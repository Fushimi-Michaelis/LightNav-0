"""Single-device offline adapter training and resumable optimizer state."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import signal
import time
from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml
from transformers import set_seed

from lightnav.geometry import CameraCalibration, load_geometry, save_geometry
from lightnav.geometry_dataset import TrainingManifest
from lightnav.geometry_sampling import R2R_GOAL_POLICY, stop_capped_indices
from lightnav.geometry_training import (
    collate_training_inputs, forward_training_batch, load_training_bundle, process_training_sample,
)

from lightnav.vision_distill import (
    PairTeacherCache, capture_premerge, cosine_logits, current_tubelet, select_matches, vision_kl,
)
from lightnav.vit_lora import ViTLoRAConfig

CHANNELS = ("apos", "opos", "act_l0", "act_l1", "act_l2")
GIB = 1024 ** 3


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def split_indices(manifest, path, fraction, seed):
    identity = {"manifest_sha256": manifest.sha256, "rows": len(manifest), "fraction": fraction, "seed": seed}
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved["source"] != identity:
            raise ValueError(f"split {path} was prepared for a different manifest, seed or fraction")
        return saved["train"], saved["validation"]
    trajectories = defaultdict(list)
    episode_keys = {}
    for i, row in enumerate(manifest.rows()):
        key = row["scene_id"], row["episode_id"]
        if key not in episode_keys:
            trajectory = row.get("trajectory_id")
            if trajectory is None:
                shard = manifest.path.parent / "episodes" / str(row["episode_id"]) / "episode.json"
                record = json.loads(shard.read_text())
                if (record["scene_id"], record["episode_id"]) != key:
                    raise ValueError(f"archived trajectory has inconsistent identity: {shard}")
                trajectory = record["trajectory_id"]
            episode_keys[key] = (key[0], str(trajectory))
        trajectories[episode_keys[key]].append(i)
    if len(trajectories) < 2:
        raise ValueError("a trajectory-disjoint split requires at least two source trajectories")
    keys = sorted(trajectories)
    random.Random(seed).shuffle(keys)
    count = min(len(keys) - 1, max(1, round(len(keys) * fraction)))
    validation_keys, train_keys = keys[:count], keys[count:]
    train = sorted(i for key in train_keys for i in trajectories[key])
    validation = sorted(i for key in validation_keys for i in trajectories[key])
    write_json(path, {"source": identity, "validation_trajectories": validation_keys,
                      "train": train, "validation": validation})
    return train, validation


def _tensor_digest(named_tensors):
    digest = hashlib.sha256()
    for name, tensor in sorted(named_tensors):
        value = tensor.detach().cpu().contiguous()
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}\n".encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def trainable_groups(model, optimizer):
    groups = defaultdict(list)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if name == "model.visual.pose_rope_alpha":
                groups["pose_rope"].append((name, parameter))
            elif ".geometry_mlp." in name:
                groups["mlp"].append((name, parameter))
            elif name.startswith("model.visual.blocks.") and ".attn." in name and ".lora." in name:
                groups["lora"].append((name, parameter))
            else:
                raise ValueError(f"unexpected trainable parameter {name}")
    actual = [id(p) for group in optimizer.param_groups for p in group["params"]]
    expected = [id(p) for tensors in groups.values() for _, p in tensors]
    if not groups.get("mlp") or sorted(actual) != sorted(expected):
        raise ValueError("optimizer and trainable model parameter sets differ")
    return dict(groups)


def _processed(bundle, manifest, index, paired=False):
    row = manifest[index]
    sample = manifest.load_sample(bundle, row)
    inputs = process_training_sample(bundle, sample)
    if paired:
        inputs['_current_tubelet'] = current_tubelet(sample, inputs)
    return inputs, row


def form_micro_batches(examples, maximum_size, patch_budget):
    pending, patches = [], 0
    for example in examples:
        count = len(example["_patch_rays"])
        if patch_budget and count > patch_budget:
            raise ValueError(f"sample needs {count} ViT patches; raise --patch-budget above {patch_budget}")
        if pending and (len(pending) == maximum_size or (patch_budget and patches + count > patch_budget)):
            yield pending
            pending, patches = [], 0
        pending.append(example)
        patches += count
    if pending:
        yield pending


def _lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup - 1)
    return .1 + .9 * .5 * (1 + math.cos(math.pi * min(progress, 1.)))


def _adapter_initialization(path, config, reference, base_weights):
    path = path.resolve(strict=True)
    adapter = json.loads((path / "geometry_config.json").read_text())
    lora = config.get("vit_lora")
    expected_lora = asdict(ViTLoRAConfig(**lora)) if lora is not None else None
    expected_reference = CameraCalibration.load(reference).to_dict() if reference else None
    if adapter.get("vit_lora") != expected_lora or adapter.get("pose_rope_reference") != expected_reference:
        raise ValueError("initial adapter LoRA or Pose RoPE configuration differs from this run")
    source_run = path / "run.json"
    if source_run.is_file() and json.loads(source_run.read_text())["settings"]["base_weights"] != base_weights:
        raise ValueError("initial adapter used a different base checkpoint")
    return {"path": str(path), "sha256": {
        name: hashlib.sha256((path / name).read_bytes()).hexdigest()
        for name in ("geometry_config.json", "geometry_mlp.safetensors")
    }}


def _save_state(output, bundle, optimizer, scheduler, step, initial, eval_record):
    path = output / f"checkpoint-{step:08d}"
    if path.exists():
        raise FileExistsError(path)
    with TemporaryDirectory(prefix=".checkpoint-", dir=output) as tmp:
        stage = Path(tmp) / "state"
        save_geometry(bundle.model, stage)
        torch.save({"step": step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state() if bundle.device.type == "cuda" else None,
                    "python_rng": random.getstate(), "initial_mlp_sha256": initial}, stage / "training_state.pt")
        (stage / "run.json").write_bytes((output / "run.json").read_bytes())
        if eval_record is not None:
            write_json(stage / "eval.json", eval_record)
        stage.rename(path)
    write_json(output / "latest.json", {"checkpoint": path.name, "global_step": step})
    return path


@torch.no_grad()
def evaluate(bundle, manifest, indices):
    correct = torch.zeros(5, dtype=torch.long, device=bundle.device)
    action_correct = torch.zeros((), dtype=torch.long, device=bundle.device)
    loss_sum, logits = 0., []
    for i in indices:
        example, _ = _processed(bundle, manifest, i)
        result = forward_training_batch(bundle.model, collate_training_inputs(bundle, [example]), supervised_only=True)
        matched = result.logits.argmax(-1)[:5] == result.targets[:5]
        correct += matched
        action_correct += matched[2:].all()
        loss_sum += result.loss.item()
        logits.append((str(i), result.logits.cpu()))
    return {"indices": indices, "loss": loss_sum / (7 * len(indices)),
            "accuracy": dict(zip(CHANNELS, (correct / len(indices)).tolist())),
            "action_exact_match": action_correct.item() / len(indices),
            "logits_sha256": _tensor_digest(logits)}


def _parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--model-path", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True, help="Shared trajectory-disjoint split JSON.")
    p.add_argument("--validation-fraction", type=float, default=.01)
    p.add_argument("--eval-samples", type=int, default=16, help="Deterministic validation subset; 0 disables eval.")
    p.add_argument("--seed", type=int, default=20261124)
    duration = p.add_mutually_exclusive_group(required=True)
    duration.add_argument("--epochs", type=int)
    duration.add_argument("--steps", type=int)
    p.add_argument("--micro-batch", type=int, default=1, help="Samples per forward pass (default: 1).")
    batch = p.add_mutually_exclusive_group()
    batch.add_argument("--batch-size", type=int, help="Effective batch size. Defaults to config training.batch_size.")
    batch.add_argument("--grad-accum", type=int, help="Set gradient accumulation steps directly.")
    p.add_argument("--patch-budget", type=int, default=0, help="Max pre-merge ViT patches per micro-batch; 0 disables.")
    p.add_argument("--checkpointing", choices=("none", "vision", "all"), default="vision")
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--learning-rate", type=float, help="Override the peak AdamW learning rate in the config.")
    p.add_argument("--stop-cap", type=float, help="Optional R2R STOP sampling fraction cap.")
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--resume", action="store_true", help="Restore the last complete checkpoint in --output.")
    p.add_argument("--init-adapter", type=Path, help="Initialize a new run from adapter weights with a fresh optimizer.")
    p.add_argument("--verify-reload", action="store_true", help="Reload latest adapter on the base and verify its eval.")
    p.add_argument("--order", type=Path, help="Frozen sequence of training row indices to iterate in order.")
    p.add_argument("--stop-after", type=int, help="Stop this invocation at an optimizer step and save for resume.")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                   help="CPU runs use FP32 for functional validation.")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--pose-rope", action="store_true", help="Enable reference-camera visual RoPE.")
    p.add_argument("--pose-rope-reference", type=Path, default=Path("configs/pose_rope_reference.json"))
    p.add_argument("--vision-distill", action=argparse.BooleanOptionalAction, default=None, help="Enable pre-merger visual KL.")
    p.add_argument("--pair-cache", type=Path, help="Directory containing the offline teacher cache.")
    p.add_argument("--vision-temperature", type=float, default=.1)
    p.add_argument("--vision-weight", type=float, default=.1)
    p.add_argument("--vision-warmup", type=int, default=100)
    p.add_argument("--audit-vision-kl", action="store_true", help="Audit visual-only gradients on one real batch.")
    p.add_argument("--audit-updates", action="store_true", help="Verify the first two updates and frozen parameter versions.")
    return p


def run(args, config):
    torch.set_num_threads(args.cpu_threads)
    cuda = args.device == "cuda"
    if cuda and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("this single-GPU training entry requires CUDA with BF16 support")
    base_path = (args.model_path or Path(config["model"]["model_path"])).resolve(strict=True)
    manifest = TrainingManifest(args.manifest)
    train, validation = split_indices(manifest, args.split, args.validation_fraction, args.seed)
    val_ids = random.Random(args.seed).sample(validation, min(len(validation), args.eval_samples))
    order = None
    if args.order:
        explicit = json.loads(args.order.read_text())
        allowed = set(train)
        order = explicit["indices"]
        if (explicit["manifest_sha256"] != manifest.sha256 or not order or any(i not in allowed for i in order)
                or args.stop_cap is not None or args.epochs is not None):
            raise ValueError("explicit order must use this training split with --steps and without --stop-cap")
    ref_path = args.pose_rope_reference if args.pose_rope else config["model"].get("pose_rope_reference")
    ref_path = Path(ref_path).resolve(strict=True) if ref_path else None
    pairs = None
    if args.vision_distill:
        pairs = PairTeacherCache(args.pair_cache, manifest, args.split, base_path,
                                 args.vision_temperature, train if order is None else order)
        if ref_path and json.loads(ref_path.read_text()) != pairs.metadata['reference']:
            raise ValueError('pose RoPE and distillation use different reference calibration')
    effective = args.micro_batch * args.grad_accum
    stop_rows = None
    epoch_size = len(train)
    if args.stop_cap is not None:
        train_members = set(train)
        stop_rows = set()
        for i, row in enumerate(manifest.rows()):
            if i not in train_members:
                continue
            if row.get("sample_policy") != R2R_GOAL_POLICY:
                raise ValueError("STOP cap only supports the R2R goal_location sample policy")
            if row["is_expert_stop"]:
                stop_rows.add(i)
        cap = Fraction(str(args.stop_cap))
        motion = len(train) - len(stop_rows)
        if motion == 0:
            raise ValueError("STOP cap requires motion samples")
        # Largest prefix with at most one pass through motion rows.
        rate = min(cap, Fraction(len(stop_rows), len(train)))
        # At prefix N, N - floor(N * rate) is the number of motion rows.
        epoch_size = (motion * rate.denominator) // (rate.denominator - rate.numerator)
    per_epoch = math.ceil(epoch_size / effective)
    total_steps = args.steps if args.steps is not None else per_epoch * args.epochs
    warmup = min(args.warmup_steps, total_steps - 1)
    checkpoint_source = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(base_path.glob("*.safetensors"))}
    settings = {"config": config, "base_path": str(base_path), "base_weights": checkpoint_source,
                "manifest": str(manifest.path.resolve()), "manifest_sha256": manifest.sha256,
                "split_sha256": hashlib.sha256(args.split.read_bytes()).hexdigest(),
                "order_sha256": hashlib.sha256(args.order.read_bytes()).hexdigest() if args.order else None,
                "train_rows": len(train), "validation_rows": len(validation), "train_epoch_rows": epoch_size,
                "validation_indices": val_ids, "seed": args.seed, "micro_batch": args.micro_batch,
                "grad_accum": args.grad_accum, "effective_batch": effective, "patch_budget": args.patch_budget,
                "checkpointing": args.checkpointing, "steps": total_steps, "warmup_steps": warmup,
                "stop_cap": args.stop_cap, "torch": torch.__version__, "cuda": torch.version.cuda,
                "train_device": args.device, "pose_rope_reference": str(ref_path) if ref_path else None,
                "pose_rope_reference_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest() if ref_path else None,
                "vision_distill": {"cache_sha256": hashlib.sha256((pairs.directory/"cache.json").read_bytes()).hexdigest(),
                                    "temperature": args.vision_temperature, "weight": args.vision_weight,
                                    "warmup": args.vision_warmup} if pairs else None}
    if args.learning_rate is not None:
        settings["learning_rate"] = args.learning_rate
    continuing = args.resume or args.verify_reload
    saved_run = None
    if continuing:
        saved_run = json.loads((args.output / "run.json").read_text())
        if "adapter_initialization" in saved_run["settings"]:
            settings["adapter_initialization"] = saved_run["settings"]["adapter_initialization"]
        if saved_run["settings"] != settings:
            raise ValueError("resume/evaluation requires the same model, data, and schedule arguments")
    else:
        if args.init_adapter is not None:
            rope_reference = ref_path if args.pose_rope or config["model"].get("pose_rope") else None
            settings["adapter_initialization"] = _adapter_initialization(
                args.init_adapter, config, rope_reference, checkpoint_source)
        args.output.mkdir(parents=True, exist_ok=False)
    run_lock = (args.output / ".train.lock").open("a")
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    set_seed(args.seed)
    bundle, optimizer = load_training_bundle(args.config, model_path=base_path, seed=args.seed,
                                              checkpointing=args.checkpointing, device=args.device,
                                              pose_rope_reference=ref_path if args.pose_rope else None,
                                              learning_rate=args.learning_rate)
    if args.init_adapter is not None:
        load_geometry(bundle.model, settings["adapter_initialization"]["path"])
    groups = trainable_groups(bundle.model, optimizer)
    if saved_run is not None and "adapter_initialization" in settings:
        initial = saved_run["initial_mlp_sha256"]
        lora_initial = saved_run["initial_lora_sha256"]
    else:
        initial = _tensor_digest(groups["mlp"])
        lora_initial = _tensor_digest(groups["lora"]) if "lora" in groups else None
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: _lr_factor(i, total_steps, warmup))
    model = bundle.model
    param_report = {key: {"tensors": {name: p.numel() for name, p in group},
                          "total": sum(p.numel() for _, p in group)} for key, group in groups.items()}
    optimizer_count = sum(p.numel() for g in optimizer.param_groups for p in g["params"])
    free, total_memory = torch.cuda.mem_get_info() if cuda else (None, None)
    prototypes = pairs.prototypes.to(bundle.device) if pairs else None
    log_path = args.output / "metrics.jsonl"

    def log(**metrics):
        line = json.dumps(metrics, allow_nan=False)
        with log_path.open("a") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    progress = 0
    if continuing:
        candidates = sorted(args.output.glob("checkpoint-[0-9]*"))
        if not candidates:
            raise FileNotFoundError("no complete training checkpoint")
        latest = candidates[-1]
        load_geometry(model, latest)
        state = torch.load(latest / "training_state.pt", map_location="cpu")
        progress = state["step"]
        if state["initial_mlp_sha256"] != initial:
            raise ValueError("resume initial geometry MLP checksum mismatch")
        if args.verify_reload:
            expected = json.loads((latest / "eval.json").read_text())
            actual = evaluate(bundle, manifest, expected["indices"])
            if any(actual.get(key) != value for key, value in expected.items()):
                raise RuntimeError(f"reloaded validation does not match saved checkpoint: {actual}")
            log(event="reload_verified", step=progress, **actual)
            return
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        if cuda:
            torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])
        log(event="resume", step=progress, next_lr=optimizer.param_groups[0]["lr"])
    else:
        environment = {"gpu": torch.cuda.get_device_name() if cuda else None,
                       "free_after_load_gib": free/GIB if cuda else None,
                       "total_gib": total_memory/GIB if cuda else None,
                       "frozen_dtype": str(next(model.parameters()).dtype), "adapter_dtype": "torch.float32",
                       "ce_dtype": "torch.float32", "attention": model.config._attn_implementation,
                       "training_lm_head": "native_full_sequence",
                       "use_cache": False}
        write_json(args.output / "run.json", {"settings": settings, "environment": environment,
                                              "initial_mlp_sha256": initial, "initial_lora_sha256": lora_initial,
                                              "trainable": param_report,
                                              "optimizer_parameters": optimizer_count})
        log(event="start", initial_mlp_sha256=initial, initial_lora_sha256=lora_initial, trainable=param_report,
            optimizer_parameters=optimizer_count, environment=environment)

    stopped = False

    def request_stop(_signal, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    end = min(total_steps, args.stop_after or total_steps)
    cached_epoch, epoch_indices = None, None
    audited = [(name, p) for group in groups.values() for name, p in group]
    frozen = [(p, p._version) for p in model.parameters() if not p.requires_grad] if args.audit_updates else []
    kl_audited = False
    for step in range(progress, end):
        epoch, batch_index = divmod(step, per_epoch)
        if order is not None:
            indices = [order[(step * effective + offset) % len(order)] for offset in range(effective)]
        else:
            if epoch != cached_epoch:
                epoch_indices = list(train)
                random.Random(args.seed + epoch).shuffle(epoch_indices)
                if stop_rows is not None:
                    records = [{"sample_policy": R2R_GOAL_POLICY, "is_expert_stop": i in stop_rows} for i in epoch_indices]
                    schedule = list(stop_capped_indices(records, epoch_size, args.stop_cap, args.seed + epoch))
                    epoch_indices = [epoch_indices[i] for i, _ in schedule]
                cached_epoch = epoch
            indices = epoch_indices[batch_index * effective:(batch_index + 1) * effective]
        started = time.monotonic()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        original = {name: p.detach().clone() for name, p in audited} if args.audit_updates and step < 2 else None
        items = [_processed(bundle, manifest, i, paired=pairs is not None) for i in indices]
        examples, records = zip(*items)
        batches = list(form_micro_batches(examples, args.micro_batch, args.patch_budget))
        patches = [sum(len(x["_patch_rays"]) for x in batch) for batch in batches]
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=bundle.device)
        kl_sum, entropy_sum = 0., 0.
        cached = {id(example): pairs[i] for example, i in zip(examples, indices)} if pairs else {}
        match_count = sum(len(pair[0]) for pair in cached.values())
        weight = args.vision_weight * min((step+1)/max(1,args.vision_warmup),1.) if pairs else 0.
        try:
            for cpu_batch in batches:
                phase = "collate"
                batch = collate_training_inputs(bundle, cpu_batch)
                phase = "forward"
                targets = [cached[id(example)] for example in cpu_batch] if pairs else []
                if any(len(pair[0]) for pair in targets):
                    with capture_premerge(model) as features:
                        result = forward_training_batch(model, batch)
                    if len(features) != 1:
                        raise RuntimeError("expected one pre-merger ViT tensor")
                    hidden, teacher = select_matches(features.pop(), cpu_batch, targets)
                    kl, entropy = vision_kl(cosine_logits(hidden, prototypes), teacher, args.vision_temperature)
                    kl_sum += kl.detach().item()
                    entropy_sum += entropy.detach().item()
                    if args.audit_vision_kl and not kl_audited:
                        grads = torch.autograd.grad(kl/max(1,match_count), [p for _, p in audited],
                                                    retain_graph=True, allow_unused=True)
                        audit_norms = {name: grad.norm().item() for (name,_),grad in zip(audited,grads) if grad is not None}
                        if any(not any(audit_norms.get(name,0.)>0 for name,_ in groups[key]) for key in ('mlp','lora')):
                            raise RuntimeError("visual KL did not reach the geometry MLP and visual LoRA")
                        if prototypes.requires_grad or teacher.requires_grad:
                            raise RuntimeError("teacher targets must be frozen")
                        log(event="vision_kl_gradient_audit", step=step+1, gradient_norms=audit_norms,
                            teacher_requires_grad=False)
                        kl_audited = True
                    penalty = kl * (weight/match_count)
                else:
                    result = forward_training_batch(model, batch)
                    penalty = 0.
                loss_sum += result.loss.detach() * (7 * len(cpu_batch))
                phase = "backward"
                (result.loss * (len(cpu_batch) / len(indices)) + penalty).backward()
                del result, batch, penalty
        except torch.OutOfMemoryError:
            log(event="oom", step=step + 1, phase=phase, indices=indices, patches=patches,
                allocated_gib=torch.cuda.max_memory_allocated() / GIB,
                reserved_gib=torch.cuda.max_memory_reserved() / GIB)
            raise
        group_norms = {key: torch.linalg.vector_norm(torch.stack([
            p.grad.norm() for _, p in group if p.grad is not None])).item()
            for key, group in groups.items() if any(p.grad is not None for _, p in group)}
        alpha_grad = model.model.visual.pose_rope_alpha.grad if "pose_rope" in groups else None
        alpha_grad = alpha_grad.item() if alpha_grad is not None else None
        norm = torch.nn.utils.clip_grad_norm_([p for _, p in audited], 1., error_if_nonfinite=True)
        if not torch.isfinite(loss_sum):
            raise RuntimeError(f"non-finite loss at step {step + 1}")
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        changed = {}
        if original is not None:
            changed = {key: [name for name, p in group if not torch.equal(original[name], p)]
                       for key, group in groups.items()}
            if any(not names for names in changed.values()) or any(p._version != ver or p.grad is not None for p, ver in frozen):
                raise RuntimeError("an adapter group did not update or a frozen parameter changed")
            if step == 1 and any(len(changed[key]) != len(group) for key, group in groups.items()):
                raise RuntimeError("some trainable tensors did not update after two consecutive steps")
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        progress = step + 1
        stop_count = sum(row.get("is_teacher_stop", row.get("is_expert_stop", False)) for row in records)
        nav_ce = loss_sum.item() / (7 * len(indices))
        mean_kl = kl_sum / max(1, match_count)
        log(event="train", step=progress, epoch=epoch + 1, loss=nav_ce+weight*mean_kl,
            nav_ce=nav_ce, vision_kl=mean_kl, weighted_vision_kl=weight*mean_kl, vision_weight=weight,
            vision_matches=match_count, teacher_entropy=entropy_sum/match_count if match_count else None,
            pose_rope_alpha_grad=alpha_grad,
            grad_norm=norm.item(), adapter_grad_norms=group_norms,
            pose_rope_alpha=(model.model.visual.pose_rope_alpha.item() if "pose_rope" in groups else None),
            pose_rope_fallback=(sum(x["_pose_rope_fallback"] for x in examples) / sum(patches)
                                if "pose_rope" in groups else None), lr=lr, next_lr=optimizer.param_groups[0]["lr"], samples=len(indices),
            indices=indices, stops=stop_count, histories=[len(row["frames"]) for row in records],
            micro_batch_sizes=[len(b) for b in batches], vit_patches=patches, elapsed_sec=elapsed,
            samples_per_sec=len(indices) / elapsed,
            allocated_gib=torch.cuda.max_memory_allocated()/GIB if cuda else None,
            reserved_gib=torch.cuda.max_memory_reserved()/GIB if cuda else None, updates=changed)
        if stopped or progress == end or progress % args.save_every == 0:
            eval_record = evaluate(bundle, manifest, val_ids) if val_ids else None
            if eval_record:
                log(event="validation", step=progress, **eval_record)
            path = _save_state(args.output, bundle, optimizer, scheduler, progress, initial, eval_record)
            log(event="checkpoint", step=progress, path=str(path), interrupted=stopped or progress < total_steps)
        if stopped:
            break


def main():
    parser = _parser()
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.init_adapter is not None and (args.resume or args.verify_reload):
        parser.error("--init-adapter starts a new run and cannot be combined with --resume or --verify-reload")
    if args.learning_rate is not None and (not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("--learning-rate must be positive and finite")
    if args.micro_batch < 1:
        parser.error("--micro-batch must be positive")
    if args.grad_accum is None:
        batch_size = args.batch_size
        if batch_size is None:
            batch_size = config.get("training", {}).get("batch_size", 4 * args.micro_batch)
        if type(batch_size) is not int or batch_size < 1 or batch_size % args.micro_batch:
            parser.error("effective batch size must be a positive multiple of --micro-batch")
        args.grad_accum = batch_size // args.micro_batch
    positive = (args.grad_accum, args.save_every, args.steps or args.epochs or 0)
    if (min(positive) < 1 or not 0 < args.validation_fraction < 1
            or min(args.eval_samples, args.patch_budget, args.warmup_steps, args.seed) < 0
            or (args.stop_after is not None and args.stop_after < 1)
            or (args.stop_cap is not None and not 0 <= args.stop_cap < 1)):
        parser.error("invalid training duration, batch, split, or sampling arguments")
    if args.vision_distill is None:
        args.vision_distill = bool(config.get("vision_distill", False))
    if (args.vision_distill != bool(args.pair_cache) or args.cpu_threads<1 or args.vision_warmup<0
            or not math.isfinite(args.vision_temperature) or args.vision_temperature<=0
            or not math.isfinite(args.vision_weight) or args.vision_weight<0
            or (args.audit_vision_kl and not args.vision_distill)):
        parser.error("invalid vision distillation options")
    run(args, config)
