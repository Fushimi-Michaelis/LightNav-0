"""Differentiable RGB and navigation supervision for calibrated vision adapters."""

from __future__ import annotations

import re
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import torch
import yaml
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from lightnav.geometry import _visual, as_calibration, freeze_for_geometry_training, geometry_context
from lightnav.inference.config import InferenceConfig
from lightnav.inference.frame_preprocessing import choose_video_size, rgb_frame_to_model_tensor
from lightnav.inference.model import load_hf_model
from lightnav.inference.samples import build_slowfast_prompt, build_vln_traj_sample
from lightnav.slowfast import slowfast_segments
from lightnav.pose_rope import enable_pose_rope, pose_rope_context

_FIVE_TOKENS = re.compile(
    r"<apos_\d+><opos_\d+><act_l0_\d+><act_l1_\d+><act_l2_\d+>"
)


def load_training_bundle(config_path: str | Path, *, model_path=None, seed=None, checkpointing="none",
                         device=None, pose_rope_reference=None, learning_rate=None):
    """Load the HF base and train only the geometry MLP and optional ViT LoRA."""
    config = yaml.safe_load(Path(config_path).read_text())
    if config.get("trainable") != "geometry_mlp" or config.get("loss") != "causal_lm":
        raise ValueError("expected trainable: geometry_mlp and loss: causal_lm; add vit_lora to enable LoRA")
    options = dict(config["model"])
    if model_path is not None:
        options["model_path"] = str(model_path)
    options.setdefault("attn_implementation", "sdpa")
    if device is not None:
        options["device"] = device
    if pose_rope_reference is not None:
        options.update(pose_rope=True, pose_rope_reference=str(pose_rope_reference))
    weight_dtype = torch.float32 if options.get("device") == "cpu" else torch.bfloat16
    inference = InferenceConfig(**options)
    if not inference.geometry_enabled or inference.backend != "hf":
        raise ValueError("geometry training needs geometry_enabled=true and backend=hf")
    requested = config.get("vit_lora")
    if seed is None:
        bundle = load_hf_model(inference, task_type="vlnce", weight_dtype=weight_dtype)
    else:
        # Isolate MLP initialization from model loading and the optional LoRA RNG stream.
        if inference.geometry_checkpoint:
            raise ValueError("use --init-adapter or --resume to train with saved adapters")
        from lightnav.geometry import enable_geometry

        inference.geometry_enabled = False
        pose_rope, reference = inference.pose_rope, inference.pose_rope_reference
        inference.pose_rope, inference.pose_rope_reference = False, None
        bundle = load_hf_model(inference, task_type="vlnce", weight_dtype=weight_dtype)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            enable_geometry(bundle.model)
        bundle.geometry_enabled = bundle.data_processor.geometry_enabled = True
        if pose_rope:
            from lightnav.geometry import CameraCalibration

            if reference is None:
                raise ValueError("pose_rope requires a standard calibration JSON")
            enable_pose_rope(bundle.model, CameraCalibration.load(reference))
            bundle.data_processor.pose_rope_reference = _visual(bundle.model)._pose_rope_reference
    installed = getattr(_visual(bundle.model), "_vit_lora_config", None)
    if requested is not None:
        from lightnav.vit_lora import ViTLoRAConfig, enable_vit_lora

        enable_vit_lora(bundle.model, ViTLoRAConfig(**requested))
    elif installed is not None:
        raise ValueError("vit_lora setting does not match the supplied adapter checkpoint")
    params = freeze_for_geometry_training(bundle.model)
    set_training_checkpointing(bundle.model, checkpointing)
    optimizer_options = dict(config["optimizer"])
    if learning_rate is not None:
        optimizer_options["lr"] = learning_rate
    optimizer = torch.optim.AdamW(params, **optimizer_options)
    return bundle, optimizer


def set_training_checkpointing(model, mode):
    if mode not in ("none", "vision", "all"):
        raise ValueError(f"unknown checkpointing mode {mode}")
    for blocks, active in ((_visual(model).blocks, mode != "none"),
                           (model.model.language_model.layers, mode == "all")):
        for block in blocks:
            block.gradient_checkpointing = active
            block._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
            # HF checks this flag on the block. Frozen child modules remain in eval mode.
            block.training = active
    model.config.use_cache = False
    model.config.text_config.use_cache = False


def build_training_sample(bundle, rgb_frames, instruction: str, navigation_tokens: str,
                          camera_calibration: Any, *, aspect_mode: str = "stretch") -> dict:
    """Same RGB resize/normalization, SlowFast layout and prompt as inference.

    ``rgb_frames`` is the FULL history up to this decision, never future frames.
    Targets must already be calibrated/correct for this view; no pseudo labels
    or synthetic labels are silently generated here.
    """
    if _FIVE_TOKENS.fullmatch(navigation_tokens) is None:
        raise ValueError("expected exactly apos, opos, act_l0, act_l1, act_l2 navigation tokens")
    tokens = re.findall(r"<[^>]+>", navigation_tokens)
    tokenizer = bundle.tokenizer
    for token in tokens:
        tid = tokenizer.convert_tokens_to_ids(token)
        if tid is None or tid == tokenizer.unk_token_id or tokenizer.encode(
            token, add_special_tokens=False
        ) != [tid]:
            raise ValueError(f"navigation target is not a registered single token: {token}")
    if not getattr(bundle, "geometry_enabled", False):
        raise ValueError("training bundle must enable geometry")
    if getattr(bundle, "action_method", None) != "rvq":
        raise ValueError("five-token geometry experiment requires an RVQ checkpoint")
    cal = as_calibration(camera_calibration)
    if not len(rgb_frames):
        raise ValueError("training sample needs observed RGB frames")
    if aspect_mode not in ("stretch", "keep"):
        raise ValueError("aspect_mode must be stretch or keep")
    size = bundle.video_size
    if aspect_mode == "keep":
        vp = bundle.processor.video_processor
        size = choose_video_size(cal.image_size, size, multiple=vp.patch_size * vp.merge_size)
    def preprocess(index):
        frame = rgb_frames[index]
        if tuple(frame.shape[:2]) != cal.image_size:
            raise ValueError("RGB source size differs from calibrated image_size")
        return rgb_frame_to_model_tensor(frame, size)

    total = len(rgb_frames)
    if bundle.slowfast_tiers:
        selection = slowfast_segments(total - 1, total, bundle.slowfast_tiers)
        frames = {i: preprocess(i) for i in sorted({i for seg in selection for i in seg["frame_ids"]})}
        segments = [{"video": torch.stack([frames[i] for i in seg["frame_ids"]]),
                     "frame_indices": seg["frame_ids"], "total_frames": total,
                     "pool_spatial": seg["pool_spatial"], "pool_mode": seg["pool_mode"]}
                    for seg in selection]
        sample = build_slowfast_prompt(segments, instruction, bundle)
    else:
        video = torch.stack([preprocess(i) for i in range(total)])
        sample = build_vln_traj_sample(video, instruction, list(range(total)), bundle)
    sample["conversations"][-1]["value"] = navigation_tokens
    sample["camera_calibration"] = cal
    sample.pop("_allow_vit_cache", None)
    return sample


def prepare_training_batch(bundle, sample: dict) -> dict:
    return collate_training_inputs(bundle, [process_training_sample(bundle, sample)])


def process_training_sample(bundle, sample):
    inputs = bundle.data_processor.process_sample(sample, add_generation_prompt=False)
    answer = sample["conversations"][-1]["value"]
    expected = bundle.tokenizer.encode(answer + "<|im_end|>\n", add_special_tokens=False)
    positions = torch.where(inputs["labels"] != -100)[0]
    expected_suffix = torch.arange(inputs["input_ids"].numel() - len(expected), inputs["input_ids"].numel())
    if (len(expected) != 7 or not torch.equal(positions, expected_suffix)
            or inputs["labels"][positions].tolist() != expected):
        raise ValueError("expected five navigation tokens, EOT, and newline at the supervised suffix")
    return inputs


def collate_training_inputs(bundle, examples):
    """Right pad text; concatenate grid, pixels and ray rows in matching sample order."""
    length = max(x["input_ids"].numel() for x in examples)
    batch = {}
    for key, pad in (("input_ids", bundle.tokenizer.pad_token_id), ("attention_mask", False),
                     ("labels", -100)):
        values = [F.pad(x[key], (0, length - x[key].shape[-1]), value=pad) for x in examples]
        batch[key] = torch.stack(values)
    # HF generation currently falls back to three repeated text positions because
    # the inference processor discards mm_token_type_ids. Match that path.
    positions = (batch["attention_mask"].long().cumsum(-1) - 1).masked_fill(~batch["attention_mask"], 0)
    batch["position_ids"] = positions.unsqueeze(0).expand(3, -1, -1)
    if all(x["input_ids"].numel() == length for x in examples):
        batch.pop("attention_mask")
    for key in ("pixel_values_videos", "video_grid_thw", "_patch_rays"):
        batch[key] = torch.cat([x[key] for x in examples])
    if "_pose_rope_delta" in examples[0]:
        batch["_pose_rope_delta"] = torch.cat([x["_pose_rope_delta"] for x in examples])
    # A batch may mix pooled and unpooled samples. The latter have no metadata.
    if any("_original_video_grid_thw" in x for x in examples):
        batch["_original_video_grid_thw"] = torch.cat([
            x.get("_original_video_grid_thw", x["video_grid_thw"]) for x in examples
        ])
        batch["_post_vit_pool_factors"] = torch.cat([
            x.get("_post_vit_pool_factors", torch.ones(len(x["video_grid_thw"]), dtype=torch.long))
            for x in examples
        ])
    for key, value in batch.items():
        dtype = next(bundle.model.parameters()).dtype if key == "pixel_values_videos" else value.dtype
        batch[key] = value.to(device=bundle.device, dtype=dtype)
    return batch


class SupervisedOutput(NamedTuple):
    loss: torch.Tensor
    logits: torch.Tensor
    targets: torch.Tensor


def forward_training_batch(model, batch: dict, *, supervised_only=False):
    """Native HF shifted causal-LM cross entropy, WITH autograd through frozen layers.

    Call ``loss.backward()`` and the adapter optimizer normally. Never
    call the inference engine here: its generate path intentionally uses no_grad.
    """
    inputs = dict(batch)
    rays = inputs.pop("_patch_rays", None)
    rope_delta = inputs.pop("_pose_rope_delta", None)
    grid = inputs.pop("_original_video_grid_thw", None)
    factors = inputs.pop("_post_vit_pool_factors", None)
    inputs.pop("_post_vit_pool_spatial", None)
    target = getattr(model, "_post_vit_target", None)
    previous_grid = getattr(target, "_post_vit_original_grid", None)
    previous_factors = getattr(target, "_post_vit_pool_factors", None)
    if target is not None:
        target._post_vit_original_grid = grid
        target._post_vit_pool_factors = factors
    try:
        with geometry_context(model, rays), pose_rope_context(model, rope_delta):
            if supervised_only:
                labels = inputs.pop("labels")[:, 1:]
                mask = labels.ne(-100)
                hidden = model.model(**inputs, use_cache=False).last_hidden_state
                logits = model.lm_head(hidden[:, :-1][mask])
                targets = labels[mask]
                return SupervisedOutput(F.cross_entropy(logits.float(), targets, reduction="sum"), logits, targets)
            return model(**inputs, use_cache=False)
    finally:
        if target is not None:
            target._post_vit_original_grid = previous_grid
            target._post_vit_pool_factors = previous_factors
