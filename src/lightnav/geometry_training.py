"""Calibrated geometry training with optional LoRA on the vision tower.

Callers must supply five ground-truth navigation tokens. This repository does
not contain the pointing/RVQ training label builder or a calibrated RGB dataset.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch
import yaml

from lightnav.geometry import _visual, as_calibration, freeze_for_geometry_training, geometry_context
from lightnav.inference.config import InferenceConfig
from lightnav.inference.frame_preprocessing import choose_video_size, rgb_frame_to_model_tensor
from lightnav.inference.model import load_hf_model
from lightnav.inference.samples import build_vln_traj_sample
from lightnav.vit_lora import ViTLoRAConfig, enable_vit_lora

_FIVE_TOKENS = re.compile(
    r"<apos_\d+><opos_\d+><act_l0_\d+><act_l1_\d+><act_l2_\d+>"
)


def load_training_bundle(config_path: str | Path):
    """Load the HF base and train only the geometry MLP and optional ViT LoRA."""
    config = yaml.safe_load(Path(config_path).read_text())
    if config.get("trainable") != "geometry_mlp" or config.get("loss") != "causal_lm":
        raise ValueError("expected trainable: geometry_mlp and loss: causal_lm; add vit_lora to enable LoRA")
    inference = InferenceConfig(**config["model"])
    if not inference.geometry_enabled or inference.backend != "hf":
        raise ValueError("geometry training needs geometry_enabled=true and backend=hf")
    requested = config.get("vit_lora")
    lora = ViTLoRAConfig(**requested) if requested is not None else None
    bundle = load_hf_model(inference, task_type="vlnce")
    installed = getattr(_visual(bundle.model), "_vit_lora_config", None)
    if installed is not None and installed != lora:
        raise ValueError("vit_lora setting does not match the supplied adapter checkpoint")
    if lora is not None:
        enable_vit_lora(bundle.model, lora)
    params = freeze_for_geometry_training(bundle.model)
    optimizer = torch.optim.AdamW(params, **config["optimizer"])
    return bundle, optimizer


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
    if any(tuple(frame.shape[:2]) != cal.image_size for frame in rgb_frames):
        raise ValueError("RGB source size differs from calibrated image_size")
    if aspect_mode not in ("stretch", "keep"):
        raise ValueError("aspect_mode must be stretch or keep")
    size = bundle.video_size
    if aspect_mode == "keep":
        vp = bundle.processor.video_processor
        size = choose_video_size(cal.image_size, size, multiple=vp.patch_size * vp.merge_size)
    video = torch.stack([rgb_frame_to_model_tensor(frame, size) for frame in rgb_frames])
    sample = build_vln_traj_sample(video, instruction, list(range(len(rgb_frames))), bundle)
    sample["conversations"][-1]["value"] = navigation_tokens
    sample["camera_calibration"] = cal
    return sample


def prepare_training_batch(bundle, sample: dict) -> dict:
    """Single-example batch; preserve original assistant labels and loss format."""
    inputs = bundle.data_processor.process_sample(sample, add_generation_prompt=False)
    batch = {}
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            dtype = value.dtype
            if value.is_floating_point():
                dtype = torch.float32 if key == "_patch_rays" else next(bundle.model.parameters()).dtype
            value = value.to(device=bundle.device, dtype=dtype)
        batch[key] = value
    for key in ("input_ids", "attention_mask", "labels"):
        batch[key] = batch[key].unsqueeze(0)
    # Match current HF generation's fallback (processor removes mm_token_type_ids).
    # Direct forward otherwise raises in transformers 5.8. Visual RoPE is untouched.
    positions = batch["attention_mask"].long().cumsum(-1) - 1
    batch["position_ids"] = positions.unsqueeze(0).expand(3, -1, -1)
    batch.pop("image_mask", None)
    batch.pop("video_mask", None)
    if (batch["labels"] != -100).sum() < 5:
        raise ValueError("navigation targets were lost or truncated")
    return batch


def forward_training_batch(model, batch: dict):
    """Native HF shifted causal-LM cross entropy, WITH autograd through frozen layers.

    Call ``loss.backward()`` and the adapter optimizer normally. Never
    call the inference engine here: its generate path intentionally uses no_grad.
    """
    inputs = dict(batch)
    rays = inputs.pop("_patch_rays", None)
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
        with geometry_context(model, rays):
            return model(**inputs, use_cache=False)
    finally:
        if target is not None:
            target._post_vit_original_grid = previous_grid
            target._post_vit_pool_factors = previous_factors
