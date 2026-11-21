"""LoRA for the fused QKV and output projections of the last Qwen3-VL vision blocks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ViTLoRAConfig:
    rank: int = 8
    alpha: float = 16
    num_layers: int = 4

    def __post_init__(self):
        if type(self.rank) is not int or self.rank < 1:
            raise ValueError("ViT LoRA rank must be a positive integer")
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("ViT LoRA alpha must be finite and positive")
        if type(self.num_layers) is not int or self.num_layers < 1:
            raise ValueError("ViT LoRA num_layers must be a positive integer")


class LoRAUpdate(nn.Module):
    def __init__(self, linear: nn.Linear, config: ViTLoRAConfig):
        super().__init__()
        kwargs = {"device": linear.weight.device, "dtype": torch.float32}
        self.A = nn.Linear(linear.in_features, config.rank, bias=False, **kwargs)
        self.B = nn.Linear(config.rank, linear.out_features, bias=False, **kwargs)
        self.scale = config.alpha / config.rank
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.B(self.A(x.to(self.A.weight.dtype))) * self.scale


def _add_update(linear, args, output):
    return output + linear.lora(args[0]).to(output.dtype)


def enable_vit_lora(model, config: ViTLoRAConfig) -> dict[str, LoRAUpdate]:
    """Validate every target before installing any update. Keep base keys intact."""
    from lightnav.geometry import _visual

    visual = _visual(model)
    if not hasattr(visual, "geometry_mlp"):
        raise ValueError("enable geometry before ViT LoRA")
    depth = len(visual.blocks)
    if config.num_layers > depth:
        raise ValueError(f"ViT LoRA num_layers exceeds visual depth {depth}")
    width = visual.config.hidden_size
    targets = {}
    for i in range(depth - config.num_layers, depth):
        attention = visual.blocks[i].attn
        for name, out_features in (("qkv", 3 * width), ("proj", width)):
            layer = getattr(attention, name, None)
            path = f"blocks.{i}.attn.{name}"
            if type(layer) is not nn.Linear or tuple(layer.weight.shape) != (out_features, width):
                raise ValueError(f"Unexpected ViT LoRA target shape or type: {path}")
            targets[path] = layer

    installed = getattr(visual, "_vit_lora_config", None)
    if installed is not None:
        if installed != config:
            raise ValueError("ViT LoRA configuration differs from the installed adapters")
        return {name: layer.lora for name, layer in targets.items()}

    adapters = {}
    for name, layer in targets.items():
        layer.requires_grad_(False)
        layer.lora = LoRAUpdate(layer, config)
        layer.register_forward_hook(_add_update)
        adapters[name] = layer.lora
    visual._vit_lora_config = config
    return adapters


def vit_lora_modules(visual) -> dict[str, LoRAUpdate]:
    return {name: module for name, module in visual.named_modules()
            if isinstance(module, LoRAUpdate)}
