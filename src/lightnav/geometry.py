"""Calibrated monocular rays and an opt-in Qwen3-VL patch-embedding residual.

Camera: OpenCV optical axes (+x right, +y down, +z forward), integer pixel
centres. Body: FLU (+x forward, +y left, +z up), metres. T_body_from_cam
maps camera points into the body frame AT THE TIME EACH IMAGE WAS CAPTURED;
it is the fixed mounting, never a world/odometry pose.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

CONVENTION = "opencv_camera_to_flu_body_metres_integer_pixel_centres"


def _matrix(value: Any, shape: tuple[int, int], name: str) -> torch.Tensor:
    value = torch.as_tensor(value, dtype=torch.float64, device="cpu").detach().clone()
    if value.shape != shape or not torch.isfinite(value).all():
        raise ValueError(f"{name} must be a finite {shape} matrix")
    return value


def _image_size(value: Any) -> tuple[int, int]:
    if len(value) != 2 or any(int(x) != x or x <= 0 for x in value):
        raise ValueError("image_size must contain positive integer [height, width]")
    return tuple(int(x) for x in value)


@dataclass(frozen=True)
class CameraCalibration:
    K: torch.Tensor
    T_body_from_cam: torch.Tensor
    image_size: tuple[int, int]

    def __post_init__(self):
        k = _matrix(self.K, (3, 3), "K")
        t = _matrix(self.T_body_from_cam, (4, 4), "T_body_from_cam")
        if not torch.allclose(k[2], torch.tensor([0., 0., 1.], dtype=k.dtype)):
            raise ValueError("K must use pinhole homogeneous pixel coordinates")
        if abs(torch.linalg.det(k).item()) < 1e-12:
            raise ValueError("K must be invertible")
        if not torch.allclose(t[3], torch.tensor([0., 0., 0., 1.], dtype=t.dtype)):
            raise ValueError("T_body_from_cam must have homogeneous last row [0,0,0,1]")
        r = t[:3, :3]
        if (not torch.allclose(r.T @ r, torch.eye(3, dtype=r.dtype), atol=1e-6, rtol=1e-6)
                or not torch.isclose(torch.linalg.det(r), r.new_tensor(1.), atol=1e-6)):
            raise ValueError("T_body_from_cam must contain a proper rigid rotation")
        object.__setattr__(self, "K", k)
        object.__setattr__(self, "T_body_from_cam", t)
        object.__setattr__(self, "image_size", _image_size(self.image_size))

    @classmethod
    def from_dict(cls, data: dict) -> CameraCalibration:
        if data.get("convention") != CONVENTION:
            raise ValueError(f"camera calibration must explicitly declare convention={CONVENTION!r}")
        keys = [key for key in ("T_body_from_cam", "T_cam_from_body") if key in data]
        if len(keys) != 1 or "K" not in data or "image_size" not in data:
            raise ValueError("calibration needs K, image_size and exactly one camera/body transform")
        t = _matrix(data[keys[0]], (4, 4), keys[0])
        if keys[0] == "T_cam_from_body":
            t = torch.linalg.inv(t)
        return cls(data["K"], t, data["image_size"])

    @classmethod
    def load(cls, path: str | Path) -> CameraCalibration:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self) -> dict:
        return {"convention": CONVENTION, "K": self.K.tolist(),
                "T_body_from_cam": self.T_body_from_cam.tolist(),
                "image_size": list(self.image_size)}

    def transformed(self, pixel_transform: Any, image_size: tuple[int, int]) -> CameraCalibration:
        """Apply known old->new pixel affine (resize/crop/pad): K_new = A @ K.

        E.g. crop (left, top) then pad (pad_left, pad_top) adds
        (-left + pad_left, -top + pad_top) to principal point. No pose change.
        """
        a = _matrix(pixel_transform, (3, 3), "pixel_transform")
        return CameraCalibration(a @ self.K, self.T_body_from_cam, image_size)

    def resized(self, image_size: tuple[int, int]) -> CameraCalibration:
        """Match F.interpolate(..., align_corners=False), including half pixels."""
        h, w = _image_size(image_size)
        sh, sw = h / self.image_size[0], w / self.image_size[1]
        a = [[sw, 0., (sw - 1.) / 2.], [0., sh, (sh - 1.) / 2.], [0., 0., 1.]]
        return self.transformed(a, (h, w))


def as_calibration(value: Any) -> CameraCalibration:
    if isinstance(value, CameraCalibration):
        return value
    if isinstance(value, dict):
        return CameraCalibration.from_dict(value)
    raise ValueError("geometry branch requires camera_calibration (K and T_body_from_cam)")


def patch_rays(calibration: CameraCalibration, grid_thw: torch.Tensor,
               patch_size: int, merge_size: int) -> torch.Tensor:
    """[sum(t*h*w),6], ordered t, block_row, block_col, inner_row, inner_col.

    Uses PRE spatial-merge / PRE post-ViT-pooling grids. The same mounting is
    repeated over all tubelets, including odd trailing-frame duplication.
    """
    rows = []
    for t, h, w in torch.as_tensor(grid_thw).reshape(-1, 3).tolist():
        if min(t, h, w) <= 0 or h % merge_size or w % merge_size:
            raise ValueError("visual grid must be positive and divisible by spatial_merge_size")
        cal = calibration.resized((h * patch_size, w * patch_size))
        rr, cc = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        # First pixel centre is 0, so a 16px patch has centre 7.5, not 8.
        uv = torch.stack(((cc + .5) * patch_size - .5,
                          (rr + .5) * patch_size - .5, torch.ones_like(rr)), dim=-1)
        uv = uv.reshape(h // merge_size, merge_size, w // merge_size, merge_size, 3)
        uv = uv.permute(0, 2, 1, 3, 4).reshape(-1, 3).double()
        d_cam = torch.linalg.solve(cal.K, uv.T).T
        d = d_cam @ cal.T_body_from_cam[:3, :3].T
        d = torch.nn.functional.normalize(d, dim=-1)
        o = cal.T_body_from_cam[:3, 3].expand_as(d)
        rows.append(torch.cat((o, d), dim=-1).repeat(t, 1))
    if not rows:
        raise ValueError("geometry branch needs a non-empty visual grid")
    return torch.cat(rows).float()


def geometry_for_sample(sample: dict, inputs: dict, *, patch_size: int,
                        merge_size: int, pool_stage: str) -> torch.Tensor:
    cal = as_calibration(sample.get("camera_calibration"))
    if sample.get("_vit_cached_keys") is not None:
        raise ValueError("geometry branch does not support selective vLLM tubelet caching")
    segments = sample["video_segments"]
    if pool_stage == "pre_vit" and any(int(s.get("pool_spatial", 1)) > 1 for s in segments):
        raise ValueError("geometry branch requires post_vit pooling for pooled history")
    grid = inputs.get("_original_video_grid_thw", inputs["video_grid_thw"])
    grid = torch.as_tensor(grid).reshape(-1, 3)
    if len(segments) != len(grid):
        raise ValueError("geometry requires one visual grid per video segment")
    for segment, (_, h, w) in zip(segments, grid.tolist()):
        if tuple(segment["video"].shape[-2:]) != (h * patch_size, w * patch_size):
            raise ValueError("unexpected processor resize/crop/padding; update calibration explicitly")
    rays = patch_rays(cal, grid, patch_size, merge_size)
    pixels = inputs["pixel_values_videos"]
    if pixels.ndim != 2 or rays.shape[0] != pixels.shape[0]:
        raise ValueError("geometry/visual token count mismatch")
    return rays


class GeometryMLP(nn.Sequential):
    def __init__(self, hidden_size: int):
        super().__init__(nn.Linear(6, 128), nn.GELU(), nn.Linear(128, hidden_size))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)


class _GeometryInjection:
    def __init__(self, visual):
        self.visual = visual
        self.rays: ContextVar = ContextVar(f"lightnav_rays_{id(self)}", default=None)
        self.handle = visual.patch_embed.register_forward_hook(self.inject)

    def inject(self, module, args, output):
        rays = self.rays.get()
        if rays is None:
            raise ValueError("geometry branch enabled but patch_rays/calibration are missing")
        if rays.shape != (output.shape[0], 6) or not torch.isfinite(rays).all():
            raise ValueError("patch_rays must be finite [visual_token_count,6]")
        mlp = self.visual.geometry_mlp
        param = next(mlp.parameters())
        # Keep the tiny adapter in FP32 even when the original model uses BF16.
        with torch.autocast(device_type=output.device.type, enabled=False):
            residual = mlp(rays.to(device=param.device, dtype=param.dtype))
        return output + residual.to(dtype=output.dtype, device=output.device)


def _visual(model):
    inner = getattr(model, "model", model)
    visual = getattr(inner, "visual", None)
    if visual is None or getattr(visual.config, "model_type", None) != "qwen3_vl_vision":
        raise TypeError("geometry branch supports the HF Qwen3-VL vision layout only")
    return visual


def enable_geometry(model, checkpoint: str | Path | None = None) -> GeometryMLP:
    """Opt-in instance-local hook; stock transformers/site-packages are untouched."""
    import transformers

    if transformers.__version__ != "5.8.0":
        raise RuntimeError("geometry layout verified only with transformers==5.8.0")
    visual = _visual(model)
    if not hasattr(visual, "geometry_mlp"):
        dim = int(visual.config.hidden_size)
        visual.geometry_mlp = GeometryMLP(dim).to(device=visual.patch_embed.proj.weight.device)
        model._geometry_injection = _GeometryInjection(visual)
    if checkpoint is not None:
        load_geometry(model, checkpoint)
    return visual.geometry_mlp


@contextmanager
def geometry_context(model, rays: torch.Tensor | None):
    """Shared by differentiable training forward and HF autoregressive generation."""
    injection = getattr(model, "_geometry_injection", None)
    if injection is None:
        if rays is not None:
            raise ValueError("patch_rays supplied while geometry branch is disabled")
        yield
        return
    if rays is None:
        raise ValueError("geometry branch enabled but camera calibration is missing")
    token = injection.rays.set(rays)
    try:
        yield
    finally:
        injection.rays.reset(token)


def freeze_for_geometry_training(model) -> list[nn.Parameter]:
    from lightnav.vit_lora import vit_lora_modules

    visual = _visual(model)
    adapters = [visual.geometry_mlp, *vit_lora_modules(visual).values()]
    model.requires_grad_(False)
    # eval disables stochastic frozen layers; it does NOT disable autograd.
    model.eval()
    for adapter in adapters:
        adapter.requires_grad_(True)
        adapter.train()
    trainable = [p for adapter in adapters for p in adapter.parameters()]
    if hasattr(visual, "pose_rope_alpha"):
        trainable.append(visual.pose_rope_alpha.requires_grad_(True))
    return trainable


def save_geometry(model, directory: str | Path) -> None:
    """Save MLP and any installed ViT LoRA weights in one adapter checkpoint."""
    from safetensors.torch import save_file

    from lightnav.vit_lora import vit_lora_modules

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    visual = _visual(model)
    mlp = visual.geometry_mlp
    weights = dict(mlp.state_dict())
    config = {"format_version": 1, "convention": CONVENTION, "hidden_size": mlp[-1].out_features,
              "bottleneck": 128, "injection": "after_patch_embed_before_absolute_position"}
    lora = getattr(visual, "_vit_lora_config", None)
    if lora is not None:
        config.update(format_version=2, vit_lora=asdict(lora))
        for name, module in vit_lora_modules(visual).items():
            weights.update({f"{name}.{k}": v for k, v in module.state_dict().items()})
    if hasattr(visual, "pose_rope_alpha"):
        config.update(format_version=3, pose_rope_reference=visual._pose_rope_reference)
        weights["pose_rope_alpha"] = visual.pose_rope_alpha
    save_file({k: v.detach().cpu().contiguous() for k, v in weights.items()},
              str(directory / "geometry_mlp.safetensors"))
    (directory / "geometry_config.json").write_text(json.dumps(config, indent=2) + "\n")


def load_geometry(model, directory: str | Path) -> None:
    from safetensors.torch import load_file

    from lightnav.vit_lora import ViTLoRAConfig, enable_vit_lora

    directory = Path(directory)
    config = json.loads((directory / "geometry_config.json").read_text())
    version = config.get("format_version")
    visual = _visual(model)
    mlp = visual.geometry_mlp
    if (version not in (1, 2, 3) or config.get("convention") != CONVENTION
            or config.get("hidden_size") != mlp[-1].out_features or config.get("bottleneck") != 128
            or config.get("injection") != "after_patch_embed_before_absolute_position"):
        raise ValueError("geometry checkpoint architecture/convention mismatch")
    weights = load_file(str(directory / "geometry_mlp.safetensors"))
    if "vit_lora" not in config and getattr(visual, "_vit_lora_config", None) is not None:
        raise ValueError("load an MLP-only checkpoint into a model without ViT LoRA")
    if "vit_lora" in config:
        lora = ViTLoRAConfig(**config["vit_lora"])
        for name, module in enable_vit_lora(model, lora).items():
            prefix = f"{name}.lora."
            state = {k[len(prefix):]: weights.pop(k) for k in list(weights) if k.startswith(prefix)}
            module.load_state_dict(state, strict=True)
    if version == 3:
        from lightnav.pose_rope import enable_pose_rope

        enable_pose_rope(model, config["pose_rope_reference"])
        with torch.no_grad():
            visual.pose_rope_alpha.copy_(weights.pop("pose_rope_alpha"))
    elif hasattr(visual, "pose_rope_alpha"):
        raise ValueError("cannot restore a checkpoint without pose RoPE into an enabled model")
    mlp.load_state_dict(weights, strict=True)
