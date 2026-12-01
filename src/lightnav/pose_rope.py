"""Continuous reference-camera rotation compensation for HF Qwen3-VL vision RoPE."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from lightnav.geometry import _visual, as_calibration


def patch_grid(height, width, merge_size, *, device=None):
    """Native (row, col) in merge-block order, before either spatial pooling."""
    if min(height, width, merge_size) <= 0 or height % merge_size or width % merge_size:
        raise ValueError("invalid pre-merge grid")
    row, col = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    return (torch.stack((row, col), -1).reshape(height // merge_size, merge_size, width // merge_size, merge_size, 2)
            .permute(0, 2, 1, 3, 4).reshape(-1, 2))


def rotation_offsets(rays, grid, reference, patch_size, merge_size):
    """Reuse normalized R_body_from_cur K_cur^-1 p. Origin and depth are excluded."""
    reference = as_calibration(reference)
    reference_rotation = reference.T_body_from_cam[:3, :3]
    offsets, valid_rows = [], []
    start = 0
    for t, h, w in grid.reshape(-1, 3).tolist():
        count = t * h * w
        native = patch_grid(h, w, merge_size).repeat(t, 1).double()
        ref = reference.resized((h * patch_size, w * patch_size))
        directions = rays[start:start + count, 3:].double() @ reference_rotation
        uvw = directions @ ref.K.T
        z = uvw[:, 2]
        grid_xy = ((uvw[:, :2] / z.clamp_min(1e-6)[:, None]) + .5) / patch_size - .5
        rotated = grid_xy.flip(-1)
        bounds = rotated.new_tensor([h - 1, w - 1])
        # RoPE interpolates only within the reference patch-centre lattice.
        # Float32 ray normalization can move nominal boundary centres by ~1e-6.
        valid = (z > 1e-6) & ((rotated >= -1e-5) & (rotated <= bounds + 1e-5)).all(-1)
        delta = rotated.clamp_min(0).minimum(bounds) - native
        delta = torch.where(delta.abs() < 1e-5, 0., delta)
        offsets.append(torch.where(valid[:, None], delta, 0.).float())
        valid_rows.append(valid)
        start += count
    if start != len(rays) or not offsets:
        raise ValueError("RoPE geometry and ray rows disagree")
    return torch.cat(offsets), torch.cat(valid_rows)


def enable_pose_rope(model, calibration):
    visual = _visual(model)
    ref = as_calibration(calibration).to_dict()
    if hasattr(visual, 'pose_rope_alpha'):
        if visual._pose_rope_reference != ref:
            raise ValueError("pose RoPE reference differs from the installed reference")
        return
    visual._pose_rope_reference = ref
    visual._pose_rope_offsets = ContextVar('vision_rope_offsets', default=None)
    native = visual.rot_pos_emb
    visual.pose_rope_alpha = torch.nn.Parameter(torch.zeros((), device=visual.patch_embed.proj.weight.device))

    def compensated(grid_thw):
        delta = visual._pose_rope_offsets.get()
        native_phase = native(grid_thw)
        if delta is None or delta.shape != (native_phase.shape[0], 2):
            raise ValueError("pose RoPE requires one calibrated offset per pre-merge patch")
        # Algebraically (g_native + alpha * delta) * inv_freq. At alpha=0 this
        # adds exact zeros while still differentiating alpha through Q and K.
        inv_freq = visual.rotary_pos_emb.inv_freq.float()
        correction = delta.float().unsqueeze(-1) * inv_freq * visual.pose_rope_alpha
        return native_phase + correction.flatten(1).to(native_phase.dtype)

    visual.rot_pos_emb = compensated


@contextmanager
def pose_rope_context(model, offsets):
    visual = getattr(getattr(model, 'model', None), 'visual', None)
    var = getattr(visual, '_pose_rope_offsets', None)
    if var is None:
        if offsets is not None:
            raise ValueError("camera RoPE offsets supplied with pose_rope disabled")
        yield
        return
    token = var.set(offsets)
    try:
        yield
    finally:
        var.reset(token)
