"""Dense calibrated patch matches using raw Habitat optical-axis depth in metres."""
from __future__ import annotations

import numpy as np


REASONS = ('valid', 'joint_invalid', 'joint_depth_edge', 'behind', 'out_of_frame',
           'reference_invalid', 'reference_depth_edge', 'occluded', 'depth_disagreement')


def patch_rows(height, width, merge):
    grid = np.stack(np.mgrid[:height, :width], axis=-1)
    return grid.reshape(height // merge, merge, width // merge, merge, 2).transpose(0, 2, 1, 3, 4).reshape(-1, 2)


def resize_k(camera, size):
    sy, sx = np.asarray(size) / camera['image_size']
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]]) @ camera['K']


def sampled_depth(depth, uv, footprint=0.):
    h, w = depth.shape
    x, y = np.nan_to_num(uv, nan=0., posinf=0., neginf=0.).T
    x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    i, j = x.astype(int), y.astype(int)
    i1, j1 = np.minimum(i + 1, w - 1), np.minimum(j + 1, h - 1)
    four = np.stack((depth[j, i], depth[j, i1], depth[j1, i], depth[j1, i1]), axis=-1)
    a, b = x - i, y - j
    z = ((1-a)*(1-b)*four[:, 0] + a*(1-b)*four[:, 1] + (1-a)*b*four[:, 2] + a*b*four[:, 3])
    values = four
    if np.any(footprint):
        radius = np.broadcast_to(footprint, (len(uv), 2))
        corners = np.stack([depth[np.clip(np.rint(y + sy * radius[:, 1]), 0, h-1).astype(int),
                                  np.clip(np.rint(x + sx * radius[:, 0]), 0, w-1).astype(int)]
                            for sx, sy in [(-1,-1),(-1,1),(1,-1),(1,1)]], axis=-1)
        values = np.concatenate((values, corners), axis=-1)
    good = np.isfinite(values).all(-1) & (values > 1e-5).all(-1)
    edge = np.ptp(np.where(np.isfinite(values), values, 0.), axis=-1) > np.maximum(.14, .07*z)
    return z, good, edge


def dense_patch_matches(joint, reference, depth_joint, depth_reference, *, model_hw, patch=16, merge=2,
                        depth_representation='optical_z'):
    h, w = model_hw
    native = patch_rows(h//patch, w//patch, merge)
    uv_model = (native[:, ::-1] + .5) * patch - .5
    uv_h = np.c_[uv_model, np.ones(len(native))]
    k_joint_model = resize_k(joint, model_hw)
    rays = np.linalg.solve(k_joint_model, uv_h.T).T
    joint_uv = (rays @ np.asarray(joint['K']).T)[:, :2]
    scale = np.asarray(joint['image_size'])[::-1] / np.asarray(model_hw)[::-1]
    z_joint, joint_valid, joint_edge = sampled_depth(depth_joint, joint_uv, footprint=scale * patch / 4)
    joint_factor = np.linalg.norm(rays, axis=-1) if depth_representation == 'ray_distance' else 1.
    t_ref_joint = np.linalg.solve(reference['T_body_from_cam'], joint['T_body_from_cam'])
    xyz_joint = rays * (z_joint / joint_factor)[:, None]
    xyz_ref = xyz_joint @ t_ref_joint[:3, :3].T + t_ref_joint[:3, 3]
    z_ref = xyz_ref[:, 2]
    in_front = np.isfinite(z_ref) & (z_ref > 1e-5)
    ref_rays = xyz_ref / np.where(in_front, z_ref, 1.)[:, None]
    ref_uv = (ref_rays @ np.asarray(reference['K']).T)[:, :2]
    ref_model_uv = (ref_rays @ resize_k(reference, model_hw).T)[:, :2]
    ref_rc = (((ref_model_uv + .5) / patch) - .5)[:, ::-1]
    inside = ((ref_rc >= -1e-6) & (ref_rc <= [h//patch-1+1e-6,w//patch-1+1e-6])).all(-1)
    z_read, ref_valid, ref_edge = sampled_depth(depth_reference, ref_uv)
    depth_pred = np.linalg.norm(xyz_ref, axis=-1) if depth_representation == 'ray_distance' else z_ref
    residual = depth_pred - z_read
    tolerance = np.maximum(.06, .025*depth_pred)
    reason = np.select([~joint_valid, joint_edge, ~in_front, ~inside, ~ref_valid, ref_edge,
                        residual > tolerance, -residual > tolerance], list(range(1, 9)), default=0)
    return {'indices': np.arange(len(native), dtype=np.int64),
            'ref_rc': np.nan_to_num(ref_rc, nan=0., posinf=0., neginf=0.).clip([0,0],[h//patch-1,w//patch-1]).astype(np.float32),
            'valid': reason == 0, 'reason': reason.astype(np.uint8),
            'joint_uv': joint_uv, 'ref_uv': ref_uv, 'depth_residual': residual}
