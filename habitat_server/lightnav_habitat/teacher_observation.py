"""Capture Habitat-Sim's actual camera and raw sensor observation for teacher rollouts."""
from __future__ import annotations

import numpy as np

from .viewpoint import mount_calibration


def _xyzw(rotation):
    return list(rotation.vector) + [rotation.scalar]


def add_rollout_observation(sim, obs):
    from habitat_sim.utils.common import quat_to_coeffs

    agent = sim.get_agent(0)
    rgb, depth = [agent._sensors[name] for name in ('rgb', 'depth')]
    rgb_spec, depth_spec = rgb.specification(), depth.specification()
    if (not np.allclose(rgb.node.translation, depth.node.translation)
            or not np.allclose(_xyzw(rgb.node.rotation), _xyzw(depth.node.rotation))
            or float(rgb_spec.hfov) != float(depth_spec.hfov)):
        raise RuntimeError('rollout RGB/depth camera calibration mismatch')
    # Habitat-Lab caches the exact Sim RGBD used by the task observation. Its public
    # depth observation is clipped and usually normalized. Store raw optical Z.
    raw = sim._prev_sim_obs
    if not np.array_equal(raw['rgb'][..., :3], obs['rgb']):
        raise RuntimeError('raw RGB does not match the returned rollout frame')
    depth_m = np.asarray(raw['depth'], dtype=np.float32).squeeze()
    if depth_m.shape != obs['rgb'].shape[:2]:
        raise RuntimeError('raw depth and RGB disagree on frame size')
    cal = mount_calibration({'rotation_xyzw': _xyzw(rgb.node.rotation), 'height_m': 0.},
                            obs['rgb'].shape[:2], float(rgb_spec.hfov))
    x, y, z = rgb.node.translation
    t = cal['T_body_from_cam']
    t[0][3], t[1][3], t[2][3] = -float(z), -float(x), float(y)
    state = sim.get_agent_state()
    obs['rollout_camera_calibration'] = cal
    obs['rollout_body_world'] = {'position_m': state.position.tolist(),
                                 'rotation_xyzw': quat_to_coeffs(state.rotation).tolist()}
    obs['rollout_depth_optical_z_m'] = depth_m
