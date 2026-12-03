#!/usr/bin/env python3
"""Re-render one recorded teacher RGBD frame with the original Habitat camera."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from lightnav_habitat.teacher_observation import add_rollout_observation
from lightnav_habitat.vlnce import VLNCEEnv

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--episode-id', required=True)
    parser.add_argument('--frame', type=int, help='Defaults to the recorded RGB probe frame.')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--habitat-config', type=Path, default=ROOT/'habitat_server/configs/vlnce_r2r.yaml')
    args = parser.parse_args()
    if not args.episode_id.isdecimal() or (args.frame is not None and args.frame < 0):
        parser.error('expected a decimal episode ID and a nonnegative frame index')
    identity = json.loads((args.run/'selection.json').read_text())['identity']
    if hashlib.sha256(args.habitat_config.read_bytes()).hexdigest() != identity['simulator_sha256']:
        parser.error('the Habitat configuration differs from the recording')
    shard = args.run/'episodes'/args.episode_id
    episode = json.loads((shard/'summary.json').read_text())
    frame_index = args.frame if args.frame is not None else episode['probe_frame_index']
    with (shard/'frames.jsonl').open() as stream:
        frame = next((row for row in map(json.loads, stream) if row['frame_index'] == frame_index), None)
    if frame is None:
        parser.error('frame is missing; specify --frame for an episode without an RGB probe')

    from habitat_sim.utils.common import quat_from_coeffs

    with TemporaryDirectory() as tmp:
        selection = Path(tmp)/'episode.json'
        selection.write_text(json.dumps([{'scene_id': episode['scene_id'], 'episode_id': args.episode_id}]))
        env = VLNCEEnv(config_path=str(args.habitat_config), data_path=identity['data_dir'],
                       scenes_dir=identity['scene_dir'], split='train', seed=identity['seed'],
                       gpu_id=int(os.environ.get('HABITAT_SIM_GPU_ID', '0')), episode_manifest=str(selection))
        try:
            _, info = env.reset()
            if str(info['episode_id']) != args.episode_id or not info['scene_id'].endswith(episode['scene_id']):
                raise RuntimeError('Habitat loaded the wrong episode')
            sim = env._habitat_env.sim
            state = frame['body_world']
            raw = sim.get_observations_at(state['position_m'], quat_from_coeffs(state['rotation_xyzw']),
                                          keep_agent_at_new_pose=True)
            obs = {'rgb': np.ascontiguousarray(raw['rgb'][..., :3])}
            add_rollout_observation(sim, obs)
        finally:
            env.close()

    for key in ('K', 'T_body_from_cam'):
        if not np.allclose(obs['rollout_camera_calibration'][key], episode['camera_calibration_std'][key],
                           rtol=0., atol=1e-7):
            raise RuntimeError(f'replay calibration has changed: {key}')
    rgb = obs['rgb']
    sha = hashlib.sha256(rgb.tobytes()).hexdigest()
    report = {'episode_id': args.episode_id, 'frame_index': frame_index, 'body_world': state,
              'recorded_rgb_sha256': frame['rgb_sha256'], 'replay_rgb_sha256': sha,
              'rgb_exact': sha == frame['rgb_sha256'], 'depth': episode['depth']}
    depth = obs['rollout_depth_optical_z_m']
    report['point_depth_checks'] = []
    with (shard/'decisions.jsonl').open() as stream:
        for row in map(json.loads, stream):
            if row['frame_index'] != frame_index:
                continue
            for field, point in (row['point_evidence_std'] or {}).items():
                if point['status'] == 'estimated_3d':
                    x, y = point['depth_pixel_xy']
                    z = float(depth[y, x])
                    report['point_depth_checks'].append({'field': field, 'recorded_optical_z_m': point['optical_z_m'],
                                                         'replay_optical_z_m': z,
                                                         'absolute_error_m': abs(z - point['optical_z_m'])})
    if frame_index == episode['probe_frame_index']:
        saved = np.asarray(Image.open(shard/'rgb_std_probe.png').convert('RGB'))
        error = np.abs(saved.astype(np.int16) - rgb)
        report.update(max_rgb_channel_error=int(error.max()), differing_pixels=int(np.any(error != 0, axis=-1).sum()))
    args.out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(args.out/'rgb.png')
    np.save(args.out/'depth_optical_z_m.npy', depth, allow_pickle=False)
    (args.out/'replay.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))
    return 0 if report['rgb_exact'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
