"""Read-only teacher labels and matched observations from the stock Habitat policy."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from lightnav.habitat.policy import extract_instruction
from lightnav.habitat.results import make_json_safe
from lightnav.vln_utils import APOS_VOCAB_SIZE, OPOS_VOCAB_SIZE, decode_point_pixel_center

FIELDS = ('apos', 'opos', 'act_l0', 'act_l1', 'act_l2')
_TOKEN = re.compile(r'<(apos|opos|act_l[012])_(\d+)>')
DEPTH = {'source': 'Habitat-Sim raw RGB-aligned depth', 'definition': 'positive optical-axis Z',
         'unit': 'metres', 'invalid': 'missing, nonfinite or nonpositive'}


def scene_key(scene: str) -> str:
    if '/mp3d/' in scene:
        return 'mp3d/' + scene.split('/mp3d/', 1)[1]
    if scene.startswith('mp3d/'):
        return scene
    raise ValueError(f'Not an MP3D scene: {scene}')


def rgb_sha256(rgb):
    return hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def _finite_measure(info, key):
    value = info.get(key)
    return float(value) if value is not None and math.isfinite(value) else None


def extract_teacher_tokens(ids, tokenizer, levels):
    """Select atomic tokens by their actual model IDs. Never tokenize generated text again."""
    limits = dict(zip(FIELDS, (APOS_VOCAB_SIZE, OPOS_VOCAB_SIZE, *levels), strict=True))
    found = []
    for position, (token_id, literal) in enumerate(zip(ids, tokenizer.convert_ids_to_tokens(ids), strict=True)):
        match = _TOKEN.fullmatch(literal) if literal is not None else None
        if match:
            field, number = match.groups()
            found.append((field, {'id': token_id, 'token': literal, 'code': int(number), 'position': position}))
    if tuple(field for field, _ in found) != FIELDS:
        return None, 'expected one ordered apos, opos, act_l0, act_l1, act_l2'
    for field, item in found:
        if item['code'] >= limits[field]:
            return None, f'{field} code outside the checkpoint vocabulary'
    return dict(found), None


def point_evidence(tokens, obs):
    cal = obs['rollout_camera_calibration']
    h, w = cal['image_size']
    depth = obs.get('rollout_depth_optical_z_m')
    result = {}
    for field in ('apos', 'opos'):
        decoded = decode_point_pixel_center(tokens[field]['code'], w, h)
        if decoded is None:
            result[field] = {'status': 'special_token'}
            continue
        # The pointing decoder measures from the image edge. K uses integer-pixel centres.
        u, v = decoded[0] - .5, decoded[1] - .5
        x, y = math.floor(u + .5), math.floor(v + .5)
        point = {'grid_center_from_image_edge': list(decoded), 'pixel_uv': [u, v], 'depth_pixel_xy': [x, y]}
        z = float(depth[y, x]) if depth is not None and depth.shape == (h, w) else None
        if z is None:
            point.update(status='missing_depth', optical_z_m=None)
        elif not math.isfinite(z) or z <= 0:
            point.update(status='invalid_depth', optical_z_m=None)
        else:
            ray = np.linalg.solve(np.asarray(cal['K']), [u, v, 1.])
            point.update(status='estimated_3d', optical_z_m=z, camera_xyz_m_estimate=(z * ray).tolist())
        result[field] = point
    return result


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as fd:
        json.dump(make_json_safe(value), fd, indent=2, ensure_ascii=False, allow_nan=False)
        fd.write('\n')
        fd.flush()
        os.fsync(fd.fileno())
    temporary.replace(path)


def write_jsonl(path, records):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as fd:
        for row in records:
            fd.write(json.dumps(make_json_safe(row), ensure_ascii=False, allow_nan=False) + '\n')
        fd.flush()
        os.fsync(fd.fileno())
    temporary.chmod(0o444)
    temporary.replace(path)


class RolloutAlignmentError(RuntimeError):
    """Environment and frozen selection differ. Abort rather than label a wrong episode."""


class EpisodeCapture:
    def __init__(self, entry, episodes, reference):
        import torch

        self.entry, self.episodes, self.reference = entry, episodes, reference
        self.started = time.monotonic()
        self.frames, self.decisions = [], []
        self.instruction = entry['instruction']
        self.probe = None
        self.pending = None
        self.execution_steps = 0
        torch.cuda.reset_peak_memory_stats()

    def frame(self, obs, info):
        frame = len(self.frames)
        if int(info['steps']) != frame:
            raise RolloutAlignmentError('observation index disagrees with the Habitat step')
        cal = obs['rollout_camera_calibration']
        if (cal['convention'] != self.reference['convention'] or cal['image_size'] != self.reference['image_size']
                or not np.allclose(cal['K'], self.reference['K'], atol=1e-7, rtol=0)
                or not np.allclose(cal['T_body_from_cam'], self.reference['T_body_from_cam'], atol=1e-6, rtol=0)):
            raise RolloutAlignmentError('teacher observation differs from the standard camera')
        state = obs['rollout_body_world']
        self.frames.append({'frame_index': frame, 'env_steps': frame, 'body_world': state,
                            'rgb_sha256': rgb_sha256(obs['rgb'])})
        if frame == 0:
            self.calibration = cal
            q, q0 = np.array(state['rotation_xyzw']), np.array(self.entry['start_rotation'])
            if (not np.allclose(state['position_m'], self.entry['start_position'], atol=1e-5)
                    or not np.isclose(abs(q @ q0), 1., atol=1e-5)):
                raise RolloutAlignmentError('initial observation differs from dataset start pose')

    def decision(self, obs, generation, policy_info, tokenizer, levels):
        frame = len(self.frames) - 1
        generation = generation or {}
        ids = generation.get('token_ids')
        tokens, parse_error = (extract_teacher_tokens(ids, tokenizer, levels) if ids is not None
                               else (None, 'generation unavailable'))
        segments = generation.get('history_segments', [])
        if ids is not None:
            used = [i for seg in segments for i in seg['frame_indices']]
            if not used or min(used) < 0 or max(used) != frame:
                raise RolloutAlignmentError('model-selected history disagrees with rollout frame indices')
        row = {'decision_id': len(self.decisions), 'frame_index': frame, 'history_segments': segments,
               'raw_generation_ids': ids, 'raw_generation_text': generation.get('text'),
               'teacher_tokens_std': tokens, 'token_parse_error': parse_error,
               'controller_fallback': bool(policy_info.get('decode_error')),
               'controller_decode_error': policy_info.get('decode_error'),
               'action_waypoint_index': policy_info.get('action_waypoint_index'),
               'action_waypoint': policy_info.get('action_waypoint'),
               'point_evidence_std': point_evidence(tokens, obs) if tokens is not None else None,
               'execution': None}
        self.decisions.append(row)
        self.pending = row
        if self.probe is None and frame >= 2 and tokens is not None:
            self.probe = (frame, obs['rgb'].copy())

    def execute(self, action):
        frame = len(self.frames)-1
        execution = {'frame_index': frame, 'env_step_requested': frame+1, 'action_sent': action,
                     'decision_id': self.pending['decision_id'] if self.pending is not None else None,
                     'runner_forced_stop': self.pending is None, 'execution_confirmed': False}
        if self.pending is not None:
            self.pending['execution'] = execution
        self.last_execution = execution
        return execution

    def finish(self, info, *, terminated=False, truncated=False, error=None):
        import torch

        had_step = hasattr(self, 'last_execution')
        forced = had_step and self.last_execution['runner_forced_stop']
        reason = info.get('termination_reason', 'unknown')
        success = bool(info.get('success', False)) and error is None
        timeout = bool(forced or (truncated and not terminated))
        for row in self.decisions:
            exec_ = row['execution'] or {}
            row['teacher_label_valid'] = bool(row['teacher_tokens_std'] and not row['controller_fallback']
                                              and exec_.get('execution_confirmed'))
        target = self.episodes / self.entry['episode_id']
        with TemporaryDirectory(prefix='.episode-', dir=self.episodes) as tmp:
            stage = Path(tmp) / 'episode'
            stage.mkdir()
            write_jsonl(stage/'frames.jsonl', self.frames)
            write_jsonl(stage/'decisions.jsonl', self.decisions)
            if success and self.probe is not None:
                Image.fromarray(self.probe[1]).save(stage/'rgb_std_probe.png')
            meta = {**self.entry, 'instruction': self.instruction, 'success': success, 'timeout': timeout,
                    'status': 'exception' if error is not None else 'timeout' if timeout else 'completed',
                    'environment_termination_reason': reason, 'terminated': terminated, 'truncated': truncated,
                    'runner_forced_stop': bool(forced), 'last_execution': self.last_execution if had_step else None,
                    'env_steps': self.execution_steps, 'generation_attempts': len(self.decisions),
                    'decision_count': sum(row['raw_generation_ids'] is not None for row in self.decisions),
                    'valid_decisions': sum(row['teacher_label_valid'] for row in self.decisions),
                    'final_distance_m': _finite_measure(info, 'distance_to_goal'), 'spl': _finite_measure(info, 'spl'),
                    'camera_calibration_std': getattr(self, 'calibration', None), 'depth': DEPTH,
                    'probe_frame_index': self.probe[0] if success and self.probe is not None else None,
                    'error': error, 'peak_torch_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_torch_reserved_bytes': torch.cuda.max_memory_reserved(),
                    'elapsed_seconds': time.monotonic()-self.started}
            write_json(stage/'summary.json', meta)
            stage.rename(target)
        print(f"[teacher] completed {meta['episode_id']} success={success} steps={meta['env_steps']} "
              f"decisions={meta['decision_count']} seconds={meta['elapsed_seconds']:.2f}", flush=True)


class RecordingEnv:
    """Instrument the existing eval loop's environment without changing its action choices."""

    def __init__(self, remote, entries, episodes, reference):
        self.remote, self.entries, self.episodes, self.reference = remote, iter(entries), episodes, reference
        self.current = None
        self.info = {}

    def reset(self):
        if self.current is not None:
            raise RuntimeError('eval reset before the previous episode reached a terminal observation')
        entry = next(self.entries)
        self.current = EpisodeCapture(entry, self.episodes, self.reference)
        self.info = {}
        obs, self.info = self.remote.reset()
        key = scene_key(self.info['scene_id']), str(self.info['episode_id'])
        if key != (entry['scene_id'], entry['episode_id']):
            raise RolloutAlignmentError(f'expected episode {entry["episode_id"]}, received {key}')
        instruction = extract_instruction(obs)
        if instruction != entry['instruction']:
            raise RolloutAlignmentError(f'wrong instruction for episode {entry["episode_id"]}')
        self.current.instruction = instruction
        self.current.frame(obs, self.info)
        return obs, self.info

    def step(self, action):
        capture = self.current
        execution = capture.execute(action)
        result = self.remote.step(action)
        obs, _, terminated, truncated, info = result
        self.info = info
        capture.frame(obs, info)
        capture.execution_steps = int(info['steps'])
        execution.update(execution_confirmed=True, env_step_after=int(info['steps']), terminated=terminated,
                         truncated=truncated, environment_termination_reason=info.get('termination_reason'),
                         environment_action_summary=info.get('termination_details', {}).get('executed_action'))
        capture.pending = None
        if terminated or truncated:
            capture.finish(info, terminated=terminated, truncated=truncated)
            self.current = None
        return result

    def close(self):
        # The launcher owns the server process. Avoid a second RPC on an outstanding
        # REQ socket following a timeout.
        self.remote.disconnect()

    def finish_exception(self, exc):
        if self.current is None or isinstance(exc, (StopIteration, RolloutAlignmentError)):
            return False
        self.current.finish(self.info, error={'type': type(exc).__name__, 'message': str(exc)})
        self.current = None
        return True


class RecordingPolicy:
    def __init__(self, policy, engine, bundle, env):
        self.policy, self.engine, self.bundle, self.env = policy, engine, bundle, env

    def reset(self, obs):
        self.policy.reset(obs)

    def stop_action(self):
        return self.policy.stop_action()

    def get_info(self):
        return self.policy.get_info()

    def act(self, obs, info):
        self.engine.last_rollout_generation = None
        try:
            return self.policy.act(obs, info)
        finally:
            self.env.current.decision(obs, self.engine.last_rollout_generation, self.get_info(),
                                      self.bundle.tokenizer, self.policy.rvq.levels)


def published_summaries(out, entries):
    for entry in entries:
        path = out/'episodes'/entry['episode_id']/'summary.json'
        if path.is_file():
            row = json.loads(path.read_text())
            if any(row[key] != entry[key] for key in ('episode_id', 'scene_id', 'cohort')):
                raise RolloutAlignmentError(f'published episode differs from plan: {path}')
            yield row


def export_indexes(out, summaries):
    write_jsonl(out/'episode_stats.jsonl', summaries)

    def records():
        for episode in summaries:
            if not episode['success']:
                continue
            eid = episode['episode_id']
            folder = out/'episodes'/eid
            with (folder/'decisions.jsonl').open() as fd:
                for line in fd:
                    row = json.loads(line)
                    if row['teacher_label_valid']:
                        yield {**row, **{k: episode[k] for k in ('episode_id','scene_id','trajectory_id','instruction',
                                                                 'cohort','joint_pose_id','camera_calibration_std')},
                               'frame_states': f'episodes/{eid}/frames.jsonl'}
    write_jsonl(out/'teacher_index.jsonl', records())
