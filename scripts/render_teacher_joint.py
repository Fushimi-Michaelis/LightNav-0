#!/usr/bin/env python3
"""Replay published teacher decisions and build per-episode joint-view observations."""
import argparse
import hashlib
import json
import os
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from lightnav.pose_pairs import dense_patch_matches, sampled_depth
from lightnav.vln_utils import APOS_ROTL_ID, APOS_ROTR_ID, APOS_STOP_ID, encode_point_pixel
from lightnav_habitat.viewpoint import CameraRig, for_condition, mount_calibration
from lightnav_habitat.vlnce import VLNCEEnv
from prepare_pose_pairs import digest, read_rows, write_json, write_overlay

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ('apos', 'opos', 'act_l0', 'act_l1', 'act_l2')


def select_episode_ids(run, plan, requested):
    if requested:
        return requested
    if plan['identity']['mode'] not in ('all', 'trajectory_manifest'):
        raise ValueError('--all-successful needs a full rollout plan')
    expected = {row['episode_id'] for row in plan['primary']}
    stats = list(read_rows(run/'episode_stats.jsonl'))
    if len(stats) != len(expected) or {row['episode_id'] for row in stats} != expected:
        raise ValueError('wait for the full teacher rollout and its aggregate export to finish')
    return [row['episode_id'] for row in stats if row['success']]


def joint_point(field, token, evidence, transform, intrinsics, depth):
    code = token['code']
    if field == 'apos' and code in (APOS_ROTL_ID, APOS_ROTR_ID, APOS_STOP_ID):
        return code, {'status': 'body_action'}
    if evidence['status'] != 'estimated_3d':
        return None, {'status': 'unknown', 'source_status': evidence['status']}
    xyz = (transform @ [*evidence['camera_xyz_m_estimate'], 1])[:3]
    z = float(xyz[2])
    audit = {'joint_xyz_m_estimate': xyz.tolist()}
    hidden_code = 0 if field == 'opos' else None
    if z <= 0:
        return hidden_code, dict(audit, status='behind')
    u, v = (intrinsics @ xyz)[:2] / z
    audit['joint_uv'] = [u, v]
    h, w = depth.shape
    if not (-.5 <= u < w-.5 and -.5 <= v < h-.5):
        return hidden_code, dict(audit, status='out_of_frame')
    observed, good, edge = sampled_depth(depth, np.array([[u, v]]))
    if not good[0] or edge[0]:
        return None, dict(audit, status='depth_unknown')
    audit['joint_observed_z_m'] = float(observed[0])
    tol = max(.06, .025*z)
    if z > observed[0] + tol:
        return hidden_code, dict(audit, status='occluded')
    if z < observed[0] - tol:
        return None, dict(audit, status='depth_disagreement')
    return encode_point_pixel(u+.5, v+.5, w, h), dict(audit, status='visible')


def draw_points(path, std, joint, decision, audit):
    canvas = Image.new('RGB', (2*std.width, std.height))
    canvas.paste(std); canvas.paste(joint, (std.width, 0))
    draw = ImageDraw.Draw(canvas)
    for field, color in [('apos', 'cyan'), ('opos', 'yellow')]:
        src = decision['point_evidence_std'][field].get('pixel_uv')
        dst = audit[field].get('joint_uv')
        if src and dst and audit[field]['status'] == 'visible':
            points = [tuple(src), (dst[0]+std.width, dst[1])]
            draw.line(points, fill=color, width=2)
            for x, y in points:
                draw.ellipse([x-3,y-3,x+3,y+3], outline=color, width=2)
    canvas.save(path)


def render_episode(a, identity, summary, mount, stage, video, vocab):
    eid = summary['episode_id']
    shard = a.run/'episodes'/eid
    frames = list(read_rows(shard/'frames.jsonl'))
    original_decisions = list(read_rows(shard/'decisions.jsonl'))
    decisions = {row['frame_index']:row for row in original_decisions}
    if len(decisions) != len(original_decisions):
        raise ValueError('multiple teacher decisions reference the same frame')
    selection = stage/'episode.json'
    write_json(selection, [{'episode_id':eid, 'scene_id':summary['scene_id']}])
    ref = summary['camera_calibration_std']
    joint = mount_calibration(mount, ref['image_size'], mount['hfov_deg'])
    if not np.allclose(mount['T_body_from_cam'], joint['T_body_from_cam']) or not np.allclose(ref['K'], joint['K']):
        raise ValueError('calibration mismatch')
    transform = np.linalg.solve(joint['T_body_from_cam'], ref['T_body_from_cam'])
    baseline = for_condition(mount, 'baseline')
    calibrated_baseline = mount_calibration(baseline, ref['image_size'], mount['hfov_deg'])
    if not np.allclose(calibrated_baseline['T_body_from_cam'], ref['T_body_from_cam']):
        raise ValueError('reference camera does not match the recorded standard mount')
    for name in ('standard','joint','matches'):
        (stage/name).mkdir()
    if a.save_depth:
        (stage/'depth').mkdir()
    rig = CameraRig()
    env = VLNCEEnv(str(a.habitat_config), data_path=identity['data_dir'], scenes_dir=identity['scene_dir'],
                   split='train', seed=identity['seed'], episode_manifest=str(selection), rollout_observations=True)
    counts = {'frames':0, 'valid_decisions':0, 'complete_labels':0}
    points_drawn = set()
    with closing(env), (stage/'samples.jsonl').open('w') as target:
        obs, info = env.reset()
        if str(info['episode_id']) != eid or not info['scene_id'].endswith(summary['scene_id']):
            raise ValueError('wrong replay episode')
        sim = env._habitat_env.sim
        proxy = SimpleNamespace(get_agent=sim.get_agent, get_sensor_observations=sim.get_sensor_observations,
                                sensor_suite=SimpleNamespace(get_observations=lambda data: data))
        for i, frame in enumerate(frames):
            rgb = np.ascontiguousarray(obs['rgb'])
            if i != frame['frame_index'] or hashlib.sha256(rgb.tobytes()).hexdigest() != frame['rgb_sha256']:
                raise ValueError(f'{eid}/{i}: standard RGB hash mismatch')
            state = obs['rollout_body_world']
            if (not np.allclose(state['position_m'], frame['body_world']['position_m'], atol=1e-5, rtol=0)
                    or not np.isclose(abs(np.dot(state['rotation_xyzw'], frame['body_world']['rotation_xyzw'])),1,atol=1e-5)):
                raise ValueError(f'{eid}/{i}: body pose mismatch')
            std = Image.fromarray(rgb)
            z_ref = obs['rollout_depth_optical_z_m']
            perturbed = rig.apply_and_render(proxy, mount, {})
            img = Image.fromarray(perturbed['rgb'][...,:3])
            z_joint = perturbed['depth'].squeeze()
            rig.apply_and_render(proxy, baseline, {})
            name = f'{i:05d}'
            std.save(stage/'standard'/f'{name}.png')
            img.save(stage/'joint'/f'{name}.png')
            if a.save_depth:
                np.savez_compressed(stage/'depth'/f'{name}.npz', joint=z_joint, standard=z_ref)
            counts['frames'] += 1
            d = decisions.get(i)
            if d and d['teacher_label_valid']:
                counts['valid_decisions'] += 1
                matches = dense_patch_matches(joint, ref, z_joint, z_ref, **video)
                np.savez_compressed(stage/'matches'/f'{name}.npz', **{k:matches[k] for k in ('indices','ref_rc','valid','reason')})
                if i == 0:
                    write_overlay(stage/'patch_matches.png', img, std, matches)
                original = d['teacher_tokens_std']
                tokens, audit = {}, {}
                for field in CHANNELS:
                    item = original[field]
                    if vocab[item['token']] != item['id'] or d['raw_generation_ids'][item['position']] != item['id']:
                        raise ValueError('teacher token failed checkpoint ID verification')
                    if field.startswith('act'):
                        tokens[field] = {'id':item['id'], 'token':item['token']}
                        continue
                    evidence = d['point_evidence_std'][field]
                    if evidence['status'] == 'estimated_3d':
                        x,y = evidence['depth_pixel_xy']
                        if not np.isclose(z_ref[y,x],evidence['optical_z_m'],atol=1e-5,rtol=0):
                            raise ValueError(f'{eid}/{i}: standard point depth mismatch')
                    code, audit[field] = joint_point(field,item,evidence,transform,np.array(joint['K']),z_joint)
                    literal = f'<{field}_{code}>'
                    tokens[field] = None if code is None else {'token':literal, 'id':vocab[literal]}
                visible = {key for key in audit if audit[key]['status']=='visible'}
                if visible - points_drawn:
                    draw_points(stage/f'points_{name}.png', std, img, d, audit)
                    points_drawn |= visible
                counts['complete_labels'] += int(all(tokens.values()))
                row = {'frame_index':i, 'decision_id':d['decision_id'], 'history_segments':d['history_segments'],
                       'teacher_tokens_std':original, 'student_tokens_joint':tokens, 'point_evidence_std':d['point_evidence_std'],
                       'joint_point_evidence':audit, 'matches':int(matches['valid'].sum()),
                       'terminal':bool(d['execution']['terminated'])}
                target.write(json.dumps(row, allow_nan=False)+'\n')
            if i+1 < len(frames):
                execution = d['execution'] if d else summary['last_execution']
                if not execution or execution['env_step_after'] != i+1 or not execution['execution_confirmed']:
                    raise ValueError('no verified action for next observed frame')
                obs, _, terminated, truncated, info = env.step(execution['action_sent'])
                if bool(terminated or truncated) != (i+2 == len(frames)):
                    raise ValueError('episode termination differs from recording')
    if not info.get('success') or counts['valid_decisions'] != summary['valid_decisions']:
        raise ValueError('success or decision count differs from original')
    return counts, joint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('run','out'):
        p.add_argument('--'+field, required=True, type=Path)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument('--episode-id', action='append')
    selection.add_argument('--all-successful', action='store_true', help='Replay the completed full run’s successful episodes.')
    p.add_argument('--save-depth', action='store_true')
    p.add_argument('--habitat-config', type=Path, default=ROOT/'habitat_server/configs/vlnce_r2r.yaml')
    a = p.parse_args()
    plan = json.loads((a.run/'selection.json').read_text())
    identity = plan['identity']
    pose_path = Path(identity['pose_manifest'])
    if digest(pose_path)!=identity['pose_manifest_sha256'] or digest(a.habitat_config)!=identity['simulator_sha256']:
        raise ValueError('recording configuration mismatch')
    episode_ids = select_episode_ids(a.run, plan, a.episode_id)
    ids = set(episode_ids)
    if not ids or len(ids) != len(episode_ids) or not all(i.isdecimal() for i in ids):
        raise ValueError('expected unique original episode IDs')
    mounts = {(r['scene_id'],r['episode_id'],r['pose_id']):r for r in read_rows(pose_path) if r['episode_id'] in ids}
    model = Path(identity['model'])
    tokenizer = json.loads((model/'tokenizer.json').read_text())
    vocab = {v['content']:v['id'] for v in tokenizer['added_tokens']}
    common = json.loads((model/'eval_config.json').read_text())['common']
    vp = json.loads((model/'processor_config.json').read_text())['video_processor']
    video = dict(model_hw=common['video_size'],patch=vp['patch_size'],merge=vp['merge_size'])
    episodes = a.out/'episodes'
    episodes.mkdir(parents=True,exist_ok=True)
    for eid in episode_ids:
        shard = a.run/'episodes'/eid
        s = json.loads((shard/'summary.json').read_text())
        if not s['success'] or s['episode_id']!=eid:
            raise ValueError('requires a published successful episode')
        mount = mounts[s['scene_id'],eid,s['joint_pose_id']]
        if str(mount['trajectory_id']) != str(s['trajectory_id']):
            raise ValueError('joint camera belongs to another trajectory')
        settings = {'source':str(shard.resolve()), 'source_sha256':{f:digest(shard/f) for f in ('summary.json','frames.jsonl','decisions.jsonl')},
                    'pose_manifest_sha256':identity['pose_manifest_sha256'],'geometry':video,'save_depth':a.save_depth,
                    'mount':mount}
        dest = episodes/eid
        if dest.exists():
            if json.loads((dest/'metadata.json').read_text())['settings']!=settings:
                raise ValueError('existing output differs from requested input')
            print('already rendered',eid,flush=True)
            continue
        started = time.monotonic()
        with TemporaryDirectory(dir=episodes) as tmp:
            stage = Path(tmp)/'episode'
            stage.mkdir()
            counts,joint = render_episode(a,identity,s,settings['mount'],stage,video,vocab)
            write_json(stage/'metadata.json',dict(settings=settings, counts=counts, calibration=joint,
                       elapsed_seconds=time.monotonic()-started, episode_id=eid, scene_id=s['scene_id'],
                       trajectory_id=s['trajectory_id'],instruction=s['instruction']))
            stage.rename(dest)
        print(eid,counts,flush=True)


if __name__ == '__main__':
    main()
