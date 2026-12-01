#!/usr/bin/env python3
"""Render standard partners and dense matches at fixed archived R2R body states."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import random
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import yaml

from lightnav.pose_pairs import REASONS, dense_patch_matches
from lightnav_habitat.viewpoint import CameraRig, for_condition, mount_calibration

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def read_rows(path):
    with path.open('rb') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def select(args, scenes, split):
    validation_indices = set(split['validation'])
    bins = {'train': {}, 'validation': {}}
    fixed = {}
    rng = random.Random(args.seed)
    scene_sizes = {}
    for idx, row in enumerate(read_rows(args.archive / 'train.jsonl')):
        side = 'validation' if idx in validation_indices else 'train'
        scene = row['scene_id']; eid = row['episode_id']
        if idx in args.include_index:
            if side != 'train':
                raise ValueError(f'explicit training pair {idx} belongs to validation')
            fixed[idx] = (idx, row, side)
        if not (args.min_history <= len(row['frames']) <= args.max_history):
            continue
        if scene not in scene_sizes:
            scene_sizes[scene] = (scenes / scene).stat().st_size / 2**20
        if args.max_scene_mib and scene_sizes[scene] > args.max_scene_mib:
            continue
        bucket = bins[side].setdefault(scene, {})
        # Keep one deterministic random decision per episode before selecting across scenes.
        value = rng.random()
        if eid not in bucket or value < bucket[eid][0]:
            bucket[eid] = (value, idx, row, side)

    if set(args.include_index) != set(fixed):
        raise ValueError('requested manifest row does not exist')
    result = list(fixed.values())
    for side, count in [('train', args.train), ('validation', args.validation)]:
        lists = [sorted(values.values(), key=lambda r:r[0]) for values in bins[side].values()]
        rng.shuffle(lists)
        active = [r for r in result if r[2] == side]
        while len(active) < count and lists:
            for items in lists:
                _, idx, row, sp = items.pop(0)
                if idx not in fixed:
                    active.append((idx, row, sp))
                if len(active) >= count:
                    break
            lists = [items for items in lists if items]
        if len(active) != count:
            raise ValueError(f'not enough {side} pairs')
        result = [r for r in result if r[2] != side] + active
    return result


def simulator(scene, cfg, sensor):
    import habitat_sim as hs
    import magnum as mn

    backend = hs.SimulatorConfiguration()
    backend.scene_id = str(scene)
    backend.gpu_device_id = cfg['habitat_sim_v0']['gpu_device_id']
    backend.allow_sliding = cfg['habitat_sim_v0']['allow_sliding']
    backend.load_semantic_mesh = False
    agent = hs.agent.AgentConfiguration()
    nominal = cfg['agents']['main_agent']['sim_sensors']['rgb_sensor']['position']
    for name, kind in [('rgb', hs.SensorType.COLOR), ('depth', hs.SensorType.DEPTH)]:
        spec = hs.CameraSensorSpec()
        spec.uuid, spec.sensor_type, spec.sensor_subtype = name, kind, hs.SensorSubType.PINHOLE
        spec.resolution = [sensor['height'], sensor['width']]
        spec.hfov = sensor['hfov']
        spec.position = mn.Vector3(*nominal)
        agent.sensor_specifications.append(spec)
    return hs.Simulator(hs.Configuration(backend, [agent]))


def render(sim, state, mount):
    from habitat_sim import AgentState
    from habitat_sim.utils.common import quat_from_coeffs

    yaw = state['body_yaw_rad']
    agent = AgentState()
    agent.position = np.asarray(state['body_position_world'])
    agent.rotation = quat_from_coeffs([0, np.sin(yaw/2), 0, np.cos(yaw/2)])
    sim.get_agent(0).set_state(agent, reset_sensors=True)
    proxy = SimpleNamespace(get_agent=sim.get_agent, get_sensor_observations=sim.get_sensor_observations,
                            sensor_suite=SimpleNamespace(get_observations=lambda x: x))
    observations = CameraRig().apply_and_render(proxy, mount, {})
    return Image.fromarray(observations['rgb'][...,:3]), np.asarray(observations['depth']).copy()


def write_overlay(path, left, right, data, occlusions=False):
    canvas = Image.new('RGB', (left.width + right.width, left.height))
    canvas.paste(left, (0,0)); canvas.paste(right,(left.width,0)); draw = ImageDraw.Draw(canvas)
    mask = data['reason'] == REASONS.index('occluded') if occlusions else data['valid']
    indices = np.flatnonzero(mask)
    for i in indices[::max(1, len(indices)//20)][:24]:
        u,v=data['joint_uv'][i]; x,y=data['ref_uv'][i]; x += left.width
        color = '#ffb85c' if occlusions else ('#00e0c6' if i%2 else '#82a7ff')
        draw.line((u,v,x,y),fill=color,width=1)
        for a,b in [(u,v),(x,y)]: draw.ellipse((a-2,b-2,a+2,b+2),fill=color)
    draw.text((5,5),'joint',fill='white',stroke_width=2,stroke_fill='black')
    draw.text((left.width+5,5),'standard',fill='white',stroke_width=2,stroke_fill='black')
    canvas.save(path)


def run(args):
    src = json.loads((args.archive/'source.json').read_text())
    settings = args.archive/'pose_manifest.jsonl'
    if src['pose_manifest_sha256'] != digest(settings):
        raise ValueError('frozen pose manifest differs from the archive')
    split = json.loads(args.split.read_text())
    if digest(args.archive/'train.jsonl') != split['source']['manifest_sha256']:
        raise ValueError('split and archived training index disagree')
    scenes = Path(src['scenes'])
    cfg = yaml.safe_load(args.habitat_config.read_text())['habitat']['simulator']
    if digest(args.habitat_config) != src['inputs_sha256']['habitat_config']:
        raise ValueError('Habitat configuration differs from the original run')
    video_cfg = json.loads((Path(src['checkpoint'])/'eval_config.json').read_text())
    size = video_cfg['common']['video_size']
    video = json.loads((Path(src['checkpoint'])/'processor_config.json').read_text())['video_processor']
    geometry = dict(model_hw=size, patch=video['patch_size'], merge=video['merge_size'])
    reference = json.loads(args.reference.read_text())
    sensor = src['sensor']
    h,w = reference['image_size']; f = w / (2 * np.tan(np.deg2rad(sensor['hfov']) / 2))
    if [h,w] != [sensor['height'],sensor['width']] or not np.allclose(reference['K'], [[f,0,(w-1)/2],[0,f,(h-1)/2],[0,0,1]]):
        raise ValueError('reference calibration does not match the Habitat reference sensor')
    validate = {(r['scene_id'], r['episode_id'], r['pose_id']):r for r in read_rows(settings)}
    selected = select(args, scenes, split)
    args.out.mkdir(parents=True, exist_ok=False)
    pairs = []
    occlusion_example, diagnostic_example, height_example = False, False, False
    for scene in sorted({row['scene_id'] for _,row,_ in selected}):
        with closing(simulator(scenes/scene, cfg, sensor)) as sim:
            for i,row,partition in [v for v in selected if v[1]['scene_id']==scene]:
                eid, step, pid = row['episode_id'], row['step_id'], row['pose_id']
                shard = args.archive/'episodes'/eid
                meta = json.loads((shard/'episode.json').read_text())
                mount = validate[(scene,eid,pid)]
                joint = row['camera_calibration']
                if meta['mount'] != mount or any(mount[k] != joint[k] for k in joint):
                    raise ValueError('sample calibration does not match frozen pose')
                rig = for_condition(mount,'baseline')
                standard = mount_calibration(rig, (h,w), sensor['hfov'])
                if (standard['convention'] != reference['convention']
                        or not np.allclose(standard['T_body_from_cam'], reference['T_body_from_cam'])):
                    raise ValueError('reference extrinsics differ from the rendered standard mount')
                with gzip.open(shard/'actions.jsonl.gz','rt') as fd:
                    states = list(map(json.loads,fd))
                state = states[step]
                now, prev = state, states[max(0,step-1)]
                if now['step_id'] != step or prev['step_id'] != max(0,step-1):
                    raise ValueError('expert step or tubelet predecessor is misaligned')
                image_joint, depth_joint = render(sim,now,mount)
                image_ref, depth_ref = render(sim,now,rig)
                image_prev = image_ref if step == 0 else render(sim,prev,rig)[0]
                jpeg = io.BytesIO(); image_joint.save(jpeg,format='JPEG',quality=92)
                if jpeg.getvalue() != (args.archive/row['current_frame']).read_bytes():
                    raise ValueError(f'joint source RGB differs from archived frame {eid}/{step}')
                matches = dense_patch_matches(joint,reference,depth_joint,depth_ref,**geometry)
                directory = args.out/str(i); directory.mkdir()
                image_prev.save(directory/'ref_previous.png'); image_ref.save(directory/'ref.png')
                np.savez_compressed(directory/'matches.npz', **{k:matches[k] for k in ('indices','ref_rc','valid','reason')})
                counts = np.bincount(matches['reason'], minlength=len(REASONS))
                if not height_example and abs(mount['height_offset_m']) > .08 and counts[0] > 0:
                    write_overlay(args.out/'height_offset.png',image_joint,image_ref,matches)
                    height_example = True
                if not occlusion_example and counts[REASONS.index('occluded')] >= 3:
                    write_overlay(args.out/'occlusion.png',image_joint,image_ref,matches,occlusions=True)
                    occlusion_example = True
                if not diagnostic_example and counts[0] > 0:
                    pure = {**mount,'height_m':rig['height_m']}
                    cal = {**joint,'T_body_from_cam':np.asarray(joint['T_body_from_cam']).copy()}
                    cal['T_body_from_cam'][2,3]=rig['height_m']
                    image,depth = render(sim,now,pure)
                    optical = dense_patch_matches(cal,reference,depth,depth_ref,**geometry)
                    radial = dense_patch_matches(cal,reference,depth,depth_ref,**geometry,depth_representation='ray_distance')
                    write_overlay(args.out/'rotation_only.png',image,image_ref,optical)
                    write_json(args.out/'depth_convention.json',{
                        'pair':i,'optical_z_valid':int(optical['valid'].sum()),
                        'ray_distance_valid':int(radial['valid'].sum()),
                        'tolerances':'max(0.06 m, 0.025*z); common joint/reference visibility and edge masks'})
                    diagnostic_example = True
                pairs.append(dict(index=i, partition=partition, scene_id=scene, episode_id=eid,
                                  trajectory_id=meta['trajectory_id'], pose_id=pid, step_id=step,
                                  history=len(row['frames']), joint_rgb=str(args.archive/row['current_frame']),
                                  expert_position=now['body_position_world'], body_yaw_rad=now['body_yaw_rad'],
                                  tubelet_frames=[max(0,step-1),step], valid=int(counts[0]),
                                  reasons=dict(zip(REASONS,counts.tolist()))))
                print(f"pair {i} {partition}, {counts[0]}/{len(matches['valid'])} valid",flush=True)
    write_json(args.out/'pairs.json', {'format':1,'manifest_sha256':split['source']['manifest_sha256'],
               'split_sha256':digest(args.split),'pose_manifest_sha256':src['pose_manifest_sha256'],
               'reference':reference,'geometry':geometry,'pairs':pairs})
    indices = [i for i,_,p in selected if p=='train']; random.Random(args.seed).shuffle(indices)
    write_json(args.out/'order.json',{'manifest_sha256':split['source']['manifest_sha256'],'indices':indices})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--split',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=ROOT/'configs/pose_rope_reference.json')
    parser.add_argument('--habitat-config',type=Path,default=ROOT/'habitat_server/configs/vlnce_r2r.yaml')
    parser.add_argument('--seed',type=int,default=20261201)
    parser.add_argument('--train',type=int,default=8)
    parser.add_argument('--validation',type=int,default=4)
    parser.add_argument('--min-history',type=int,default=2)
    parser.add_argument('--max-history',type=int,default=24)
    parser.add_argument('--max-scene-mib',type=float,default=180.)
    parser.add_argument('--include-index',type=int,action='append',default=[])
    args=parser.parse_args(); args.archive=args.archive.resolve()
    run(args)


if __name__=='__main__': main()
