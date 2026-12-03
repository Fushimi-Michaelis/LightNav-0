#!/usr/bin/env python3
"""Collect standard-camera, closed-loop R2R teacher rollouts from original weights."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import threading
import time

import torch

from lightnav.habitat.r2r_teacher_selection import validate_manifest
from lightnav.habitat.remote_env import RemoteEnvClient
from lightnav.habitat.runner import HabitatEvalConfig, _default_engine_factory, build_velocity_policy, run_habitat_eval
from lightnav.habitat.teacher_rollouts import RecordingEnv, RecordingPolicy, export_indexes, published_summaries, scene_key, write_json

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interrupt_collection(_signal, _frame):
    raise KeyboardInterrupt


def dataset(args):
    source = json.loads((args.archive/'source.json').read_text())
    path = args.data/'train/train.json.gz'
    if sha(path) != source['inputs_sha256']['train']:
        raise ValueError('R2R train data differ from the frozen pose archive')
    poses_path = args.archive/'pose_manifest.jsonl'
    if sha(poses_path) != source['pose_manifest_sha256']:
        raise ValueError('pose manifest differs from its archive checksum')
    with poses_path.open() as stream:
        pose_rows = [json.loads(line) for line in stream]
    with gzip.open(path, 'rt') as stream:
        raw = json.load(stream)['episodes']
    poses = {(r['scene_id'], str(r['episode_id'])):r for r in pose_rows}
    if len(raw) != len(poses) or len(poses) != len(pose_rows):
        raise ValueError('train dataset and frozen pose manifest have different sizes')
    rows = []
    for r in raw:
        scene, eid = scene_key(r['scene_id']), str(r['episode_id'])
        pose = poses.pop((scene,eid))
        if not eid.isdecimal() or pose['split'] != 'train' or str(pose['trajectory_id']) != str(r['trajectory_id']):
            raise ValueError(f'frozen pose disagrees with train episode {eid}')
        rows.append({'scene_id':scene, 'episode_id':eid, 'trajectory_id':str(r['trajectory_id']),
                     'joint_pose_id':pose['pose_id'], 'instruction':r['instruction']['instruction_text'],
                     'start_position':r['start_position'], 'start_rotation':r['start_rotation'],
                     'start_geodesic_m':r['info']['geodesic_distance']})
    if len({r['episode_id'] for r in rows}) != len(rows):
        raise ValueError('rollout shard names require unique R2R episode IDs')
    return rows, raw, source


def stratify(rows, seed):
    rng = random.Random(seed)
    ranked = sorted(rows, key=lambda r:(r['start_geodesic_m'],r['scene_id'],r['episode_id']))
    seen = set()
    picks = []
    for i in range(5):
        band = ranked[i*len(ranked)//5:(i+1)*len(ranked)//5]
        candidate = rng.choice([r for r in band if r['scene_id'] not in seen] or band)
        seen.add(candidate['scene_id'])
        picks.append({**candidate, 'length_quintile':i+1})
    return picks


def make_plan(args):
    rows, raw, source = dataset(args)
    key = lambda r:(r['scene_id'],r['episode_id'])
    if args.trajectory_manifest:
        payload = args.trajectory_manifest.read_bytes()
        manifest = json.loads(payload)
        selected = validate_manifest(manifest, raw, source['inputs_sha256']['train'])
        by_id = {row['episode_id']: row for row in rows}
        primary, supplement = [by_id[str(row['episode_id'])] for row in selected], []
    elif args.all:
        primary, supplement = rows, []
    else:
        primary = stratify(rows, args.selection_seed)
        used = {r['episode_id'] for r in primary}
        supplement = stratify([r for r in rows if r['episode_id'] not in used], args.selection_seed+1)
    identity = {'mode':'all' if args.all else 'pilot', 'train_total':len(rows),
                'selection_rule':'five seeded start-geodesic quintiles, preferring unused scenes',
                'selection_seed':args.selection_seed, 'seed':args.seed, 'model':str(args.model_path),
                'base_weights':{p.name:[p.stat().st_size,p.stat().st_mtime_ns]
                                for p in sorted(args.model_path.glob('*.safetensors'))},
                'checkpoint_eval_sha256':sha(args.model_path/'eval_config.json'),
                'camera_reference_sha256':sha(args.reference), 'max_steps':500, 'success_distance_m':3.0,
                'simulator_sha256':sha(args.habitat_config), 'pose_manifest':str(args.archive/'pose_manifest.jsonl'),
                'pose_manifest_sha256':source['pose_manifest_sha256'], 'train_sha256':source['inputs_sha256']['train'],
                'data_dir':str(args.data),'scene_dir':str(args.scenes), 'backend':'hf', 'precision':'BF16',
                'sampling':'greedy', 'depth_mode':'raw optical axis metres, sparse point samples plus exact pose replay'}
    if args.trajectory_manifest:
        identity.update(mode='trajectory_manifest', selection_rule=manifest['schema'], selection_seed=manifest['seed'],
                        trajectory_manifest=str(args.trajectory_manifest),
                        trajectory_manifest_sha256=hashlib.sha256(payload).hexdigest())
    cohort = 'primary' if identity['mode'] == 'pilot' else 'full'
    return {'identity':identity,
            'primary':[{**row,'cohort':cohort} for row in sorted(primary,key=key)],
            'supplement':[{**row,'cohort':'supplement'} for row in sorted(supplement,key=key)]}


def execution_selection(plan, episode_ids):
    if not episode_ids:
        return plan['primary']
    requested = set(episode_ids)
    if len(requested) != len(episode_ids):
        raise ValueError('duplicate --episode-id')
    selected = [row for row in plan['primary'] if row['episode_id'] in requested]
    missing = requested - {row['episode_id'] for row in selected}
    if missing:
        raise ValueError(f"episode IDs outside the trajectory manifest: {', '.join(sorted(missing))}")
    return selected


@contextmanager
def habitat_server(args, selection, folder):
    write_json(folder/'pending_episodes.json', selection)
    ready = folder/'habitat.ready'
    env = {**os.environ, 'PYTHONPATH':str(ROOT/'habitat_server'), 'HABITAT_SIM_GPU_ID':'0',
           'CUDA_VISIBLE_DEVICES':str(args.gpu), 'PYTHONUNBUFFERED':'1'}
    cmd = [str(args.habitat_python),'-m','lightnav_habitat.serve','--task','vlnce','--split','train',
           '--config',str(args.habitat_config),'--data-path',str(args.data),'--scenes-dir',str(args.scenes),
           '--seed',str(args.seed),'--episode-manifest',str(folder/'pending_episodes.json'),
           '--ready-file',str(ready),'--rollout-observations','--bind-host','127.0.0.1','--port',str(args.port)]
    started = time.monotonic()
    with (folder/'habitat.log').open('w') as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            while not ready.is_file():
                if proc.poll() is not None or time.monotonic()-started > 180:
                    raise RuntimeError(f'Habitat could not start. See {folder / "habitat.log"}')
                time.sleep(.2)
            yield time.monotonic()-started
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


class GpuMemorySampler:
    def __init__(self, gpu):
        self.gpu, self.peak_mib = gpu, None
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.done.is_set():
            try:
                value = int(subprocess.check_output(['nvidia-smi','-i',str(self.gpu),'--query-gpu=memory.used',
                            '--format=csv,noheader,nounits'],text=True,timeout=3).strip())
                self.peak_mib = max(self.peak_mib or 0,value)
            except (OSError, ValueError, subprocess.SubprocessError):
                return
            self.done.wait(.5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()


def collect(args, out, plan, reference, scheduled):
    model = None
    model_seconds = 0.
    sim_seconds = 0.
    attempts = out/'runs'
    attempts.mkdir(exist_ok=True)
    episodes = out/'episodes'
    episodes.mkdir(exist_ok=True)

    def load_once(cfg):
        nonlocal model, model_seconds
        if model is None:
            started = time.monotonic()
            model = _default_engine_factory(cfg)
            model[0].capture_rollout_generation = True
            torch.cuda.synchronize()
            model_seconds = time.monotonic()-started
            print(f'[teacher] model loaded in {model_seconds:.2f}s',flush=True)
        return model

    def cohort(entries):
        nonlocal sim_seconds
        while True:
            completed = {row['episode_id'] for row in published_summaries(out,entries)}
            pending = [row for row in entries if row['episode_id'] not in completed]
            print(f'[teacher] {len(completed)} already committed, {len(pending)} pending',flush=True)
            if not pending:
                return
            folder = attempts/f'run-{len(list(attempts.iterdir()))+1:04d}'
            folder.mkdir()
            cfg = HabitatEvalConfig(str(args.model_path), server=f'tcp://127.0.0.1:{args.port}',
                                    backend='hf', episodes=len(pending), output_dir=str(folder), seed=args.seed,
                                    zmq_timeout_ms=120000)
            with habitat_server(args, pending, folder) as startup:
                sim_seconds += startup
                wrapped = None

                def env_factory(_):
                    nonlocal wrapped
                    wrapped = RecordingEnv(RemoteEnvClient(cfg.server, timeout_ms=cfg.zmq_timeout_ms,
                                            recv_retries=0),pending,episodes,reference)
                    return wrapped

                def policy_factory(cfg, engine, bundle, info):
                    policy = build_velocity_policy(cfg,engine,bundle,info)
                    if policy.method != 'rvq':
                        raise ValueError('teacher collection requires the released RVQ model')
                    return RecordingPolicy(policy,engine,bundle,wrapped)

                try:
                    run_habitat_eval(cfg, engine_factory=load_once, env_factory=env_factory,
                                     policy_factory=policy_factory)
                except Exception as exc:
                    if wrapped is None or not wrapped.finish_exception(exc):
                        raise
                    print(f'[teacher] recorded exception and will continue: {exc}',flush=True)
                else:
                    result = list(published_summaries(out,pending))
                    if len(result) != len(pending):
                        raise RuntimeError('evaluation ended before every pending episode was recorded')
                    return

    before = list(published_summaries(out,plan['primary']+plan['supplement']))
    started = time.monotonic()
    with GpuMemorySampler(args.gpu) as gpu:
        try:
            cohort(scheduled)
            primary = list(published_summaries(out,plan['primary']))
            if plan['supplement'] and not any(row['success'] for row in primary):
                cohort(plan['supplement'])
        finally:
            summaries = list(published_summaries(out,plan['primary']+plan['supplement']))
            export_indexes(out,summaries)
            sessions = out/'sessions.jsonl'
            with sessions.open('a') as stream:
                stream.write(json.dumps({'wall_seconds':time.monotonic()-started, 'model_load_seconds':model_seconds,
                                         'habitat_startup_seconds':sim_seconds, 'peak_device_mib':gpu.peak_mib,
                                         'before':len(before), 'after':len(summaries)})+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('archive','model-path','habitat-python','out','data','scenes'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--reference',type=Path,default=ROOT/'configs/pose_rope_reference.json')
    p.add_argument('--habitat-config',type=Path,default=ROOT/'habitat_server/configs/vlnce_r2r.yaml')
    p.add_argument('--seed',type=int,default=20261114)
    p.add_argument('--selection-seed',type=int,default=20261203)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--port',type=int,default=5569)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument('--all',action='store_true',help='Collect every R2R train episode. Default: 5 primary pilot episodes.')
    selection.add_argument('--trajectory-manifest',type=Path,help='Collect one frozen selection per expert trajectory.')
    p.add_argument('--episode-id',action='append',help='Only run this manifest episode ID. Repeatable for acceptance runs.')
    p.add_argument('--resume',action='store_true',help='Validate the existing plan and skip committed episodes.')
    args=p.parse_args()
    for key in ('archive','model_path','out','data','scenes','reference','habitat_config'):
        setattr(args,key,getattr(args,key).resolve())
    if args.trajectory_manifest:
        args.trajectory_manifest = args.trajectory_manifest.resolve()
    elif args.episode_id:
        p.error('--episode-id requires --trajectory-manifest')
    # Keep interpreter symlink semantics: resolve() would escape its virtualenv.
    args.habitat_python=args.habitat_python.absolute()
    if args.seed < 0 or args.selection_seed < 0 or args.gpu < 0 or not 1 <= args.port <= 65535:
        p.error('invalid seed, GPU or port')
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false',LIGHTNAV_ATTN='sdpa',
                      VLN_EVAL_TEMPERATURE='0',VLN_EVAL_TRAJ_TOP1='0')
    signal.signal(signal.SIGTERM, interrupt_collection)
    torch.set_num_threads(4)
    plan=make_plan(args)
    scheduled = execution_selection(plan, args.episode_id)
    args.out.mkdir(parents=True,exist_ok=args.resume)
    with (args.out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path=args.out/'selection.json'
        if plan_path.is_file() and json.loads(plan_path.read_text()) != plan:
            raise ValueError('existing rollout selection differs from this run')
        if not plan_path.is_file():
            write_json(plan_path,plan)
        print(f"R2R train inventory {plan['identity']['train_total']}; primary {len(plan['primary'])}; "
              f"scheduled {len(scheduled)}",flush=True)
        collect(args,args.out,plan,json.loads(args.reference.read_text()),scheduled)


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
