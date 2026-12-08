#!/usr/bin/env python3
"""Freeze a joint-view student index and stream its standard-camera teacher cache."""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from lightnav.eval_config import get_task_params
from lightnav.geometry_dataset import TrainingManifest
from lightnav.geometry_runner import split_indices, write_json
from lightnav.processing import VLNQwen3VLProcessor
from lightnav.slowfast import slowfast_segments, validate_slowfast_tiers
from lightnav.vision_distill import bilinear_features, cosine_logits, vision_kl

from cache_pose_teacher import feature_tubelet, fit_prototypes, stock_visual

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('apos','opos','act_l0','act_l1','act_l2')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


@contextmanager
def lock(folder):
    folder.mkdir(exist_ok=True)
    with (folder/'.lock').open('a') as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def build_index(a, identity, checkpoint):
    folders = sorted(p for p in (a.root/'episodes').iterdir() if p.name.isdecimal() and (p/'metadata.json').is_file())
    settings = {'episodes': {p.name: [sha(p/'samples.jsonl'), sha(p/'metadata.json')] for p in folders},
                'seed':a.seed, 'validation_fraction':a.validation_fraction,'model':str(checkpoint)}
    final = a.root/'dataset'
    if final.exists():
        if read(final/'settings.json') != settings:
            raise ValueError('existing dataset uses a different snapshot or split')
        return
    config = get_task_params(read(checkpoint/'eval_config.json'), 'vlnce')
    tiers = validate_slowfast_tiers(config['slowfast_tiers'])
    channels, reasons = Counter(), Counter()
    total = complete = stops = ce_stops = 0
    with TemporaryDirectory(dir=a.root) as tmp:
        stage = Path(tmp)/'dataset'
        stage.mkdir()
        with (stage/'train.jsonl').open('w') as out:
            for folder in folders:
                meta = read(folder/'metadata.json')
                if meta['settings']['pose_manifest_sha256'] != identity['pose_manifest_sha256']:
                    raise ValueError('wrong pose archive')
                expected_source = (a.run/'episodes'/folder.name).resolve()
                if Path(meta['settings']['source']) != expected_source:
                    raise ValueError('rendered shard belongs to another rollout')
                prefix = Path('..')/'episodes'/folder.name
                with (folder/'samples.jsonl').open() as stream:
                    for d in map(json.loads, stream):
                        i = d['frame_index']
                        history = [{'frame_indices':s['frame_ids'],'pool_spatial':s['pool_spatial'],'pool_mode':s['pool_mode']}
                                   for s in slowfast_segments(i,i+1,tiers)]
                        if history != d['history_segments']:
                            raise ValueError(f'{folder.name}/{i}: SlowFast history differs from teacher')
                        tokens = d['student_tokens_joint']
                        total += 1
                        stops += d['terminal']
                        channels.update(field for field in FIELDS if tokens[field] is not None)
                        reasons.update(field+'_'+e['status'] for field,e in d['joint_point_evidence'].items())
                        if not all(tokens.values()):
                            continue
                        complete += 1
                        ce_stops += d['terminal']
                        frames = [str(prefix/'joint'/f'{j:05d}.png') for j in range(i+1)]
                        row = {k:meta[k] for k in ('episode_id','scene_id','trajectory_id','instruction')}
                        row.update(step_id=i, decision_id=d['decision_id'], frames=frames, current_frame=frames[-1],
                                   pose_id=meta['settings']['mount']['pose_id'], camera_calibration=meta['calibration'],
                                   teacher_tokens_std=d['teacher_tokens_std'], student_tokens_joint=tokens,
                                   teacher_history_segments=history,is_teacher_stop=d['terminal'],
                                   navigation_tokens=''.join(tokens[k]['token'] for k in FIELDS),
                                   token_ids=[tokens[k]['id'] for k in FIELDS],
                                   tubelet_frames=[max(0,i-1),i])
                        out.write(json.dumps(row)+'\n')
        manifest = TrainingManifest(stage/'train.jsonl')
        split_indices(manifest, stage/'split.json', a.validation_fraction, a.seed)
        write_json(stage/'stats.json',dict(total=total,complete=complete,stops=stops,ce_stops=ce_stops,
                                            channels=dict(channels),point_status=dict(reasons)))
        write_json(stage/'settings.json',settings)
        stage.rename(final)


def cache(a, identity, checkpoint):
    dataset = a.root/'dataset'
    manifest = TrainingManifest(dataset/'train.jsonl')
    split = read(dataset/'split.json')
    folder = a.root/'pair_cache'
    proto_file = folder/'prototypes.safetensors'
    spec = dict(format=1, manifest_sha256=manifest.sha256, split_sha256=sha(dataset/'split.json'),
                base_checkpoint=str(checkpoint),base_weights=identity['base_weights'],
                temperature=a.temperature,prototype_count=128,seed=a.seed,device=a.device,
                processor_sha256=sha(checkpoint/'processor_config.json'),eval_config_sha256=sha(checkpoint/'eval_config.json'),
                reference=read(a.reference),pose_manifest_sha256=identity['pose_manifest_sha256'])
    if (sha(a.reference) != identity['camera_reference_sha256']
            or spec['eval_config_sha256'] != identity['checkpoint_eval_sha256']
            or {p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in checkpoint.glob('*.safetensors')} != identity['base_weights']):
        raise ValueError('teacher checkpoint or reference changed since collection')
    if (folder/'settings.json').exists() and read(folder/'settings.json') != spec:
        raise ValueError('existing teacher cache has different settings')
    write_json(folder/'settings.json',spec)
    visual = vp = None
    size = read(checkpoint/'eval_config.json')['common']['video_size']
    processor_config = read(checkpoint/'processor_config.json')['video_processor']
    merge_size = processor_config['merge_size']
    expected_grid = [1, *(side // processor_config['patch_size'] for side in size)]

    def extract(row, view):
        nonlocal visual, vp
        if visual is None:
            visual = stock_visual(checkpoint, a.device)
            vp = VLNQwen3VLProcessor.from_pretrained(checkpoint, local_files_only=True).video_processor
            if vp.temporal_patch_size != 2 or vp.merge_size != merge_size:
                raise ValueError('teacher and cached patch geometries differ')
        base = a.root/'episodes'/row['episode_id']/view
        return feature_tubelet(visual,vp,[base/f'{i:05d}.png' for i in row['tubelet_frames']],size)

    if not proto_file.exists():
        # At most 128 tubelets contribute to a train-only, bounded feature sample.
        subset = random.Random(a.seed).sample(split['train'],min(128,len(split['train'])))
        quota = math.ceil(32768/len(subset))
        rng = torch.Generator().manual_seed(a.seed)
        samples = []
        for i in subset:
            features,_ = extract(manifest[i],'standard')
            samples.append(features[torch.randperm(len(features),generator=rng)[:quota]])
        proto = fit_prototypes(samples,128,a.seed,32768)
        tmp = folder/'prototypes.tmp'
        save_file({'prototypes':proto},tmp)
        tmp.replace(proto_file)
    proto = load_file(proto_file)['prototypes']
    proto_hash = sha(proto_file)
    checksums, comparisons = {}, []
    total_matches = 0
    # Each published episode receipt authenticates its flat, loader-compatible rows.
    for eid, iterator in groupby(enumerate(manifest.rows()),key=lambda item:item[1]['episode_id']):
        rows = list(iterator)
        receipt = folder/f'episode-{eid}.json'
        if receipt.exists():
            done = read(receipt)
            if (done['prototype_sha256'] != proto_hash or set(done['sha256']) != {str(i) for i,_ in rows}
                    or any(sha(folder/f'{i}.safetensors') != h for i,h in done['sha256'].items())):
                raise ValueError('invalid cache receipt '+eid)
        else:
            done = {'prototype_sha256':proto_hash,'sha256':{},'matches':0,'comparisons':[]}
            for i,row in rows:
                reference, grid = extract(row,'standard')
                path = a.root/'episodes'/eid/'matches'/f"{row['step_id']:05d}.npz"
                with np.load(path) as match:
                    valid = match['valid']
                    indices = torch.from_numpy(match['indices'][valid].copy())
                    rc = torch.from_numpy(match['ref_rc'][valid].copy())
                if grid != expected_grid or len(reference) != grid[1]*grid[2]:
                    raise ValueError('expected one unpooled tubelet')
                feat = bilinear_features(reference,rc,*grid[1:],merge_size) if len(indices) else reference[:0]
                cos = cosine_logits(feat,proto)
                dest = folder/f'{i}.safetensors'
                tmp = dest.with_suffix('.tmp')
                save_file({'indices':indices,'cosine':cos.half().contiguous()},tmp)
                tmp.replace(dest)
                done['sha256'][str(i)] = sha(dest)
                done['matches'] += len(indices)
                if len(indices)>1 and len(done['comparisons'])<3:
                    student,_ = extract(row,'joint')
                    pred = cosine_logits(student[indices],proto)
                    perm = torch.randperm(len(indices),generator=torch.Generator().manual_seed(a.seed+i))
                    def mean_kl(x,y):
                        return vision_kl(x,y,a.temperature)[0].item()/len(indices)
                    done['comparisons'].append(dict(index=i, same=mean_kl(cos,cos), aligned=mean_kl(pred,cos),
                                                    shuffled=mean_kl(pred,cos[perm])))
            write_json(receipt,done)
        checksums.update(done['sha256']); total_matches += done['matches']
        comparisons.extend(done['comparisons'])
    write_json(folder/'cache.json',{**spec,'train_indices':split['train'],'examples_sha256':checksums,
               'prototypes_sha256':proto_hash,'total_match_rows':total_matches,'comparison':comparisons})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--reference',type=Path,default=ROOT/'configs/pose_rope_reference.json')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--seed',type=int,default=20261124)
    p.add_argument('--temperature',type=float,default=.1)
    p.add_argument('--validation-fraction',type=float,default=.01)
    a=p.parse_args()
    if a.temperature<=0 or not 0<a.validation_fraction<1:
        p.error('invalid temperature or split fraction')
    torch.set_num_threads(3)
    identity=read(a.run/'selection.json')['identity']
    checkpoint=Path(identity['model'])
    with lock(a.root):
        build_index(a,identity,checkpoint)
        started=time.monotonic()
        with lock(a.root/'pair_cache'):
            cache(a,identity,checkpoint)
        print('cache seconds',time.monotonic()-started,flush=True)


if __name__=='__main__':
    main()
