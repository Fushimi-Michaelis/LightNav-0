#!/usr/bin/env python3
"""Freeze the stock visual tower, fit reference prototypes and cache paired logits."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

from lightnav.inference.frame_preprocessing import rgb_frame_to_model_tensor
from lightnav.geometry_dataset import TrainingManifest
from lightnav.processing import VLNQwen3VLProcessor
from lightnav.vision_distill import bilinear_features, cosine_logits, vision_kl


def digest(path): return sha256(path.read_bytes()).hexdigest()


def stock_visual(checkpoint, device):
    cfg = Qwen3VLConfig.from_pretrained(checkpoint, local_files_only=True)
    cfg.vision_config._attn_implementation = 'sdpa'
    visual = Qwen3VLVisionModel(cfg.vision_config)
    prefix = 'model.visual.'
    index = json.loads((checkpoint/'model.safetensors.index.json').read_text())['weight_map']
    weights = {}
    for shard in sorted({path for name,path in index.items() if name.startswith(prefix)}):
        with safe_open(checkpoint/shard, framework='pt', device='cpu') as file:
            for key in file.keys():
                if key.startswith(prefix): weights[key[len(prefix):]] = file.get_tensor(key)
    visual.load_state_dict(weights, strict=True)
    # BF16 is the GPU training setting. CPU verification explicitly uses FP32.
    inv_freq = visual.rotary_pos_emb.inv_freq.clone()
    visual.to(device=device, dtype=torch.bfloat16 if device == 'cuda' else torch.float32)
    visual.rotary_pos_emb.inv_freq = inv_freq.to(device)
    return visual.eval().requires_grad_(False)


@torch.no_grad()
def feature_tubelet(visual, vp, paths, size):
    frames = []
    for path in paths:
        with Image.open(path) as img:
            frames.append(rgb_frame_to_model_tensor(np.asarray(img.convert('RGB')),size))
    video = torch.stack(frames)
    x = vp(videos=[video], do_resize=False, do_rescale=False, do_normalize=False,
           do_sample_frames=False, return_tensors='pt')
    grid = x['video_grid_thw'].to(visual.device)
    output = visual(x['pixel_values_videos'].to(device=visual.device,dtype=visual.dtype), grid_thw=grid)
    return output.last_hidden_state.float().cpu(), grid[0].tolist()


def fit_prototypes(features, k, seed, maximum):
    rng = torch.Generator().manual_seed(seed)
    points = F.normalize(torch.cat(features).float(), dim=-1)
    order = torch.randperm(len(points),generator=rng)
    points = points[order[:maximum]]
    if len(points) < k: raise ValueError('not enough training feature rows for prototype fitting')
    proto = points[:k].clone()
    for _ in range(16):
        labels = (points @ proto.T).argmax(-1)
        sums = torch.zeros_like(proto).index_add_(0,labels,points)
        proto = torch.where(sums.norm(dim=-1,keepdim=True)>0,F.normalize(sums,dim=-1),proto)
    return proto.contiguous()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--model-path',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--prototypes',type=int,default=128)
    p.add_argument('--prototype-samples',type=int,default=32768)
    p.add_argument('--temperature',type=float,default=.1)
    p.add_argument('--seed',type=int,default=20261201)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--cpu-threads',type=int,default=8)
    a=p.parse_args()
    if not 0 < a.temperature or min(a.prototypes,a.prototype_samples,a.cpu_threads)<1:
        p.error('temperature and sample counts must be positive')
    torch.set_num_threads(a.cpu_threads)
    a.model_path=a.model_path.resolve(strict=True)
    manifest=TrainingManifest(a.manifest)
    rows=json.loads((a.pairs/'pairs.json').read_text()); geometry=rows['geometry']; size=geometry['model_hw']
    h,w=(s//geometry['patch'] for s in size); merge=geometry['merge']
    if manifest.sha256 != rows['manifest_sha256']:
        raise ValueError('paired file references a different training index')
    visual=stock_visual(a.model_path,a.device)
    vp=VLNQwen3VLProcessor.from_pretrained(a.model_path,local_files_only=True).video_processor
    if (geometry['patch'],merge,vp.temporal_patch_size)!=(vp.patch_size,vp.merge_size,2):
        raise ValueError('teacher and paired patch geometries differ')
    a.out.mkdir(parents=True,exist_ok=False)
    # The pilot holds a tiny number of patches. At scale only the sampled train
    # rows and one standard tubelet at a time need to be retained.
    fit_rows=[]
    feature_tmp=a.out/'_reference_features'; feature_tmp.mkdir()
    rng=torch.Generator().manual_seed(a.seed)
    train_count=sum(row['partition']=='train' for row in rows['pairs'])
    quota=max(1, (a.prototype_samples + train_count - 1)//train_count)
    for row in rows['pairs']:
        i=row['index']; pair=a.pairs/str(i)
        output,grid=feature_tubelet(visual,vp,[pair/'ref_previous.png',pair/'ref.png'],size)
        if grid!=[1,h,w]: raise ValueError(f'unexpected teacher grid {grid}')
        if row['partition']=='train': fit_rows.append(output[torch.randperm(len(output),generator=rng)[:quota]])
        save_file({'native':output},feature_tmp/f'{i}.safetensors')
    proto=fit_prototypes(fit_rows,a.prototypes,a.seed,a.prototype_samples)
    save_file({'prototypes':proto},a.out/'prototypes.safetensors')
    total_valid=0; total_bytes=0; comparisons=[]; checksums={}
    from safetensors.torch import load_file
    for row in rows['pairs']:
        i=row['index']; reference=load_file(feature_tmp/f'{i}.safetensors')['native']
        with np.load(a.pairs/str(i)/'matches.npz',allow_pickle=False) as data:
            valid=np.flatnonzero(data['valid']); rc=torch.from_numpy(data['ref_rc'][valid]); indices=torch.from_numpy(data['indices'][valid])
        selected=bilinear_features(reference,rc,h,w,merge) if len(valid) else reference[:0]
        cos=cosine_logits(selected,proto)
        path=a.out/f'{i}.safetensors'
        save_file({'indices':indices.contiguous(),'cosine':cos.half().contiguous()},path)
        checksums[str(i)]=digest(path); total_valid+=len(valid); total_bytes+=path.stat().st_size
        if len(valid)>4:
            record=manifest[i]
            source=[manifest.path.parent/record['frames'][index] for index in row['tubelet_frames']]
            student,_=feature_tubelet(visual,vp,source,size)
            student_cos=cosine_logits(student[indices],proto)
            direct=vision_kl(student_cos,cos,a.temperature)[0].item()/len(valid)
            shuffled=vision_kl(student_cos,cos[torch.randperm(len(valid),generator=rng)],a.temperature)[0].item()/len(valid)
            comparisons.append({'index':i,'matches':len(valid),'same_features_kl':vision_kl(cos,cos,a.temperature)[0].item(),
                          'geometric_kl':direct,'shuffled_kl':shuffled})
        (feature_tmp/f'{i}.safetensors').unlink()
        print(f'cached {i}: {len(valid)} matches',flush=True)
    feature_tmp.rmdir()
    weights={p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in sorted(a.model_path.glob('*.safetensors'))}
    metadata={k:rows[k] for k in ('manifest_sha256','split_sha256','pose_manifest_sha256','geometry','reference')}
    metadata.update(format=1,base_checkpoint=str(a.model_path),base_weights=weights,
                    temperature=a.temperature,prototype_count=a.prototypes,seed=a.seed,
                    prototypes_sha256=digest(a.out/'prototypes.safetensors'),pairs_sha256=digest(a.pairs/'pairs.json'),
                    processor_sha256=digest(a.model_path/'processor_config.json'),
                    eval_config_sha256=digest(a.model_path/'eval_config.json'),examples_sha256=checksums,
                    train_indices=[r['index'] for r in rows['pairs'] if r['partition']=='train'],
                    total_match_rows=total_valid,cache_example_bytes=total_bytes,teacher_device=a.device,
                    teacher_dtype=str(visual.dtype),comparison=comparisons)
    (a.out/'cache.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__': main()
