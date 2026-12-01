"""Pre-merger cross-view visual distillation for released Qwen3-VL SlowFast."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from lightnav.geometry import _visual


def current_tubelet(sample, inputs):
    grid = inputs.get('_original_video_grid_thw', inputs['video_grid_thw'])
    starts = 0
    expected = [max(0, sample['video_segments'][0]['total_frames']-2),
                sample['video_segments'][0]['total_frames']-1]
    for segment, (t,h,w) in zip(sample['video_segments'], grid.tolist(), strict=True):
        if segment['pool_spatial'] == 1 and segment['frame_indices'] == expected and t == 1:
            return starts, h*w
        starts += t*h*w
    raise ValueError('vision KL needs the released unpooled two-frame current tier')


@contextmanager
def capture_premerge(model):
    captured = []
    handle = _visual(model).register_forward_hook(lambda _m, _a, output: captured.append(output.last_hidden_state))
    try:
        yield captured
    finally:
        handle.remove()


def spatial_features(features, h, w, merge):
    return (features.reshape(h//merge,w//merge,merge,merge,-1)
            .permute(0,2,1,3,4).reshape(h,w,-1))


def bilinear_features(native, rc, h, w, merge):
    spatial = spatial_features(native.float(), h, w, merge)
    grid = torch.stack((2 * rc[:, 1] / (w-1) - 1, 2 * rc[:, 0] / (h-1) - 1), -1)
    return F.grid_sample(spatial.permute(2,0,1)[None], grid[None,None], align_corners=True)[0,:,0].T


def cosine_logits(features, prototypes):
    return F.normalize(features.float(), dim=-1) @ prototypes.float().T


def vision_kl(student_cosine, teacher_cosine, temperature):
    """Return sums of per-match KL and teacher entropy. Teacher uses no gradients."""
    if student_cosine.shape != teacher_cosine.shape:
        raise ValueError('student and teacher prototype shapes differ')
    student = F.log_softmax(student_cosine.float() / temperature, dim=-1)
    teacher = F.log_softmax(teacher_cosine.detach().float() / temperature, dim=-1)
    probs = teacher.exp()
    return (probs * (teacher - student)).sum(), -(probs * teacher).sum()


def select_matches(premerge, examples, cached):
    features, targets = [], []
    offset = 0
    for example, pair in zip(examples, cached, strict=True):
        start, count = example['_current_tubelet']
        indices, teacher = pair
        if indices.numel() and (indices.min() < 0 or indices.max() >= count):
            raise ValueError('teacher match index is outside the current student tubelet')
        features.append(premerge[offset+start:offset+start+count][indices.to(premerge.device)])
        targets.append(teacher)
        offset += len(example['_patch_rays'])
    if offset != len(premerge):
        raise ValueError('pre-merger student token ordering disagrees with batch')
    return torch.cat(features), torch.cat(targets).to(premerge.device)


class PairTeacherCache:
    def __init__(self, directory, manifest, split_path, checkpoint, temperature, allowed):
        from safetensors.torch import load_file

        self.directory = Path(directory)
        self.metadata = json.loads((self.directory/'cache.json').read_text())
        expected = {'manifest_sha256': manifest.sha256, 'split_sha256': sha256(split_path.read_bytes()).hexdigest(),
                    'base_checkpoint': str(checkpoint.resolve()), 'temperature': temperature, 'format': 1,
                    'processor_sha256': sha256((checkpoint/'processor_config.json').read_bytes()).hexdigest(),
                    'eval_config_sha256': sha256((checkpoint/'eval_config.json').read_bytes()).hexdigest()}
        if any(self.metadata.get(k) != v for k, v in expected.items()):
            raise ValueError('teacher cache manifest, split, base checkpoint, or temperature mismatch')
        self.prototype_path = self.directory/'prototypes.safetensors'
        if sha256(self.prototype_path.read_bytes()).hexdigest() != self.metadata['prototypes_sha256']:
            raise ValueError('teacher prototype checksum mismatch')
        self.prototypes = load_file(self.prototype_path)['prototypes']
        if (self.prototypes.ndim != 2 or len(self.prototypes) != self.metadata['prototype_count']
                or not torch.isfinite(self.prototypes).all()):
            raise ValueError('invalid teacher prototypes')
        self.indices = set(self.metadata['train_indices'])
        if not set(allowed) <= self.indices:
            raise ValueError('teacher cache does not cover the training order; use the paired order.json')
        sources = {p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in sorted(checkpoint.glob('*.safetensors'))}
        if sources != self.metadata['base_weights']:
            raise ValueError('teacher weights changed since cache creation')

    def __getitem__(self, index):
        from safetensors.torch import load_file

        path = self.directory/f'{index}.safetensors'
        if sha256(path.read_bytes()).hexdigest() != self.metadata['examples_sha256'][str(index)]:
            raise ValueError(f'teacher cache bytes changed for sample {index}')
        pair = load_file(path)
        return pair['indices'], pair['cosine']
