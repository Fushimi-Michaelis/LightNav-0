"""Contracts shared by the two offline adapter training entry points."""

import json

import pytest
import torch

from lightnav.geometry_dataset import TrainingManifest
from lightnav.geometry_runner import form_micro_batches, split_indices


def test_held_out_split_groups_reference_trajectories(tmp_path):
    manifest_path = tmp_path / "train.jsonl"
    rows = [dict(episode_id=str(i), scene_id="scene", trajectory_id=str(i // 4)) for i in range(16)]
    manifest_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = TrainingManifest(manifest_path)
    split = tmp_path / "split.json"
    training, held_out = split_indices(manifest, split, .25, 17)
    assert len(training) == 12 and len(held_out) == 4
    assert {rows[i]["trajectory_id"] for i in training}.isdisjoint(rows[i]["trajectory_id"] for i in held_out)
    assert split_indices(manifest, split, .25, 17) == (training, held_out)
    with pytest.raises(ValueError, match="different manifest"):
        split_indices(manifest, split, .25, 19)


def test_patch_budget_preserves_long_rows_and_sample_order():
    examples = [{"_patch_rays": torch.empty((n, 6))} for n in (10, 6, 20, 3, 4)]
    chunks = list(form_micro_batches(examples, maximum_size=2, patch_budget=20))
    assert list(map(len, chunks)) == [2, 1, 2]
    assert [id(x) for b in chunks for x in b] == list(map(id, examples))
    with pytest.raises(ValueError, match="sample needs 20 ViT patches"):
        list(form_micro_batches(examples, maximum_size=2, patch_budget=19))
