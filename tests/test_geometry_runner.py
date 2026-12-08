"""Contracts shared by the two offline adapter training entry points."""

import json
from types import SimpleNamespace

import pytest
import torch

from lightnav import geometry_runner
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


def test_action_exact_match_requires_all_three_action_tokens(monkeypatch):
    bundle = SimpleNamespace(device=torch.device("cpu"), model=None)
    targets = torch.zeros(7, dtype=torch.long)
    predictions = ([1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0])
    monkeypatch.setattr(geometry_runner, "_processed", lambda _bundle, _manifest, index: (index, None))
    monkeypatch.setattr(geometry_runner, "collate_training_inputs", lambda _bundle, examples: examples[0])

    def forward(_model, index, *, supervised_only):
        assert supervised_only
        logits = torch.nn.functional.one_hot(torch.tensor(predictions[index]), 2).float()
        return SimpleNamespace(logits=logits, targets=targets, loss=torch.tensor(7.0))

    monkeypatch.setattr(geometry_runner, "forward_training_batch", forward)
    metrics = geometry_runner.evaluate(bundle, None, [0, 1])
    assert metrics["action_exact_match"] == .5
    assert metrics["accuracy"] == {"apos": .5, "opos": 1, "act_l0": 1, "act_l1": .5, "act_l2": 1}
