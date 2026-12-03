import gzip
import json

import pytest

from lightnav.habitat.r2r_teacher_selection import SEED, generate, progress, snapshot, validate_manifest


def _episode(eid, scene, trajectory):
    return {"episode_id": eid, "scene_id": scene, "trajectory_id": trajectory,
            "instruction": {"instruction_text": f"Original instruction for {eid}. "}}


def test_snapshot_is_deterministic_with_numeric_episode_sorting_and_scene_keys():
    episodes = [_episode(i, "a", 1) for i in (20, 11, 2)]
    episodes += [_episode(i, "b", 1) for i in (5, 33, 9)]
    episodes.append(_episode(44, "b", 2))
    manifest = snapshot(episodes, "digest", SEED)
    assert manifest == snapshot(reversed(episodes), "digest", SEED)
    assert manifest["source_stats"] == {
        "episodes": 7, "trajectories": 3, "scenes": 2, "episodes_per_trajectory": {"1": 1, "3": 2},
    }
    selected = validate_manifest(manifest, episodes, "digest")
    assert [(r["scene_id"], r["trajectory_id"]) for r in selected] == [("a", 1), ("b", 1), ("b", 2)]
    assert [r["episode_id"] for r in selected] == [2, 9, 44]
    assert all(r["instruction_text"] == f"Original instruction for {r['episode_id']}. " for r in selected)
    selected[0]["instruction_text"] = "Changed"
    with pytest.raises(ValueError, match="deterministic selection"):
        validate_manifest(manifest, episodes, "digest")


def test_manifest_generation_reuses_equal_file_and_keeps_differing_file(tmp_path):
    train, out = tmp_path/"train.json.gz", tmp_path/"manifest.json"
    train.write_bytes(gzip.compress(json.dumps({"episodes": [_episode(1, "a", 1)]}).encode()))
    generate(train, out, SEED)
    before = out.read_bytes(), out.stat().st_ino
    generate(train, out, SEED)
    assert (out.read_bytes(), out.stat().st_ino) == before
    with pytest.raises(ValueError, match="existing manifest differs"):
        generate(train, out, SEED+1)
    assert (out.read_bytes(), out.stat().st_ino) == before


def test_progress_reads_published_shards_including_failures_and_ignores_unselected(tmp_path):
    plan = {"identity": {"mode": "trajectory_manifest"},
            "primary": [{"episode_id": str(i), "scene_id": "a", "trajectory_id": str(i), "cohort": "full"}
                        for i in range(6)]}
    (tmp_path/"selection.json").write_text(json.dumps(plan))
    assert progress(tmp_path)["estimated_remaining_hours"] is None
    for i, time, success in [(0, 80, True), (1, 100, False), (55, 150, True)]:
        folder = tmp_path/"episodes"/str(i)
        folder.mkdir(parents=True)
        row = {"episode_id": str(i), "scene_id": "a", "trajectory_id": str(i), "cohort": "full",
               "success": success, "elapsed_seconds": time}
        (folder/"summary.json").write_text(json.dumps(row))
    (tmp_path/"episodes"/"2").mkdir()
    assert progress(tmp_path) == {"total": 6, "completed": 2, "successful": 1, "remaining": 4,
                                  "mean_episode_seconds": 90., "estimated_remaining_hours": .1,
                                  "estimated_remaining_days": 0.}
