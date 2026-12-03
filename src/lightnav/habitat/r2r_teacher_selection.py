"""Freeze one train episode per R2R expert trajectory and inspect collection progress."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

SEED = 20261125


def snapshot(episodes, train_sha256, seed):
    groups = defaultdict(list)
    seen = set()
    for episode in episodes:
        episode_id = episode["episode_id"]
        if episode_id in seen:
            raise ValueError(f"duplicate original episode ID {episode_id}")
        seen.add(episode_id)
        groups[episode["scene_id"], episode["trajectory_id"]].append(episode)

    rng = random.Random(seed)
    selected = []
    for group in sorted(groups):
        candidates = sorted(groups[group], key=lambda row: row["episode_id"])
        chosen = rng.choice(candidates)
        selected.append({
            "episode_id": chosen["episode_id"],
            "scene_id": chosen["scene_id"],
            "trajectory_id": chosen["trajectory_id"],
            "instruction_text": chosen["instruction"]["instruction_text"],
        })
    return {
        "schema": "r2r_train_one_episode_per_trajectory_v1",
        "split": "train",
        "seed": seed,
        "train_sha256": train_sha256,
        "source_stats": {
            "episodes": len(seen),
            "trajectories": len(groups),
            "scenes": len({scene for scene, _ in groups}),
            "episodes_per_trajectory": {
                str(size): count for size, count in sorted(Counter(map(len, groups.values())).items())
            },
        },
        "episodes": selected,
    }


def validate_manifest(manifest, episodes, train_sha256):
    seed = manifest.get("seed")
    if type(seed) is not int or seed < 0 or manifest != snapshot(episodes, train_sha256, seed):
        raise ValueError("trajectory manifest differs from the deterministic selection for this R2R train split")
    return manifest["episodes"]


def generate(train, out, seed):
    train_bytes = train.read_bytes()
    episodes = json.loads(gzip.decompress(train_bytes))["episodes"]
    manifest = snapshot(episodes, hashlib.sha256(train_bytes).hexdigest(), seed)
    payload = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent) as stage:
        stage.write(payload)
        stage.flush()
        os.fsync(stage.fileno())
        try:
            os.link(stage.name, out)
        except FileExistsError:
            if out.read_bytes() != payload:
                raise ValueError(f"existing manifest differs from deterministic selection: {out}") from None
            print(f"Reused {out}")
        else:
            print(f"Created {out}")
    print(json.dumps({**manifest["source_stats"], "selected": len(manifest["episodes"]), "seed": seed}))


def progress(out):
    plan = json.loads((out/"selection.json").read_text())
    if plan["identity"]["mode"] != "trajectory_manifest":
        raise ValueError("this directory is not a trajectory-manifest rollout")
    complete = []
    for episode in plan["primary"]:
        path = out/"episodes"/episode["episode_id"]/"summary.json"
        if not path.is_file():
            continue
        row = json.loads(path.read_text())
        if any(row[field] != episode[field] for field in ("episode_id", "scene_id", "trajectory_id", "cohort")):
            raise ValueError(f"published episode differs from selection: {path}")
        complete.append(row)
    remaining = len(plan["primary"]) - len(complete)
    mean_time = sum(row["elapsed_seconds"] for row in complete)/len(complete) if complete else None
    seconds = remaining * mean_time if mean_time is not None else None
    return {
        "total": len(plan["primary"]),
        "completed": len(complete),
        "successful": sum(row["success"] for row in complete),
        "remaining": remaining,
        "mean_episode_seconds": round(mean_time, 2) if mean_time is not None else None,
        "estimated_remaining_hours": round(seconds/3600, 2) if seconds is not None else None,
        "estimated_remaining_days": round(seconds/86400, 2) if seconds is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    select = subparsers.add_parser("select", help="Create or verify the frozen one-episode-per-trajectory manifest.")
    select.add_argument("--train", type=Path, required=True, help="Original train.json.gz.")
    select.add_argument("--out", type=Path, required=True, help="Trajectory selection JSON file.")
    select.add_argument("--seed", type=int, default=SEED)
    status = subparsers.add_parser("status", help="Read published episode shards, including during an active run.")
    status.add_argument("--out", type=Path, required=True, help="Collector output directory.")
    args = parser.parse_args()
    if args.command == "select":
        if args.seed < 0:
            parser.error("--seed must be nonnegative")
        generate(args.train, args.out, args.seed)
    else:
        print(json.dumps(progress(args.out), indent=2))


if __name__ == "__main__":
    main()
