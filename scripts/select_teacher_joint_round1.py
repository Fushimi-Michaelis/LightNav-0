#!/usr/bin/env python3
"""Freeze the first 4,096 decisions for joint-view student training."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

SAMPLES = 4096
TRAJECTORIES = 900
BATCH_SIZE = 8
SEED = 20261124


@dataclass(frozen=True)
class Decision:
    index: int
    step: int
    history: int
    stop: bool


def read_training(data):
    dataset = data / "dataset"
    split_bytes = (dataset / "split.json").read_bytes()
    split = json.loads(split_bytes)
    training = set(split["train"])
    validation = set(split["validation"])
    if len(training) != len(split["train"]) or len(validation) != len(split["validation"]) or training & validation:
        raise ValueError("expected disjoint, unique train and validation row indices")

    trajectories = defaultdict(list)
    validation_trajectories = set()
    digest = hashlib.sha256()
    count = 0
    with (dataset / "train.jsonl").open("rb") as f:
        for index, line in enumerate(f):
            digest.update(line)
            row = json.loads(line)
            key = (row["scene_id"], str(row["trajectory_id"]))
            if index in training:
                trajectories[key].append(Decision(index, row["step_id"], len(row["frames"]), row["is_teacher_stop"]))
            elif index in validation:
                validation_trajectories.add(key)
            else:
                raise ValueError(f"row {index} is missing from the split")
            count += 1

    manifest_sha = digest.hexdigest()
    if (count != len(training)+len(validation) or split["source"]["manifest_sha256"] != manifest_sha
            or set(trajectories) & validation_trajectories):
        raise ValueError("split does not match the manifest or has overlapping trajectories")
    cache_path = data / "pair_cache" / "cache.json"
    cache_bytes = cache_path.read_bytes()
    cache = json.loads(cache_bytes)
    split_sha = hashlib.sha256(split_bytes).hexdigest()
    if cache["manifest_sha256"] != manifest_sha or cache["split_sha256"] != split_sha:
        raise ValueError("teacher cache belongs to another manifest or split")
    return trajectories, cache, {
        "manifest_sha256": manifest_sha,
        "split_sha256": split_sha,
        "cache_sha256": hashlib.sha256(cache_bytes).hexdigest(),
        "validation_samples": len(validation),
    }


def choose(trajectories, rng):
    by_scene = defaultdict(list)
    for key in sorted(trajectories):
        by_scene[key[0]].append(key)
    if len(by_scene) > TRAJECTORIES or len(trajectories) < TRAJECTORIES:
        raise ValueError("cannot cover every scene in the requested trajectory budget")
    # One trajectory per scene, then sample the remaining budget across all scenes.
    chosen = {rng.choice(keys) for keys in by_scene.values()}
    chosen.update(rng.sample(sorted(trajectories.keys() - chosen), TRAJECTORIES-len(chosen)))
    keys = sorted(chosen)
    rng.shuffle(keys)

    moving = {key: [r for r in trajectories[key] if not r.stop] for key in keys}
    stops = {key: [r for r in trajectories[key] if r.stop] for key in keys}
    selected = defaultdict(list)
    source_count = sum(map(len, trajectories.values()))
    source_stops = sum(row.stop for group in trajectories.values() for row in group)
    target_stops = round(SAMPLES * source_stops / source_count)
    mandatory_stops = [key for key in keys if not moving[key]]
    optional_stops = [key for key in keys if moving[key] and stops[key]]
    n_optional = target_stops-len(mandatory_stops)
    if not 0 <= n_optional <= len(optional_stops):
        raise ValueError("selected trajectories cannot reproduce the source STOP proportion")
    for key in mandatory_stops+rng.sample(optional_stops, n_optional):
        selected[key].append(rng.choice(stops[key]))

    # Fill in rounds across trajectories. Within each trajectory, choose the
    # decision furthest in time from its already selected decisions.
    active = [key for key in keys if moving[key]]
    for key in active:
        rng.shuffle(moving[key])
    count = target_stops
    while active and count < SAMPLES:
        next_round = []
        for key in active:
            candidates = moving[key]
            if selected[key]:
                row = max(candidates, key=lambda r: min(abs(r.step-old.step) for old in selected[key]))
                candidates.remove(row)
            else:
                row = candidates.pop()
            selected[key].append(row)
            count += 1
            if candidates:
                next_round.append(key)
            if count == SAMPLES:
                break
        active = next_round
    if count != SAMPLES or len(selected) != TRAJECTORIES:
        raise ValueError("selected trajectories cannot fill the requested sample budget")
    return selected, target_stops


def make_order(data):
    trajectories, cache, identity = read_training(data)
    rng = random.Random(SEED)
    chosen, stops = choose(trajectories, rng)
    rows = [r for decisions in chosen.values() for r in decisions]
    rng.shuffle(rows)
    indices = [r.index for r in rows]
    if len(set(indices)) != SAMPLES or any(str(i) not in cache["examples_sha256"] for i in indices):
        raise ValueError("the order has repeated rows or incomplete teacher cache coverage")
    scene_counts = Counter()
    for key, decisions in chosen.items():
        scene_counts[key[0]] += len(decisions)
    history = sorted(r.history for r in rows)
    return {**identity, "seed": SEED, "batch_size": BATCH_SIZE, "steps": SAMPLES//BATCH_SIZE,
            "samples": len(rows), "trajectories": len(chosen), "stop_samples": stops,
            "scene_samples": dict(sorted(scene_counts.items())),
            "history_p50": history[len(history)//2],
            "history_p95": history[95*len(history)//100],
            "history_max": history[-1], "indices": indices}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    order = make_order(args.data_root)
    payload = (json.dumps(order, indent=2) + "\n").encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.out.parent) as candidate:
        candidate.write(payload)
        candidate.flush()
        os.fsync(candidate.fileno())
        try:
            os.link(candidate.name, args.out)
        except FileExistsError:
            if args.out.read_bytes() != payload:
                raise ValueError(f"existing order differs from the current frozen inputs: {args.out}") from None
    print(f"{order['samples']} samples, {order['steps']} steps, {order['trajectories']} trajectories, "
          f"{len(order['scene_samples'])} scenes, {order['stop_samples']} STOP")
    print(args.out)


if __name__ == "__main__":
    main()
