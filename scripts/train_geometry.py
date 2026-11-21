#!/usr/bin/env python3
"""Train the selected adapters from a JSONL manifest of labelled RGB histories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import set_seed

from lightnav.geometry import save_geometry
from lightnav.geometry_training import (
    build_training_sample,
    forward_training_batch,
    load_training_bundle,
    prepare_training_batch,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True, help="Number of optimizer updates.")
    parser.add_argument("--seed", type=int, default=0, help="Initialization seed.")
    parser.add_argument("--output", type=Path, required=True, help="New checkpoint directory.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.output.exists():
        parser.error("--output must be a new directory")
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if not rows:
        parser.error("--manifest contains no samples")

    set_seed(args.seed)
    bundle, optimizer = load_training_bundle(args.config)
    args.output.mkdir(parents=True, exist_ok=False)
    for step in range(args.steps):
        row = rows[step % len(rows)]
        frames = []
        for path in row["frames"]:
            with Image.open(args.manifest.parent / path) as image:
                frames.append(np.asarray(image.convert("RGB")))
        sample = build_training_sample(
            bundle, frames, row["instruction"], row["navigation_tokens"], row["camera_calibration"],
        )
        batch = prepare_training_batch(bundle, sample)
        optimizer.zero_grad(set_to_none=True)
        loss = forward_training_batch(bundle.model, batch).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step + 1}")
        loss.backward()
        optimizer.step()
        print(f"step={step + 1} loss={loss.detach().item():.6f}", flush=True)

    save_geometry(bundle.model, args.output)


if __name__ == "__main__":
    main()
