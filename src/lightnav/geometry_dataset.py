"""Read the supervised RGB-history JSONL used by both geometry experiments."""

from __future__ import annotations

import hashlib
import json
from array import array
from pathlib import Path

import numpy as np
from PIL import Image

from lightnav.geometry_training import build_training_sample


class TrainingManifest:
    """Index line offsets so large manifests stay on disk."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.offsets = array("Q")
        digest = hashlib.sha256()
        with self.path.open("rb") as stream:
            offset = 0
            for line in stream:
                digest.update(line)
                if line.strip():
                    self.offsets.append(offset)
                offset += len(line)
        self.sha256 = digest.hexdigest()
        if not self.offsets:
            raise ValueError(f"{path} contains no samples")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            return json.loads(stream.readline())

    def rows(self):
        with self.path.open("rb") as stream:
            yield from (json.loads(line) for line in stream if line.strip())

    def load_sample(self, bundle, row):
        paths = row["frames"]
        if "history_frame_indices" in row:
            step = row["step_id"]
            parent = Path(row["current_frame"]).parent
            expected = [str(parent / f"{i:05d}.jpg") for i in range(step + 1)]
            if (row["history_frame_indices"] != [0, step + 1]
                    or paths != expected or paths[-1] != row["current_frame"]):
                raise ValueError("R2R history must be the chronological prefix of one pose replay")
        if "token_ids" in row:
            actual = bundle.tokenizer.encode(row["navigation_tokens"], add_special_tokens=False)
            if actual != row["token_ids"]:
                raise ValueError("training manifest token IDs differ from the current checkpoint")
        return build_training_sample(
            bundle, _RGBHistory(self.path.parent, paths), row["instruction"], row["navigation_tokens"],
            row["camera_calibration"],
        )


class _RGBHistory:
    def __init__(self, root, paths):
        self.root = root
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.root / self.paths[index]) as image:
            return np.asarray(image.convert("RGB"))
