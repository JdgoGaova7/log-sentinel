"""Reading the sequences written by scripts/sequences.py: keys and labels for one split."""
from pathlib import Path

import numpy as np


class Sequences:
    def __init__(self, name: str, root: Path = Path("data")):
        self.name = name
        self.data = np.load(root / "sequences" / f"{name}.npz")
        self.keys = np.load(root / "parsed" / name / "keys.npy")
        self.labels = self.data["labels"]
        self.offsets = self.data["offsets"]
        self.lines = self.data["lines"]

    def line_indices(self, i: int) -> np.ndarray:
        return self.lines[self.offsets[i]:self.offsets[i + 1]]

    def keys_of(self, i: int) -> list[int]:
        return self.keys[self.line_indices(i)].tolist()

    def part(self, split: str, part: str) -> np.ndarray:
        return self.data[f"{split}_{part}"]
