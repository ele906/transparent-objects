"""Load either domain from the audited manifests. Returns uint8 RGB and a boolean mask."""
import csv
from functools import lru_cache
import numpy as np

from paths import PROJECT, RUN, SAVED


@lru_cache(maxsize=13)
def array(root, key):
    return np.load(root / "cache" / (key + ".npy"), mmap_mode="r")


class GlassDataset:
    def __init__(self, domain, split, exclude_duplicates=False, *, saved=False):
        if domain not in ("real", "synthetic") or split not in (
            "train",
            "validation",
            "test",
        ):
            raise ValueError("Expected real or synthetic and train, validation or test")
        root = SAVED if saved else RUN
        self.array_root = PROJECT if saved else RUN
        self.domain = domain
        self.split = split
        with (root / (domain + "_manifest.csv")).open() as f:
            self.rows = [r for r in csv.DictReader(f) if r["split"] == split]
        if exclude_duplicates and domain == "real" and split == "train":
            with (root / "excluded_train.csv").open() as f:
                excluded = {r["index"] for r in csv.DictReader(f)}
            self.rows = [r for r in self.rows if r["index"] not in excluded]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        if self.domain == "real":
            a = array(self.array_root, self.split)[int(r["index"])]
            return a[:, :, :3].copy(), a[:, :, 3].astype(bool)
        a = array(self.array_root, r["category"])[int(r["scene"])]
        start = 0 if r["condition"] == "sharp" else 3
        return a[:, :, start : start + 3].copy(), a[:, :, 6].astype(bool)
