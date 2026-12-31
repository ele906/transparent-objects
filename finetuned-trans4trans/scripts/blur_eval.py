"""Run with sbatch --array=0-2 --gres=gpu:l40:1 cluster.sh blur_eval.py."""
import os
from pathlib import Path

import cv2
import numpy as np
import torch

# Set the run directory before paths and finetune read it.
HERE = Path(__file__).resolve().parent
os.environ["T4T_RUN"] = str(HERE / "run/blur_1e-5")
from paths import PROJECT, SAVED
import finetune as ft

task = int(os.environ["SLURM_ARRAY_TASK_ID"])
ft.manifest = ft.read(SAVED / "synthetic_manifest.csv")
ft.arrays = {k: np.load(PROJECT / "cache" / (k + ".npy"), mmap_mode="r")
             for k in ["test", *ft.cats]}
for name in ft.names:
    path = HERE / "run/sweep/1e-5/cache" / (name + ".pt")
    ft.heads[name].load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
jobs = [r for r in ft.rows("test") if (r[0] != "test") == (task == 2)]
assert len(jobs) == 4428
if task == 1:
    cv2.setNumThreads(1)

    def blurred_batch(rows):
        images = []
        for key, i, _ in rows:
            a = ft.arrays[key][i].copy()
            bg = (a[:, :, 3] == 0).astype(np.float32)
            rgb = a[:, :, :3]
            numerator = cv2.GaussianBlur(rgb * bg[:, :, None], (0, 0), 3.125)
            denominator = cv2.GaussianBlur(bg, (0, 0), 3.125)
            blurred = numerator / denominator.clip(min=1e-8)[:, :, None]
            np.copyto(rgb, blurred.round().clip(0, 255).astype(np.uint8),
                      where=bg[:, :, None].astype(bool))
            images.append(a)
        return torch.from_numpy(np.stack(images)).cuda(non_blocking=True)

    ft.batch = blurred_batch

ft.evaluate(["original", "blurred", "synthetic"][task], jobs)
print("Done", task, len(jobs))
