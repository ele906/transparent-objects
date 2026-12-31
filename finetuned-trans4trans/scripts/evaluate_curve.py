"""Evaluate one shard of the test set at every saved training step."""
import copy
import csv
import os
import time

import torch


@torch.inference_mode()
def evaluate_curve(jobs, names, template, batch, encode, foreground_logit, mask_loss):
    shard = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    count = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
    started = time.perf_counter()
    checkpoints = {}
    for step in range(25, 626, 25):
        weights = torch.load(f"cache/step_{step}.pt", map_location="cpu", weights_only=True)
        for name in names:
            head = copy.deepcopy(template).eval()
            head.load_state_dict(weights[name])
            checkpoints[step, name] = head

    # Preserve the batches used for the original test evaluation.
    totals = torch.zeros((len(checkpoints), 2), dtype=torch.float64, device="cuda")
    counts = [0, 0]
    starts = range(0, len(jobs), 12)[shard::count]
    for i, start in enumerate(starts):
        part = jobs[start:start + 12]
        domain = int(part[0][0] != "test")
        assert all((r[0] != "test") == domain for r in part)
        data = batch(part)
        features = encode(data)
        target = data[:, :, :, 3].float()
        losses = torch.stack([
            mask_loss(foreground_logit(head, features), target, per_image=True).double().sum()
            for head in checkpoints.values()
        ])
        totals[:, domain] += losses
        counts[domain] += len(part)
        if i % 10 == 0:
            torch.cuda.synchronize()
            print(i + 1, "of", len(starts), "batches", round(time.perf_counter()-started, 1), "s")

    with open(f"curve_{shard}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "model", "n_real", "n_synthetic", "real_sum", "synthetic_sum"])
        for key, values in zip(checkpoints, totals.tolist()):
            writer.writerow([*key, *counts, *values])
    print("Done", counts, time.perf_counter()-started)
