"""Score the fixed-budget sweep on validation, then test the selected curves."""
import copy
import csv
import os
import shutil
from pathlib import Path

import torch

rates = ("1e-4", "3e-5", "1e-5", "3e-6")
steps = range(25, 626, 25)


def checkpoint(rate, step):
    return Path(rate) / "cache" / f"step_{step}.pt"


@torch.inference_mode()
def evaluate(split, jobs, names, template, batch, encode, foreground_logit, mask_loss):
    shard = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    count = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
    remaining = os.environ.get("T4T_REMAINING") == "1" and split == "test"
    selected = {}
    if split == "test":
        with open("selected.csv") as f:
            selected = {r["model"]: r["lr"] for r in csv.DictReader(f)}
        assert set(selected) == set(names)

    models = {}
    for rate in rates:
        for step in steps:
            wanted = [n for n in names if step == 625 or (split == "test" and step == 25) or selected.get(n) == rate]
            if remaining:
                wanted = [n for n in names if n not in wanted]
            if not wanted:
                continue
            weights = torch.load(checkpoint(rate, step), map_location="cpu", weights_only=True)
            for name in wanted:
                head = copy.deepcopy(template).eval()
                head.load_state_dict(weights[name])
                models[name, rate, step] = head

    totals = torch.zeros((len(models), 2), dtype=torch.float64, device="cuda")
    counts = [0, 0]
    for domain in (0, 1):
        group = [r for r in jobs if int(r[0] != split) == domain]
        starts = range(0, len(group), 12)[shard::count]
        for i, start in enumerate(starts):
            data = batch(group[start:start+12])
            features = encode(data)
            target = data[:, :, :, 3].float()
            totals[:, domain] += torch.stack([
                mask_loss(foreground_logit(head, features), target, per_image=True).double().sum()
                for head in models.values()
            ])
            counts[domain] += len(data)
            if i % 20 == 0:
                torch.cuda.synchronize()
                print(split, domain, i+1, "of", len(starts))

    assert torch.isfinite(totals).all()
    prefix = "remaining" if remaining else split
    with open(f"{prefix}_{shard}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "lr", "step", "n_real", "n_synthetic", "real_sum", "synthetic_sum"])
        for key, values in zip(models, totals.tolist()):
            writer.writerow([*key, *counts, *values])
    print("Done", counts)
    if split == "validation":
        assert counts == [1000, 1000] and count == 1
        scores = dict(zip(models, (totals.sum(1) / sum(counts)).tolist()))
        Path("selected").mkdir(exist_ok=True)
        with open("selected.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "lr", "validation_loss"])
            for name in names:
                rate = min(rates, key=lambda lr: scores[name, lr, 625])
                writer.writerow([name, rate, scores[name, rate, 625]])
                shutil.copyfile(Path(rate) / "cache" / (name + ".pt"), Path("selected") / (name + ".pt"))
                print(name, rate, scores[name, rate, 625])

