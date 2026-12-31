"""Keep the sweep measurements in long form for plotting."""
import csv
from pathlib import Path
from paths import SAVED

root = Path(__file__).resolve().parent / "run/sweep"
rates = ("1e-4", "3e-5", "1e-5", "3e-6")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def export(filename, header, rows):
    with (SAVED / filename).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


training = []
timings = []
for lr in rates:
    rows = read(root / lr / "loss.csv")
    assert len(rows) == 625
    for r in rows:
        for name in ("real", "sphere", "diverse", "mixed"):
            training.append([lr, name, r["step"], int(r["step"])/625, r[name]])
    timings.append([lr, *read(root / lr / "timing.csv")[0].values()])
export("lr_training.csv", ["lr", "model", "step", "epoch", "loss"], training)
export("lr_timing.csv", ["lr", "training_seconds", "total_seconds_through_checkpoints"], timings)

measurements = []
for split, shards in [("validation", 1), ("test", 4), ("remaining", 4)]:
    totals = {}
    for i in range(shards):
        for r in read(root / f"{split}_{i}.csv"):
            key = r["model"], r["lr"], int(r["step"])
            a = totals.setdefault(key, [0, 0, 0., 0.])
            for j, k in enumerate(["n_real", "n_synthetic", "real_sum", "synthetic_sum"]):
                a[j] += float(r[k])
    for (model, lr, step), (nr, ns, sr, ss) in totals.items():
        assert nr == ns == (1000 if split == "validation" else 4428)
        measurements.append(["test" if split == "remaining" else split, lr, model, step, step/625, sr/nr, ss/ns, (sr+ss)/(nr+ns)])
assert len(measurements) == 416
export("lr_evaluation.csv", ["split", "lr", "model", "step", "epoch", "real", "synthetic", "overall"], measurements)
