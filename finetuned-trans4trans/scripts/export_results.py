"""Rebuild the CSVs used by figures/gen_plots.ipynb from raw evaluation runs."""
import csv
import sys

import numpy as np

from paths import RUN, SAVED


def blur():
    root = RUN / "blur_1e-5"
    models = ["pretrained", "real", "sphere", "diverse", "mixed"]
    rng = np.random.default_rng(429)


    def scores(file, condition=None):
        result = {}
        with (root / (file + "_iou.csv")).open() as f:
            for r in csv.DictReader(f):
                if condition and r["condition"] != condition:
                    continue
                key = r["source"], int(r["index"])
                assert key not in result
                result[key] = [float(r[m]) for m in models]
        return result


    def bootstrap(values):
        # Resample the same image or scene IDs for both conditions and all models.
        n = len(values)
        draws = np.empty((10000, 2, len(models)))
        for i in range(0, len(draws), 100):
            ids = rng.integers(n, size=(100, n))
            draws[i:i+100] = values[ids].mean(axis=1)
        limits = np.percentile(draws, [2.5, 97.5], axis=0)
        differences = np.percentile(draws[:, 1] - draws[:, 0], [2.5, 97.5], axis=0)
        return limits, differences


    summary = []
    raw = []
    for group, first, bottom, n in [("real", "Original", 70, 4428), ("synthetic", "Sharp", 30, 2214)]:
        if group == "real":
            a, b = scores("original"), scores("blurred")
        else:
            a, b = scores("synthetic", "sharp"), scores("synthetic", "blurred")
        assert a.keys() == b.keys() and len(a) == n
        values = 100 * np.array([[a[k], b[k]] for k in a])
        assert np.all((0 <= values) & (values <= 100))
        for key in a:
            for condition, dataset in [(first.lower(), a), ("blurred", b)]:
                raw.append([group, *key, condition, *dataset[key]])
        means = values.mean(axis=0)
        limits, changes = bootstrap(values)
        assert limits.min() > bottom
        for j, model in enumerate(models):
            row = [group, model, n, means[0,j], *limits[:,0,j], means[1,j], *limits[:,1,j],
                   means[1,j]-means[0,j], *changes[:,j]]
            summary.append(row)
            print(group, model, np.round(row[3:], 3))

    with (SAVED / "background_iou_1e-5.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group","model","pairs","original_pct","original_low","original_high",
                    "blurred_pct","blurred_low","blurred_high","change_pp","change_low","change_high"])
        w.writerows(summary)
    with (SAVED / "background_iou_per_image_1e-5.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group","source","index","condition",*models])
        w.writerows(raw)


def sweep():
    root = RUN / "sweep"
    models = ("real", "sphere", "diverse", "mixed")
    rates = ("1e-4", "3e-5", "1e-5", "3e-6")


    def read(path):
        with path.open() as f:
            return list(csv.DictReader(f))


    def scores(split, shards, expected):
        sums = {}
        for i in range(shards):
            seen = set()
            for row in read(root / f"{split}_{i}.csv"):
                key = row["model"], row["lr"], int(row["step"])
                assert key not in seen
                seen.add(key)
                sums.setdefault(key, np.zeros(4))
                sums[key] += [float(row[k]) for k in ("n_real", "n_synthetic", "real_sum", "synthetic_sum")]
            assert len(seen) == (16 if split == "validation" else 124)
        means = {}
        for key, values in sums.items():
            nr, ns, real, synthetic = values
            assert nr == ns == expected and np.isfinite(values).all()
            means[key] = (real/nr, synthetic/ns, (real+synthetic)/(nr+ns))
        return means


    val = scores("validation", 1, 1000)
    test = scores("test", 4, 4428)
    selected = {row["model"]: row["lr"] for row in read(root / "selected.csv")}
    with (SAVED / "lr_sweep.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "lr", "selected", "val_real", "val_synthetic", "val_overall",
                         "test_real", "test_synthetic", "test_overall", "test_step25", "test_change"])
        for name in models:
            assert selected[name] == min(rates, key=lambda lr: val[name, lr, 625][-1])
            for rate in rates:
                key = name, rate, 625
                writer.writerow([name, rate, rate == selected[name], *val[key], *test[key], test[name, rate, 25][-1], test[key][-1]-test[name, rate, 25][-1]])
                print(name, rate, *[round(x, 5) for x in (*val[key], *test[key])])

    steps = np.arange(25, 626, 25)
    with (SAVED / "lr_loss_curves.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "lr", "step", "epoch", "train_25_step_mean", "test_real", "test_synthetic", "test_overall"])
        for name in models:
            rate = selected[name]
            data = read(root / rate / "loss.csv")
            assert [int(r["step"]) for r in data] == list(range(1, 626))
            train = np.array([float(r[name]) for r in data]).reshape(-1, 25).mean(axis=1)
            losses = np.array([test[name, rate, step] for step in steps])
            for step, tr, values in zip(steps, train, losses):
                writer.writerow([name, rate, step, step/625, tr, *values])


def curve():
    series = ("real", "diverse", "sphere", "mixed")
    steps = range(25, 626, 25)
    path = SAVED / "test_loss_curve.csv"


    totals = {(step, name): np.zeros(4) for step in steps for name in series}
    for shard in range(4):
        seen = set()
        with (RUN / f"curve_{shard}.csv").open() as f:
            for row in csv.DictReader(f):
                key = int(row["step"]), row["model"]
                assert key not in seen
                seen.add(key)
                totals[key] += [float(row[k]) for k in
                                ("n_real", "n_synthetic", "real_sum", "synthetic_sum")]
        assert seen == totals.keys()
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "epoch", "model", "real", "synthetic", "overall"])
        for (step, name), values in totals.items():
            nr, ns, real, synthetic = values
            assert nr == ns == 4428 and np.isfinite(values).all()
            writer.writerow([step, step / 625, name, real / nr, synthetic / ns,
                             (real + synthetic) / (nr + ns)])


def loss():
    names = ["pretrained", "real", "diverse", "sphere", "mixed"]
    def read(path):
        with path.open() as f:
            return list(csv.DictReader(f))


    rows = read(RUN / "test_loss.csv")
    reference = read(SAVED / "test_iou.csv")
    for row, expected in zip(rows, reference, strict=True):
        if any(row[k] != expected[k] for k in ("source", "index", "condition")):
            raise ValueError("Test set differs from the original IoU evaluation")

    real = np.array([row["condition"] == "real" for row in rows])
    loss = np.array([[float(row[k]) for k in names] for row in rows])
    assert real.sum() == (~real).sum() == 4428 and np.isfinite(loss).all()
    means = np.stack([loss[real].mean(0), loss[~real].mean(0), loss.mean(0)])
    with (SAVED / "test_loss.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "real", "synthetic", "overall"])
        writer.writerows(zip(names, *means))


if __name__ == "__main__":
    exports = {"blur": blur, "sweep": sweep, "curve": curve, "loss": loss}
    if len(sys.argv) != 2 or sys.argv[1] not in exports:
        sys.exit("Usage: python export_results.py [blur|sweep|curve|loss]")
    exports[sys.argv[1]]()
