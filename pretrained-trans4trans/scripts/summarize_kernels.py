"""Validate the kernel experiment and bootstrap paired changes by image."""
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import DATA, RESULTS

data_folder = DATA / "whole_image_blur"
root = RESULTS / "whole_image_blur"
root.mkdir(parents=True, exist_ok=True)
sigma_only = "--sigma-only" in sys.argv
prefix = "sigma" if sigma_only else "kernel"
df = pd.read_csv(data_folder / f"{prefix}_scores.csv", dtype={"id": str})
ref = pd.read_csv(data_folder / "scores_500.csv", dtype={"id": str}).set_index(
    ["dataset", "id"], verify_integrity=True
)
assert len(df) == (12000 if sigma_only else 15000) and df.iou.between(0, 1).all()
fixed = [(k, 2.0) for k in (3, 5, 7, 9, 13, 19, 25)]
scaled = [(3, 0.5), (7, 1.0), (9, 1.5), (13, 2.0), (19, 3.0), (25, 4.0), (31, 5.0)]
expected = {(31, i / 2) for i in range(1, 11)} if sigma_only else set(fixed + scaled)
rng = np.random.default_rng(429)
records = []
contrasts = []
for group in ["synthetic", "real"]:
    sub = df[df.dataset == group]
    original = ref.loc[group]
    assert len(original) == 500
    ix = original.index

    def lookup(frame):
        values = frame.set_index("id", verify_integrity=True).iou
        assert set(values.index) == set(ix)
        return values.loc[ix].to_numpy() * 100

    base = lookup(sub[sub.method == "original"])
    pillow = lookup(sub[sub.method == "pillow"])
    for values, name in [(base, "original_iou"), (pillow, "blurred_iou")]:
        diff = np.abs(values - original[name].to_numpy() * 100)
        print(group, name, "mean/max deviation (points)", diff.mean(), diff.max())
    groups = sub[sub.method == "opencv"].groupby(["kernel", "sigma"])
    assert set(groups.groups) == expected
    idx = rng.integers(0, len(ix), size=(10000, len(ix)), dtype=np.int32)
    if sigma_only:
        diff = lookup(groups.get_group((31, 2.5))) - lookup(groups.get_group((31, 2.0)))
        low, high = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
        contrasts.append(
            dict(
                dataset=group,
                sigma_2_5_minus_2_points=diff.mean(),
                lower=low,
                upper=high,
            )
        )
    for (k, s), arr in [((0, 0), base), ((None, 2), pillow)] + [
        (key, lookup(frame)) for key, frame in groups
    ]:
        delta = arr - base
        lo, hi = np.percentile(delta[idx].mean(axis=1), [2.5, 97.5])
        records.append(
            dict(
                dataset=group,
                method="pillow" if k is None else ("original" if k == 0 else "opencv"),
                kernel=k,
                sigma=s,
                n=len(ix),
                mean_iou_pct=arr.mean(),
                change_points=delta.mean(),
                lower=lo,
                upper=hi,
                improved=sum(delta > 0),
                worsened=sum(delta < 0),
                tied=sum(delta == 0),
            )
        )
out = pd.DataFrame(records)
out.to_csv(root / f"{prefix}_summary.csv", index=False)
print(out.round(3).to_string(index=False))
if sigma_only:
    pd.DataFrame(contrasts).to_csv(root / "sigma_contrast.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for group, color, label in [
        ("synthetic", "#1658a2", "Synthetic"),
        ("real", "#b34318", "Real photos"),
    ]:
        g = out[(out.dataset == group) & (out.method != "pillow")].sort_values("sigma")
        y = g.change_points.to_numpy()
        ax.errorbar(
            g.sigma,
            y,
            yerr=[g.change_points - g.lower, g.upper - g.change_points],
            marker="o",
            capsize=3,
            color=color,
            label=label,
        )
    ax.set_xticks(np.arange(0, 5.1, 0.5))
    ax.set(
        xlabel="Gaussian σ (pixels) · 0 represents the unfiltered image",
        ylabel="Mean IoU change from original (percentage points)",
        title="Whole-image blur at fixed 31×31 kernel size",
    )
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1, 0.66))
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(root / "sigma.png", dpi=160)
    fig, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
    for group, color, label, marker in [
        ("synthetic", "#1658a2", "Synthetic renders", "o"),
        ("real", "#b34318", "Real photos", "s"),
    ]:
        g = out[(out.dataset == group) & (out.method != "pillow")].sort_values("sigma")
        ax.plot(
            g.sigma, g.mean_iou_pct, marker=marker, lw=2.5, color=color, label=label
        )
        for j in (0, -1):
            point = g.iloc[j]
            ax.annotate(
                f"{point.mean_iou_pct:.1f}%",
                (point.sigma, point.mean_iou_pct),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                color=color,
            )
    ax.set_xticks(np.arange(0, 5.1, 0.5))
    ax.set(
        xlabel="Gaussian σ (pixels)    ·    0 = unfiltered",
        ylabel="Mean segmentation IoU (%)",
        title="Whole-image Gaussian blur at 31×31 pixels · 500 images per group",
        ylim=(40, 100),
        xlim=(-0.22, 5.22),
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower center", ncol=2, frameon=False)
    fig.savefig(root / "sigma_iou.png", dpi=180)
    sys.exit(0)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
for ax, settings, title in zip(
    axes, [fixed, scaled], ["Fixed Gaussian σ = 2 px", "Increasing Gaussian σ"]
):
    for group, color, label in [
        ("synthetic", "#1658a2", "Synthetic"),
        ("real", "#b34318", "Real photos"),
    ]:
        g = out[out.dataset == group].set_index(["kernel", "sigma"]).loc[settings]
        x = np.arange(len(settings))
        y = g.change_points.to_numpy()
        ax.errorbar(
            x,
            y,
            yerr=[y - g.lower.to_numpy(), g.upper.to_numpy() - y],
            color=color,
            marker="o",
            capsize=3,
            label=label,
        )
    ax.axhline(0, color="#555", lw=0.8, ls="--")
    ax.set_xticks(
        x,
        [
            f"{k}×{k}" + (f"\nσ={s:g}" if settings == scaled else "")
            for k, s in settings
        ],
        fontsize=9,
    )
    ax.set_title(title)
    ax.set_xlabel("Gaussian kernel (pixels)")
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Mean IoU change from original (percentage points)")
axes[0].legend(frameon=False, loc="center right", bbox_to_anchor=(1, 0.66))
fig.suptitle(
    "Whole-image blur on 500 renders and 500 photos · 95% paired bootstrap intervals"
)
fig.savefig(root / "kernels.png", dpi=160)
