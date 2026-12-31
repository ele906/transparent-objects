import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from paths import SAVED, RUN

data = SAVED
results = RUN / "saved_analysis"
results.mkdir(parents=True, exist_ok=True)

models = ["pretrained", "real", "sphere", "diverse", "mixed"]
trained_models = models[1:]
photos_list = pd.read_csv(data / "real_manifest.csv")
summary_rows = []


def add_summary(split, group, rows):
    mean_iou = rows[models].mean() * 100
    summary_rows.append(
        {"split": split, "group": group, "n": len(rows), **mean_iou.to_dict()}
    )


for split in ("validation", "test"):
    scores = pd.read_csv(data / f"{split}_iou.csv")
    photos = scores[scores["source"] == split].set_index("index")
    scenes = scores[scores["source"] != split]

    add_summary(split, "real", photos)
    if split == "test":
        other_hashes = photos_list.loc[photos_list["split"] != "test", "sha256"]
        unique = photos_list[
            (photos_list["split"] == "test") & ~photos_list["sha256"].isin(other_hashes)
        ].drop_duplicates("sha256")
        unique_photos = photos.loc[unique["index"]]
        add_summary(split, "real_unique_disjoint", unique_photos)

    add_summary(split, "synthetic", scenes)
    for condition in ("sharp", "blurred"):
        add_summary(split, condition, scenes[scenes["condition"] == condition])

    pairs = scenes.set_index(["source", "index"])
    blurred = pairs[pairs["condition"] == "blurred"][models]
    sharp = pairs[pairs["condition"] == "sharp"][models]
    assert blurred.index.is_unique and sharp.index.is_unique
    assert set(blurred.index) == set(sharp.index)
    # A positive difference means IoU dropped with a sharp background.
    add_summary(split, "paired_loss_points", blurred - sharp)

    for category, rows in scenes.groupby("source"):
        add_summary(split, category, rows)

    if split == "test":
        # We left mugs and wine glasses out of synthetic training.
        new_shape = scenes["source"].isin(["mug", "wineglass"])
        seen = scenes[~new_shape]
        held_out = scenes[new_shape]
        add_summary(split, "seen_shapes", seen)
        add_summary(split, "held_out_shapes", held_out)

        # Average both backgrounds for each scene before resampling.
        test_groups = {
            "real": photos,
            "real_unique_disjoint": unique_photos,
            "synthetic": scenes.groupby(["source", "index"])[models].mean(),
            "held_out_shapes": held_out.groupby(["source", "index"])[models].mean(),
        }

summary = pd.DataFrame(summary_rows)
summary.to_csv(results / "summary.csv", index=False)
print(summary.round(2).to_string(index=False))

test_summary = summary[summary["split"] == "test"].set_index("group")
plot_data = test_summary.loc[["real", "seen_shapes", "held_out_shapes"], models].T
ax = plot_data.plot.bar(
    figsize=(10, 5), color=["#26559c", "#118275", "#ca6423"], rot=0, width=0.75
)
ax.set_xticklabels(["Pretrained", "Real only", "Spheres only", "Eight shapes", "Mixed"])
ax.set(
    ylabel="Mean foreground IoU (%)",
    ylim=(0, 105),
    title="Trans4Trans · Test performance after decoder fine-tuning",
)
ax.legend(
    ["Real photos", "Familiar shapes", "Mugs and wine glasses"],
    ncol=3,
    loc="upper center",
    frameon=False,
)
ax.spines[["right", "top"]].set_visible(False)
plt.tight_layout()
plt.savefig(results / "comparison.png", dpi=160)

# How much did each decoder improve over the original model?
rng = np.random.default_rng(429)
changes = []
for group, scores in test_groups.items():
    gains = scores[trained_models].subtract(scores["pretrained"], axis=0) * 100
    values = gains.to_numpy()
    samples = []
    for _ in range(5000):
        rows = rng.integers(0, len(values), size=len(values))
        samples.append(values[rows].mean(axis=0))

    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    for i, name in enumerate(trained_models):
        changes.append(
            {
                "test_group": group,
                "model": name,
                "mean_change_points": gains[name].mean(),
                "lower": low[i],
                "upper": high[i],
            }
        )

pd.DataFrame(changes).to_csv(results / "test_changes.csv", index=False)