from pathlib import Path

import pandas as pd
from paths import SAVED as saved

here = Path(__file__).resolve().parent
analysis = here / "run/saved_analysis"
models = ["pretrained", "real", "sphere", "diverse", "mixed"]
rows = []


def add(split, group, data):
    means = data[models].mean() * 100
    rows.append(dict(split=split, group=group, n=len(data), **means))


for split, path in [("Training", analysis / "train_iou.csv"),
                    ("Validation", saved / "validation_iou.csv"),
                    ("Test", saved / "test_iou.csv")]:
    data = pd.read_csv(path)
    real = data.condition == "real"
    add(split, "Real", data[real])
    add(split, "Synthetic", data[~real])

add("Original", "Real", data[real])
add("Sharp", "Synthetic", data[data.condition == "sharp"])
add("Blurred", "Synthetic", data[data.condition == "blurred"])
blurred = pd.read_csv(analysis / "real_bg_iou.csv")
assert list(blurred["index"]) == list(data.loc[real, "index"])
add("Blurred", "Real", blurred)
pd.DataFrame(rows).to_csv(here.parent / "figures/iou.csv", index=False)
