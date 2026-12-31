"""Two-sided paired t-tests for fixed 1e-5 checkpoints and pretrained baseline."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

results = Path(__file__).resolve().parents[1] / "results"
data = pd.read_csv(results / "background_iou_per_image_1e-5.csv")
summary = pd.read_csv(results / "background_iou_1e-5.csv").set_index(["group", "model"])
rows = []
for group, original, n in [("real", "original", 4428), ("synthetic", "sharp", 2214)]:
    subset = data[data.group == group]
    for model in ["pretrained", "real", "sphere", "diverse", "mixed"]:
        pairs = subset.pivot(index=["source", "index"], columns="condition", values=model) * 100
        assert pairs.shape == (n, 2) and np.isfinite(pairs.values).all()
        change = (pairs.blurred - pairs[original]).mean()
        assert np.isclose(change, summary.loc[(group, model), "change_pp"])
        test = ttest_rel(pairs.blurred, pairs[original], alternative="two-sided")
        rows.append([group, model, n, change, test.statistic, n-1, test.pvalue])
out = pd.DataFrame(rows, columns=["group","model","pairs","change_pp","t","df","p"])
order = out.p.sort_values().index
out.loc[order, "p_holm"] = np.minimum(1, np.maximum.accumulate(
    out.p.loc[order].values * np.arange(len(out), 0, -1)))
out["significant"] = out.p_holm < .05
print(out.to_string(index=False))
out.to_csv(results / "paired_blur_tests_1e-5.csv", index=False)
