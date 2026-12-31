"""Validate sampled baselines and bootstrap within-image changes."""
import numpy as np
import pandas as pd

from paths import DATA, RESULTS

data_folder = DATA / "whole_image_blur"
root = RESULTS / "whole_image_blur"
root.mkdir(parents=True, exist_ok=True)
scores = pd.read_csv(data_folder / "scores_500.csv", dtype={"id": str})
assert scores.shape[0] == 1000 and scores.groupby("dataset").size().to_dict() == {
    "real": 500,
    "synthetic": 500,
}
assert (
    scores[["original_iou", "blurred_iou"]].apply(lambda x: x.between(0, 1)).all().all()
)
assert np.allclose(
    scores.change_points, 100 * (scores.blurred_iou - scores.original_iou)
)
rng = np.random.default_rng(429)
summary = []
for group, df in scores.groupby("dataset"):
    assert df.id.nunique() == 500
    if group == "synthetic":
        ref = (
            pd.read_csv(root.parent / "synthetic_1000/pairs.csv", dtype={"pair": str})
            .set_index("pair")
            .sharp_iou
        )
    else:
        ref = (
            pd.read_csv(DATA / "data/real_transformer_scores.csv")
            .set_index("image_id")
            .baseline_iou
        )
    print(
        group,
        "max baseline deviation (points)",
        100 * abs(df.original_iou.to_numpy() - ref.loc[df.id].to_numpy()).max(),
    )
    d = df.change_points.to_numpy()
    lo, hi = np.percentile(rng.choice(d, (10000, len(d))).mean(axis=1), [2.5, 97.5])
    summary.append(
        dict(
            dataset=group,
            n=len(df),
            original_pct=100 * df.original_iou.mean(),
            blurred_pct=100 * df.blurred_iou.mean(),
            change_points=d.mean(),
            lower=lo,
            upper=hi,
            improved=(d > 0).sum(),
            worse=(d < 0).sum(),
            ties=(d == 0).sum(),
        )
    )
out = pd.DataFrame(summary)
out.to_csv(root / "summary_500.csv", index=False)
print(out.to_string(index=False))
