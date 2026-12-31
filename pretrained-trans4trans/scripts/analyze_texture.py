"""Do texture measurements help us predict IoU?"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import DATA, RESULTS

data_folder = DATA / "texture_analysis"
root = RESULTS / "texture_analysis"
root.mkdir(parents=True, exist_ok=True)


names = ["canny", "sobel", "laplacian", "entropy", "fft"]
titles = [
    "Canny density",
    "Mean Sobel magnitude",
    "Laplacian variance",
    "Local entropy (bits)",
    "FFT energy fraction",
]


# Keep IDs as strings so the image scores line up with the texture measurements.
real = pd.read_csv(DATA / "data/real_transformer_texture.csv", dtype={"image_id": str})
real = real.set_index("image_id", verify_integrity=True)
scores = pd.read_csv(DATA / "data/real_transformer_scores.csv", dtype={"image_id": str})
real_iou = scores.set_index("image_id", verify_integrity=True)["baseline_iou"]
assert np.allclose(1 - real_iou.loc[real.index], real["iou_error"])

pairs = pd.read_csv(RESULTS / "synthetic_1000/pairs.csv", dtype={"pair": str})
pairs = pairs.set_index("pair", verify_integrity=True)

# Account for object properties before adding background texture.
columns = [
    "foreground_fraction",
    "boundary_gradient",
    "interior_edge_density",
    "dominant_category",
]
real_controls = pd.get_dummies(
    real[columns], columns=["dominant_category"], drop_first=True, dtype=float
)
synth_controls = pd.get_dummies(
    pairs[["pattern", "radius", "x", "y"]], drop_first=True, dtype=float
)
correlation_rows = []
models = []
coefficients = []
fig, axes = plt.subplots(3, 5, figsize=(16, 9), layout="constrained")
colors = ["#08766b", "#3853a3", "#bc541c"]
labels = [
    "Real photos\nIoU (%)",
    "Sharp renders\nIoU (%)",
    "Matched renders\nIoU loss (points)",
]


def correlations(label, features, scores, plot):
    for column, metric in enumerate(names):
        values = features[metric]
        pearson = values.corr(scores)
        spearman = values.corr(scores, method="spearman")
        correlation_rows.append(
            {
                "sample": label,
                "metric": metric,
                "n": values.count(),
                "pearson": pearson,
                "spearman": spearman,
            }
        )

        # Only three of the comparisons go in the figure.
        if plot is None:
            continue

        ax = axes[plot, column]
        ax.scatter(values, scores, s=6, alpha=0.32, c=colors[plot], linewidths=0)
        ax.set_xlabel(f"r = {pearson:.2f}    ρ = {spearman:.2f}")
        if plot == 0:
            ax.set_title(titles[column], fontsize=12, pad=10)
        if column == 0:
            ax.set_ylabel(labels[plot])
        if plot == 2:
            ax.axhline(0, c="gray", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)


def compare_models(label, features, scores, controls):
    # Use the same photos and folds for all three models.
    ids = features.dropna().index
    target = scores.loc[ids]
    folds = KFold(5, shuffle=True, random_state=42)
    groups = {
        "controls": [],
        "canny_sobel": ["canny", "sobel"],
        "all_five": names,
    }
    for model, metrics in groups.items():
        texture = features.loc[ids, metrics]
        inputs = pd.concat([controls.loc[ids], texture], axis=1)
        predictions = cross_val_predict(LinearRegression(), inputs, target, cv=folds)
        error = target - predictions
        # Report each texture coefficient in IoU points per standard deviation.
        for metric in metrics:
            values = inputs[metric]
            inputs[metric] = (values - values.mean()) / values.std(ddof=0)

        regression = sm.OLS(target, sm.add_constant(inputs))
        fit = regression.fit(cov_type="HC3")
        models.append(
            dict(
                sample=label,
                model=model,
                n=len(ids),
                rmse=np.sqrt((error**2).mean()),
                mae=error.abs().mean(),
                r2=fit.rsquared,
            )
        )
        intervals = fit.conf_int()
        for term in fit.params.index:
            lo, hi = intervals.loc[term]
            coefficients.append(
                dict(
                    sample=label,
                    model=model,
                    term=term,
                    estimate=fit.params[term],
                    lower=lo,
                    upper=hi,
                    p=fit.pvalues[term],
                )
            )


def analysis(label, features, scores, controls, plot=None):
    assert len(features) == len(scores) == 1000
    assert features.index.is_unique and set(features.index) == set(scores.index)
    features = features.loc[scores.index, names]
    correlations(label, features, scores, plot)
    compare_models(label, features, scores, controls)


def get_features(data, condition):
    rows = data[data["condition"] == condition]
    rows = rows.set_index("id", verify_integrity=True)
    return rows[names]


exterior = pd.read_csv(data_folder / "features.csv", dtype={"id": str})
backdrop = pd.read_csv(data_folder / "backdrop.csv", dtype={"id": str})

# For photos, we can only see the background outside the object.
photos = get_features(exterior, "real")
analysis("real", photos, 100 * real_iou, real_controls, plot=0)

# For renders, we also have the original pattern behind the glass.
for area, data in [("exterior", exterior), ("backdrop", backdrop)]:
    sharp = get_features(data, "sharp")
    blurred = get_features(data, "blurred")
    change = sharp - blurred

    # Check that the two metrics from the earlier pairs experiment still agree.
    for metric in ["canny", "sobel"]:
        saved = pairs[f"delta_{area}_{metric}"]
        measured = change.loc[pairs.index, metric]
        assert np.allclose(measured, saved, atol=1e-6)

    sharp_plot = None
    change_plot = None
    if area == "exterior":
        sharp_plot = 1
        change_plot = 2

    sharp_iou = 100 * pairs["sharp_iou"]
    blurred_iou = 100 * pairs["blurred_iou"]
    analysis(area + "_sharp", sharp, sharp_iou, synth_controls, sharp_plot)
    analysis(area + "_blurred", blurred, blurred_iou, synth_controls)
    analysis(
        area + "_change", change, pairs["drop_points"], synth_controls, change_plot
    )

pd.DataFrame(correlation_rows).to_csv(root / "correlations.csv", index=False)
pd.DataFrame(models).to_csv(root / "models.csv", index=False)
pd.DataFrame(coefficients).to_csv(root / "regression.csv", index=False)

fig.suptitle(
    "Visible background texture and Trans4Trans segmentation\nRows 1–2 show texture levels. Row 3 shows sharp minus blurred texture.",
    fontsize=15,
)
fig.savefig(root / "exterior.png", dpi=160)
print(pd.DataFrame(models).round(3).to_string(index=False))
print(pd.DataFrame(correlation_rows).round(3).to_string(index=False))