# Compare the same glass sphere with a sharp and a blurred background.
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import LinearRegression

from paths import DATA, RESULTS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data_folder = DATA / "synthetic_1000"
root = RESULTS / "synthetic_1000"
root.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(data_folder / "scores.csv")
# Sort by scene number so each row refers to the same sphere.
blur = df[df["condition"] == "blurred"].set_index("pair").sort_index()
sharp = df[df["condition"] == "sharp"].set_index("pair").sort_index()
controls = ["pattern", "radius", "x", "y"]
assert blur[controls].equals(sharp[controls])
assert list(blur.index) == list(range(1, 1001))

backdrop = ["backdrop_canny", "backdrop_sobel"]
exterior = ["exterior_canny", "exterior_sobel"]
metrics = backdrop + exterior
delta = sharp[metrics] - blur[metrics]

pairs = blur[controls].copy()
for metric in metrics:
    pairs["delta_" + metric] = delta[metric]

# A positive loss means the model did worse on the sharp image.
loss = 100 * (blur["iou"] - sharp["iou"])
pairs["blurred_iou"] = blur["iou"]
pairs["sharp_iou"] = sharp["iou"]
pairs["drop_points"] = loss
pairs.to_csv(root / "pairs.csv")

# Sample whole pairs with replacement to get a 95% confidence interval.
rng = np.random.default_rng(429)
means = []
for _ in range(10000):
    sample = rng.choice(loss, size=len(loss))
    means.append(sample.mean())

lower, upper = np.percentile(means, [2.5, 97.5])
print("Mean blurred IoU", blur["iou"].mean())
print("Mean sharp IoU", sharp["iou"].mean())
print("Mean loss in points", loss.mean())
print("95% interval", lower, upper)
print("Pairs with lower IoU on sharp images", (loss > 0).sum())
print(pairs.groupby("pattern")["drop_points"].agg(["size", "mean"]))


def correlations(condition, data, error):
    rows = []
    for metric in metrics:
        values = data[metric]
        rows.append(
            {
                "condition": condition,
                "metric": metric,
                "pearson": values.corr(error),
                "spearman": values.corr(error, method="spearman"),
            }
        )
    return rows


rows = correlations("sharp", sharp, 1 - sharp["iou"])
rows += correlations("blurred", blur, 1 - blur["iou"])
rows += correlations("paired", delta, loss)
table = pd.DataFrame(rows)
table.to_csv(root / "correlations.csv", index=False)
print(table)

# Start with the pattern, size and position. Then add texture from each region.
base = pd.get_dummies(blur[controls], drop_first=True, dtype=float)
folds = KFold(5, shuffle=True, random_state=42)
results = []
coefficients = []
models = {"controls": [], "backdrop": backdrop, "exterior": exterior}
for name, columns in models.items():
    inputs = pd.concat([base, delta[columns]], axis=1)
    predictions = cross_val_predict(LinearRegression(), inputs, loss, cv=folds)
    error = loss - predictions

    # Scale texture so each coefficient represents one standard deviation.
    for column in columns:
        values = delta[column]
        inputs[column] = (values - values.mean()) / values.std(ddof=0)

    model = sm.OLS(loss, sm.add_constant(inputs))
    fit = model.fit(cov_type="HC3")
    results.append(
        {
            "model": name,
            "r2": fit.rsquared,
            "rmse": np.sqrt((error**2).mean()),
            "mae": error.abs().mean(),
        }
    )

    intervals = fit.conf_int()
    for term in fit.params.index:
        lower, upper = intervals.loc[term]
        coefficients.append(
            {
                "model": name,
                "term": term,
                "estimate": fit.params[term],
                "lower": lower,
                "upper": upper,
                "p": fit.pvalues[term],
            }
        )

results = pd.DataFrame(results)
coefficients = pd.DataFrame(coefficients)
results.to_csv(root / "models.csv", index=False)
coefficients.to_csv(root / "regression.csv", index=False)
print(results)
print(coefficients[coefficients["term"].isin(metrics)])
print(delta.corr())

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
colors = {"checker": "#2757A3", "stripe": "#B04B15", "spot": "#008070"}
axes[0].plot([0, 100], [0, 100], "--", color="#808080")
axes[0].set(
    xlabel="Blurred IoU (%)",
    ylabel="Sharp IoU (%)",
    title="Matched segmentation scores",
    xlim=(-2, 102),
    ylim=(-2, 102),
)
axes[1].set_title("Canny edge density")
axes[2].set_title("Mean Sobel magnitude")
for ax in axes[1:]:
    ax.axhline(0, color="#808080", linestyle="--")
    ax.set(xlabel="Sharp − blurred", ylabel="IoU loss (points)")


def scatter(ax, x, y, pattern):
    ax.scatter(
        x,
        y,
        s=10,
        color=colors[pattern],
        alpha=0.45,
        label=pattern.capitalize(),
        linewidths=0,
    )
    ax.spines[["right", "top"]].set_visible(False)


for pattern in colors:
    group = pairs[pairs["pattern"] == pattern]
    scatter(axes[0], 100 * group["blurred_iou"], 100 * group["sharp_iou"], pattern)
    scatter(axes[1], group["delta_backdrop_canny"], group["drop_points"], pattern)
    scatter(axes[2], group["delta_backdrop_sobel"], group["drop_points"], pattern)

axes[0].legend(frameon=False, loc="upper left", markerscale=2)
fig.suptitle("Trans4Trans on 1,000 matched glass-sphere scenes", fontsize=16)
fig.savefig(root / "texture.png", dpi=160)
