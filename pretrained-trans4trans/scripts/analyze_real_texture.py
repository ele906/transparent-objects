"""Measure associations between local texture and errors in real dataset photos."""
from paths import PILOT
import csv

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from trans10k_labels import decode_labels


def main():
    data = PILOT / "real_texture_full"
    cv2.setNumThreads(1)
    with (data / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    results = extract_features(data, rows)
    report(data, results, len(rows))


def extract_features(data, rows):
    results = []
    for row in rows:
        mask = decode_labels(Image.open(data / row["mask_path"]))
        foreground = (mask > 0) & (mask < 12)
        gray = cv2.imread(str(data / row["image_path"]), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != foreground.shape:
            raise ValueError(f"Image and mask are missing or misaligned for {row['image_id']}")
        # Skip the first 4 pixels on either side of the outline when counting edges.
        edges = cv2.Canny(gray, 25, 60) > 0
        inside = cv2.distanceTransform(foreground.astype(np.uint8), cv2.DIST_L2, 5)
        outside = cv2.distanceTransform((~foreground).astype(np.uint8), cv2.DIST_L2, 5)
        interior = inside > 4
        background = (outside > 4) & (outside <= 40)
        if not interior.any() or not background.any():
            continue
        # Use the skipped band to measure outline strength.
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        gradient = cv2.magnitude(gx, gy)
        inner_edge = (inside > 0) & (inside <= 4)
        outer_edge = (outside > 0) & (outside <= 4)
        near_outline = inner_edge | outer_edge
        dominant_category = np.bincount(mask[foreground]).argmax()
        results.append(
            {
                "image_id": row["image_id"],
                "interior_edge_density": edges[interior].mean(),
                "background_edge_density": edges[background].mean(),
                "foreground_fraction": foreground.mean(),
                "boundary_gradient": gradient[near_outline].mean(),
                "dominant_category": dominant_category,
                "iou_error": 1 - float(row["baseline_iou"]),
            }
        )
    return results


def fit_model(inputs, error):
    coefficients, _, _, _ = np.linalg.lstsq(inputs, error, rcond=None)
    return coefficients


def bootstrap(inputs, error, repeats, rng):
    # Pick photos with replacement and fit the regression again each time.
    samples = []
    for _ in range(repeats):
        ids = rng.integers(len(error), size=len(error))
        coefficients = fit_model(inputs[ids], error[ids])
        samples.append(coefficients)
    return np.percentile(samples, [2.5, 97.5], axis=0)


def prediction_error(inputs, error, folds):
    predictions = np.zeros(len(error))
    for test in folds:
        train = np.setdiff1d(np.arange(len(error)), test)
        coefficients = fit_model(inputs[train], error[train])
        predictions[test] = inputs[test] @ coefficients
    return np.abs(error - predictions).mean()


def report(data, results, sample_count):
    table = pd.DataFrame(results)
    table.to_csv(data / "texture_associations.csv", index=False, lineterminator="\r\n")
    names = ["background_edge_density", "interior_edge_density", "foreground_fraction"]
    features = table[names].to_numpy(dtype=float)
    features = (features - features.mean(axis=0)) / features.std(axis=0)
    error = table["iou_error"].to_numpy() * 100

    # The column of ones lets the regression fit an intercept.
    intercept = np.ones(len(results))
    inputs = np.column_stack((intercept, features))
    estimate = fit_model(inputs, error)
    rng = np.random.default_rng(429)
    lower, upper = bootstrap(inputs, error, 10000, rng)
    lines = [
        "Real-image texture analysis",
        "",
        f"Analyzed {len(results)} of {sample_count} Trans10K-v2 validation photos.",
        "Images require both a usable interior and a nearby exterior measurement region.",
        "At 512 × 512, interior pixels are more than 4 px inside the silhouette.",
        "Background pixels lie 4–40 px outside the silhouette. Edge density is the",
        "fraction marked by Canny with thresholds 25 and 60.",
        "",
        "Outcome: 100 × (1 − foreground IoU) for unmodified inputs.",
        "Each coefficient gives the estimated change in IoU error in percentage points",
        "per one standard deviation of that feature, adjusting for the other two.",
        "Intervals are paired with the image as the bootstrap unit (10,000 samples).",
        "",
    ]
    for i, name in enumerate(names, start=1):
        lines.append(
            f"{name}: {estimate[i]:+.1f} pp (95% CI {lower[i]:+.1f} to {upper[i]:+.1f})"
        )
    lines += [
        "",
        "These are associations on naturally varying photos from one validation",
        "subset. Scene and object properties can still confound the estimates.",
    ]
    if len(results) >= 200:
        # Check whether edge density still helps after accounting for object properties.
        area = np.log(table["foreground_fraction"].to_numpy())
        gradient = table["boundary_gradient"].to_numpy()
        categories = pd.get_dummies(table["dominant_category"], drop_first=True)
        controls = np.column_stack((intercept, area, gradient, categories))
        background = features[:, 0]
        interior = features[:, 1]
        with_background = np.column_stack((controls, background))
        adjusted = np.column_stack((controls, background, interior))
        adjusted_est = fit_model(adjusted, error)
        low, high = bootstrap(adjusted, error, 4000, rng)
        lines += [
            "",
            "Sensitivity analysis adds dominant object class, log object area,",
            "and mean Sobel gradient near the outline as controls.",
        ]
        for i, name in enumerate(names[:2], start=controls.shape[1]):
            lines.append(
                f"{name}: {adjusted_est[i]:+.1f} pp (95% CI {low[i]:+.1f} to {high[i]:+.1f})"
            )

        # Test all three models on the same five groups of photos.
        folds = np.array_split(rng.permutation(len(results)), 5)
        models = {
            "Controls only": controls,
            "Controls + background texture": with_background,
            "Controls + background and interior texture": adjusted,
        }
        lines += ["", "Five-fold held-out mean absolute prediction error (IoU points)."]
        for label, inputs in models.items():
            mae = prediction_error(inputs, error, folds)
            lines.append(f"{label}: {mae:.2f}")

        quartiles = np.array_split(np.argsort(background), 4)
        lines += [
            "",
            "Unadjusted mean IoU error by increasing background edge-density quartile.",
        ]
        for i, subset in enumerate(quartiles, 1):
            lines.append(f"Q{i} (n={len(subset)}): {error[subset].mean():.1f} pp")
    summary = "\n".join(lines) + "\n"
    (data / "texture_summary.txt").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
