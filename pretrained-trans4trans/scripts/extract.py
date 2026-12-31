"""Measure exterior texture on real photos and paired renders."""
import csv
from multiprocessing import Pool
import cv2
import numpy as np
from PIL import Image

from paths import folder, PILOT
from raytracer.sphere import render_scene, scene_parameters

here = folder("texture_analysis")
pilot = PILOT

from trans10k_labels import decode_labels
from utils import (
    canny_edge_density,
    mean_sobel_gradient,
    laplacian_variance,
    mean_local_entropy,
    fft_high_frequency_energy,
)


def features(gray, region):
    # Use unmasked rectangular tiles to avoid Fourier artifacts at the silhouette.
    tiles = np.lib.stride_tricks.sliding_window_view(region, (16, 16))[::8, ::8]
    ys, xs = np.where(tiles.all(axis=(2, 3)))
    if len(ys):
        ix = np.linspace(0, len(ys) - 1, min(64, len(ys)), dtype=int)
        fft = np.mean(
            [
                fft_high_frequency_energy(gray[y : y + 16, x : x + 16])
                for y, x in zip(8 * ys[ix], 8 * xs[ix])
            ]
        )
    else:
        fft = np.nan
    return dict(
        canny=canny_edge_density(gray, region),
        sobel=mean_sobel_gradient(gray, region),
        laplacian=laplacian_variance(gray, region),
        entropy=mean_local_entropy(gray, region),
        fft=fft,
        tiles=min(64, len(ys)),
        pixels=int(region.sum()),
    )


def measure(item):
    if isinstance(item, dict):
        folder = pilot / "real_texture_full"
        mask = decode_labels(Image.open(folder / item["mask_path"])) > 0
        images = [
            ("real", np.array(Image.open(folder / item["image_path"]).convert("L")))
        ]
        key = item["image_id"]
    else:
        mask, variants = render_scene(item)
        key = item[0] + 1
        images = [
            (
                "sharp" if condition == "complex" else "blurred",
                np.array(
                    Image.fromarray(np.uint8(image.clip(0, 255).round())).convert("L")
                ),
            )
            for condition, _, image in variants
        ]
    dist = cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 0)
    region = (dist > 4) & (dist <= 40)
    return [dict(id=key, condition=c, **features(gray, region)) for c, gray in images]


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with (pilot / "real_texture_full/manifest.csv").open() as f:
        tasks = list(csv.DictReader(f)) + list(scene_parameters(1000))
    with Pool(12) as pool, (here / "features.csv").open("x") as f:
        for i, rows in enumerate(pool.imap(measure, tasks, chunksize=4)):
            if not i:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
            w.writerows(rows)
            if i % 100 == 99:
                f.flush()
                print(i + 1, flush=True)
