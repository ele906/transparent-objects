import numpy as np
import pandas as pd
from PIL import Image

from paths import folder
from raytracer.sphere import render_scene, scene_parameters
from utils import (
    canny_edge_density,
    mean_sobel_gradient,
    laplacian_variance,
    mean_local_entropy,
    fft_high_frequency_energy,
)


def measure(item):
    mask, variants = render_scene(item)
    y, x = np.where(mask)

    # Measure the background inside the sphere's bounding box.
    box = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]
    region = np.zeros_like(mask)
    region[box] = True

    rows = []
    for condition, background, _ in variants:
        image = background.clip(0, 255).round().astype(np.uint8)
        gray = np.array(Image.fromarray(image).convert("L"))
        rows.append({
            "id": item[0] + 1,
            "condition": "sharp" if condition == "complex" else "blurred",
            "canny": canny_edge_density(gray, region),
            "sobel": mean_sobel_gradient(gray, region),
            "laplacian": laplacian_variance(gray, region),
            "entropy": mean_local_entropy(gray, region),
            "fft": fft_high_frequency_energy(gray[box]),
        })
    return rows


if __name__ == "__main__":
    results = []
    for scene in scene_parameters(1000):
        results.extend(measure(scene))

    df = pd.DataFrame(results)
    df.to_csv(folder("texture_analysis") / "backdrop.csv", index=False)
