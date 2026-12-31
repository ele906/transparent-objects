"""Compare explicit Gaussian kernels on the same sampled whole images."""
import csv
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from PIL import ImageFilter
from evaluate_blur import HERE, pilot, samples, load_model

# Vary support at sigma=2, then vary sigma with approximately 3 sigma support.
SETTINGS = [(k, 2.0) for k in (3, 5, 7, 9, 13, 19, 25)] + [
    (3, 0.5),
    (7, 1.0),
    (9, 1.5),
    (19, 3.0),
    (25, 4.0),
    (31, 5.0),
]

sigma_only = "--sigma-only" in sys.argv
if sigma_only:
    SETTINGS = [(31, s) for s in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)]
output = "sigma_scores.csv" if sigma_only else "kernel_scores.csv"


def prepare(item):
    group, key, img, mask = item
    rgb = np.asarray(img)
    variants = [rgb, np.asarray(img.filter(ImageFilter.GaussianBlur(2)))]
    variants.extend(
        cv2.GaussianBlur(
            rgb, (k, k), sigmaX=s, sigmaY=s, borderType=cv2.BORDER_REFLECT_101
        )
        for k, s in SETTINGS
    )
    return group, key, torch.from_numpy(np.stack(variants)), mask


@torch.inference_mode()
def main():

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    bench = pilot / "benchmark"
    model = load_model(
        bench / ".runtime/trans4trans", bench / "trans4trans_model_trans.pth"
    ).cuda()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
    configs = [("original", 0, 0), ("pillow", None, 2)] + [
        ("opencv", k, s) for k, s in SETTINGS
    ]
    with ThreadPoolExecutor(2) as pool, (HERE / output).open("x") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "id", "method", "kernel", "sigma", "iou"])
        source = iter(samples())
        pending = deque(pool.submit(prepare, next(source)) for _ in range(3))
        n = 0
        while pending:
            group, key, inputs, mask = pending.popleft().result()
            x = inputs.cuda().permute(0, 3, 1, 2).contiguous().float() / 255
            pred = 1 - model.evaluate((x - mean) / std).softmax(1)[:, 0] >= 0.5
            item = next(source, None)
            if item is not None:
                pending.append(pool.submit(prepare, item))
            for cfg, p in zip(configs, pred.cpu().numpy()):
                w.writerow([group, key, *cfg, (p & mask).sum() / (p | mask).sum()])
            n += 1
            if n % 25 == 0:
                f.flush()
                print(n, flush=True)


if __name__ == "__main__":
    main()
