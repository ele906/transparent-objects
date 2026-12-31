"""Stream 1,000 matched scenes through the pretrained pilot checkpoint."""
import csv
from multiprocessing import get_context

import cv2
import numpy as np
import torch
from PIL import Image

from paths import folder, PILOT
from raytracer.sphere import render_scene, scene_parameters

from model import load_model
from utils import canny_edge_detection, sobel_gradient_magnitude


HERE = folder("synthetic_1000")


def pixels(x):
    return np.uint8(np.clip(x, 0, 255).round())


def prepare(params):
    i, (x, y, radius), _ = params
    pattern = "checker" if i < 4 else ("stripe", "checker", "spot")[i % 3]
    mask, scenes = render_scene(params)
    ys, xs = np.where(mask)
    roi = np.s_[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    dist = cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 0)
    exterior = (dist > 4) & (dist <= 40)
    rows, images = [], []
    for condition, backdrop, image in scenes:
        image = pixels(image)
        images.append(image)
        row = dict(
            pair=i + 1,
            pattern=pattern,
            x=x,
            y=y,
            radius=radius,
            condition="sharp" if condition == "complex" else "blurred",
        )
        for label, arr, region in [
            ("backdrop", pixels(backdrop), roi),
            ("exterior", image, exterior),
        ]:
            gray = np.asarray(Image.fromarray(arr).convert("L"))
            row[label + "_canny"] = canny_edge_detection(gray)[region].mean()
            row[label + "_sobel"] = sobel_gradient_magnitude(gray)[region].mean()
        rows.append(row)
    return rows, np.stack(images), mask


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    bench = PILOT / "benchmark"
    model = load_model(
        bench / ".runtime/trans4trans", bench / "trans4trans_model_trans.pth"
    ).cuda()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
    params = list(scene_parameters(1000))
    with get_context("spawn").Pool(
        6, initializer=cv2.setNumThreads, initargs=(1,)
    ) as pool, torch.inference_mode(), (HERE / "scores.csv").open("x") as f:
        for start in range(0, len(params), 8):
            batch = pool.map(prepare, params[start : start + 8])
            inputs = (
                torch.from_numpy(np.concatenate([b[1] for b in batch]))
                .cuda()
                .permute(0, 3, 1, 2)
                .contiguous()
                .float()
                / 255
            )
            logits = model.evaluate((inputs - mean) / std)
            preds = (1 - logits.softmax(1)[:, 0] >= 0.5).cpu().numpy()
            for j, (rows, _, truth) in enumerate(batch):
                for k, row in enumerate(rows):
                    pred = preds[2 * j + k]
                    row["iou"] = (truth & pred).sum() / (truth | pred).sum()
                    if start == j == k == 0:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
            f.flush()
            if start % 80 == 0:
                print(start + len(batch), flush=True)


if __name__ == "__main__":
    main()
