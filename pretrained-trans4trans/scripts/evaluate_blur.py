"""Compare unmodified RGB inputs with whole-image Gaussian blur."""
import csv
import random
import numpy as np
from PIL import Image, ImageFilter
import torch
from torchvision import transforms

from paths import folder, PILOT
from raytracer.sphere import render_scene, scene_parameters

from model import load_model
from trans10k_labels import decode_labels

HERE = folder("whole_image_blur")
pilot = PILOT


def samples():
    rng = random.Random(429)
    # Replay both original draws before extending each sample without replacement.
    synthetic, real = [rng.sample(range(1000), 100) for _ in range(2)]
    for ids in (synthetic, real):
        remaining = sorted(set(range(1000)).difference(ids))
        ids.extend(rng.sample(remaining, 400))
    scenes = list(scene_parameters(1000))
    for i in sorted(synthetic):
        mask, variants = render_scene(scenes[i])
        sharp = next(arr for condition, _, arr in variants if condition == "complex")
        yield "synthetic", str(i + 1), Image.fromarray(
            np.uint8(sharp.clip(0, 255).round())
        ), mask
    folder = pilot / "real_texture_full"
    with (folder / "manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1000
    for i in sorted(real):
        row = rows[i]
        image = Image.open(folder / row["image_path"]).convert("RGB")
        labels = decode_labels(Image.open(folder / row["mask_path"]))
        assert (labels < 12).all()
        yield "real", row["image_id"], image, labels > 0


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    bench = pilot / "benchmark"
    model = load_model(
        bench / ".runtime/trans4trans", bench / "trans4trans_model_trans.pth"
    ).cuda()
    prep = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    with (HERE / "scores_500.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["dataset", "id", "original_iou", "blurred_iou", "change_points"]
        )
        for n, (dataset, key, img, mask) in enumerate(samples(), 1):
            batch = torch.stack(
                [prep(img), prep(img.filter(ImageFilter.GaussianBlur(2)))]
            ).cuda()
            preds = (1 - model.evaluate(batch).softmax(1)[:, 0] >= 0.5).cpu().numpy()
            a, b = [(p & mask).sum() / (p | mask).sum() for p in preds]
            writer.writerow([dataset, key, a, b, 100 * (b - a)])
            if n % 20 == 0:
                f.flush()
                print(n, flush=True)


if __name__ == "__main__":
    main()
