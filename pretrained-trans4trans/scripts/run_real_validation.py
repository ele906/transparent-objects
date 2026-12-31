"""Run the pretrained model on the original validation photos."""
from paths import PILOT
import csv

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from model import write_csv
from model import boundary_fscore, load_model
from trans10k_labels import decode_labels


def main():
    torch.set_num_threads(2)
    data = PILOT / "real_texture_full"
    bench = PILOT / "benchmark"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(
        bench / ".runtime/trans4trans", bench / "trans4trans_model_trans.pth"
    )
    model = model.to(device)
    preprocess = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    with (data / "manifest.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    results = []
    for row in rows:
        image = Image.open(data / row["image_path"]).convert("RGB")
        mask = Image.open(data / row["mask_path"])
        labels = decode_labels(mask)
        if np.any(labels >= 12):
            raise ValueError(f"Unrecognized mask labels in {row['mask_path']}")
        valid = labels < 12
        truth = (labels > 0) & valid
        edge_density = (cv2.Canny(np.asarray(image.convert("L")), 25, 60) > 0).mean()
        with torch.inference_mode():
            inputs = preprocess(image).unsqueeze(0).to(device)
            logits = model.evaluate(inputs)
            foreground = 1 - logits.softmax(dim=1)[0, 0]
            pred = foreground.cpu().numpy() >= 0.5

        overlap = (pred & truth).sum()
        union = (pred | truth).sum()
        results.append(
            {
                **row,
                "edge_density": edge_density,
                "foreground_fraction": truth.mean(),
                "baseline_iou": overlap / union if union else float("nan"),
                "baseline_boundary": boundary_fscore(pred, truth),
            }
        )
    write_csv(data / "metrics.csv", results)


if __name__ == "__main__":
    main()
