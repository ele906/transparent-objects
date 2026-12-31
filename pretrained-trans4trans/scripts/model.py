import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def outline(mask):
    return mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(
        bool
    )


def boundary_fscore(pred, truth):
    predicted, actual = outline(pred), outline(truth)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    if not predicted.any():
        return 0.0
    precision = cv2.dilate(actual.astype(np.uint8), kernel)[predicted].mean()
    recall = cv2.dilate(predicted.astype(np.uint8), kernel)[actual].mean()
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def load_model(repo, checkpoint):
    sys.path.insert(0, str(repo))
    from segmentron.config import cfg

    cfg.update_from_file(str(repo / "configs/trans10kv2/pvt_tiny_FPT.yaml"))
    cfg.PHASE = "test"
    cfg.TEST.TEST_MODEL_PATH = ""
    cfg.TEST.SCALES = [1.0]
    cfg.TEST.FLIP = False
    from segmentron.models.model_zoo import get_segmentation_model

    model = get_segmentation_model().eval()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights.get("state_dict", weights))
    return model


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
