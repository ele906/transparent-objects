"""Decode indexed or colorized Trans10K-v2 segmentation masks."""
import numpy as np

PALETTE = (
    (0, 0, 0),
    (120, 120, 70),
    (235, 255, 7),
    (6, 230, 230),
    (204, 255, 4),
    (120, 120, 120),
    (140, 140, 140),
    (255, 51, 7),
    (224, 5, 255),
    (204, 5, 255),
    (150, 5, 61),
    (4, 250, 7),
)


def decode_labels(mask):
    if mask.mode in {"P", "L", "I"}:
        return np.asarray(mask, dtype=np.uint8)
    rgb = np.asarray(mask.convert("RGB"))
    labels = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    for index, color in enumerate(PALETTE):
        labels[np.all(rgb == color, axis=-1)] = index
    return labels
