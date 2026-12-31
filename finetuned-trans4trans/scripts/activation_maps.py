import random

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import GlassDataset
from model import load_model
from paths import BENCH, PROJECT


@torch.inference_mode()
def sample(model, domain, rng):
    data = GlassDataset(domain, "test", saved=True)
    mean = torch.tensor([.485, .456, .406])[:, None, None]
    std = torch.tensor([.229, .224, .225])[:, None, None]
    images, maps = [], []

    # Skip the classifier to get the decoder features directly.
    head = model.fpt_head
    classifier = head.pred
    head.pred = torch.nn.Identity()
    try:
        for i in rng.sample(range(len(data)), 5):
            rgb, _ = data[i]
            x = torch.from_numpy(rgb).permute(2, 0, 1) / 255
            features = model.encoder(((x - mean) / std)[None])
            images.append(rgb)
            maps.append(head(*features)[0].norm(dim=0).numpy())
    finally:
        head.pred = classifier
    return images, maps


def plot(real, pretrained, synthetic, diverse):
    low, high = np.percentile([pretrained, diverse], [1, 99])
    fig, axes = plt.subplots(4, 5, figsize=(11, 8.3), layout="constrained")
    fig.suptitle("Activation Maps", fontsize=18)
    rows = [
        ("Real Images", real),
        ("Pretrained Model", pretrained),
        ("Synthetic Images", synthetic),
        ("Fine Tuned on\nDiverse Synthetic\nData", diverse),
    ]
    for row, (label, images) in zip(axes, rows):
        row[0].text(-.08, .5, label, transform=row[0].transAxes, ha="right", va="center")
        for ax, image in zip(row, images):
            ax.set_axis_off()
            if image.ndim == 3:
                ax.imshow(image)
            else:
                heat = ax.imshow(image, cmap="inferno", vmin=low, vmax=high)

    fig.colorbar(heat, ax=axes, shrink=.65, label="Decoder activation (L2 norm)", extend="both")
    fig.savefig(PROJECT / "figures/activation_maps.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    rng = random.Random(42)
    model = load_model(BENCH / ".runtime/trans4trans", BENCH / "trans4trans_model_trans.pth")
    real, pretrained = sample(model, "real", rng)

    weights = torch.load(PROJECT / "cache/diverse.pt", map_location="cpu", weights_only=True)
    model.fpt_head.load_state_dict(weights)
    synthetic, diverse = sample(model, "synthetic", rng)
    plot(real, pretrained, synthetic, diverse)
