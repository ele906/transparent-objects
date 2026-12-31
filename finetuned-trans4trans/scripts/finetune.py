"""Train four decoders with the same encoder, then compare their masks."""
import copy
import csv
import os
import sys
import time

# Include library startup in the total job time.
job_start = time.perf_counter()

import numpy as np
import torch
from torch.nn import functional as F

from audit import cats
from evaluate_curve import evaluate_curve
from evaluate_sweep import evaluate as score_sweep
from model import load_model
from paths import BENCH, PROJECT, SAVED, start_run

torch.manual_seed(429)
rng = np.random.default_rng(429)
start_run()
model = (
    load_model(BENCH / ".runtime/trans4trans", BENCH / "trans4trans_model_trans.pth")
    .eval()
    .cuda()
)

# Freeze everything first. Only the four copies below get gradients.
model.requires_grad_(False)
names = ["real", "sphere", "diverse", "mixed"]
heads = {"pretrained": model.fpt_head}
for name in names:
    heads[name] = copy.deepcopy(model.fpt_head).requires_grad_(True)
mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def encode(batch):
    # get RGB channels only (drop alpha if present) and reshape to NCHW
    x = batch[:, :, :, :3]
    x = x.permute(0, 3, 1, 2).contiguous()

    # normalize to [0,1]
    x = x.float() / 255.0

    # run through the encoder (no grads, use bf16 for speed)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        feats = model.encoder((x - mean) / std)

    return feats


def foreground_logit(head, features):
    # the pretrained checkpoint has 12 classes but we only care about
    # class 0 = background vs class 1+ = "glass" (all non-bg classes)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # convert features to bf16 before passing to head
        feats_bf16 = []
        for f in features:
            feats_bf16.append(f.bfloat16())
        low = head(*feats_bf16)

    # upsample logits back to 512x512 (encoder outputs are lower res)
    logits = F.interpolate(
        low.float(), size=(512, 512), mode="bilinear", align_corners=True
    )

    # foreground score = logsumexp over all non-bg classes minus bg logit
    bg_logit = logits[:, 0]
    fg_logits = logits[:, 1:]
    fg_score = fg_logits.logsumexp(1) - bg_logit

    return fg_score

def batch(rows):
    images = []
    for source, index, start in rows:
        image = arrays[source][index]
        if source in cats:
            # Each render stores sharp RGB, blurred RGB, then one shared mask.
            rgb = image[:, :, start : start + 3]
            mask = image[:, :, 6]
            image = np.dstack([rgb, mask])
        images.append(image)
    return torch.from_numpy(np.stack(images)).cuda(non_blocking=True)


def mask_loss(logits, mask, per_image=False):
    prob = logits.sigmoid()
    overlap = (prob * mask).sum((1, 2))
    total = prob.sum((1, 2)) + mask.sum((1, 2))
    dice = (2 * overlap + 1) / (total + 1)
    if per_image:
        bce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
        return bce.mean((1, 2)) + 1 - dice
    return F.binary_cross_entropy_with_logits(logits, mask) + 1 - dice.mean()


def shuffle_images(images):
    order = []
    while len(order) < 5000:
        order.extend(rng.permutation(len(images)))
    return [images[i] for i in order[:5000]]

def tune():
    # one optimizer per head
    optimizers = {}
    for name in names:
        optimizers[name] = torch.optim.AdamW(
            heads[name].parameters(), lr=float(os.environ.get("T4T_LR", "1e-4")), weight_decay=0.01
        )

    for name in names:
        heads[name].train()

    # filter out the excluded train images
    excluded = set()
    for r in read("excluded_train.csv"):
        excluded.add(int(r["index"]))

    real = []
    for r in training:
        if r[0] == "train" and r[1] not in excluded:
            real.append(r)

    synth = []
    for r in training:
        if r[0] in cats:
            synth.append(r)

    spheres = []
    for r in synth:
        if r[0] == "sphere":
            spheres.append(r)

    real_order = shuffle_images(real)
    sphere_order = shuffle_images(spheres)
    diverse_order = shuffle_images(synth)

    # which indices of the batch each head trains on
    # 0-8 real, 8-16 sphere, 16-24 diverse, and a mixed one
    batches = {
        "real": slice(0, 8),
        "sphere": slice(8, 16),
        "diverse": slice(16, 24),
        "mixed": [0, 1, 2, 3, 16, 17, 18, 19],
    }

    print("unique training counts", len(real), len(spheres), len(synth))

    f = open("loss.csv", "w")
    writer = csv.writer(f)
    writer.writerow(["step", *names])

    torch.cuda.synchronize()
    training_seconds = 0.0
    started = time.perf_counter()
    for step in range(625):
        start = step * 8
        end = start + 8

        # 8 real + 8 sphere + 8 diverse = batch of 24
        data = batch(
            real_order[start:end]
            + sphere_order[start:end]
            + diverse_order[start:end]
        )

        features = encode(data)

        losses = []
        for name, indices in batches.items():
            target = data[indices, :, :, 3].float()

            optimizers[name].zero_grad(set_to_none=True)

            logits = foreground_logit(
                heads[name], [layer[indices] for layer in features]
            )
            loss = mask_loss(logits, target)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                heads[name].parameters(), 1.0, error_if_nonfinite=True
            )
            optimizers[name].step()

            losses.append(loss.detach())

        writer.writerow([step + 1, *torch.stack(losses).tolist()])

        if (step + 1) % 25 == 0:
            f.flush()
            torch.cuda.synchronize()
            training_seconds += time.perf_counter() - started
            print("step", step + 1, "training seconds", training_seconds)
            if "--curve" in sys.argv:
                torch.save({n: heads[n].state_dict() for n in names},
                           f"cache/step_{step+1}.pt")
            started = time.perf_counter()

    f.close()
    with open("timing.csv", "w") as timing:
        timing.write("training_seconds,total_seconds_through_checkpoints\n")
        timing.write(f"{training_seconds},{time.perf_counter()-job_start}\n")

    # save each trained head
    for name in names:
        torch.save(heads[name].state_dict(), "cache/" + name + ".pt")

@torch.inference_mode()
def evaluate(split, rows):
    for head in heads.values():
        head.eval()
    with open(split + "_iou.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["source", "index", "condition", *heads])
        for start in range(0, len(rows), 12):
            part = rows[start : start + 12]
            data = batch(part)
            features = encode(data)
            truth = data[:, :, :, 3].bool()
            scores = []
            for head in heads.values():
                pred = foreground_logit(head, features) >= 0
                intersection = (pred & truth).sum((1, 2))
                union = (pred | truth).sum((1, 2))
                scores.append(intersection / union.clamp_min(1))
            for (source, index, channel), row in zip(
                part, torch.stack(scores, dim=1).tolist()
            ):
                condition = "real"
                if source in cats:
                    condition = "sharp" if channel == 0 else "blurred"
                w.writerow([source, index, condition, *row])
            if start % 600 == 0:
                print(split, start, len(rows))
                f.flush()


def rows(split):
    # Only these official indices and same-split synthetic scenes may enter a batch.
    real = [(split, i, 0) for i in range(len(arrays[split]))]
    synthetic = [
        (r["category"], int(r["scene"]), 0 if r["condition"] == "sharp" else 3)
        for r in manifest
        if r["split"] == split
    ]
    assert len(real) == len(synthetic)
    return real + synthetic

# ------------------------------------------------------------------------------------------------------
#                                         Main loop
# ------------------------------------------------------------------------------------------------------
def main():
    global manifest, arrays, training
    if "--test-loss" in sys.argv:
        manifest = read(SAVED / "synthetic_manifest.csv")
        arrays = {
            key: np.load(PROJECT / "cache" / (key + ".npy"), mmap_mode="r")
            for key in ["test", *cats]
        }
        for name in names:
            state = torch.load(PROJECT / "cache" / (name + ".pt"),
                               map_location="cpu", weights_only=True)
            heads[name].load_state_dict(state)
            heads[name].eval()

        jobs = rows("test")
        with torch.inference_mode(), open("test_loss.csv", "w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["source", "index", "condition", *heads])
            for start in range(0, len(jobs), 12):
                part = jobs[start:start + 12]
                data = batch(part)
                features = encode(data)
                target = data[:, :, :, 3].float()
                losses = []
                for head in heads.values():
                    logits = foreground_logit(head, features)
                    losses.append(mask_loss(logits, target, per_image=True))
                for (source, index, channel), values in zip(
                    part, torch.stack(losses, dim=1).tolist()
                ):
                    condition = "real" if source == "test" else ("blurred" if channel else "sharp")
                    writer.writerow([source, index, condition, *values])
                if start % 600 == 0:
                    print("test loss", start, len(jobs))
        print("Evaluated", len(jobs))
        sys.exit(0)

    manifest = read("synthetic_manifest.csv")
    arrays = {
        key: np.load("cache/" + key + ".npy", mmap_mode="r")
        for key in ["train", "validation", "test", *cats]
    }
    if "--score-sweep" in sys.argv:
        split = sys.argv[sys.argv.index("--score-sweep") + 1]
        score_sweep(split, rows(split), names, model.fpt_head, batch, encode, foreground_logit, mask_loss)
        sys.exit(0)

    if "--evaluate-curve" in sys.argv:
        evaluate_curve(rows("test"), names, model.fpt_head, batch, encode, foreground_logit, mask_loss)
        sys.exit(0)

    training = rows("train")

    # load each training array into memory up front.
    def load_train(key):
        a = arrays[key]
        n = 1 + max(index for source, index, _ in training if source == key)
        arrays[key] = np.array(a[:n])
        print("loaded", key)

    # load train + first 8 cat arrays one by one
    for key in ["train", *cats[:8]]:
        load_train(key)

    tune()
    if "--curve" in sys.argv:
        sys.exit(0)

    # go back to mmap for the cat arrays after tuning
    for key in cats[:8]:
        arrays[key] = np.load("cache/" + key + ".npy", mmap_mode="r")

    for split in ["validation", "test"]:
        jobs = rows(split)

        # Load this split once and reuse it for all five models.
        def load_split(key):
            idx = [i for source, i, _ in jobs if source == key]
            if idx:
                lo, hi = min(idx), max(idx) + 1
                block = arrays[key][lo:hi].copy()
                arrays[key] = {j: block[j - lo] for j in range(lo, hi)}

        # load the split array plus all the cat arrays, one at a time
        for key in [split, *cats]:
            load_split(key)

        evaluate(split, jobs)

        # reset cat arrays back to mmap for the next split
        for key in cats:
            arrays[key] = np.load("cache/" + key + ".npy", mmap_mode="r")

if __name__ == "__main__":
    main()
