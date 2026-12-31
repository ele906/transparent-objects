"""Write the training exclusions and synthetic image manifest."""

import csv
from collections import Counter
from pathlib import Path

from paths import start_run

cats = "sphere cube panel cylinder bottle glass bowl vase mug wineglass".split()
sizes = {"train": 5000, "validation": 1000, "test": 4428}
fields = (
    "category_id scene category seed split pattern blur_radius pixels "
    "cx cy scale aspect roll tilt yaw thickness ior light gloss"
).split()


def audit():
    start_run()
    with open("real_manifest.csv", newline="") as f:
        real = list(csv.DictReader(f))

    # Compare file hashes because the same photo can have different filenames.
    eval_hashes = {row["sha256"] for row in real if row["split"] != "train"}
    train_hashes = set()
    with open("excluded_train.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "filename", "reason"])

        for row in real:
            if row["split"] != "train":
                continue
            photo_hash = row["sha256"]
            if photo_hash in eval_hashes:
                writer.writerow([row["index"], row["filename"], "evaluation overlap"])
            elif photo_hash in train_hashes:
                writer.writerow([row["index"], row["filename"], "duplicate train"])
            train_hashes.add(photo_hash)

    real_counts = Counter(row["split"] for row in real)
    empty = sum(int(row["foreground_pixels"]) == 0 for row in real)
    print("real", real_counts, "empty", empty)

    test_hashes = {row["sha256"] for row in real if row["split"] == "test"}
    val_hashes = {row["sha256"] for row in real if row["split"] == "validation"}
    print(
        "test overlap with train/validation",
        len(test_hashes & train_hashes),
        len(test_hashes & val_hashes),
    )

    cache = Path("cache")
    image_counts = Counter()
    with open("synthetic_manifest.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "condition", *fields])

        for category in cats:
            scene_counts = Counter()
            with (cache / f"{category}.csv").open(newline="") as src:
                rows = csv.DictReader(src, fieldnames=fields)
                for scene, row in enumerate(rows):
                    split = row["split"]
                    scene_counts[split] += 1
                    for condition in ("sharp", "blurred"):
                        image_id = f"{category}_{scene:03d}_{condition}"
                        writer.writerow([image_id, condition, *row.values()])
                        image_counts[split] += 1
            print(category, scene_counts)

    print("synthetic", image_counts)


if __name__ == "__main__":
    audit()
