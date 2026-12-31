"""Save each image and its binary mask together in a NumPy array."""
import csv
import hashlib
import io
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from trans10k_labels import decode_labels
from paths import BENCH, start_run

folder = BENCH / "trans10k_v2"
if not (folder / "test.parquet").exists():
    raise FileNotFoundError(folder / "test.parquet")
start_run()


def decode(row):
    image_bytes = row["image"]["bytes"]
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    mask = Image.open(io.BytesIO(row["mask"]["bytes"]))
    assert mask.size == image.size
    mask = decode_labels(mask.resize((512, 512), Image.Resampling.NEAREST))
    if (mask >= 12).any():
        raise ValueError(row["mask"]["path"])
    rgb = np.array(image.resize((512, 512), Image.Resampling.BILINEAR))
    return row["image"]["path"], hashlib.sha256(image_bytes).hexdigest(), rgb, mask > 0


seen = {}

with open("real_manifest.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["split", "index", "filename", "sha256", "foreground_pixels"])
    for split, size in [("train", 5000), ("validation", 1000), ("test", 4428)]:
        out = np.lib.format.open_memmap(
            "cache/" + split + ".npy",
            mode="w+",
            dtype="uint8",
            shape=(size, 512, 512, 4),
        )
        i = 0
        for path in sorted(folder.glob(split + "*.parquet")):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
                for row in batch.to_pylist():
                    filename, image_hash, rgb, mask = decode(row)
                    if image_hash in seen:
                        print("duplicate", split, filename, seen[image_hash])
                    seen[image_hash] = (split, filename)
                    out[i, :, :, :3] = rgb
                    out[i, :, :, 3] = mask
                    writer.writerow([split, i, filename, image_hash, mask.sum()])
                    i += 1
                f.flush()
        assert i == size
        out.flush()
        del out
        print(split, i)
