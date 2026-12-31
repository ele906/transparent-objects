"""Resize the validation photos and masks to 512 x 512."""
import csv
import io
from paths import PILOT
from PIL import Image
import pyarrow.parquet as pq


def main():
    parquet = PILOT / "benchmark/trans10k_v2/validation.parquet"
    output = PILOT / "real_texture_full"
    table = pq.read_table(parquet, columns=["image", "mask"])
    for folder in ("images", "masks"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(len(table)):
        image_id = f"validation_{index:04d}"
        image_path = f"images/{image_id}.png"
        mask_path = f"masks/{image_id}.png"
        image = Image.open(io.BytesIO(table["image"][index].as_py()["bytes"]))
        image.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR).save(
            output / image_path
        )
        mask = Image.open(io.BytesIO(table["mask"][index].as_py()["bytes"]))
        # Keep palette indices, which encode semantic class labels.
        mask.resize((512, 512), Image.Resampling.NEAREST).save(output / mask_path)
        rows.append(
            {"image_id": image_id, "image_path": image_path, "mask_path": mask_path}
        )
    with (output / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
