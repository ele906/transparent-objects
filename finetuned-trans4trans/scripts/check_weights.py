"""Compare every saved decoder tensor to its pretrained value on CPU."""
import csv
import torch
from paths import BENCH, RUN, PROJECT
import sys

weights_dir = PROJECT if "--saved" in sys.argv else RUN

RUN.mkdir(parents=True, exist_ok=True)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


raw = load(BENCH / "trans4trans_model_trans.pth")
weights = {k.removeprefix("module."): v for k, v in raw.get("state_dict", raw).items()}
print("encoder", sum(t.numel() for k, t in weights.items() if k.startswith("encoder.")))
base = {
    k.removeprefix("fpt_head."): v
    for k, v in weights.items()
    if k.startswith("fpt_head.")
}
print("decoder", len(base), sum(t.numel() for t in base.values()))
with (RUN / "weight_changes.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "run",
            "block",
            "parameters",
            "tensors",
            "changed_tensors",
            "changed_values",
            "relative_l2_pct",
        ]
    )
    for run in ["real", "sphere", "diverse", "mixed"]:
        tuned = load(weights_dir / "cache" / (run + ".pt"))
        assert tuned.keys() == base.keys()
        for block in ["head1", "head2", "head3", "head4", "pred", "total"]:
            keys = [k for k in base if block == "total" or k.startswith(block + ".")]
            before = torch.cat([base[k].flatten().double() for k in keys])
            after = torch.cat([tuned[k].flatten().double() for k in keys])
            assert torch.isfinite(after).all()
            changes = sum(not torch.equal(base[k], tuned[k]) for k in keys)
            row = [
                run,
                block,
                len(before),
                len(keys),
                changes,
                int((before != after).sum()),
                round(float(100 * (after - before).norm() / before.norm()), 5),
            ]
            print(*row)
            w.writerow(row)
