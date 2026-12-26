"""Count both backward schedules from forward selections, without reverse lists."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from ownership_probe import DEFAULT, aligned


def census(indices, width, size):
    """Causal selection with a compulsory current unit; full aligned groups only."""
    bsz, hk, n, _ = indices.shape
    if size % width or n % size:
        raise ValueError("each task must cover complete selection units")
    q_cols, kv_rows = [], []
    for ids in indices.reshape(bsz * hk, n, -1):
        counts = [0] * (n // size)
        for start in range(0, n, size):
            units = set()
            for i in range(start, start + size):
                row = {int(x) for x in ids[i] if x >= 0}
                # Each position selects itself; no strictly future unit.
                if not row or max(row) != i // width:
                    raise ValueError("expected a causal selection including self")
                units.update(row)
                for dest in {u * width // size for u in row}:
                    counts[dest] += 1
            # The final row of each current unit exposes the entire unit.
            q_cols.append(width * len(units))
        kv_rows.extend(counts)
    return q_cols, kv_rows


def project(q_cols, kv_rows, size, g, d, dv):
    unique = len(q_cols) * size  # all positions active on both sides
    extra_kv = sum(q_cols) - unique
    extra_q = g * (sum(kv_rows) - unique)
    return dict(
        Q_slots=aligned(g * size) * sum(aligned(c) for c in q_cols),
        KV_slots=aligned(size) * sum(aligned(g * r) for r in kv_rows),
        Q_read=2 * (d + dv) * extra_kv,
        KV_read=2 * (d + dv) * extra_q,
        Q_grad=4 * (d + dv) * extra_kv,
        KV_grad=4 * d * extra_q,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument(
        "--replay", type=Path, default=Path(__file__).with_name("ownership_probe.csv")
    )
    args = parser.parse_args()
    with args.replay.open() as f:
        check = {
            (r["case"], int(r["positions"]), r["owner"]): r
            for r in csv.DictReader(f)
            if r["cut"] == "aligned"
        }
    manifest = json.loads((args.root / "manifest.json").read_text())
    writer = None
    for sample in manifest["samples"]:
        if sample["branch"] not in ("block", "token"):
            continue
        name = Path(sample["file"]).stem
        g0 = sample["q_shape"][1] // sample["k_shape"][1]
        d, dv = sample["k_shape"][-1], sample["v_shape"][-1]
        with np.load(args.root / sample["file"], allow_pickle=False) as z:
            ids = z["indices"]
        for size in (16, 32, 64):
            q_cols, kv_rows = census(ids, sample["index_width"], size)
            for g in sorted({1, 2, 4, 8, 16, g0}):
                result = project(q_cols, kv_rows, size, g, d, dv)
                if g == g0:
                    for owner in ("Q", "KV"):
                        ref = check[name, size, owner]
                        for key, field in (
                            ("slots", "padded_slots"),
                            ("read", "extra_read_bytes"),
                            ("grad", "extra_grad_bytes"),
                        ):
                            if result[f"{owner}_{key}"] != int(ref[field]):
                                raise ValueError((name, size, owner, key))
                row = dict(
                    case=name,
                    positions=size,
                    G=g,
                    source="replay" if g == g0 else "projection",
                    **result,
                )
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()
