"""Extend cann_pair.py fixtures with a matched block occupancy and an order-only control."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from cann_pair import WIDTH, check, encode, reference
from matched_selection import patterns


def history_runs(idx1, count1):
    # Only the 1024 later queries' references to the first eight KV blocks.
    runs = 0
    for col in range(8):
        rows = idx1[0, 0, col, :count1[0, 0, col]]
        rows = rows[rows >= 8 * WIDTH]
        assert len(rows) == WIDTH
        runs += 1 + np.count_nonzero(np.diff(rows) != 1)
    return runs


def controls(root):
    torch.set_num_threads(1)
    masks = {name: mask for name, _, mask in patterns(WIDTH)}
    with np.load(root / "shared.npz") as src:
        base = dict(src)
    tensors = {key: base[key] for key in ("q", "k", "v", "do")}
    # In each 128-row group, keep 16 selections per historical block but
    # make each set of 16 contiguous instead of alternating every row.
    pos = np.arange(16 * WIDTH)
    units = pos // WIDTH
    history = np.where(units < 8, -1, (pos // 16) % 8)
    ids = np.stack([units, history], axis=-1).astype(np.int32)[None, None]
    masks["striped16"] = np.tril(units[:, None] == units) | (history[:, None] == units)
    masks["shared_stride8"] = masks["shared"]
    reordered = base["idx1"].copy()
    for j in range(8):
        rows = reordered[0, 0, j, WIDTH:2 * WIDTH]
        rows[:] = rows.reshape(-1, 8).T.flatten()

    report = []
    occupancy = {}
    for name, keep in masks.items():
        if name == "striped16":
            data = {**tensors, **encode(ids), **reference(keep, **tensors)}
        elif name == "shared_stride8":
            data = {**base, "idx1": reordered}
        else:
            with np.load(root / f"{name}.npz") as src:
                data = dict(src)
        for key in (*tensors, "count0", "count1", "scale"):
            np.testing.assert_array_equal(data[key], base[key])
        for axis in (0, 1):
            np.testing.assert_array_equal(keep.sum(axis), masks["shared"].sum(axis))
        check(keep, **{k: data[k] for k in ("idx0", "count0", "idx1", "count1")})
        occupancy[name] = keep.reshape(16, WIDTH, 16, WIDTH).sum((1, 3))
        if name in ("striped16", "shared_stride8"):
            np.savez_compressed(root / f"{name}.npz", **data)
        report.append(dict(case=name, scores_all_heads=keep.sum() * tensors["q"].shape[1],
                           active_128x128=np.count_nonzero(occupancy[name]),
                           idx0_full_entries=data["count0"].sum(), idx1_entries=data["count1"].sum(),
                           history_q_runs=history_runs(data["idx1"], data["count1"])))
    np.testing.assert_array_equal(occupancy["interleaved"], occupancy["striped16"])
    with (root / "controls.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, type=Path, help="output directory of cann_pair.py")
    controls(parser.parse_args().fixtures)
