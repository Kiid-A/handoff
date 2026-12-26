"""Count consecutive query IDs per KV position from captured training masks."""
import csv
import sys

import numpy as np

from ownership_probe import DEFAULT


def measure(path):
    with np.load(path) as z:
        keep = z["keep"]
        b, h, q, k = keep.shape
        hk = z["k"].shape[1]
        # Shared heads have the same mask. Count their common list only once.
        grouped = keep.reshape(b, hk, h // hk, q, k)
        rows = grouped[:, :, 0]
        np.testing.assert_array_equal(grouped, np.broadcast_to(rows[:, :, None], grouped.shape))
    # A run starts at each 0 -> 1 transition down a KV column, including q=0.
    starts = rows.copy()
    starts[:, :, 1:] &= ~rows[:, :, :-1]
    runs = starts.sum()
    return dict(case=path.stem, entries=rows.sum(), q_runs=runs,
                mean_run_length=round(rows.sum() / runs, 4),
                max_queries_per_kv=rows.sum(axis=2).max())


if __name__ == "__main__":
    files = sorted(DEFAULT.glob("*.npz"))
    if not files:
        raise SystemExit("No short training pairs. See ascend-sparse-attn-bench/docs/TRAINING_PAIRS.md.")
    results = [measure(f) for f in files]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
