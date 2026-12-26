"""Requires the small training captures in the extras package, not an NPU."""
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1] / "ascend-sparse-attn-bench/.cache/training"
for step in ("00", "07"):
    with np.load(root / f"token_token_{step}.npz", allow_pickle=False) as z:
        b, h, n, k = z["keep"].shape
        hkv = z["k"].shape[1]
        g = h // hkv
        mask = z["keep"][:, ::g]
        np.testing.assert_array_equal(np.repeat(mask, g, axis=1), z["keep"])
        for size in (1, 2, 4, 8, 16):
            rows = mask.reshape(b, hkv, n//size, size, k).any(axis=3).sum()
            print(f"step={step} group={size} kv_rows={rows} area={rows*size*g}")
