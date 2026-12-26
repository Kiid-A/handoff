"""Two matched FP16 inputs for CANN GenericBlockSparseAttentionGrad (950).

Both layouts: BNSD, blockShape=[1,128], maskType=1, isConsistentTopk=false.
layoutSparsePattern=0: residualBlockMode=1; no metadata.
layoutSparsePattern=1: residualBlockMode=0; build metadata on device.
Index contracts: ops-transformer 8768a14a3, attention/
generic_block_sparse_attention_grad/docs/aclnnGenericBlockSparseAttentionGrad.md
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from matched_selection import patterns

WIDTH, G, D = 128, 4, 128


def encode(ids):
    """ids includes the current unit even when it is only partially visible."""
    n = ids.shape[2]
    idx0 = np.zeros_like(ids)
    count0 = np.zeros((1, 1, n), np.int32)
    idx1 = np.zeros((1, 1, n // WIDTH, n), np.int32)
    count1 = np.zeros(idx1.shape[:3], np.int32)
    for i, row in enumerate(ids[0, 0]):
        for unit in sorted(row[row >= 0]):
            if unit < (i + 1) // WIDTH:
                idx0[0, 0, i, count0[0, 0, i]] = unit
                count0[0, 0, i] += 1
            idx1[0, 0, unit, count1[0, 0, unit]] = i
            count1[0, 0, unit] += 1
    return dict(idx0=idx0, count0=count0, idx1=idx1, count1=count1)


def check(visible, idx0, count0, idx1, count1):
    # Reconstruct the two distinct tail contracts before applying any scores.
    q_mask, kv_mask = np.zeros_like(visible), np.zeros_like(visible)
    for i, n in enumerate(count0[0, 0]):
        full = (i + 1) // WIDTH
        for unit in idx0[0, 0, i, :n]:
            assert 0 <= unit < full
            q_mask[i, unit * WIDTH : (unit + 1) * WIDTH] = True
        q_mask[i, full * WIDTH : i + 1] = True
    for unit, n in enumerate(count1[0, 0]):
        rows = idx1[0, 0, unit, :n]
        assert len(np.unique(rows)) == n
        kv_mask[rows, unit * WIDTH : (unit + 1) * WIDTH] = True
    np.testing.assert_array_equal(q_mask, visible)
    np.testing.assert_array_equal(np.tril(kv_mask), visible)


def reference(visible, q, k, v, do):
    # The forward result is rounded only for the operator input, not for autograd.
    a, b, c = (torch.from_numpy(x).float().requires_grad_() for x in (q, k, v))
    scale = np.float32(D**-0.5)
    scores = (a @ b.transpose(-2, -1)) * float(scale)
    scores.masked_fill_(~torch.from_numpy(visible), -torch.inf)
    lse = scores.logsumexp(-1, keepdim=True)
    out = scores.softmax(-1) @ c
    dq, dk, dv = torch.autograd.grad(out, (a, b, c), torch.from_numpy(do).float())
    assert all(t.isfinite().all() for t in (out, lse, dq, dk, dv))
    return dict(
        scale=scale,
        o=out.detach().half().numpy(),
        lse=lse.detach().numpy(),
        dq_ref=dq.numpy(),
        dk_ref=dk.numpy(),
        dv_ref=dv.numpy(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    rng = np.random.default_rng(17)
    inputs = {
        name: rng.standard_normal((1, heads, 16 * WIDTH, D)).astype(np.float16)
        for name, heads in (("q", G), ("k", 1), ("v", 1), ("do", G))
    }
    for name, ids, visible in patterns(WIDTH):
        indices = encode(ids)
        check(visible, **indices)
        result = reference(visible, **inputs)
        np.savez_compressed(args.out / f"{name}.npz", **inputs, **indices, **result)


if __name__ == "__main__":
    main()
