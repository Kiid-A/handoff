"""Counterexample: same block schedule, different answers and packing costs.

From the workspace root:
PYTHONPATH=ascend-sparse-attn/python python3 experiments/operator-design/same_blocks.py
"""
from collections import Counter
from itertools import combinations, product

import numpy as np
import torch
from ascend_sparse_attn import (
    MaskSpec,
    build_block_plan,
    plan_attention,
    sparse_attention,
    sparse_attention_backward,
)


def examples():
    for rows in product(combinations(range(4), 2), repeat=4):
        ids = np.array(rows)
        mask = np.zeros((4, 4), dtype=bool)
        mask[np.arange(4)[:, None], ids] = True
        if np.all(mask.sum(0) == 2) and np.all(
            mask.reshape(2, 2, 2, 2).sum((1, 3)) == 2
        ):
            yield ids, mask


def dense(q, k, v, do, mask):
    qt, kt, vt = (torch.tensor(x, requires_grad=True) for x in (q, k, v))
    raw = (qt @ kt.transpose(-2, -1)) / np.sqrt(q.shape[-1])
    logits = raw.tanh().masked_fill(~torch.tensor(mask), -torch.inf)
    out = logits.softmax(-1) @ vt
    grads = torch.autograd.grad(out, (qt, kt, vt), torch.tensor(do))
    return [x.detach().numpy() for x in (out, logits.logsumexp(-1), *grads)]


def work(plan):
    # Only for the index path here: no extra filtering, one task per pair of queries.
    columns = [np.concatenate([t.cols for t in task.tiles]) for task in plan.tasks]
    assert len(columns) == 2
    w = sum(len(c) for c in columns)
    c = sum(len(t.rows) * len(k.cols) for t in plan.tasks for k in t.tiles)
    peak = int(np.bincount(np.concatenate(columns)).max())
    return w, c, peak


def main():
    hist = Counter()
    torch.set_num_threads(1)
    rng = np.random.default_rng(17)
    tensors = [rng.normal(size=(1, 1, 4, d)) for d in (3, 3, 2, 2)]
    q, k, v, do = tensors
    max_error = 0
    pattern = None
    for ids, mask in examples():
        spec = MaskSpec.from_dense_mask(mask)
        csr = build_block_plan(spec, 2, 2)
        sig = (
            tuple(csr.kv_block_offsets),
            tuple(csr.kv_block_indices),
            tuple(csr.block_types),
        )
        assert sig == ((0, 2, 4), (0, 1, 0, 1), (1, 1, 1, 1))
        if pattern is None:
            pattern = sig
            print("v0 offsets, ids, types:", sig)
        expected = dense(*tensors, mask)
        for data in ({"mask_mod": spec}, {"indices": ids[None, None]}):
            plan = plan_attention(q, k, v, **data, tile=(2, 2))
            if "indices" in data:
                w, c, peak = work(plan)
                assert c == 2 * w
                hist[w, c, peak] += 1
            else:
                assert (
                    sum(len(t.rows) * len(k.cols) for t in plan.tasks for k in t.tiles)
                    == 16
                )
            result = sparse_attention(q, k, v, plan, score_mod=lambda s, *_: np.tanh(s))
            for direction in ("q_outer", "kv_outer"):
                grads = sparse_attention_backward(
                    q,
                    k,
                    v,
                    do,
                    result,
                    traversal=direction,
                    score_grad=lambda s, *_: 1 - np.tanh(s) ** 2,
                )
                for x, y in zip((result.out, result.lse, *grads), expected):
                    np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-12)
                    max_error = max(max_error, float(np.max(np.abs(x - y))))
        if ids.tolist() in (
            [[0, 2], [0, 2], [1, 3], [1, 3]],
            [[0, 2], [1, 3], [0, 2], [1, 3]],
        ):
            zeros = np.zeros((1, 1, 4, 1))
            values = np.array([1.0, 2.0, 4.0, 8.0]).reshape(zeros.shape)
            upstream = np.arange(1.0, 5.0).reshape(zeros.shape)
            tiny = plan_attention(
                zeros, zeros, values, indices=ids[None, None], tile=(2, 2)
            )
            state = sparse_attention(zeros, zeros, values, tiny)
            dv = sparse_attention_backward(zeros, zeros, values, upstream, state)[2]
            np.testing.assert_array_equal(state.out.ravel(), mask @ values.ravel() / 2)
            np.testing.assert_array_equal(dv.ravel(), mask.T @ upstream.ravel() / 2)
            print(
                ids.tolist(),
                "O",
                state.out.ravel(),
                "dV",
                dv.ravel(),
                "W,C,peak",
                work(tiny),
            )
    print("mask count by (W, C, peak):", sorted(hist.items()))
    print("maximum absolute error against torch float64:", max_error)


if __name__ == "__main__":
    main()
