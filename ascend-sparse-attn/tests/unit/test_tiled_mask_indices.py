"""Intersections of a MaskSpec and explicit sparse indices."""
import numpy as np
import pytest

from ascend_sparse_attn import (
    MaskSpec,
    plan_attention,
    reference_sparse_attention,
    sparse_attention,
    sparse_attention_backward,
)


def inputs():
    rng = np.random.default_rng(1214)
    return tuple(
        rng.standard_normal(shape)
        for shape in ((1, 4, 3, 3), (1, 2, 5, 3), (1, 2, 5, 2), (1, 4, 3, 2))
    )


@pytest.mark.parametrize("packing", ["seq_driven", "head_packed", "hybrid"])
@pytest.mark.parametrize("index_heads", [1, 2, 4])
@pytest.mark.parametrize("plan_heads", [1, 4])
def test_mask_spec_intersects_indices(packing, index_heads, plan_heads):
    q, k, v, do = inputs()
    batch, hq, nq, _ = q.shape
    nk = k.shape[2]
    group = hq // k.shape[1]

    ids = np.empty((batch, index_heads, nq, 3), dtype=np.int32)
    for b, source, i in np.ndindex(batch, index_heads, nq):
        row = (np.arange(3) + b + source + i) % (nk + 1)
        row[row == nk] = -1
        ids[b, source, i] = row

    base = np.fromfunction(lambda i, j: (j <= i + 1) & ((i + j) % 3 != 1), (nq, nk))
    spec_dense = np.broadcast_to(base, (hq, nq, nk)).copy()
    for h in range(hq):
        if plan_heads == 4:
            spec_dense[h] &= (h % 2 == 0) | (np.arange(nq)[:, None] != 1)

    dense = np.empty_like(spec_dense)
    for h in range(hq):
        source = 0 if index_heads == 1 else h // group if index_heads == 2 else h
        for b in range(batch):
            for i in range(nq):
                membership = np.isin(np.arange(nk), ids[b, source, i])
                base_h = spec_dense[0 if plan_heads == 1 else h, i]
                dense[h, i] = base_h & membership

    spec = MaskSpec.from_dense_mask(
        spec_dense[0] if plan_heads == 1 else spec_dense, name="spec_and_indices"
    )
    plan = plan_attention(
        q,
        k,
        v,
        mask_mod=spec,
        indices=ids,
        tile=(2, 3),
        packing=packing,
    )
    result = sparse_attention(q, k, v, plan, scale=0.7)
    expected_out, expected_lse = reference_sparse_attention(
        q, k, v, MaskSpec.from_dense_mask(dense), scale=0.7
    )
    np.testing.assert_allclose(result.out, expected_out, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(result.lse, expected_lse, rtol=1e-6, atol=1e-6)

    q_outer = sparse_attention_backward(q, k, v, do, result, traversal="q_outer")
    kv_outer = sparse_attention_backward(q, k, v, do, result, traversal="kv_outer")
    for left, right in zip(q_outer, kv_outer):
        np.testing.assert_allclose(left, right, rtol=1e-11, atol=1e-12)
