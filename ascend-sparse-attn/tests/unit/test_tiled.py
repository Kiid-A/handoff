"""Independent dense visibility and finite differences for both task schedules."""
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
    rng = np.random.default_rng(17)
    return tuple(
        rng.standard_normal(shape)
        for shape in ((2, 4, 5, 3), (2, 2, 7, 3), (2, 2, 7, 2), (2, 4, 5, 2))
    )


@pytest.mark.parametrize("packing", ["seq_driven", "head_packed", "hybrid"])
@pytest.mark.parametrize("source", ["spec", "block", "token"])
def test_irregular_tiles(packing, source):
    q, k, v, do = inputs()
    keep = np.zeros((2, 4, 5, 7), dtype=bool)
    ids = np.full((2, 2, 5, 4), -1, dtype=np.int32)
    for b, g, i in np.ndindex(2, 2, 5):
        blocks = [3, 0] if (b + g + i) % 2 else [1, 2]
        tokens = [j for j in range(7) if j // 2 in blocks]
        selected = blocks if source == "block" else tokens
        ids[b, g, i, : len(selected)] = selected
        for h in (2 * g, 2 * g + 1):
            for j in tokens:
                keep[b, h, i, j] = i != 1 and j <= i + 2 and (j + h) % 3 != 1

    kwargs = dict(
        mask_mod=lambda b, h, i, j: (i != 1) & (j <= i + 2) & ((j + h) % 3 != 1),
        indices=ids,
        index_unit=source,
    )
    if source == "block":
        kwargs["block_size"] = 2
    if source == "spec":
        keep[1] = keep[0]
        kwargs = dict(mask_mod=MaskSpec.from_dense_mask(keep[0]))
    plan = plan_attention(q, k, v, tile=(3, 3), packing=packing, **kwargs)
    result = sparse_attention(q, k, v, plan, scale=0.7)
    for b in range(2):
        gold = reference_sparse_attention(
            q[b : b + 1], k[b : b + 1], v[b : b + 1], MaskSpec.from_dense_mask(keep[b]), scale=0.7
        )
        for actual, target in zip((result.out, result.lse), gold):
            np.testing.assert_allclose(actual[b], target[0], rtol=1e-6, atol=1e-7)
    grad = sparse_attention_backward(q, k, v, do, result)
    rev = sparse_attention_backward(q, k, v, do, result, traversal="kv_outer")
    for x, y in zip(grad, rev):
        np.testing.assert_allclose(x, y, rtol=1e-11, atol=1e-12)
    assert not grad[0][:, :, 1].any()


def test_score_gradient_and_shared_kv_finite_differences():
    q, k, v, do = inputs()
    plan = plan_attention(
        q,
        k,
        v,
        mask_mod=lambda b, h, i, j: (i != 0) & (i + 1 >= j),
        packing="head_packed",
        tile=(2, 3),
    )

    def mod(s, b, h, i, j):
        return np.tanh(s) + 0.05 * (i - j) + 0.02 * h * j

    def deriv(s, b, h, i, j):
        return 1 - np.tanh(s) ** 2

    def run():
        return sparse_attention(q, k, v, plan, scale=0.3, score_mod=mod)

    result = run()
    rng = np.random.default_rng(18)
    for array, grad in zip(
        (q, k, v), sparse_attention_backward(q, k, v, do, result, score_grad=deriv)
    ):
        eps = 1e-5
        direction = rng.standard_normal(array.shape)
        original = array.copy()
        array[:] = original + eps * direction
        plus = run().out
        array[:] = original - eps * direction
        minus = run().out
        array[:] = original
        np.testing.assert_allclose(
            np.sum((plus - minus) * do) / (2 * eps), np.sum(direction * grad), rtol=1e-7, atol=1e-8
        )
    with pytest.raises(ValueError, match="score_grad"):
        sparse_attention_backward(q, k, v, do, result)


def test_packed_different_heads_empty_row_and_decode():
    q, k, v, do = inputs()
    q, do = q[:, :, :1], do[:, :, :1]
    ids = np.tile(
        np.array([[[[2, 6], [4, 0], [-1, -1], [3, 1]]]], dtype=np.int64).reshape(1, 4, 1, 2),
        (2, 1, 1, 1),
    )
    plan = plan_attention(q, k, v, indices=ids, packing="head_packed", tile=(2, 2))
    result = sparse_attention(q, k, v, plan)
    assert np.isneginf(result.lse[:, 2]).all()
    assert not result.out[:, 2].any()
    assert not sparse_attention_backward(q, k, v, do, result, traversal="kv_outer")[0][:, 2].any()
    for b, h in np.ndindex(2, 4):
        if h != 2:
            keys = ids[b, h, 0]
            x = q[b, h, 0] @ k[b, h // 2, keys].T / np.sqrt(3)
            np.testing.assert_allclose(
                result.out[b, h, 0], np.exp(x) @ v[b, h // 2, keys] / np.exp(x).sum()
            )


@pytest.mark.parametrize("bad", [[0, 0], [-2, 1], [7, 0]])
def test_invalid_indices(bad):
    q, k, v, _ = inputs()
    with pytest.raises(ValueError):
        plan_attention(q, k, v, indices=np.tile(bad, (2, 1, 5, 1)))


def test_shared_heads_and_fully_masked():
    q, k, v, do = inputs()
    plan = plan_attention(q, k, v, indices=np.full((2, 1, 5, 2), -1, dtype=np.int32))
    assert plan.packing == "head_packed" and not plan.tasks
    result = sparse_attention(q, k, v, plan)
    assert np.isneginf(result.lse).all() and not result.out.any()
    assert all(not x.any() for x in sparse_attention_backward(q, k, v, do, result))


def test_csr_full_blocks_still_apply_score_mod():
    q, k, v, _ = inputs()
    mask = MaskSpec.from_dense_mask(np.ones((2, 5, 7), dtype=bool))
    plan = plan_attention(q, k, v, mask_mod=mask, tile=(2, 3))
    assert all(tile.keep is None for task in plan.tasks for tile in task.tiles)
    result = sparse_attention(q, k, v, plan, score_mod=lambda s, b, h, i, j: 0 * s + j)
    w = np.exp(np.arange(7))
    expected = (w / w.sum()) @ v.repeat(2, axis=1)
    np.testing.assert_allclose(result.out, np.repeat(expected[:, :, None, :], 5, axis=2))


def test_batch_specific_mask_and_padding():
    q, k, v, do = inputs()
    plan = plan_attention(q, k, v, mask_mod=lambda b, h, i, j: j == i + b, tile=(3, 3))
    result = sparse_attention(q, k, v, plan)
    for b in range(2):
        np.testing.assert_allclose(result.out[b], v[b, :, b : b + 5].repeat(2, axis=0))
    dq, dk, dv = sparse_attention_backward(q, k, v, do, result, traversal="kv_outer")
    # dP and the row dot product use different reduction orders.
    np.testing.assert_allclose(dq, 0.0, atol=1e-14)
    np.testing.assert_allclose(dk, 0.0, atol=1e-14)
    for b in range(2):
        np.testing.assert_allclose(dv[b, :, b : b + 5], do[b].reshape(2, 2, 5, 2).sum(axis=1))
