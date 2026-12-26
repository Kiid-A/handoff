"""L0 no-device unit tests for MaskSpec, BlockPlan, UB budget, and reference."""

import numpy as np
import pytest

from ascend_sparse_attn import (
    BLOCK_FULL,
    BLOCK_PARTIAL,
    MaskSpec,
    build_block_plan,
    check_aiv_ub_budget,
    reference_sparse_attention,
)


def test_causal_block_plan_counts() -> None:
    spec = MaskSpec.causal(128)
    plan = build_block_plan(spec, block_q=64, block_k=64)
    # 2x2 blocks: (0,0)=PARTIAL, (0,1)=EMPTY, (1,0)=FULL, (1,1)=PARTIAL
    assert plan.nnz_blocks == 3
    assert plan.full_blocks == 1
    assert plan.partial_blocks == 2
    assert plan.empty_blocks == 1
    assert plan.kv_block_offsets.tolist() == [0, 1, 3]
    assert plan.kv_block_indices.tolist() == [0, 0, 1]
    assert plan.block_types.tolist() == [BLOCK_PARTIAL, BLOCK_FULL, BLOCK_PARTIAL]


def test_msa2_routing_prefers_head_packed_and_q_outer() -> None:
    mask = np.zeros((1, 16, 256), dtype=np.bool_)
    mask[0, :, :64] = True
    spec = MaskSpec.from_dense_mask(mask, name="msa2_like")
    plan = build_block_plan(spec, block_q=16, block_k=16, group_size=128)
    assert plan.kernel_family == "head_packed"
    assert plan.bwd_mode == "q_outer"


def test_aiv_ub_budget_fits_typical_tile() -> None:
    # 1C:2V with B_q=64 -> 32 rows per AIV, B_k=64, D_v=128
    report = check_aiv_ub_budget(block_q_per_aiv=32, block_k=64, head_dim_v=128)
    assert report.ok
    assert report.limit_bytes == 248 * 1024

    simt_report = check_aiv_ub_budget(
        block_q_per_aiv=32, block_k=64, head_dim_v=128, use_simt=True
    )
    assert simt_report.ok
    assert simt_report.limit_bytes == 216 * 1024


def test_reference_handles_empty_rows_without_nan() -> None:
    rng = np.random.default_rng(42)
    q = rng.standard_normal((1, 2, 4, 8)).astype(np.float32)
    k = rng.standard_normal((1, 2, 4, 8)).astype(np.float32)
    v = rng.standard_normal((1, 2, 4, 8)).astype(np.float32)
    mask = np.zeros((1, 4, 4), dtype=np.bool_)
    mask[0, 1, :2] = True  # rows 0, 2, 3 are completely empty
    spec = MaskSpec.from_dense_mask(mask)
    out, lse = reference_sparse_attention(q, k, v, spec)
    assert not np.isnan(out).any()
    assert np.all(out[:, :, [0, 2, 3], :] == 0.0)
    assert np.all(np.isneginf(lse[:, :, [0, 2, 3]]))
    assert np.isfinite(lse[:, :, 1]).all()
