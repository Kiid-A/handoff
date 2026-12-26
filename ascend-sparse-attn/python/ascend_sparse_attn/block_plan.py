"""BlockPlan: block classification, CSR compression, and cost-model routing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mask_spec import MaskSpec

BLOCK_EMPTY = 0
BLOCK_PARTIAL = 1
BLOCK_FULL = 2


@dataclass(frozen=True)
class BlockPlan:
    """Compressed block-sparse schedule consumed by arch35 host/kernels."""

    plan_heads: int
    seq_len_q: int
    seq_len_kv: int
    block_q: int
    block_k: int
    num_q_blocks: int
    num_kv_blocks: int
    kv_block_offsets: np.ndarray  # [plan_heads * num_q_blocks + 1], int32
    kv_block_indices: np.ndarray  # [nnz_blocks], int32
    block_types: np.ndarray  # [nnz_blocks], uint8 (BLOCK_PARTIAL or BLOCK_FULL)
    empty_blocks: int
    partial_blocks: int
    full_blocks: int
    kernel_family: str  # "seq_driven" | "head_packed"
    bwd_mode: str  # "kv_outer" | "q_outer"
    order_mode: str = "ascending"  # "ascending" | "score_desc"

    @property
    def nnz_blocks(self) -> int:
        return int(self.kv_block_indices.size)


def build_block_plan(
    spec: MaskSpec,
    block_q: int = 64,
    block_k: int = 64,
    group_size: int = 1,
    order_mode: str = "ascending",
) -> BlockPlan:
    """Lower a MaskSpec into a compressed BlockPlan with routing decisions."""
    if block_q <= 0 or block_k <= 0:
        raise ValueError("block_q and block_k must be positive.")
    if group_size <= 0:
        raise ValueError("group_size must be positive.")
    if order_mode not in ("ascending", "score_desc"):
        raise ValueError(f"Unsupported order_mode: {order_mode}")

    num_q_blocks = (spec.seq_len_q + block_q - 1) // block_q
    num_kv_blocks = (spec.seq_len_kv + block_k - 1) // block_k
    total_rows = spec.plan_heads * num_q_blocks

    offsets = np.zeros(total_rows + 1, dtype=np.int32)
    indices: list[int] = []
    types: list[int] = []

    empty_blocks = 0
    partial_blocks = 0
    full_blocks = 0
    max_kv_fanin = 0

    row_idx = 0
    for h in range(spec.plan_heads):
        kv_fanin = np.zeros(num_kv_blocks, dtype=np.int32)
        mask_h = spec.dense_mask[h]
        for qb in range(num_q_blocks):
            q0 = qb * block_q
            q1 = min(q0 + block_q, spec.seq_len_q)
            q_full = (q1 - q0) == block_q
            for kb in range(num_kv_blocks):
                k0 = kb * block_k
                k1 = min(k0 + block_k, spec.seq_len_kv)
                tile = mask_h[q0:q1, k0:k1]
                if not tile.any():
                    empty_blocks += 1
                    continue
                k_full = (k1 - k0) == block_k
                if q_full and k_full and tile.all():
                    types.append(BLOCK_FULL)
                    full_blocks += 1
                else:
                    types.append(BLOCK_PARTIAL)
                    partial_blocks += 1
                indices.append(kb)
                kv_fanin[kb] += 1
            row_idx += 1
            offsets[row_idx] = len(indices)
        if kv_fanin.size:
            max_kv_fanin = max(max_kv_fanin, int(kv_fanin.max()))

    g_over_bk = group_size / float(block_k)
    kernel_family = (
        "head_packed" if ((group_size >= 8 and block_q <= 32) or g_over_bk >= 2.0) else "seq_driven"
    )
    bwd_mode = "q_outer" if (g_over_bk >= 2.0 and max_kv_fanin <= 16) else "kv_outer"

    return BlockPlan(
        plan_heads=spec.plan_heads,
        seq_len_q=spec.seq_len_q,
        seq_len_kv=spec.seq_len_kv,
        block_q=block_q,
        block_k=block_k,
        num_q_blocks=num_q_blocks,
        num_kv_blocks=num_kv_blocks,
        kv_block_offsets=offsets,
        kv_block_indices=np.asarray(indices, dtype=np.int32),
        block_types=np.asarray(types, dtype=np.uint8),
        empty_blocks=empty_blocks,
        partial_blocks=partial_blocks,
        full_blocks=full_blocks,
        kernel_family=kernel_family,
        bwd_mode=bwd_mode,
        order_mode=order_mode,
    )
