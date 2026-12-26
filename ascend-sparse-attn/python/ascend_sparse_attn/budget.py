"""Static Ascend 950 (DAV_3510) per-AIV UB budget checker."""

from __future__ import annotations

from dataclasses import dataclass

AIV_USABLE_UB_BYTES_DEFAULT = 248 * 1024  # 256 KB physical - 8 KB compiler reserved
SIMT_MIN_DCACHE_BYTES = 32 * 1024
UB_ALIGN_BYTES = 32


@dataclass(frozen=True)
class UbBudgetReport:
    ok: bool
    used_bytes: int
    limit_bytes: int
    breakdown: dict[str, int]


def _align_up(value: int, align: int = UB_ALIGN_BYTES) -> int:
    return ((value + align - 1) // align) * align


def check_aiv_ub_budget(
    block_q_per_aiv: int,
    block_k: int,
    head_dim_v: int,
    double_buffer: bool = True,
    use_simt: bool = False,
    simt_dcache_bytes: int = SIMT_MIN_DCACHE_BYTES,
    ub_limit_bytes: int = AIV_USABLE_UB_BYTES_DEFAULT,
) -> UbBudgetReport:
    """Estimate per-AIV UB footprint under 1C:2V (each AIV holds half of B_q).

    Buffers modeled:
      - S/P tile (FP32, optionally double-buffered)
      - O accumulator (FP32, resident across KV loop)
      - Softmax running state (m, l, rescale scratch in FP32)
      - P cast buffer (BF16/FP16 for UB -> L1)
    """
    if use_simt and simt_dcache_bytes < SIMT_MIN_DCACHE_BYTES:
        raise ValueError(f"SIMT requires >= {SIMT_MIN_DCACHE_BYTES} B DCache reservation.")

    effective_limit = ub_limit_bytes - (simt_dcache_bytes if use_simt else 0)
    stages = 2 if double_buffer else 1

    s_fp32 = _align_up(block_q_per_aiv * block_k * 4) * stages
    p_bf16 = _align_up(block_q_per_aiv * block_k * 2) * stages
    o_acc_fp32 = _align_up(block_q_per_aiv * head_dim_v * 4)
    softmax_state = _align_up(block_q_per_aiv * 4) * 4  # m, l, m_new, alpha

    breakdown = {
        "s_fp32": s_fp32,
        "p_bf16": p_bf16,
        "o_acc_fp32": o_acc_fp32,
        "softmax_state_fp32": softmax_state,
    }
    used = sum(breakdown.values())
    return UbBudgetReport(
        ok=used <= effective_limit,
        used_bytes=used,
        limit_bytes=effective_limit,
        breakdown=breakdown,
    )
