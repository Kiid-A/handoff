"""Exact FP64/FP32 NumPy reference for block-sparse attention (empty-row safe)."""

from __future__ import annotations

import math

import numpy as np

from .mask_spec import MaskSpec


def reference_sparse_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    spec: MaskSpec,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact sparse attention in FP64.

    Args:
        q: [B, H_q, L_q, D_qk]
        k: [B, H_kv, L_kv, D_qk]
        v: [B, H_kv, L_kv, D_v]
        spec: MaskSpec with dense_mask [H_plan, L_q, L_kv] (H_plan == 1 or H_q)
        scale: optional softmax scale; defaults to 1 / sqrt(D_qk)

    Returns:
        out: [B, H_q, L_q, D_v] float32
        lse: [B, H_q, L_q] float32 (-inf for completely masked rows)
    """
    b, h_q, l_q, d_qk = q.shape
    _, h_kv, l_kv, _ = k.shape
    d_v = v.shape[-1]
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
    if spec.plan_heads not in (1, h_q):
        raise ValueError(f"plan_heads ({spec.plan_heads}) must be 1 or H_q ({h_q})")

    group = h_q // h_kv
    softmax_scale = (1.0 / math.sqrt(d_qk)) if scale is None else scale

    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)

    out = np.zeros((b, h_q, l_q, d_v), dtype=np.float64)
    lse = np.full((b, h_q, l_q), -np.inf, dtype=np.float64)

    for h in range(h_q):
        kv_h = h // group
        mask_h = spec.dense_mask[0 if spec.plan_heads == 1 else h]  # [L_q, L_kv]
        scores = np.matmul(q64[:, h], np.swapaxes(k64[:, kv_h], -1, -2)) * softmax_scale
        row_has_any = mask_h.any(axis=-1)  # [L_q]
        if not row_has_any.any():
            continue
        active_rows = np.where(row_has_any)[0]
        active_mask = mask_h[active_rows]  # [R, L_kv]
        active_scores = np.where(active_mask[None, :, :], scores[:, active_rows, :], -np.inf)
        row_max = np.max(active_scores, axis=-1, keepdims=True)
        exp_scores = np.where(active_mask[None, :, :], np.exp(active_scores - row_max), 0.0)
        row_sum = np.sum(exp_scores, axis=-1, keepdims=True)
        probs = exp_scores / row_sum
        out[:, h, active_rows, :] = np.matmul(probs, v64[:, kv_h])
        lse[:, h, active_rows] = (row_max + np.log(row_sum)).squeeze(-1)

    return out.astype(np.float32), lse.astype(np.float32)
