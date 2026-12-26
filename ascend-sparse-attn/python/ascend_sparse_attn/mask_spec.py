"""MaskSpec: hardware-independent sparse attention mask specification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MaskSpec:
    """Mathematical ground truth of which (q, k) positions are visible."""

    seq_len_q: int
    seq_len_kv: int
    dense_mask: np.ndarray  # shape: [H_plan, seq_len_q, seq_len_kv], dtype=bool
    name: str = "custom"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.seq_len_q < 0 or self.seq_len_kv < 0:
            raise ValueError("Sequence lengths must be non-negative.")
        if self.dense_mask.dtype != np.bool_:
            raise TypeError(f"dense_mask must be bool, got {self.dense_mask.dtype}")
        if self.dense_mask.ndim != 3:
            raise ValueError(f"dense_mask must be 3D [H_plan, L_q, L_kv], got {self.dense_mask.shape}")
        if self.dense_mask.shape[1:] != (self.seq_len_q, self.seq_len_kv):
            raise ValueError(
                f"dense_mask shape {self.dense_mask.shape} disagrees with "
                f"({self.seq_len_q}, {self.seq_len_kv})"
            )

    @property
    def plan_heads(self) -> int:
        return int(self.dense_mask.shape[0])

    @classmethod
    def causal(cls, seq_len: int, plan_heads: int = 1) -> "MaskSpec":
        base = np.tril(np.ones((seq_len, seq_len), dtype=np.bool_))
        mask = np.broadcast_to(base[None, :, :], (plan_heads, seq_len, seq_len)).copy()
        return cls(seq_len_q=seq_len, seq_len_kv=seq_len, dense_mask=mask, name="causal")

    @classmethod
    def sliding_window(
        cls, seq_len: int, window_size: int, causal: bool = True, plan_heads: int = 1
    ) -> "MaskSpec":
        if window_size <= 0:
            raise ValueError("window_size must be positive.")
        q = np.arange(seq_len)[:, None]
        k = np.arange(seq_len)[None, :]
        if causal:
            base = (k <= q) & (q - k < window_size)
        else:
            half = window_size // 2
            base = np.abs(q - k) <= half
        mask = np.broadcast_to(base[None, :, :], (plan_heads, seq_len, seq_len)).copy()
        return cls(
            seq_len_q=seq_len,
            seq_len_kv=seq_len,
            dense_mask=mask,
            name="sliding_window",
            metadata={"window_size": window_size, "causal": causal},
        )

    @classmethod
    def from_dense_mask(cls, mask: np.ndarray, name: str = "custom") -> "MaskSpec":
        arr = np.asarray(mask, dtype=np.bool_)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        if arr.ndim != 3:
            raise ValueError(f"Expected 2D or 3D mask, got shape {arr.shape}")
        return cls(seq_len_q=arr.shape[1], seq_len_kv=arr.shape[2], dense_mask=arr, name=name)
