"""CPU execution model for sparse tiles. A task owns its output rows.

Rows flatten (query head, query position) within a batch. Columns address one
KV head. Transposing the task graph swaps ownership, not softmax's row axis.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np

from .block_plan import BLOCK_FULL, build_block_plan
from .mask_spec import MaskSpec


@dataclass(frozen=True)
class Tile:
    cols: np.ndarray
    keep: np.ndarray | None  # None: all in-bounds entries are visible


@dataclass(frozen=True)
class Task:
    batch: int
    kv_head: int
    rows: np.ndarray
    tiles: tuple[Tile, ...]


@dataclass(frozen=True)
class AttentionPlan:
    q_shape: tuple[int, ...]
    k_shape: tuple[int, ...]
    v_shape: tuple[int, ...]
    packing: str
    block_k: int
    tasks: tuple[Task, ...]

    def transposed(self) -> Iterator[Task]:
        """One owner per aligned KV block, across ALL heads sharing that KV."""
        buckets = defaultdict(list)
        for task in self.tasks:
            # A gathered tile may span several aligned blocks. Merge all parts
            # of a block per forward task, including different head masks.
            blocks = {}
            for tile in task.tiles:
                ids = tile.cols // self.block_k
                for kb in np.unique(ids):
                    start = int(kb) * self.block_k
                    width = min(self.block_k, self.k_shape[2] - start)
                    if start not in blocks:
                        blocks[start] = np.zeros((len(task.rows), width), dtype=bool)
                    select = ids == kb
                    blocks[start][:, tile.cols[select] - start] = (
                        True if tile.keep is None else tile.keep[:, select]
                    )
            for start, keep in blocks.items():
                active = keep.any(axis=1)
                if active.any():
                    buckets[task.batch, task.kv_head, start].append(
                        Tile(task.rows[active], keep[active].T)
                    )
        for (b, g, start), parts in buckets.items():
            keys = np.arange(start, min(start + self.block_k, self.k_shape[2]))
            yield Task(b, g, keys, tuple(parts))


def _indexed_rows(ids, unit, length):
    valid = ids[ids != -1].astype(np.int64)
    if len(np.unique(valid)) != len(valid):
        raise ValueError("duplicate index within one row")
    if np.any(valid < 0) or np.any(valid >= (length + unit - 1) // unit):
        raise ValueError("index out of bounds")
    if unit == 1:
        return valid
    tokens = (valid[:, None] * unit + np.arange(min(unit, length))).ravel()
    return tokens[tokens < length]


def plan_attention(
    q,
    k,
    v,
    *,
    mask_mod: MaskSpec | Callable | None = None,
    indices=None,
    index_unit="token",
    block_size=None,
    tile=(64, 64),
    packing="auto",
) -> AttentionPlan:
    """Compile a CPU plan without retaining a dense attention matrix.

    mask_mod(b,h,i,j) is a vectorized boolean predicate, intersected with
    indices[B,1|Hkv|Hq,Lq,topk]. -1 pads; block_size is the logical KV width.
    tile bounds matrix rows and columns independently of logical block size.
    """
    if any(x.ndim != 4 or min(x.shape) < 1 for x in (q, k, v)):
        raise ValueError("expected positive [B,H,L,D] shapes")
    batch, hq, nq, d = q.shape
    _, hk, nk, _ = k.shape
    if k.shape[0] != batch or v.shape[:3] != k.shape[:3] or k.shape[-1] != d or hq % hk:
        raise ValueError("incompatible Q/K/V shapes or head groups")
    m, n = tile
    if not all(isinstance(x, int) and x > 0 for x in tile):
        raise ValueError("tile sizes must be positive integers")
    if mask_mod is None and indices is None:
        raise ValueError("supply mask_mod or indices")
    if index_unit == "block":
        if indices is None or not isinstance(block_size, int) or block_size <= 0:
            raise ValueError("block indices require a positive block_size")
    elif index_unit != "token" or block_size is not None:
        raise ValueError("use token indices or block indices with block_size")
    group = hq // hk
    if indices is not None:
        indices = np.asarray(indices)
        if (
            indices.ndim != 4
            or indices.shape[::2] != (batch, nq)
            or indices.shape[1] not in (1, hk, hq)
            or indices.dtype not in (np.int32, np.int64)
        ):
            raise ValueError("indices must be [B,1|Hkv|Hq,Lq,T] int32 or int64")
    if packing == "auto":
        shared = indices is not None and indices.shape[1] != hq
        packing = "head_packed" if shared and group > 1 else "seq_driven"
    if packing not in ("seq_driven", "head_packed", "hybrid"):
        raise ValueError("unknown packing")
    spec = mask_mod if isinstance(mask_mod, MaskSpec) else None
    csr = None
    if spec is not None:
        if spec.dense_mask.shape[1:] != (nq, nk) or spec.plan_heads not in (1, hk, hq):
            raise ValueError("incompatible MaskSpec")
        if packing == "seq_driven" and indices is None:
            csr = build_block_plan(spec, m, n, group)

    def make_task(b, g, rows):
        heads, pos = np.divmod(rows, nq)
        membership = None
        if indices is not None:
            axis = indices.shape[1]
            # Identical indices across GQA heads need only be validated once.
            sources = [(0 if axis == 1 else g if axis == hk else h, i) for h, i in zip(heads, pos)]
            candidates = {
                src: _indexed_rows(indices[(b,) + src], block_size or 1, nk)
                for src in dict.fromkeys(sources)
            }
            union = np.unique(np.concatenate(list(candidates.values())))
            if len(candidates) > 1:
                membership = np.zeros((len(rows), len(union)), dtype=bool)
                for i, src in enumerate(sources):
                    membership[i, np.searchsorted(union, candidates[src])] = True
            chunks = (
                (union[t : t + n], mask_mod is None and membership is None)
                for t in range(0, len(union), n)
            )
        elif csr is not None:
            axis = 0 if spec.plan_heads == 1 else g if spec.plan_heads == hk else heads[0]
            row = axis * csr.num_q_blocks + pos[0] // m
            lo, hi = csr.kv_block_offsets[row : row + 2]
            chunks = (
                (np.arange(kb * n, min((kb + 1) * n, nk)), kind == BLOCK_FULL)
                for kb, kind in zip(csr.kv_block_indices[lo:hi], csr.block_types[lo:hi])
            )
        else:
            chunks = ((np.arange(t, min(t + n, nk)), False) for t in range(0, nk, n))
        tiles = []
        for cols, full in chunks:
            if full:
                tiles.append(Tile(cols, None))
                continue
            keep = np.ones((len(rows), len(cols)), dtype=bool)
            if membership is not None:
                keep &= membership[:, np.searchsorted(union, cols)]
            if spec is not None:
                axis = 0 if spec.plan_heads == 1 else g if spec.plan_heads == hk else heads[:, None]
                keep &= spec.dense_mask[axis, pos[:, None], cols]
            elif mask_mod is not None:
                visible = np.asarray(mask_mod(b, heads[:, None], pos[:, None], cols[None, :]))
                if visible.dtype != np.bool_:
                    raise TypeError("mask_mod must return boolean visibility")
                keep &= visible
            if keep.any():
                tiles.append(Tile(cols, None if keep.all() else keep))
        return Task(b, g, rows, tuple(tiles))

    tasks = []
    for b in range(batch):
        for g in range(hk):
            rows = np.arange(g * group * nq, (g + 1) * group * nq).reshape(group, nq)
            if packing == "hybrid":
                rows = rows.T.reshape(1, -1)
            elif packing == "head_packed":
                rows = rows.T
            for line in rows:
                for start in range(0, len(line), m):
                    task = make_task(b, g, line[start : start + m])
                    if task.tiles:
                        tasks.append(task)
    return AttentionPlan(q.shape, k.shape, v.shape, packing, n, tuple(tasks))


def _scores(raw, fn, batch, rows, cols, nq):
    if fn is None:
        return raw
    h, i = np.divmod(rows[:, None], nq)
    return np.broadcast_to(fn(raw, batch, h, i, cols[None, :]), raw.shape)


def _inputs(q, k, v, plan):
    if (q.shape, k.shape, v.shape) != (plan.q_shape, plan.k_shape, plan.v_shape):
        raise ValueError("plan and tensor shapes disagree")
    return (
        q.astype(np.float64, copy=False).reshape(len(q), -1, q.shape[-1]),
        k.astype(np.float64, copy=False),
        v.astype(np.float64, copy=False),
    )


@dataclass(frozen=True)
class AttentionResult:
    out: np.ndarray
    lse: np.ndarray
    plan: AttentionPlan
    scale: float
    score_mod: Callable | None


def sparse_attention(q, k, v, plan: AttentionPlan, *, scale=None, score_mod=None):
    """FP64 online softmax over active tiles; zero output and -inf LSE for empty rows."""
    qf, kf, vf = _inputs(q, k, v, plan)
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    out = np.zeros((*qf.shape[:2], v.shape[-1]))
    lse = np.full(qf.shape[:2], -np.inf)
    for task in plan.tasks:
        b, g, rows = task.batch, task.kv_head, task.rows
        acc = np.zeros((len(rows), v.shape[-1]))
        peak = np.full(len(rows), -np.inf)
        denom = np.zeros(len(rows))
        for tile in task.tiles:
            cols = tile.cols
            raw = (qf[b, rows] @ kf[b, g, cols].T) * scale
            logits = _scores(raw, score_mod, b, rows, cols, q.shape[2])
            if tile.keep is not None:
                logits = np.where(tile.keep, logits, -np.inf)
            new = np.maximum(peak, logits.max(axis=1))
            safe = np.where(np.isneginf(new), 0.0, new)
            alpha = np.exp(peak - safe)
            weights = np.exp(logits - safe[:, None])
            acc = acc * alpha[:, None] + weights @ vf[b, g, cols]
            denom = denom * alpha + weights.sum(axis=1)
            peak = new
        live = denom > 0
        out[b, rows[live]] = acc[live] / denom[live, None]
        lse[b, rows[live]] = peak[live] + np.log(denom[live])
    return AttentionResult(
        out.reshape(*q.shape[:3], -1), lse.reshape(q.shape[:3]), plan, scale, score_mod
    )


def sparse_attention_backward(
    q, k, v, do, result: AttentionResult, *, traversal="q_outer", score_grad=None
):
    """Recompute probabilities; score_grad is the pointwise derivative w.r.t. scaled QK."""
    if traversal not in ("q_outer", "kv_outer"):
        raise ValueError("unknown traversal")
    if (score_grad is None) != (result.score_mod is None):
        raise ValueError("score_mod and score_grad must be supplied together for backward")
    if do.shape != result.out.shape:
        raise ValueError("dO shape mismatch")
    plan = result.plan
    qf, kf, vf = _inputs(q, k, v, plan)
    dy = np.asarray(do, dtype=np.float64).reshape(len(q), -1, v.shape[-1])
    delta = np.sum(dy * result.out.reshape(dy.shape), axis=-1)
    lse = result.lse.reshape(delta.shape)
    dq, dk, dv = map(np.zeros_like, (qf, kf, vf))
    reverse = traversal == "kv_outer"
    for task in plan.transposed() if reverse else plan.tasks:
        b, g = task.batch, task.kv_head
        for tile in task.tiles:
            if reverse:
                rows, cols, keep = tile.cols, task.rows, tile.keep.T
            else:
                rows, cols, keep = task.rows, tile.cols, tile.keep
            x, y, z = qf[b, rows], kf[b, g, cols], dy[b, rows]
            dp = z @ vf[b, g, cols].T
            raw = (x @ y.T) * result.scale
            logits = _scores(raw, result.score_mod, b, rows, cols, q.shape[2])
            norm = lse[b, rows, None]
            visible = np.isfinite(norm) if keep is None else keep & np.isfinite(norm)
            p = np.exp(np.where(visible, logits, -np.inf) - np.where(visible, norm, 0.0))
            ds = p * (dp - delta[b, rows, None])
            if score_grad is not None:
                ds *= np.where(visible, _scores(raw, score_grad, b, rows, cols, q.shape[2]), 0.0)
            ds *= result.scale
            dk[b, g, cols] += ds.T @ x
            dq[b, rows] += ds @ y
            dv[b, g, cols] += p.T @ z
    return dq.reshape(q.shape), dk, dv
