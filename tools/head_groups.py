"""Synthetic GQA training control: change overlap while preserving row/column degrees."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'ascend-sparse-attn/python'), str(ROOT / 'ascend-sparse-attn-bench/scripts')]
from ascend_sparse_attn import plan_attention, sparse_attention, sparse_attention_backward
from training_pairs import dense, task_counts


def selection(stride):
    # 16 query positions attend to a 16-token history. Rotate the 4-token set per head.
    h, pos, slot = np.indices((4, 16, 4), dtype=np.int32)
    ids = ((pos + stride * h + slot) % 16)[None]
    keep = np.zeros((1, 4, 16, 16), dtype=bool)
    np.put_along_axis(keep, ids, True, axis=-1)
    np.testing.assert_equal(keep.sum(-1), 4)
    np.testing.assert_equal(keep.sum(-2), 4)
    return ids, keep


def check():
    torch.set_num_threads(1)
    rng = np.random.default_rng(17)
    q, k, v, do = [rng.standard_normal((1, h, 16, d)) for h, d in [(4, 16), (1, 16), (1, 12), (4, 12)]]
    print('synthetic: 256 visible scores; union columns summed over all tasks (not HBM bytes)')
    for name, stride, expected in [('same', 0, 4), ('partial', 1, 7), ('disjoint', 4, 16)]:
        ids, keep = selection(stride)
        np.testing.assert_equal(keep.any(1).sum(-1), expected)
        a, b, c = [torch.from_numpy(t).requires_grad_() for t in (q, k, v)]
        out, lse = dense(a, b, c, torch.from_numpy(keep))
        gradients = torch.autograd.grad(out, (a, b, c), torch.from_numpy(do))
        ref = [t.detach().numpy() for t in (out, lse, *gradients)]
        for packing in ('head_packed', 'seq_driven', 'hybrid'):
            plan = plan_attention(q, k, v, indices=ids, tile=(16, 8), packing=packing)
            stats = task_counts(plan, keep)
            state = sparse_attention(q, k, v, plan)
            for traversal in ('q_outer', 'kv_outer'):
                grad = sparse_attention_backward(q, k, v, do, state, traversal=traversal)
                for actual, target in zip((state.out, state.lse, *grad), ref):
                    np.testing.assert_allclose(actual, target, atol=1e-12, rtol=1e-10, equal_nan=False)
            print(name, packing, 'OK', 'tasks=', stats['tasks'], 'KV_rows=', stats['planned_KV_rows'],
                  'score_area=', stats['score_area'], 'max_writers=', stats['contributing_tasks_max'])


if __name__ == '__main__':
    check()
