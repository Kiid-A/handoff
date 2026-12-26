"""Run with both repositories on PYTHONPATH. Uses local benchmark fixtures only."""
import argparse

import numpy as np
from cases import load_case
from ascend_sparse_attn import plan_attention, sparse_attention, sparse_attention_backward


def shape_only(s):
    def stub(h, l, d):
        return np.broadcast_to(0.0, (1, s[h], s[l], s[d]))

    return stub("H_q", "L_q", "D_qk"), stub("H_kv", "L_kv", "D_qk"), stub("H_kv", "L_kv", "D_v")


def profile(meta, ids):
    """Exact symbolic update counts assuming local reduction over the owned dimension."""
    s = meta["shape"]
    assert (s["B"], s["H_kv"], ids.shape[1]) == (1, 1, 1)
    for positions in (1, 4):
        plan = plan_attention(
            *shape_only(s),
            indices=ids,
            packing="hybrid" if positions > 1 else "head_packed",
            tile=(positions * s["H_q"], 64),
        )
        writers = np.zeros(s["L_kv"], dtype=int)
        visible = capacity = 0
        for task in plan.tasks:
            for tile in task.tiles:
                area = len(tile.cols) * len(task.rows)
                capacity += area
                visible += area if tile.keep is None else int(tile.keep.sum())
                writers[tile.cols] += 1
        assert visible == meta["stats"]["visible_elements"] * s["H_q"]
        print(
            meta["case_id"],
            "Q-outer",
            positions,
            "Q/task",
            "visible/issued",
            f"{visible/capacity:.2%}",
            "KV updates",
            writers.sum(),
            "max writers",
            writers.max(),
        )
    for width in (32, 48, 64):
        plan = plan_attention(*shape_only(s), indices=ids, packing="hybrid", tile=(64, width))
        writers = np.zeros(s["L_q"] * s["H_q"], dtype=int)
        visible_rev = capacity = 0
        for task in plan.transposed():
            for tile in task.tiles:
                visible_rev += int(tile.keep.sum())
                capacity += tile.keep.size
                writers[tile.cols] += 1
        assert visible_rev == visible
        print(
            meta["case_id"],
            "KV-outer",
            width,
            "visible/issued",
            f"{visible/capacity:.2%}",
            "Q updates",
            writers.sum(),
            "max writers",
            writers.max(),
        )


def compare(meta, ids):
    """Full dimensions, independent FP64 PyTorch dense autograd in row chunks."""
    import torch

    s = meta["shape"]
    rng = torch.Generator().manual_seed(meta["inputs"]["seed"])

    def data(shape):
        return torch.randn(shape, generator=rng).bfloat16().double().requires_grad_()

    q, k, v = [data(x.shape) for x in shape_only(s)]
    dy = data((*q.shape[:-1], v.shape[-1])).detach()
    keep = torch.zeros((s["L_q"], s["L_kv"]), dtype=torch.bool)
    for i, row in enumerate(ids[0, 0]):
        keep[i, row[row != -1]] = True
    out = torch.empty_like(dy)
    lse = torch.empty(q.shape[:3], dtype=q.dtype)
    for start in range(0, s["L_q"], 16):
        r = slice(start, start + 16)
        scores = ((q[:, :, r] @ k[0, 0].T) / s["D_qk"] ** 0.5).masked_fill(~keep[r], -torch.inf)
        part = scores.softmax(-1) @ v[0, 0]
        part.backward(dy[:, :, r])
        out[:, :, r] = part.detach()
        lse[:, :, r] = scores.detach().logsumexp(-1)
    ref = (out, lse, q.grad, k.grad, v.grad)
    arrays = [x.detach().numpy() for x in (q, k, v)]
    for packing, width in (("head_packed", 64), ("hybrid", 64), ("hybrid", 48)):
        plan = plan_attention(*arrays, indices=ids, packing=packing, tile=(64, width))
        state = sparse_attention(*arrays, plan)
        for direction in ("q_outer", "kv_outer"):
            grad = sparse_attention_backward(*arrays, dy.numpy(), state, traversal=direction)
            errors = []
            for a, t in zip((state.out, state.lse, *grad), ref):
                expected = t.detach().numpy()
                errors.append(f"{np.max(np.abs(a-expected)):.3g}")
                np.testing.assert_allclose(a, expected, atol=1e-10, rtol=1e-10)
            print(meta["case_id"], packing, width, direction, "max abs O LSE dQ dK dV:", *errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--all-grads", action="store_true", help="also run full q124 and q548 autograd comparisons"
    )
    args = parser.parse_args()
    for count in (5, 124, 548):
        m, idx = load_case(f"text_flashinfer_dsa_q{count}", require_payloads=True)
        profile(m, idx)
        if count == 5 or args.all_grads:
            compare(m, idx)
