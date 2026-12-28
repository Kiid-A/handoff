"""Long attention pairs: FineWeb lengths, byte inputs, no full L x L mask."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cases import load_case
from training_pairs import DEFAULT, OUTPUTS, SEED, dense, read_text

CASES = ("text_fineweb_doc_32k", "text_fineweb_docwindow_32k")


def rule(case):
    meta, _ = load_case(case)
    mask = meta["mask"]
    if mask["family"] == "document_causal":
        cu, width = mask["cu_seqlens"], meta["shape"]["L_kv"]
    else:
        doc, window = mask["components"]
        if (mask["combine_op"], doc["kind"], window["kind"]) != (
            "intersect",
            "document",
            "causal_window",
        ):
            raise ValueError("unexpected document/window rule")
        cu, width = doc["cu_seqlens"], window["width"]
    return np.array(cu, np.int32), width, meta["stats"]["visible_elements"]


def capture(case, raw, source, path):
    torch.manual_seed(SEED)
    cu, width, expected = rule(case)
    n = int(cu[-1])
    tokens = torch.tensor(list(raw[8192 : 8192 + n + 1]))
    if len(tokens) != n + 1:
        raise ValueError("source text too short for packed training")
    # Use identical initial parameters and targets for both masks.
    embed = torch.nn.Embedding(256, 64).double()
    proj = torch.nn.Linear(64, 92).double()
    head = torch.nn.Linear(48, 256).double()
    q, k, v = [
        x.T.reshape(1, h, -1, n).transpose(-1, -2)
        for x, h in zip(proj(embed(tokens[:-1])).split([64, 16, 12], -1), (4, 1, 1))
    ]
    for t in (q, k, v):
        t.retain_grad()
    labels = tokens[1:].clone()
    labels[cu[1:] - 1] = -100
    count = (labels != -100).sum()
    loss = edges = 0
    outputs = []
    # Detach at Q/K/V to release the per-slice softmax after each backward.
    dq, dk, dv = [torch.zeros_like(t) for t in (q, k, v)]
    for start, stop in zip(cu, cu[1:]):
        for i in range(start, stop, 128):
            end = min(i + 128, stop)
            left = max(start, i - width + 1)
            rows, cols = slice(i, end), slice(left, end)
            a, b, c = [
                t.detach().requires_grad_()
                for t in (q[:, :, rows], k[:, :, cols], v[:, :, cols])
            ]
            delta = torch.arange(i, end)[:, None] - torch.arange(left, end)
            keep = (delta >= 0) & (delta < width)
            edges += int(keep.sum())
            o, lse = dense(a, b, c, keep)
            logits = head(o[0].transpose(0, 1).flatten(1))
            ce = F.cross_entropy(logits, labels[rows], reduction="sum") / count
            ce.backward(inputs=(o, a, b, c, *head.parameters()))
            dq[:, :, rows] = a.grad
            dk[:, :, cols] += b.grad
            dv[:, :, cols] += c.grad
            outputs.append((o.detach(), lse.detach(), o.grad))
            loss += ce.item()
    torch.autograd.backward((q, k, v), (dq, dk, dv))
    if edges != expected:
        raise ValueError((edges, expected))
    out, lse, do = [torch.cat(t, dim=2) for t in zip(*outputs)]
    file = case + ".npz"
    np.savez_compressed(
        path / file,
        cu_seqlens=cu,
        **{
            key: t.detach().numpy()
            for key, t in dict(
                q=q, k=k, v=v, o=out, lse=lse, do=do, dq=q.grad, dk=k.grad, dv=v.grad
            ).items()
        }
    )
    return dict(
        file=file,
        case=case,
        source=source,
        step_id=0,
        layer_id=0,
        loss=loss,
        window=width,
        visible_per_head=edges,
        q_shape=list(q.shape),
        k_shape=list(k.shape),
        v_shape=list(v.shape),
    )


def verify(path, report_dir=None):
    report_dir = path if report_dir is None else report_dir
    from ascend_sparse_attn import (
        plan_attention,
        sparse_attention,
        sparse_attention_backward,
    )

    errors = {}
    for case in CASES:
        cu, width, _ = rule(case)
        with np.load(path / (case + ".npz"), allow_pickle=False) as z:
            data = dict(z)
        np.testing.assert_array_equal(cu, data["cu_seqlens"])
        q, k, v = (data[key] for key in ("q", "k", "v"))
        starts = np.repeat(cu[:-1], np.diff(cu))

        def predicate(b, h, i, j):
            return (j >= starts[i]) & (j <= i) & (j > i - width)

        plan = plan_attention(
            q, k, v, mask_mod=predicate, packing="hybrid", tile=(64, 64)
        )
        state = sparse_attention(q, k, v, plan)
        errors[case] = {}
        for order in ("q_outer", "kv_outer"):
            got = (
                state.out,
                state.lse,
                *sparse_attention_backward(q, k, v, data["do"], state, traversal=order),
            )
            for name, t in zip(OUTPUTS, got):
                np.testing.assert_allclose(
                    t,
                    data[name],
                    atol=1e-12,
                    rtol=1e-10,
                    equal_nan=False,
                    err_msg=case + " " + name,
                )
            errors[case][order] = {
                key: float(np.max(abs(x - data[key]))) for key, x in zip(OUTPUTS, got)
            }
            print(case, order, errors[case][order], flush=True)
        del state, plan
    (report_dir / "errors.json").write_text(json.dumps(errors, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "verify"))
    parser.add_argument("--text", type=Path)
    parser.add_argument("--dir", type=Path, default=DEFAULT / "packed")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "capture":
        raw, source = read_text(args.text)
        args.dir.mkdir(parents=True, exist_ok=True)
        manifest = dict(
            format="packed-pair-v1",
            layout="BHLD",
            scale=0.25,
            log_base="e",
            seed=SEED,
            dtype="float64",
            torch=torch.__version__,
            samples=[capture(case, raw, source, args.dir) for case in CASES],
        )
        (args.dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        verify(args.dir)
