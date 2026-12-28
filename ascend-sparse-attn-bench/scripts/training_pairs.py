"""Capture one-layer training steps and replay the attention VJP on CPU."""
import argparse
import csv
from importlib.metadata import distribution, version
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cases import ROOT, load_case, visible

B, H, HK, N, D, DV = 2, 4, 2, 256, 16, 12
BLOCK = 16
SEED = 17
CAPTURE = (0, 7)
DEFAULT = ROOT / ".cache" / "training"
OUTPUTS = ("o", "lse", "dq", "dk", "dv")


def dense(q, k, v, keep):
    group = q.size(1) // k.size(1)
    scores = q @ k.repeat_interleave(group, 1).transpose(-1, -2) / q.size(-1) ** 0.5
    if not keep.any(-1).all():
        raise ValueError("empty row in training sample")
    scores = scores.masked_fill(~keep, -torch.inf)
    return scores.softmax(-1) @ v.repeat_interleave(group, 1), scores.logsumexp(-1)


@torch.no_grad()
def selection(q, k, unit):
    # The current chunk is compulsory. Only completed earlier chunks compete.
    queries = q.unflatten(1, (HK, H // HK)).mean(2)
    keys = k.unflatten(2, (-1, unit)).mean(3)
    score = queries @ keys.transpose(-1, -2)
    here = (torch.arange(N) // unit)[:, None]
    score.masked_fill_(torch.arange(N // unit) >= here, -torch.inf)
    values, ids = score.topk(3 if unit == BLOCK else 23)
    ids = torch.cat(
        (here.expand(B, HK, N, 1), ids.masked_fill(~values.isfinite(), -1)), -1
    )
    cols = torch.arange(N)
    keep = (ids[..., None] == cols // unit).any(-2) & (cols <= cols[:, None])
    return keep.repeat_interleave(H // HK, 1), ids.int()


def video_data():
    from sklearn.datasets import load_digits

    images = (
        torch.tensor(
            load_digits().images[: B * 4 * (CAPTURE[-1] + 1)], dtype=torch.float64
        )
        / 16
    )
    # [step,b,t,h,w] -> tile-first (2,4,4), then coordinates inside each tile.
    targets = (
        images.reshape(-1, B, 2, 2, 2, 4, 2, 4)
        .permute(0, 1, 2, 4, 6, 3, 5, 7)
        .reshape(-1, B, N)
    )
    meta, ids = load_case("video_fastvideo_sta_small")
    mask = np.stack([visible(meta, ids, 0, 0, i) for i in range(N)])
    return targets, torch.from_numpy(mask)


def train(mode, data, outdir, source):
    torch.manual_seed(SEED)
    video = mode == "sta"
    modules = nn.ModuleDict(
        {
            "input": nn.Linear(1, 64) if video else nn.Embedding(256, 64),
            "project": nn.Linear(64, H * D + HK * (D + DV)),
            "output": nn.Linear(H * DV, 1 if video else 256),
            "gates": nn.Linear(64, H * 3),
        }
    ).double()
    optimizer = torch.optim.AdamW(modules.parameters(), lr=0.003)
    j = torch.arange(N)
    i = j[:, None]
    spans = torch.tensor([[0, 57, 142, 256], [0, 1, 128, 256]])
    doc = (j[None, :, None] >= spans[:, None, 1:]).sum(-1)
    for step in range(CAPTURE[-1] + 1):
        optimizer.zero_grad(set_to_none=True)
        if video:
            target = data[0][step]
            x = modules["input"]((target + torch.randn_like(target) * 0.2)[..., None])
        else:
            sample = data[step]
            target = sample[:, 1:]
            x = modules["input"](sample[:, :-1])
        q, k, v = [
            t.reshape(B, N, heads, -1).transpose(1, 2)
            for t, heads in zip(
                modules["project"](x).split([H * D, HK * D, HK * DV], -1), (H, HK, HK)
            )
        ]
        saved = []

        def attend(branch, keep, ids=None, unit=None, keys=k, values=v):
            # A separate graph edge per branch gives a branch-local derivative.
            a, b, c = (t.clone() for t in (q, keys, values))
            keep = keep.expand(B, H, N, b.size(2))
            o, lse = dense(a, b, c, keep)
            if step in CAPTURE:
                for t in (a, b, c, o):
                    t.retain_grad()
                saved.append((branch, a, b, c, o, lse, keep, ids, unit))
            return o

        if mode == "document":
            keep = (doc[:, :, None] == doc[:, None, :]) & (j <= i)
            result = attend(mode, keep[:, None])
        elif video:
            result = attend(mode, data[1])
        elif mode == "token":
            keep, ids = selection(q, k, 1)
            result = attend(mode, keep, ids, 1)
        elif mode == "gated":
            keep, ids = selection(q, k, BLOCK)
            selected = attend("block", keep, ids, BLOCK)
            window = attend("window", (j <= i) & (j > i - 32))

            # Mean of complete blocks plus a learned-input-independent zero sentinel.
            def pool(t):
                return F.pad(t.unflatten(2, (-1, BLOCK)).mean(3), (0, 0, 1, 0))

            compressed = attend(
                "pooled",
                torch.arange(N // BLOCK + 1) <= (i + 1) // BLOCK,
                keys=pool(k),
                values=pool(v),
            )
            gate = modules["gates"](x).reshape(B, N, H, 3).transpose(1, 2).softmax(-1)
            result = (
                torch.stack((selected, window, compressed), -1) * gate[..., None, :]
            ).sum(-1)
        else:
            raise ValueError(mode)
        logits = modules["output"](result.transpose(1, 2).flatten(2))
        if video:
            loss = F.mse_loss(logits.squeeze(-1), target)
        else:
            labels = target.clone()
            if mode == "document":
                labels.scatter_(1, spans[:, 1:] - 1, -100)
            loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        loss.backward()
        for branch, a, b, c, o, lse, keep, ids, unit in saved:
            file = f"{mode}_{branch}_{step:02}.npz"
            tensors = dict(
                q=a,
                k=b,
                v=c,
                o=o,
                lse=lse,
                do=o.grad,
                dq=a.grad,
                dk=b.grad,
                dv=c.grad,
                keep=keep,
            )
            if ids is not None:
                tensors["indices"] = ids
            if mode == "document":
                tensors["cu_seqlens"] = spans.int()
            np.savez_compressed(
                outdir / file,
                **{name: t.detach().numpy() for name, t in tensors.items()},
            )
            yield dict(
                file=file,
                model=mode,
                branch=branch,
                source=source,
                layer_id=0,
                step_id=step,
                loss=loss.item(),
                q_shape=list(a.shape),
                k_shape=list(b.shape),
                v_shape=list(c.shape),
                index_unit={None: None, 1: "token", BLOCK: "block"}[unit],
                index_width=unit,
            )
        optimizer.step()


def read_text(text):
    if text is None:
        dist = distribution("apache-tvm-ffi")
        text = dist.locate_file(
            "tvm_ffi/3rdparty/libbacktrace/Isaac.Newton-Opticks.txt"
        )
        source = f"Opticks; libbacktrace via apache-tvm-ffi {dist.version}"
    else:
        source = f"user text: {text.name}"
    return text.read_bytes(), source


def capture(path, text):
    path.mkdir(parents=True, exist_ok=True)
    raw, source = read_text(text)
    count = (CAPTURE[-1] + 1) * B * (N + 1)
    if len(raw) < 8192 + count:
        raise ValueError(f"need at least {8192+count} bytes")
    tokens = torch.tensor(list(raw[8192 : 8192 + count])).reshape(-1, B, N + 1)
    items = []
    for mode in ("document", "token", "gated"):
        items.extend(train(mode, tokens, path, source))
    items.extend(
        train(
            "sta",
            video_data(),
            path,
            f"sklearn {version('scikit-learn')} load_digits; synthetic frames",
        )
    )
    manifest = dict(
        format="attention-pair-v1",
        seed=SEED,
        torch=torch.__version__,
        dtype="float64",
        layout="BHLD",
        scale=D**-0.5,
        log_base="e",
        samples=items,
    )
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def task_counts(plan, keep):
    """Count planned reads, and only non-masked contributions to each KV."""
    writers = np.zeros(plan.k_shape[:3], dtype=np.int32)
    slots = area = visible = 0
    nq = plan.q_shape[2]
    for task in plan.tasks:
        h, i = np.divmod(task.rows[:, None], nq)
        for tile in task.tiles:
            cols = tile.cols
            mask = keep[task.batch, h, i, cols]
            if not (
                mask.all() if tile.keep is None else np.array_equal(tile.keep, mask)
            ):
                raise ValueError("plan changes visibility")
            writers[task.batch, task.kv_head, cols] += mask.any(0)
            visible += np.count_nonzero(mask)
            slots += len(cols)
            area += mask.size
    if visible != np.count_nonzero(keep):
        raise ValueError("incorrect number of visible positions")
    return dict(
        packing=plan.packing,
        tasks=len(plan.tasks),
        planned_KV_rows=slots,
        score_area=area,
        useful_fraction=round(visible / area, 6),
        contributing_tasks_max=int(writers.max()),
    )


def replay(item, data, dtype, counts):
    from ascend_sparse_attn import (
        plan_attention,
        sparse_attention,
        sparse_attention_backward,
    )

    q, k, v, do = [
        torch.from_numpy(data[name]).to(dtype).double()
        for name in ("q", "k", "v", "do")
    ]
    keep = data["keep"]
    # Round the *inputs*, freeze the graph, regenerate references for that dtype.
    for t in (q, k, v):
        t.requires_grad_()
    out, lse = dense(q, k, v, torch.from_numpy(keep))
    ref = [
        a.detach().numpy() for a in (out, lse, *torch.autograd.grad(out, (q, k, v), do))
    ]
    if dtype == torch.float64:
        for name, a in zip(OUTPUTS, ref):
            np.testing.assert_allclose(
                a, data[name], rtol=1e-10, atol=1e-12, equal_nan=False, err_msg=name
            )
    q, k, v, do = (x.detach().numpy() for x in (q, k, v, do))
    if item["index_unit"]:
        opts = dict(
            indices=data["indices"],
            index_unit=item["index_unit"],
            mask_mod=lambda b, h, i, j: j <= i,
        )
        if item["index_unit"] == "block":
            opts["block_size"] = item["index_width"]
    elif item["model"] == "document":
        cu = data["cu_seqlens"]

        def doc(b, h, i, j):
            return (j <= i) & (
                np.searchsorted(cu[b], j, "right") == np.searchsorted(cu[b], i, "right")
            )

        opts = dict(mask_mod=doc)
    else:
        opts = dict(mask_mod=lambda b, h, i, j: keep[b, h, i, j])
    by_packing = {}
    for packing in ("hybrid", "head_packed", "seq_driven"):
        errors = by_packing[packing] = {}
        plan = plan_attention(q, k, v, packing=packing, tile=(64, 64), **opts)
        if dtype == torch.float64:
            counts.append(dict(file=item["file"], **task_counts(plan, keep)))
        state = sparse_attention(q, k, v, plan)
        for order in ("q_outer", "kv_outer"):
            got = (
                state.out,
                state.lse,
                *sparse_attention_backward(q, k, v, do, state, traversal=order),
            )
            errors[order] = {}
            for name, a, b in zip(OUTPUTS, got, ref):
                if not np.isfinite(a).all():
                    raise ValueError(f"non-finite {name}")
                np.testing.assert_allclose(
                    a,
                    b,
                    rtol=1e-10,
                    atol=1e-12,
                    equal_nan=False,
                    err_msg=f"{item['file']} {order} {name}",
                )
                errors[order][name] = float(np.max(np.abs(a - b)))
    return by_packing


def verify(path, report_dir=None):
    report_dir = path if report_dir is None else report_dir
    manifest = json.loads((path / "manifest.json").read_text())
    items = manifest["samples"]
    expected = {
        (b, s)
        for b in ("document", "token", "block", "window", "pooled", "sta")
        for s in CAPTURE
    }
    if (
        len(items) != len(expected)
        or {(x["branch"], x["step_id"]) for x in items} != expected
    ):
        raise ValueError("incomplete training collection")
    report = {}
    counts = []
    for item in items:
        with np.load(path / item["file"], allow_pickle=False) as z:
            inputs = dict(z)
        report[item["file"]] = {
            str(dt): replay(item, inputs, dt, counts)
            for dt in (torch.float64, torch.float16, torch.bfloat16)
        }
    with (report_dir / "plans.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=counts[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(counts)
    (report_dir / "errors.json").write_text(json.dumps(report, indent=2) + "\n")
    for name in OUTPUTS:
        print(
            name,
            max(
                o[name]
                for sample in report.values()
                for dt in sample.values()
                for packing in dt.values()
                for o in packing.values()
            ),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["capture", "verify"])
    ap.add_argument(
        "--text", type=Path, help="local source for capture; default: bundled Opticks"
    )
    ap.add_argument("--dir", type=Path, default=DEFAULT)
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.action == "capture":
        capture(args.dir, args.text)
    else:
        verify(args.dir)
