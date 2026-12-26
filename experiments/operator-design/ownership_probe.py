"""Replay exact backward for two task partitions of a fixed attention mask.

Run from the workspace root with OPENBLAS_NUM_THREADS=1. Input: the two
training-pair manifests in ascend-sparse-attn-bench/.cache/training.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

DEFAULT = (
    Path(__file__).resolve().parents[2] / "ascend-sparse-attn-bench/.cache/training"
)


def aligned(n):
    return (n + 15) // 16 * 16


def groups(n, size, cut):
    """Partition positions. Offset tests move boundaries, never the data."""
    order = np.arange(n)
    if cut == "wrap8":
        if n % size:
            raise ValueError("wrap control requires complete groups")
        order = np.roll(order, -8)
    if cut == "offset8":
        yield order[:8]
        order = order[8:]
    for i in range(0, len(order), size):
        yield order[i : i + size]


def tasks(keep, cu, window, g, owner, size, cut):
    """Rows are position-major within one KV head. Compact the opposite side."""
    if keep is not None:
        matrix = keep if owner == "Q" else keep.T
        n = len(keep) // g if owner == "Q" else keep.shape[1]
        for pos in groups(n, size, cut):
            fixed = (pos[:, None] * g + np.arange(g)).ravel() if owner == "Q" else pos
            band = matrix[fixed]
            other = np.flatnonzero(band.any(axis=0))
            fixed = fixed[band.any(axis=1)]
            if len(other):
                i, j = (fixed, other) if owner == "Q" else (other, fixed)
                yield i, j, keep[np.ix_(i, j)]
        return

    # Long causal windows: restart at documents; no dense 32K mask.
    for begin, end in zip(cu, cu[1:]):
        for left in range(begin, end, size):
            right = min(end, left + size)
            if owner == "Q":
                i = np.arange(left * g, right * g)
                j = np.arange(max(begin, left - window + 1), right)
            else:
                i = np.arange(left * g, min(end, right + window - 1) * g)
                j = np.arange(left, right)
            distance = i[:, None] // g - j
            yield i, j, (distance >= 0) & (distance < window)


def replay(data, scale, sample, owner, size, cut):
    bsz, hq, nq, d = data["q"].shape
    _, hk, nk, _ = data["k"].shape
    g, dv = hq // hk, data["v"].shape[-1]
    assert hq == g * hk
    count = edges = slots = largest = 0
    extra_q = extra_kv = peak_q = peak_kv = 0
    max_abs = np.zeros(3)
    for b in range(bsz):
        for h in range(hk):

            def rows(name):
                x = data[name][b, h * g : (h + 1) * g]
                return x.swapaxes(0, 1).reshape(nq * g, -1)

            q, do, o, lse = map(rows, ("q", "do", "o", "lse"))
            k, v = data["k"][b, h], data["v"][b, h]
            delta = (o * do).sum(axis=1, keepdims=True)
            grads = [np.zeros_like(x) for x in (q, k, v)]
            dq, dk, dv_out = grads
            keep = rows("keep") if "keep" in data else None
            seen = np.zeros_like(keep, dtype=np.uint8) if keep is not None else None
            qw, kw = np.zeros(nq * g, int), np.zeros(nk, int)
            for i, j, valid in tasks(
                keep, data.get("cu_seqlens"), sample.get("window"), g, owner, size, cut
            ):
                if seen is not None:
                    seen[np.ix_(i, j)] += valid
                area = aligned(len(i)) * aligned(len(j))
                slots += area
                largest = max(largest, area)
                count += 1
                edges += int(valid.sum())
                qw[i] += 1
                kw[j] += 1

                # Every fragment uses the original full-row normalization.
                a, u, c = q[i], do[i], k[j]
                logits = (a @ c.T) * scale - lse[i]
                logits[~valid] = -np.inf
                p = np.exp(logits)
                ds = scale * p * ((u @ v[j].T) - delta[i])
                dq[i] += ds @ c
                dk[j] += ds.T @ a
                dv_out[j] += p.T @ u

            if seen is not None:
                np.testing.assert_array_equal(seen, keep)
            assert (qw if owner == "Q" else kw).max() == 1
            extra_q += int(qw.sum() - np.count_nonzero(qw))
            extra_kv += int(kw.sum() - np.count_nonzero(kw))
            peak_q, peak_kv = max(peak_q, int(qw.max())), max(peak_kv, int(kw.max()))
            for idx, (actual, reference) in enumerate(
                zip(grads, (rows("dq"), data["dk"][b, h], data["dv"][b, h]))
            ):
                np.testing.assert_allclose(actual, reference, atol=1e-14, rtol=1e-10)
                max_abs[idx] = max(max_abs[idx], np.abs(actual - reference).max())

    if "visible_per_head" in sample:
        assert edges == sample["visible_per_head"] * hq * bsz
    return dict(
        case=Path(sample["file"]).stem,
        owner=owner,
        positions=size,
        cut=cut,
        tasks=count,
        edges=edges,
        padded_slots=slots,
        largest_slots=largest,
        extra_q_rows=extra_q,
        extra_kv_rows=extra_kv,
        extra_read_bytes=2 * (d + dv) * (extra_q + extra_kv),
        extra_grad_bytes=4 * (d * extra_q + (d + dv) * extra_kv),
        peak_dq=peak_q,
        peak_dkv=peak_kv,
        **{
            key: f"{err:.4e}"
            for key, err in zip(("dq_err", "dk_err", "dv_err"), max_abs)
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    args = parser.parse_args()
    writer = None
    for directory in (args.root, args.root / "packed"):
        manifest = json.loads((directory / "manifest.json").read_text())
        assert manifest["layout"] == "BHLD" and manifest["log_base"] == "e"
        for sample in manifest["samples"]:
            with np.load(directory / sample["file"], allow_pickle=False) as z:
                data = dict(z)
            plans = [(o, s, "aligned") for s in (16, 32, 64) for o in ("Q", "KV")]
            if sample.get("branch") in ("block", "token"):
                plans.extend(("KV", 16, cut) for cut in ("offset8", "wrap8"))
            for plan in plans:
                result = replay(data, manifest["scale"], sample, *plan)
                if writer is None:
                    writer = csv.DictWriter(
                        sys.stdout, result.keys(), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(result)


if __name__ == "__main__":
    main()
