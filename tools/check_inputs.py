"""Offline validation. NumPy only unless --reference is requested."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASES = ("shared", "interleaved", "striped16", "shared_stride8")


def require(ok, what):
    if not ok:
        raise ValueError(what)


def read(name):
    with np.load(ROOT / "fixtures" / (name + ".npz"), allow_pickle=False) as f:
        return dict(f)


def check(name, z, recalc=False):
    q, k = (1, 4, 2048, 128), (1, 1, 2048, 128)
    schema = {np.float16: dict(q=q, k=k, v=k, do=q, o=q),
              np.float32: dict(scale=(), lse=(1, 4, 2048, 1), dq_ref=q, dk_ref=k, dv_ref=k),
              np.int32: dict(idx0=(1, 1, 2048, 2), count0=(1, 1, 2048),
                             idx1=(1, 1, 16, 2048), count1=(1, 1, 16))}
    for typ, fields in schema.items():
        for field, shape in fields.items():
            a = z[field]
            require(a.shape == shape and a.dtype == typ and np.isfinite(a).all(),
                    f"{name}: bad shape/dtype/value of {field}")
    require(z["scale"] == np.float32(128 ** -0.5), "wrong scale")
    pos = np.arange(2048)
    block = pos // 128
    choice = dict(shared=block-8, shared_stride8=block-8, striped16=(pos//16)%8,
                  interleaved=pos%8)[name]
    unit = np.eye(16, dtype=bool)[block]
    unit[pos[1024:], choice[1024:]] = True
    visible = np.tril(np.repeat(unit, 128, axis=1))
    full = unit & (np.arange(16) < ((pos+1)//128)[:, None])
    for p, mat in enumerate((full, unit.T)):
        idx, count = z[f"idx{p}"][0, 0], z[f"count{p}"][0, 0]
        np.testing.assert_array_equal(count, mat.sum(1))
        for i, n in enumerate(count):
            expected = np.flatnonzero(mat[i])
            if p and name == "shared_stride8" and i < 8:
                expected[128:] = expected[128:].reshape(-1, 8).T.flatten()
            if not np.array_equal(idx[i, :n], expected):
                raise ValueError(f"{name}: idx{p} row {i} differs (tail/order/duplicate)")
    if recalc:
        sys.path.insert(0, str(ROOT / "experiments/operator-design"))
        import torch
        from cann_pair import reference
        torch.set_num_threads(1)
        ref = reference(visible, *(z[a] for a in ("q", "k", "v", "do")))
        for key, value in ref.items():
            # CPU library differences: allow FP16 rounding of O, small FP32 variance elsewhere.
            tol = 0.001 if key == "o" else 0.00002
            np.testing.assert_allclose(z[key], value, atol=tol, rtol=tol, err_msg=key)
    occ = visible.reshape(16,128,16,128).sum((1,3))
    runs = 0
    for row in z["idx1"][0, 0, :8, 128:256]:
        runs += 1 + np.count_nonzero(np.diff(row) != 1)
    summary = (visible.sum()*4, np.count_nonzero(occ), z["count0"].sum(), z["count1"].sum(), runs)
    return tuple(map(int, summary)), occ


def verify(recalc=False):
    with (ROOT / "fixtures/controls.csv").open() as f:
        table = {row[0]: tuple(map(int, row[1:])) for row in list(csv.reader(f))[1:]}
    base = read("shared")
    occ = {}
    for name in CASES:
        z = read(name)
        for key in base:
            if key in ("q","k","v","do","count0","count1","scale") or (name == "shared_stride8" and key != "idx1"):
                np.testing.assert_array_equal(z[key], base[key], err_msg=key)
        stats, occ[name] = check(name, z, recalc)
        require(stats == table[name], f"{name}: controls.csv differs")
        print(name, "OK: scores, active, idx0, idx1, runs =", stats, flush=True)
    np.testing.assert_array_equal(occ["striped16"], occ["interleaved"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", action="store_true", help="also recompute O/LSE and CPU FP32 gradients")
    verify(ap.parse_args().reference)
