"""Ascend 950 GBSAG: gradient check first; optional synchronized ready-input timing.
Interface reference: ops-transformer 8768a14a3. No CPU fallback.
"""
import argparse
import csv
import importlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
from time import perf_counter_ns
import numpy as np
from check_inputs import CASES, read, require, verify

OPS = ("generic_block_sparse_attention_grad", "generic_block_sparse_attention_grad_metadata")
ROUTES = ("QSAG", "GSAG")


def environment():
    versions = dict(python=platform.python_version(), numpy=np.__version__)
    for mod in ("torch", "torch_npu", "cann_ops_transformer"):
        try:
            versions[mod] = importlib.metadata.version(mod)
        except importlib.metadata.PackageNotFoundError:
            versions[mod] = "no distribution metadata"
    return versions


def backend(device, record):
    import torch
    import torch_npu
    npu = torch_npu.npu
    npu.set_device(device)
    require(npu.current_device() == device, "selected device mismatch")
    torch.use_deterministic_algorithms(False)
    record["model"] = str(npu.get_device_name(device))
    record["deterministic_algorithms"] = torch.are_deterministic_algorithms_enabled()
    record["torch_npu"] = getattr(torch_npu, "__version__", record["versions"]["torch_npu"])
    ops = importlib.import_module("cann_ops_transformer")
    record["symbols"] = {key: callable(getattr(ops, key, None)) for key in OPS}
    require(all(record["symbols"].values()), "missing GBSAG or metadata symbol; check aclnn examples")
    return torch, npu, ops


def calls(ops, tensors, scale, p):
    idx, count = tensors[f"idx{p}"], tensors[f"count{p}"]
    args = [tensors[k] for k in ("q", "k", "v", "do", "o", "lse")]
    kw = dict(layout_q="BNSD", layout_kv="BNSD", layout_sparse_pattern=p,
              mask_mode=1, softmax_precision=0, win_left=-1, win_right=-1,
              residual_block_mode=1-p, is_consistent_topk=False)

    def metadata():
        return ops.generic_block_sparse_attention_grad_metadata(idx, count, 4, 1, 128, [1, 128], **kw)

    def backward(meta):
        return ops.generic_block_sparse_attention_grad(
            *args, idx, count, [1, 128], metadata=meta, attn_mask=None, softmax_scale=scale, **kw)
    return (metadata if p else None), backward


def errors(actual, ref):
    require(actual.shape == ref.shape, "gradient shape mismatch")
    invalid = int((~np.isfinite(actual)).sum())
    info = dict(nonfinite=invalid, shape=actual.shape, dtype=str(actual.dtype))
    if invalid:
        return info
    diff = np.abs(actual.astype(np.float64) - ref)
    at = np.unravel_index(diff.argmax(), diff.shape)
    info.update(max_abs=float(diff[at]), coord=list(map(int, at)),
                rel_l2=float(np.sqrt((diff**2).sum() / max((ref.astype(np.float64)**2).sum(), 1e-300))))
    return info


def measure(sync, fn):
    sync()
    start = perf_counter_ns()
    value = fn()
    sync()
    return value, (perf_counter_ns() - start) / 1000


def execute(a, result, save):
    if not a.probe:
        result["stage"] = "inputs"
        verify()
    result["stage"] = "backend"
    torch, npu, ops = backend(a.device, result)
    if a.probe:
        return "symbols_found"
    require("950" in result["model"], "device name does not identify a 950; check hardware and installed API")
    device = torch.device(f"npu:{a.device}")
    jobs, meta_jobs = {}, {}
    gated = a.max_abs is not None
    checks = result["checks"] = {}
    failed = []
    for name in CASES if a.extra else CASES[:2]:
        result["stage"] = name + "/transfer"
        z = read(name)
        t = {k: torch.from_numpy(z[k]).to(device) for k in z if k != "scale" and not k.endswith("_ref")}
        require(all(x.device == device for x in t.values()), "wrong input device")
        for p in ((1,) if name == "shared_stride8" else (0, 1)):
            key = name + "/" + ROUTES[p]
            chk = checks[key] = {}
            build, grad = calls(ops, t, float(z["scale"]), p)
            meta = None
            if build:
                result["stage"] = key + "/metadata"
                meta, chk["first_metadata_us"] = measure(npu.synchronize, build)
                chk["metadata_elements"] = meta.numel()
                require(meta.device == device and meta.dtype == torch.int32 and meta.numel() >= 336,
                        "metadata contract mismatch; check installed version")
                meta_jobs[key] = build
            jobs[key] = lambda fn=grad, m=meta: fn(m)
            result["stage"] = key + "/grad"
            outputs, chk["first_grad_us"] = measure(npu.synchronize, jobs[key])
            require(len(outputs) == 3, "expected dQ/dK/dV")
            for g, tensor in zip(("dq", "dk", "dv"), outputs):
                require(tensor.device == device and tensor.dtype == torch.float16, g + " device/dtype")
                metric = chk[g] = errors(tensor.detach().cpu().numpy(), z[g+"_ref"])
                if metric["nonfinite"] or (gated and (metric["max_abs"] > a.max_abs or metric["rel_l2"] > a.rel_l2)):
                    failed.append(key + "/" + g)
            save()
            del outputs
    if failed:
        result["failed"] = failed
        raise ValueError("gradient checks failed: " + ", ".join(failed))
    if not gated:
        return "metrics_only_no_threshold"
    if not a.bench:
        return "gradients_passed"
    result["stage"] = "timing"
    rng = random.Random(a.seed)
    with (a.out / "samples.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["phase", "round", "position", "case", "direction", "us"])
        for phase, work in (("ready", jobs), ("metadata", meta_jobs)):
            samples = {key: [] for key in work}
            for rep in range(-10, 50):
                order = list(work)
                rng.shuffle(order)
                for index, key in enumerate(order):
                    result["stage"] = phase + "/" + key
                    value, us = measure(npu.synchronize, work[key])
                    del value
                    if rep >= 0:
                        writer.writerow([phase, rep, index, *key.split("/"), us])
                        samples[key].append(us)
                f.flush()
            result[phase + "_us"] = {k: dict(n=len(v), median=float(np.median(v)), p90=float(np.percentile(v, 90)))
                                     for k, v in samples.items()}
            save()
    return "ready_and_metadata_measured"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True, help="allocated logical NPU id")
    parser.add_argument("--out", required=True, type=Path, help="new results directory")
    parser.add_argument("--probe", action="store_true", help="check device and Python symbols only")
    parser.add_argument("--extra", action="store_true", help="include striped16 and GSAG order-only case")
    parser.add_argument("--max-abs", type=float)
    parser.add_argument("--rel-l2", type=float)
    parser.add_argument("--criteria", help="source of both error limits")
    parser.add_argument("--bench", action="store_true", help="10 warmups and 50 timed rounds after passing")
    parser.add_argument("--seed", type=int, default=17)
    a = parser.parse_args()
    limits = (a.max_abs, a.rel_l2)
    if a.device < 0 or (a.probe and (a.bench or a.extra or any(v is not None for v in limits))):
        parser.error("expected a nonnegative device; --probe is a separate mode")
    if a.bench or a.criteria or any(v is not None for v in limits):
        if not a.criteria or not all(v is not None and math.isfinite(v) and v > 0 for v in limits):
            parser.error("give predeclared --max-abs, --rel-l2 and --criteria; otherwise omit --bench")
    a.out.mkdir(parents=True, exist_ok=False)
    result = dict(versions=environment(), args={k:v for k,v in vars(a).items() if k != "out"},
                  status="running", stage="init")

    def save():
        tmp = a.out / "run.tmp"
        tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
        tmp.replace(a.out / "run.json")
    save()
    try:
        result["status"] = execute(a, result, save)
        result["stage"] = "done"
    except Exception as exc:
        result.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        save()
        print(result["status"], result["stage"], "->", a.out / "run.json")


if __name__ == "__main__":
    main()
