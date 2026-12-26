"""从固定 commit 的 flashinfer-trace (gqa_paged) 按需拉取真实 SGLang 分页物理页表并写入 .cache/。"""
import argparse
import hashlib
import json
import struct
import urllib.request
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "da915083d4c7c5e61aa3005e3d17ae488e0fc71c"
CASE = "text_flashinfer_gqa_paged16"
UUID = "10f99e8b-f0dc-4fde-a067-b5d16da46541"
URL = (
    f"https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace/resolve/{UPSTREAM_COMMIT}/"
    "blob/workloads/gqa_paged/gqa_paged_decode_h16_kv2_d128_ps64/"
    f"gqa_paged_decode_h16_kv2_d128_ps64_{UUID}.safetensors"
)


def read_safetensors(raw: bytes) -> dict[str, np.ndarray]:
    hlen = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hlen])
    out = {}
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        s, e = info["data_offsets"]
        out[k] = np.frombuffer(raw[8 + hlen + s : 8 + hlen + e], dtype="<i4").reshape(info["shape"])
    return out


def write_deterministic_npz(path: Path, indices: np.ndarray) -> str:
    buf = BytesIO()
    np.lib.format.write_array(buf, indices, version=(1, 0), allow_pickle=False)
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as zf:
        zinfo = ZipInfo("indices.npy", date_time=(1980, 1, 1, 0, 0, 0))
        zinfo.compress_type = ZIP_DEFLATED
        zinfo.create_system = 3
        zf.writestr(zinfo, buf.getvalue())
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def extract(write_meta: bool = False) -> dict:
    with urllib.request.urlopen(URL, timeout=30) as resp:
        raw = resp.read()
    tensors = read_safetensors(raw)
    indptr = tensors["kv_indptr"]
    kv_indices = tensors["kv_indices"]
    batch = len(indptr) - 1  # 16
    lens = np.diff(indptr)
    topk = int(lens.max())  # 60
    num_pages = 11059
    page_size = 64

    # [B=1, H_index=1, L_q=batch, topk]：每行记录该并发请求占用的真实物理页号
    arr = np.full((1, 1, batch, topk), -1, dtype="<i4")
    for r in range(batch):
        pages = kv_indices[indptr[r] : indptr[r + 1]]
        arr[0, 0, r, : len(pages)] = pages

    dest = ROOT / ".cache" / CASE / "payload.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    meta_path = ROOT / "metadata" / CASE / "meta.json"
    expected_sha = None if write_meta else json.loads(meta_path.read_text())["payload"]["sha256"]

    with TemporaryDirectory(dir=dest.parent) as tmp:
        tmp_path = Path(tmp) / "payload.npz"
        digest = write_deterministic_npz(tmp_path, arr)
        if expected_sha is not None and digest != expected_sha:
            raise ValueError(f"{CASE} 摘要不符: 期望 {expected_sha}，实际 {digest}")
        tmp_path.replace(dest)

    vis = int(lens.sum()) * page_size
    if write_meta:
        meta = {
            "schema_version": "1.1",
            "case_id": CASE,
            "source": {
                "kind": "upstream_fixture",
                "reference": f"https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace/blob/{UPSTREAM_COMMIT}/workloads/gqa_paged/gqa_paged_decode_h16_kv2_d128_ps64.jsonl",
                "revision": f"commit:{UPSTREAM_COMMIT}; uuid:{UUID}",
            },
            "dtype": "bf16",
            "shape": {
                "B": 1,
                "H_q": 16,
                "H_kv": 2,
                "L_q": batch,
                "L_kv": num_pages * page_size,
                "D_qk": 128,
                "D_v": 128,
            },
            "q_start": 0,
            "mask": {
                "family": "selected_blocks",
                "encoding": "npz",
                "semantics": "visible",
                "empty_rows": "forbid",
                "index_unit": "block",
                "coordinate": "paged_kv_slot",
                "page_size": page_size,
                "order": "unsorted",
                "head_axis": "shared",
                "invalid_index": -1,
                "topk": topk,
                "causal": False,
                "block_size": page_size,
            },
            "stats": {
                "sparsity_baseline": "dense_q_by_kv",
                "visible_elements": vis,
            },
            "payload": {
                "uri": f"fixture://{CASE}/payload.npz",
                "sha256": digest,
            },
            "inputs": {
                "seed": 29,
                "distribution": "torch_cpu_standard_normal",
                "dtype": "bf16",
            },
            "purpose": "来自 FlashInfer-Trace (SGLang) 真实 16 并发 GQA 分页 Decode 物理页表（11059 页池中离散抓取 44~60 页/请求），检验在线服务分页 KV 碎片与非连续块 Gather",
            "survey": {
                "scene": "在线服务 / 分页 KV 碎片（GQA Paged）",
                "source_rule": "物理页号 kv_indices 直接取自 FlashInfer gqa_paged_decode_h16_kv2_d128_ps64 上游 workload（uuid 10f99e8b, batch=16）；Q/K/V 本地生成。",
                "structure": "16 个并发 Decode 请求在 11,059 页（707,776 槽）物理 KV 池中离散抓取 824 页（每请求 44~60 页）",
                "reproduce": "python datasets/extract_flashinfer_gqa_paged.py",
            },
        }
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")

    return {"case_id": CASE, "sha256": digest, "visible_elements": vis, "npz_bytes": dest.stat().st_size}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-meta", action="store_true")
    args = ap.parse_args()
    print(json.dumps(extract(write_meta=args.write_meta), ensure_ascii=False))
