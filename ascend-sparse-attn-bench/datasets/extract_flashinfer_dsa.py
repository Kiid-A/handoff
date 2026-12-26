"""从固定 commit 的 flashinfer-trace (dsa_paged) 按需拉取真实稀疏索引并校验后写入 .cache/。"""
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
BASE_URL = (
    f"https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace/resolve/{UPSTREAM_COMMIT}/"
    "blob/workloads/dsa_paged/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64/"
    "dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64_{uuid}.safetensors"
)

CASES = {
    "text_flashinfer_dsa_q5": "83f7e25b4be94aa193a7f1413722477c",
    "text_flashinfer_dsa_q124": "0c33f8bab91c4b18bb153c3afdd4494b",
    "text_flashinfer_dsa_q548": "53f91753a5954cbd860e0c5df61e9962",
}


def read_safetensors_sparse_indices(raw: bytes) -> np.ndarray:
    hlen = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hlen])
    info = hdr["sparse_indices"]
    if info["dtype"] != "I32":
        raise ValueError(f"期望 I32，得到 {info['dtype']}")
    start, end = info["data_offsets"]
    offset = 8 + hlen
    arr = np.frombuffer(raw[offset + start : offset + end], dtype="<i4").reshape(info["shape"])
    # 适配 bench schema: [B=1, H_index=1, L_q, topk]（保留原始 paged KV 槽位坐标，不做页表反查）
    return np.ascontiguousarray(arr[None, None, :, :], dtype="<i4")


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


def extract_case(case_id: str, verify_meta: bool = True) -> dict:
    uuid = CASES[case_id]
    meta_path = ROOT / "metadata" / case_id / "meta.json"
    expected_sha = None
    if verify_meta:
        meta = json.loads(meta_path.read_text())
        expected_sha = meta["payload"]["sha256"]

    url = BASE_URL.format(uuid=uuid)
    with urllib.request.urlopen(url, timeout=30) as resp:
        raw = resp.read()
    indices = read_safetensors_sparse_indices(raw)

    dest = ROOT / ".cache" / case_id / "payload.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        tmp_path = Path(tmp) / "payload.npz"
        digest = write_deterministic_npz(tmp_path, indices)
        if expected_sha is not None and digest != expected_sha:
            raise ValueError(
                f"{case_id} 摘要不符: 期望 {expected_sha}，实际 {digest}（上游 commit {UPSTREAM_COMMIT}）"
            )
        tmp_path.replace(dest)

    valid = indices[indices != -1]
    return {
        "case_id": case_id,
        "commit": UPSTREAM_COMMIT,
        "uuid": uuid,
        "shape": list(indices.shape),
        "npz_bytes": dest.stat().st_size,
        "sha256": digest,
        "visible_elements": int(valid.size),
        "min_valid": int(valid.min()),
        "max_valid": int(valid.max()),
        "path": str(dest),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*", default=list(CASES.keys()))
    parser.add_argument("--no-verify-meta", action="store_true", help="仅首次生成摘要时跳过 metadata 比对")
    args = parser.parse_args()
    for cid in args.cases:
        if cid not in CASES:
            raise ValueError(f"未知用例: {cid}")
        info = extract_case(cid, verify_meta=not args.no_verify_meta)
        print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
