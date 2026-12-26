"""离线确定性生成 MoBA 块级路由（selected_blocks）测试附件 .cache/text_moba_block_4k/payload.npz。

按 MoBA 块路由规则：对每个 64-token KV 块做均值池化得到块表征 K_gate，
每个 query 必选自身所在块，并在严格历史块中按点积得分选取 Top-(k-1) 块（k=16），
升序排列并补 -1 填充。
"""
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASE = "text_moba_block_4k"


def save_deterministic_npz(path: Path, arr: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    npy_bytes = buf.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zinfo = zipfile.ZipInfo("indices.npy", date_time=(1980, 1, 1, 0, 0, 0))
        zinfo.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(zinfo, npy_bytes)
    sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.replace(path)
    return sha


def generate_indices() -> tuple[np.ndarray, int]:
    B, H_kv, L, D = 1, 8, 4096, 128
    block_size = 64
    num_blocks = L // block_size  # 64
    topk = 16

    rng = np.random.default_rng(2026)
    q = rng.standard_normal((H_kv, L, D), dtype=np.float32)
    k = rng.standard_normal((H_kv, L, D), dtype=np.float32)
    k_gate = k.reshape(H_kv, num_blocks, block_size, D).mean(axis=2)  # [H_kv, 64, D]
    scores = np.einsum("hld,hnd->hln", q, k_gate)  # [H_kv, L, 64]

    indices = np.full((B, H_kv, L, topk), -1, dtype=np.int32)
    for h in range(H_kv):
        for r in range(L):
            cur_blk = r // block_size
            if cur_blk == 0:
                chosen = np.array([0], dtype=np.int32)
            elif cur_blk < topk:
                chosen = np.arange(cur_blk + 1, dtype=np.int32)
            else:
                hist_scores = scores[h, r, :cur_blk]
                top_hist = np.argpartition(hist_scores, -(topk - 1))[-(topk - 1):]
                chosen = np.sort(np.append(top_hist, cur_blk)).astype(np.int32)
            indices[0, h, r, :len(chosen)] = chosen

    # Exact visible elements for batch=0, head=0 under causal=True:
    # Each selected past block contributes block_size=64; cur_blk contributes (r % block_size) + 1.
    vis_h0 = 0
    for r in range(L):
        row = indices[0, 0, r]
        valid = row[row != -1]
        cur_blk = r // block_size
        past_cnt = int(np.count_nonzero(valid < cur_blk))
        vis_h0 += past_cnt * block_size + (r % block_size + 1)
    return indices, vis_h0


def build(root: Path = ROOT, write_meta: bool = False) -> Path:
    indices, vis_h0 = generate_indices()
    out = root / ".cache" / CASE / "payload.npz"
    sha = save_deterministic_npz(out, indices)
    if write_meta:
        meta = {
            "schema_version": "1.1",
            "case_id": CASE,
            "source": {
                "kind": "synthetic",
                "reference": "https://github.com/MoonshotAI/MoBA",
                "revision": "moba_block64_topk16_seed2026_v1",
            },
            "dtype": "bf16",
            "shape": {
                "B": 1,
                "H_q": 32,
                "H_kv": 8,
                "L_q": 4096,
                "L_kv": 4096,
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
                "coordinate": "logical_kv",
                "order": "index_asc",
                "head_axis": "kv",
                "invalid_index": -1,
                "topk": 16,
                "causal": True,
                "block_size": 64,
            },
            "stats": {
                "sparsity_baseline": "dense_q_by_kv",
                "visible_elements": vis_h0,
            },
            "payload": {
                "uri": f"fixture://{CASE}/payload.npz",
                "sha256": sha,
            },
            "inputs": {
                "seed": 2026,
                "distribution": "torch_cpu_standard_normal",
                "dtype": "bf16",
            },
            "purpose": "验证 MoBA 块级路由（selected_blocks, block_size=64, topk=16, head_axis=kv, causal=true）的分头动态选块与因果裁剪",
            "survey": {
                "scene": "动态内容稀疏（MoBA 块路由）",
                "source_rule": "按 MoBA 块均值池化点积 Top-k 规则（block_size=64, topk=16, 固定种子 2026）离线导出块索引；Q/K/V 本地生成。",
                "structure": "分 KV head（8 头）独立动态选块，每 query 必选自身块 + 最多 15 个历史块（因果裁剪）",
                "reproduce": "python datasets/build_moba_block_case.py",
            },
        }
        mp = root / "metadata" / CASE / "meta.json"
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--write-meta", action="store_true")
    args = ap.parse_args()
    p = build(write_meta=args.write_meta)
    print(f"Built {p}")
