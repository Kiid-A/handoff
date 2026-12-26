"""离线确定性生成视频 DiT SVG（Sparse VideoGen）头间异构稀疏用例 .cache/video_svg_hetero_8k/payload.npz。

按 SVG 范式（16 帧 × 512 token/帧 = 8192 token，block_size=64 共 128 块）：
- Spatial Heads（KV head 0..3）：仅关注当前帧内全部 8 个块（帧内块对角全双向，93.75% 稀疏）；
- Temporal Heads（KV head 4..7）：关注跨全部 16 帧的相同空间块位置（16 个离散条带块，87.50% 稀疏）。
检验算子对不同注意力头使用完全不同稀疏模式（Per-Head 异构稀疏）的支持。
"""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASE = "video_svg_hetero_8k"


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


def build(root: Path = ROOT, write_meta: bool = False) -> Path:
    n_frames = 16
    blocks_per_frame = 8  # 8 * 64 = 512 tokens/frame
    block_size = 64
    L = n_frames * blocks_per_frame * block_size  # 8192
    H_kv = 8
    topk = n_frames  # 16 (Temporal head sees 16 blocks; Spatial head sees 8 blocks + 8 padding -1)

    indices = np.full((1, H_kv, L, topk), -1, dtype=np.int32)
    for r in range(L):
        blk = r // block_size
        f_idx, s_idx = divmod(blk, blocks_per_frame)
        spatial_blks = np.arange(f_idx * blocks_per_frame, (f_idx + 1) * blocks_per_frame, dtype=np.int32)
        temporal_blks = np.arange(n_frames, dtype=np.int32) * blocks_per_frame + s_idx
        indices[0, 0:4, r, :blocks_per_frame] = spatial_blks
        indices[0, 4:8, r, :n_frames] = temporal_blks

    out = root / ".cache" / CASE / "payload.npz"
    sha = save_deterministic_npz(out, indices)
    # head 0 is Spatial head: every row sees 8 * 64 = 512 tokens -> 8192 * 512 = 4,194,304
    vis_h0 = L * blocks_per_frame * block_size

    if write_meta:
        meta = {
            "schema_version": "1.1",
            "case_id": CASE,
            "source": {
                "kind": "synthetic",
                "reference": "https://github.com/svg-project/Sparse-VideoGen",
                "revision": "svg_16f_512tok_spatial4_temporal4_v1",
            },
            "dtype": "bf16",
            "shape": {
                "B": 1,
                "H_q": 24,
                "H_kv": 8,
                "L_q": L,
                "L_kv": L,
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
                "topk": topk,
                "causal": False,
                "block_size": block_size,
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
                "seed": 47,
                "distribution": "torch_cpu_standard_normal",
                "dtype": "bf16",
            },
            "purpose": "验证视频扩散 DiT 中 SVG（Sparse VideoGen）头间异构稀疏：前 4 头为帧内块对角双向（Spatial），后 4 头为跨帧同位条带（Temporal）",
            "survey": {
                "scene": "视频生成（DiT SVG 头间异构）",
                "source_rule": "按 Sparse VideoGen（SVG）Spatial/Temporal 头分工规则（16 帧 × 512 token，块大小 64）离线生成分头块索引；Q/K/V 本地生成。",
                "structure": "KV head 0–3 帧内块对角双向（93.75% 稀疏），KV head 4–7 跨帧同空间位置条带（87.50% 稀疏），双向非因果",
                "reproduce": "python datasets/build_svg_video_case.py",
            },
        }
        mp = root / "metadata" / CASE / "meta.json"
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-meta", action="store_true")
    args = ap.parse_args()
    print(f"Built {build(write_meta=args.write_meta)}")
