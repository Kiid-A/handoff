"""核算测试用例的掩码统计、多粒度块分布、分头负载均衡、物理页读放大与反向遍历序判据。"""
import argparse
import json
from pathlib import Path

import numpy as np
from cases import ROOT, load_case, visible

MIB = 1024 ** 2
DEFAULT_CASES = [
    "text_flashinfer_dsa_q5",
    "text_flashinfer_dsa_q124",
    "text_flashinfer_dsa_q548",
    "text_flashinfer_gqa_paged16",
    "text_flashinfer_mla_ragged_3157",
    "text_mooncake_prefix_8k",
    "text_moba_block_4k",
    "video_svg_hetero_8k",
    "vlm_video_framebi_4k",
]


def kv_bytes_per_slot(meta: dict) -> int:
    """单 batch 全 KV head 下，读取 1 个 KV 槽位的理论字节数（按 BF16/FP16 2 字节计）。"""
    s = meta["shape"]
    elem_bytes = 2
    if meta["mask"].get("coordinate") == "paged_kv_slot" and s["D_qk"] == 576 and s["D_v"] == 512:
        return s["H_kv"] * s["D_qk"] * elem_bytes
    return s["H_kv"] * (s["D_qk"] + s["D_v"]) * elem_bytes


def _head_count(meta: dict) -> int:
    s, mask = meta["shape"], meta["mask"]
    ha = mask.get("head_axis", "shared")
    if ha == "kv":
        return s["H_kv"]
    if ha == "query":
        return s["H_q"]
    return 1


def block_3state(meta: dict, indices, bsz: int = 64, head_idx: int = 0) -> dict:
    """按 bsz×bsz 统计 Empty / Partial / Full 块分布与 KV 块 fan-in（被多少 Q 块命中）。"""
    s, mask = meta["shape"], meta["mask"]
    L_q, L_kv = s["L_q"], s["L_kv"]
    nb_q = (L_q + bsz - 1) // bsz
    nb_kv = (L_kv + bsz - 1) // bsz

    # Fast analytical path for rule_3d (tile_first_THW where tile_vol % bsz == 0)
    if mask["family"] == "rule_3d" and mask["encoding"] == "parameters":
        gt, gh, gw = mask["grid_thw"]
        tt, th, tw = mask["tile_thw"]
        wt, wh, ww = mask["window_tiles_thw"]
        tile_vol = tt * th * tw
        if mask["flatten_order"] == "tile_first_THW" and tile_vol % bsz == 0:
            total_blocks = nb_q * nb_kv
            vis_tiles = wt * wh * ww
            blks_per_tile = tile_vol // bsz
            full = nb_q * (vis_tiles * blks_per_tile)
            empty = total_blocks - full
            # Exact clamped 3D tile-window fan-in (separable 1D clamped windows)
            nt, nh, nw = gt // tt, gh // th, gw // tw
            def _axis_hits(n: int, w: int) -> np.ndarray:
                hits = np.zeros(n, dtype=np.int32)
                for i in range(n):
                    s0 = max(0, min(i - w // 2, n - w))
                    hits[s0 : s0 + w] += 1
                return hits
            ht, hh, hw = _axis_hits(nt, wt), _axis_hits(nh, wh), _axis_hits(nw, ww)
            avg_fanin = float(ht.mean() * hh.mean() * hw.mean() * blks_per_tile)
            max_fanin = int(ht.max() * hh.max() * hw.max() * blks_per_tile)
            return {
                "block_size": bsz,
                "total_blocks": total_blocks,
                "empty": empty,
                "partial": 0,
                "full": full,
                "non_empty_elems": full * bsz * bsz,
                "visible_elems": full * bsz * bsz,
                "kv_fanin_mean": avg_fanin,
                "kv_fanin_max": max_fanin,
            }

    # Fast exact path for document_causal
    if mask["family"] == "document_causal":
        cu = mask["cu_seqlens"]
        q_start = meta["q_start"]
        empty = partial = full = 0
        non_empty_elems = 0
        vis_total = 0
        kv_fanin = np.zeros(nb_kv, dtype=np.int32)
        for bq in range(nb_q):
            q0, q1 = bq * bsz, min((bq + 1) * bsz, L_q)
            dq = q1 - q0
            # Collect visible counts per bk for rows in [q0, q1)
            bk_counts = {}
            for r in range(q0, q1):
                pos = q_start + r
                idx = int(np.searchsorted(cu, pos, side="right")) - 1
                s_doc = cu[idx]
                # visible keys: [s_doc, pos]
                bk0, bk1 = s_doc // bsz, pos // bsz
                for bk in range(bk0, bk1 + 1):
                    lo = max(s_doc, bk * bsz)
                    hi = min(pos + 1, (bk + 1) * bsz)
                    if hi > lo:
                        bk_counts[bk] = bk_counts.get(bk, 0) + (hi - lo)
            for bk, c in bk_counts.items():
                k0, k1 = bk * bsz, min((bk + 1) * bsz, L_kv)
                cap = dq * (k1 - k0)
                vis_total += c
                non_empty_elems += cap
                kv_fanin[bk] += 1
                if c == cap:
                    full += 1
                else:
                    partial += 1
            empty += nb_kv - len(bk_counts)
        nz_fanin = kv_fanin[kv_fanin > 0]
        return {
            "block_size": bsz,
            "total_blocks": nb_q * nb_kv,
            "empty": empty,
            "partial": partial,
            "full": full,
            "non_empty_elems": non_empty_elems,
            "visible_elems": vis_total,
            "kv_fanin_mean": float(nz_fanin.mean()) if nz_fanin.size else 0.0,
            "kv_fanin_max": int(nz_fanin.max()) if nz_fanin.size else 0,
        }

    # Fast exact path for selected_blocks when block_size % bsz == 0 or bsz % block_size == 0
    if mask["family"] == "selected_blocks" and mask["semantics"] == "visible" and not mask["causal"]:
        m_bsz = mask["block_size"]
        axis = 0 if mask["head_axis"] == "shared" else head_idx
        arr = indices[0, axis]  # [L_q, topk]
        empty = partial = full = 0
        non_empty_elems = 0
        vis_total = 0
        kv_fanin = np.zeros(nb_kv, dtype=np.int32)
        for bq in range(nb_q):
            q0, q1 = bq * bsz, min((bq + 1) * bsz, L_q)
            dq = q1 - q0
            bk_counts = {}
            for r in range(q0, q1):
                ids = arr[r]
                ids = ids[ids >= 0]
                for bid in ids:
                    t0, t1 = int(bid) * m_bsz, min((int(bid) + 1) * m_bsz, L_kv)
                    for bk in range(t0 // bsz, (t1 - 1) // bsz + 1):
                        lo = max(t0, bk * bsz)
                        hi = min(t1, (bk + 1) * bsz)
                        if hi > lo:
                            bk_counts[bk] = bk_counts.get(bk, 0) + (hi - lo)
            for bk, c in bk_counts.items():
                k0, k1 = bk * bsz, min((bk + 1) * bsz, L_kv)
                cap = dq * (k1 - k0)
                vis_total += c
                non_empty_elems += cap
                kv_fanin[bk] += 1
                if c == cap:
                    full += 1
                else:
                    partial += 1
            empty += nb_kv - len(bk_counts)
        nz_fanin = kv_fanin[kv_fanin > 0]
        return {
            "block_size": bsz,
            "total_blocks": nb_q * nb_kv,
            "empty": empty,
            "partial": partial,
            "full": full,
            "non_empty_elems": non_empty_elems,
            "visible_elems": vis_total,
            "kv_fanin_mean": float(nz_fanin.mean()) if nz_fanin.size else 0.0,
            "kv_fanin_max": int(nz_fanin.max()) if nz_fanin.size else 0,
        }

    # General exact path (uses visible())
    q_head = head_idx * (s["H_q"] // s["H_kv"]) if mask.get("head_axis") == "kv" else head_idx
    empty = partial = full = 0
    non_empty_elems = 0
    vis_total = 0
    kv_fanin = np.zeros(nb_kv, dtype=np.int32)
    for bq in range(nb_q):
        q0, q1 = bq * bsz, min((bq + 1) * bsz, L_q)
        rows = np.stack([visible(meta, indices, 0, q_head, r) for r in range(q0, q1)], axis=0)
        dq = q1 - q0
        for bk in range(nb_kv):
            k0, k1 = bk * bsz, min((bk + 1) * bsz, L_kv)
            c = int(rows[:, k0:k1].sum())
            cap = dq * (k1 - k0)
            if c == 0:
                empty += 1
            elif c == cap:
                full += 1
                non_empty_elems += cap
                vis_total += c
                kv_fanin[bk] += 1
            else:
                partial += 1
                non_empty_elems += cap
                vis_total += c
                kv_fanin[bk] += 1
    nz_fanin = kv_fanin[kv_fanin > 0]
    return {
        "block_size": bsz,
        "total_blocks": nb_q * nb_kv,
        "empty": empty,
        "partial": partial,
        "full": full,
        "non_empty_elems": non_empty_elems,
        "visible_elems": vis_total,
        "kv_fanin_mean": float(nz_fanin.mean()) if nz_fanin.size else 0.0,
        "kv_fanin_max": int(nz_fanin.max()) if nz_fanin.size else 0,
    }


def paged_access_stats(meta: dict, indices, bsz: int = 64) -> dict | None:
    """针对 paged_kv_slot 用例核算物理页读放大（Q 块共享口径与逐行总量比）、每行页数与页内连续度。"""
    mask = meta["mask"]
    if mask.get("coordinate") != "paged_kv_slot" or indices is None:
        return None
    ps = mask.get("page_size", 64)
    arr = indices[0, 0]  # [L_q, topk]
    L_q = arr.shape[0]
    if mask["index_unit"] == "block":
        row_pages = [len(np.unique(arr[r][arr[r] >= 0])) for r in range(L_q)]
        all_pages = np.unique(arr[arr >= 0])
        return {
            "page_size": ps,
            "unique_pages_total": int(all_pages.size),
            "pages_per_row_mean": float(np.mean(row_pages)),
            "pages_per_row_max": int(np.max(row_pages)),
            "read_amplification": 1.0,
            "read_amplification_per_row": 1.0,
            "intra_page_contiguity": 1.0,
        }
    # token-level paged_kv_slot (e.g. DSA)
    row_pages = []
    row_page_slots = 0
    row_valid_slots = 0
    contigs = []
    all_pages = set()
    for r in range(L_q):
        ids = arr[r][arr[r] >= 0]
        if ids.size == 0:
            continue
        u_ids = np.unique(ids)
        u_pages = np.unique(u_ids // ps)
        all_pages.update(u_pages.tolist())
        row_pages.append(int(u_pages.size))
        row_page_slots += u_pages.size * ps
        row_valid_slots += u_ids.size
        s_ids = np.sort(u_ids)
        if s_ids.size > 1:
            same_page_adj = np.count_nonzero((np.diff(s_ids) == 1) & ((s_ids[1:] // ps) == (s_ids[:-1] // ps)))
            contigs.append(same_page_adj / (s_ids.size - 1))
        else:
            contigs.append(0.0)
    # Q-block shared page read amplification (union of pages * ps / union of unique slots)
    nb_q = (L_q + bsz - 1) // bsz
    qb_page_slots = 0
    qb_valid_slots = 0
    for bq in range(nb_q):
        sub = arr[bq * bsz : min((bq + 1) * bsz, L_q)]
        u_ids = np.unique(sub[sub >= 0])
        if u_ids.size == 0:
            continue
        u_pages = np.unique(u_ids // ps)
        qb_page_slots += u_pages.size * ps
        qb_valid_slots += u_ids.size
    return {
        "page_size": ps,
        "unique_pages_total": len(all_pages),
        "pages_per_row_mean": float(np.mean(row_pages)),
        "pages_per_row_max": int(np.max(row_pages)),
        "read_amplification": (qb_page_slots / qb_valid_slots) if qb_valid_slots > 0 else 0.0,
        "read_amplification_per_row": (row_page_slots / row_valid_slots) if row_valid_slots > 0 else 0.0,
        "intra_page_contiguity": float(np.mean(contigs)),
    }


def head_imbalance_stats(meta: dict, indices, bsz: int = 64) -> dict:
    """核算跨 head 的活跃块与可见元素均衡度。"""
    n_heads = _head_count(meta)
    if n_heads == 1:
        b0 = block_3state(meta, indices, bsz=bsz, head_idx=0)
        act = b0["partial"] + b0["full"]
        return {"n_index_heads": 1, "active_min": act, "active_max": act, "imbalance_ratio": 1.0}
    actives = []
    for h in range(n_heads):
        bh = block_3state(meta, indices, bsz=bsz, head_idx=h)
        actives.append(bh["partial"] + bh["full"])
    mn, mx = min(actives), max(actives)
    return {
        "n_index_heads": n_heads,
        "active_min": mn,
        "active_max": mx,
        "imbalance_ratio": (mx / mn) if mn > 0 else float("inf"),
    }


def analyze_case(case_id: str, bsz: int = 64, root: Path = ROOT) -> dict:
    meta, indices = load_case(case_id, require_payloads=True, root=root)
    s, mask = meta["shape"], meta["mask"]
    G = s["H_q"] // s["H_kv"]
    vis = meta["stats"]["visible_elements"]
    b3 = block_3state(meta, indices, bsz=bsz, head_idx=0)
    active_blocks = b3["partial"] + b3["full"]
    bps = kv_bytes_per_slot(meta)

    block_2d_mib = active_blocks * bsz * bps / MIB
    dense_2d_mib = b3["total_blocks"] * bsz * bps / MIB
    slot_gather_mib = (
        vis * bps / MIB
        if mask["family"] == "selected_tokens" and mask["semantics"] == "visible"
        else None
    )

    # Logical block size for backward traversal ratio G / B_k
    logical_bk = (
        mask["block_size"]
        if mask["family"] == "selected_blocks"
        else (1 if mask["family"] == "selected_tokens" else bsz)
    )
    g_over_bk = G / logical_bk
    bwd_pref = "Q-outer" if g_over_bk > 1.0 else "KV-outer"

    # Forward arithmetic intensity (FLOPs / KV bytes) under 2D block sharing
    flops = 2.0 * s["H_q"] * vis * (s["D_qk"] + s["D_v"])
    kv_bytes_2d = active_blocks * bsz * bps
    ai_2d = flops / kv_bytes_2d if kv_bytes_2d > 0 else 0.0

    return {
        "case_id": case_id,
        "G": G,
        "D_qk": s["D_qk"],
        "D_v": s["D_v"],
        "head_axis": mask.get("head_axis", "shared"),
        "visible_elements": vis,
        "element_density": vis / (s["L_q"] * s["L_kv"]),
        "blocks": b3,
        "in_block_fill": vis / b3["non_empty_elems"] if b3["non_empty_elems"] > 0 else 0.0,
        "bytes_per_slot": bps,
        "block_2d_mib": block_2d_mib,
        "dense_2d_mib": dense_2d_mib,
        "block_2d_vs_dense": block_2d_mib / dense_2d_mib,
        "slot_gather_mib": slot_gather_mib,
        "gather_vs_2d": (slot_gather_mib / block_2d_mib) if slot_gather_mib is not None else None,
        "ai_2d_flops_per_byte": ai_2d,
        "logical_bk": logical_bk,
        "g_over_bk": g_over_bk,
        "bwd_pref": bwd_pref,
        "paged": paged_access_stats(meta, indices, bsz=bsz),
        "head_balance": head_imbalance_stats(meta, indices, bsz=bsz),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*", default=DEFAULT_CASES)
    parser.add_argument("--block", type=int, default=64)
    parser.add_argument("--sweep", nargs="+", type=int, help="多块粒度扫描，例如 --sweep 16 32 64 128")
    parser.add_argument("--hw", action="store_true", help="输出面向硬件与算子设计的 4 维扩展指标")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.sweep:
        print(f"| 用例 ID | " + " | ".join(f"B={b} 活跃占比 / Full占比 / 填充率" for b in args.sweep) + " |")
        print("|---|" + "---:|" * len(args.sweep))
        for cid in args.cases:
            meta, indices = load_case(cid, require_payloads=True)
            cols = []
            for b in args.sweep:
                b3 = block_3state(meta, indices, bsz=b)
                act = b3["partial"] + b3["full"]
                act_pct = act / b3["total_blocks"] * 100
                full_pct = (b3["full"] / act * 100) if act > 0 else 0.0
                fill_pct = (b3["visible_elems"] / b3["non_empty_elems"] * 100) if b3["non_empty_elems"] > 0 else 0.0
                cols.append(f"{act_pct:.1f}% / {full_pct:.0f}% / {fill_pct:.1f}%")
            print(f"| `{cid}` | " + " | ".join(cols) + " |")
        return

    results = [analyze_case(cid, bsz=args.block) for cid in args.cases]
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return

    if args.hw:
        print("| 用例 ID | G (Dq/Dv) | 2D AI (F/B) | 跨Head不均 (min/max) | 页读放大 / 页内连续度 | 反向 G/Bk → 推荐 | KV Fan-in (均/最大) |")
        print("|---|---:|---:|---:|---:|---|---:|")
        for r in results:
            hb = r["head_balance"]
            hb_s = f"1.00× ({hb['active_min']})" if hb["n_index_heads"] == 1 else f"{hb['imbalance_ratio']:.2f}× ({hb['active_min']}/{hb['active_max']})"
            pg = r["paged"]
            pg_s = f"{pg['read_amplification']:.2f}× / {pg['intra_page_contiguity']:.1%}" if pg else "—"
            b = r["blocks"]
            print(
                f"| `{r['case_id']}` | {r['G']} ({r['D_qk']}/{r['D_v']}) | {r['ai_2d_flops_per_byte']:.1f} | "
                f"{hb_s} | {pg_s} | {r['g_over_bk']:.2f} → **{r['bwd_pref']}** | {b['kv_fanin_mean']:.1f} / {b['kv_fanin_max']} |"
            )
        return

    print(f"| 用例 ID | {args.block}×{args.block} 块分布 (E/P/F) | 块内填充率 | 2D 块共享 KV (MiB) | Dense 整块 KV (MiB) | 占 Dense | 逐 Query Gather (MiB) |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for r in results:
        b = r["blocks"]
        g = f"{r['slot_gather_mib']:.2f} ({r['gather_vs_2d']:.2f}×)" if r["slot_gather_mib"] is not None else "—"
        print(
            f"| `{r['case_id']}` | `{b['empty']} / {b['partial']} / {b['full']}` | "
            f"{r['in_block_fill']:.2%} | {r['block_2d_mib']:.2f} | {r['dense_2d_mib']:.2f} | "
            f"{r['block_2d_vs_dense']:.2%} | {g} |"
        )


if __name__ == "__main__":
    main()
