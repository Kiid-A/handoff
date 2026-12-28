"""参数规则的长度档：在区间端点计数，不展开稠密注意力矩阵。"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "datasets"))
from fineweb_pack import boundaries


def documents(node):
    if node.get("family") == "document_causal" or node.get("kind") in ("document", "within_document"):
        yield node
    for child in node.get("components", []):
        yield from documents(child)


def rule_counts(mask, length, q_start, lq):
    """每个 query 的可见元素数；各叶子在本行内是半开区间。"""
    q = np.arange(q_start, q_start + lq)
    ends = []

    def compile_rule(node, origin=0):
        kind = node.get("kind", node.get("family"))
        if kind == "within_document":
            offsets = np.asarray(node["cu_seqlens"])
            return compile_rule(node["rule"], offsets[offsets.searchsorted(q, side="right")-1])
        if "components" in node:
            children = [compile_rule(child, origin) for child in node["components"]]
            op = np.logical_or if node["combine_op"] == "union" else np.logical_and
            def match(points):
                result = children[0](points)
                for child in children[1:]:
                    op(result, child(points), out=result)
                return result
            return match
        lo, hi = origin, q + 1
        if kind in ("document", "document_causal"):
            offsets = np.asarray(node["cu_seqlens"])
            doc = offsets.searchsorted(q, side="right") - 1
            lo = offsets[doc]
            if kind == "document":
                hi = offsets[doc + 1]
        elif kind == "band":
            lo = np.maximum(0, q - node["left"])
            hi = np.minimum(length, q + node["right"] + 1)
        elif kind == "causal_window":
            lo = np.maximum(origin, hi - node["width"])
        elif kind == "causal_sink":
            hi = np.minimum(hi, origin + node["count"])
        elif kind == "bidirectional_spans":
            lo = np.zeros_like(q)
            hi = np.zeros_like(q)
            for s_pos, e_pos in node["spans"]:
                in_span = (q >= s_pos) & (q < e_pos)
                lo = np.where(in_span, s_pos, lo)
                hi = np.where(in_span, e_pos, hi)
        elif kind != "causal":
            raise ValueError(f"当前规则不支持长度变体：{kind}")
        lo, hi = np.broadcast_to(lo, q.shape), np.broadcast_to(hi, q.shape)
        ends.extend((lo, hi))
        return lambda points: (points >= lo[:, None]) & (points < hi[:, None])

    match = compile_rule(mask)
    edges = np.sort(np.stack(ends, axis=1), axis=1)
    counts = (np.diff(edges, axis=1) * match(edges[:, :-1])).sum(axis=1)
    return counts if mask["semantics"] == "visible" else length - counts


def materialize(m, root, length=None, dtype=None):
    base, spec = m["shape"]["L_kv"], m.get("variants")
    L, dt = base if length is None else length, m["dtype"] if dtype is None else dtype
    if spec is None:
        if L != base or dt != m["dtype"]:
            raise ValueError("该用例没有声明所选长度或精度")
        return m
    lengths = spec["lengths"]
    if L not in lengths or base not in lengths or dt not in spec["dtypes"] or m["dtype"] not in spec["dtypes"]:
        raise ValueError("默认档或所选长度/精度未在 variants 中声明")
    if set(spec["by_length"]) != set(map(str, lengths)):
        raise ValueError("variants.by_length 必须覆盖且只覆盖声明的 lengths")
    if m.get("inputs", {}).get("dtype") != m["dtype"]:
        raise ValueError("variants 需要 inputs.dtype 与默认 dtype 一致")
    decode = spec["layout"] == "last_query"
    if (m["shape"]["L_q"], m["q_start"]) != ((1, base-1) if decode else (base, 0)):
        raise ValueError("默认 L_q 或 q_start 与 variants.layout 不符")
    docnodes = list(documents(m["mask"]))
    if bool(docnodes) == decode:
        raise ValueError("fineweb_prefix 需要文档边界；last_query 仅使用无文档边界的规则")
    rows = json.loads((root / "datasets/fineweb_lengths.json").read_text()) if docnodes else None
    for n in lengths:
        mask = copy.deepcopy(m["mask"])
        if docnodes:
            offsets = boundaries(rows, n)
            if n == base and any(node["cu_seqlens"] != offsets for node in docnodes):
                raise ValueError("默认档的文档边界不等于固定 FineWeb 长度表")
            for node in documents(mask):
                node["cu_seqlens"] = offsets
        start, lq = (n-1, 1) if decode else (0, n)
        counts = rule_counts(mask, n, start, lq)
        if mask["empty_rows"] == "forbid" and np.any(counts == 0):
            raise ValueError(f"长度 {n} 存在全空行")
        total = int(counts.sum())
        if spec["by_length"][str(n)]["visible_elements"] != total:
            raise ValueError(f"长度 {n} 的 visible_elements 应为 {total}")
        if n == base and m["stats"].get("visible_elements") != total:
            raise ValueError("默认 stats.visible_elements 与长度档不符")
        if n == L:
            selected = copy.deepcopy(m)
            selected["mask"] = mask
            selected["shape"].update(L_q=lq, L_kv=n)
            selected["q_start"] = start
            selected["dtype"] = selected["inputs"]["dtype"] = dt
            selected["stats"]["visible_elements"] = total
    return selected
