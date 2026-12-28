"""统一入口保留原始 metadata 和索引。逐行展开仅用于参考计算。"""
import hashlib
import json
from pathlib import Path

import jsonschema
import numpy as np
from history_blocks import generate as history_blocks
from case_variants import documents, materialize, rule_counts

ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = jsonschema.Draft202012Validator(json.loads((ROOT / "schema.json").read_text()))

def combine(node, k, pos):
    """递归求值一个规则组合。叶子返回布尔数组，组按 union 或 intersect 合并。

    causal_window 和 causal_sink 自带因果约束，沿用 1.1 的既有语义；
    document 只表示“同一篇文档”，需要因果时与 causal 取交集。
    """
    kind = node.get("kind")
    if kind == "causal":
        return k <= pos
    if kind == "band":
        return (k >= pos - node["left"]) & (k <= pos + node["right"])
    if kind == "causal_window":
        return (k <= pos) & (k > pos - node["width"])
    if kind == "causal_sink":
        return (k <= pos) & (k < node["count"])
    if kind == "bidirectional_spans":
        for s_pos, e_pos in node["spans"]:
            if s_pos <= pos < e_pos:
                return (k >= s_pos) & (k < e_pos)
        return np.zeros_like(k, dtype=bool)
    if kind in ("document", "within_document"):
        offsets = node["cu_seqlens"]
        index = np.searchsorted(offsets, pos, side="right") - 1
        start = offsets[index]
        same = (k >= start) & (k < offsets[index + 1])
        return same if kind == "document" else same & combine(node["rule"], k-start, pos-start)
    parts = [combine(child, k, pos) for child in node["components"]]
    merged = parts[0].copy()
    for part in parts[1:]:
        if node["combine_op"] == "union":
            merged |= part
        else:
            merged &= part
    return merged

def visible(m, indices, batch, head, row):
    s, mask = m["shape"], m["mask"]
    k = np.arange(s["L_kv"])
    pos = m["q_start"] + row
    if mask["family"] == "causal":
        match = k <= pos
    elif mask["family"] == "document_causal":
        offsets = mask["cu_seqlens"]
        start = offsets[np.searchsorted(offsets, pos, side="right") - 1]
        match = (k >= start) & (k <= pos)
    elif mask["family"] == "composite":
        match = combine(mask, k, pos)
    elif mask["family"] == "rule_3d" and mask["encoding"] == "parameters":
        gt, gh, gw = mask["grid_thw"]
        tt, th, tw = mask["tile_thw"]
        wt, wh, ww = mask["window_tiles_thw"]
        nt, nh, nw = gt // tt, gh // th, gw // tw
        tile_vol = tt * th * tw
        if mask["flatten_order"] == "tile_first_THW":
            q_tid = pos // tile_vol
            qt, rem = divmod(q_tid, nh * nw)
            qh, qw = divmod(rem, nw)
            k_tid = k // tile_vol
            kt = k_tid // (nh * nw)
            krem = k_tid % (nh * nw)
            kh = krem // nw
            kw = krem % nw
        else:
            qt, rem = divmod(pos, gh * gw)
            qh, qw = divmod(rem, gw)
            qt, qh, qw = qt // tt, qh // th, qw // tw
            kt = (k // (gh * gw)) // tt
            kh = ((k % (gh * gw)) // gw) // th
            kw = (k % gw) // tw
        lo_t = min(max(qt - wt // 2, 0), nt - wt)
        lo_h = min(max(qh - wh // 2, 0), nh - wh)
        lo_w = min(max(qw - ww // 2, 0), nw - ww)
        match = (
            (kt >= lo_t) & (kt < lo_t + wt)
            & (kh >= lo_h) & (kh < lo_h + wh)
            & (kw >= lo_w) & (kw < lo_w + ww)
        )
    elif mask["encoding"] == "survey_descriptor":
        raise NotImplementedError("该条目记录调研描述，尚未接入算子回放")
    else:
        axis = {"shared": 0, "query": head, "kv": head // (s["H_q"] // s["H_kv"])}[mask["head_axis"]]
        ids = indices[batch, axis, row]
        match = np.zeros(s["L_kv"], dtype=bool)
        if mask["index_unit"] == "block":
            match = np.isin(k // mask["block_size"], ids[ids >= 0])
            if mask["causal"]:
                match &= k <= pos
        else:
            match[ids[ids >= 0]] = True
    return match if mask["semantics"] == "visible" else ~match

def check_indices(m, indices):
    s, mask = m["shape"], m["mask"]
    if mask.get("coordinate") == "paged_kv_slot" and mask["causal"]:
        raise ValueError("paged_kv_slot 坐标不对应逻辑 token 位置，不能声明 causal=true")
    heads = {"shared": 1, "kv": s["H_kv"], "query": s["H_q"]}[mask["head_axis"]]
    expected = (s["B"], heads, s["L_q"], mask["topk"])
    if indices.shape != expected or indices.dtype.kind != "i" or indices.dtype.itemsize not in (4, 8):
        raise ValueError(f"indices 需要 {expected} 的 int32/int64，得到 {indices.shape} {indices.dtype}")
    for (batch, head, row) in np.ndindex(expected[:3]):
        raw = indices[batch, head, row]
        ids = raw[raw != -1]
        def fail(reason):
            raise ValueError(f"indices[{batch},{head},{row}] {reason}")
        size = mask.get("block_size", 1)
        limit = (s["L_kv"] + size - 1) // size
        if np.any((ids < 0) | (ids >= limit)):
            fail(f"超出 [0,{limit}) 或填充值 -1")
        if len(np.unique(ids)) != len(ids):
            fail("包含重复位置")
        if mask["order"] == "index_asc" and np.any(ids[1:] <= ids[:-1]):
            fail("有效索引未按升序排列")
        if mask["index_unit"] == "block":
            if mask["causal"] and np.any(ids * size > row + m["q_start"]):
                fail("因果块列表含完整未来块")
            if mask["empty_rows"] == "forbid" and not len(ids):
                fail("可见集合为空")
            continue
        n = len(ids) if mask["semantics"] == "visible" else s["L_kv"] - len(ids)
        if n == 0 and mask["empty_rows"] == "forbid":
            fail("有效可见集合为空")
        if mask["causal"]:
            pos = row + m["q_start"]
            future = np.count_nonzero(ids > pos)
            required = 0 if mask["semantics"] == "visible" else s["L_kv"] - pos - 1
            if future != required:
                fail("声明 causal 但存在可见的未来位置")

def load_case(case_id, require_payloads=False, root=ROOT, *, length=None, dtype=None):
    path = root / "metadata" / case_id / "meta.json"
    m = json.loads(path.read_text())
    VALIDATOR.validate(m)
    m = materialize(m, root, length, dtype)
    s = m["shape"]
    if m["case_id"] != case_id:
        raise ValueError("case_id 必须与目录名相同")
    if s["H_q"] % s["H_kv"] or m["q_start"] + s["L_q"] > s["L_kv"]:
        raise ValueError("需要 H_q 整除于 H_kv 的分组（H_q % H_kv == 0），且 query 位于 KV 范围内")
    mask = m["mask"]
    for doc in documents(mask):
        offsets = doc["cu_seqlens"]
        if offsets[0] != 0 or offsets[-1] != s["L_kv"] or any(a >= b for a, b in zip(offsets, offsets[1:])):
            raise ValueError("cu_seqlens 应从 0 严格递增至 L_kv")
    if "inputs" in m and m["inputs"]["dtype"] != m["dtype"]:
        raise ValueError("inputs.dtype 与算子输入精度不一致")
    if mask["encoding"] == "survey_descriptor":
        if require_payloads:
            raise NotImplementedError("该条目只有调研描述")
        return m, None
    if mask["family"] == "rule_3d" and mask["encoding"] == "parameters":
        gt, gh, gw = mask["grid_thw"]
        tt, th, tw = mask["tile_thw"]
        wt, wh, ww = mask["window_tiles_thw"]
        if gt % tt or gh % th or gw % tw:
            raise ValueError("rule_3d 的 grid_thw 必须能被 tile_thw 整除")
        nt, nh, nw = gt // tt, gh // th, gw // tw
        if wt > nt or wh > nh or ww > nw:
            raise ValueError("rule_3d 的 window_tiles_thw 不能超过 tile 网格尺寸")
        total_tokens = gt * gh * gw
        if s["L_q"] != total_tokens or s["L_kv"] != total_tokens:
            raise ValueError(f"rule_3d 要求 L_q == L_kv == {total_tokens}")
        if "visible_elements" in m["stats"]:
            expected = total_tokens * (wt * wh * ww) * (tt * th * tw)
            if m["stats"]["visible_elements"] != expected:
                raise ValueError(f"rule_3d visible_elements 应为 {expected}，得到 {m['stats']['visible_elements']}")
        return m, None
    if mask["family"] == "document_causal":
        offsets = mask["cu_seqlens"]
        if "visible_elements" in m["stats"]:
            expected = sum((max(0, min(b, m["q_start"]+s["L_q"])-a) *
                            (max(0, min(b, m["q_start"]+s["L_q"])-a)+1) -
                            max(0, min(b, m["q_start"])-a) * (max(0, min(b, m["q_start"])-a)+1))//2
                           for a,b in zip(offsets,offsets[1:]))
            if m["stats"]["visible_elements"] != expected:
                raise ValueError("visible_elements 与文档边界不一致")
    if mask["encoding"] == "generated":
        return m, history_blocks(m)
    if "payload" not in m:
        if mask["empty_rows"] == "forbid" and (mask["semantics"] == "masked" or mask["family"] == "composite"):
            if np.any(rule_counts(mask, s["L_kv"], m["q_start"], s["L_q"]) == 0):
                raise ValueError("可见集合为空")
        return m, None
    payload = root / ".cache" / case_id / "payload.npz"
    if not payload.exists():
        if require_payloads:
            raise ValueError(f"缺少 {payload}，来源 {m['payload']['uri']}")
        return m, None
    with payload.open("rb") as stream:
        # The payload contract also applies on Python 3.10, before file_digest.
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != m["payload"]["sha256"]:
            raise ValueError("payload.sha256 与附件内容不符")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            if data.files != ["indices"]:
                raise ValueError(f"附件应只含 indices，得到 {data.files}")
            indices = data["indices"]
    check_indices(m, indices)
    if "visible_elements" in m["stats"]:
        if mask["index_unit"] == "block":
            expected = sum(int(visible(m, indices, 0, 0, r).sum()) for r in range(s["L_q"]))
        else:
            listed = int(np.count_nonzero(indices[0, 0] != -1))
            expected = listed if mask["semantics"] == "visible" else s["L_q"] * s["L_kv"] - listed
        if m["stats"]["visible_elements"] != expected:
            raise ValueError(
                f"visible_elements 与索引附件不一致：元数据 {m['stats']['visible_elements']}，实际 {expected}"
            )
    return m, indices
