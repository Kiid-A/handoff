"""从带 survey 字段的正式用例生成 README 表 2。"""

def table_row(m):
    s = m["shape"]
    survey = m["survey"]
    case = m["case_id"]
    shape = (f"{m['dtype'].upper()}，B={s['B']}，Hq/Hkv={s['H_q']}/{s['H_kv']}，"
             f"Q×KV={s['L_q']}×{s['L_kv']}，Dqk/Dv={s['D_qk']}/{s['D_v']}")
    stats = m["stats"]
    rate = "待测"
    if "visible_elements" in stats:
        v = stats["visible_elements"]
        rate = f"{1-v/(s['L_q']*s['L_kv']):.2%}（Full）"
        if m["mask"].get("head_axis") in ("kv", "query"):
            rate += "（第 0 头）"
        if m["mask"]["family"] == "document_causal":
            causal = s["L_q"]*(2*m["q_start"]+s["L_q"]+1)//2
            rate += f"，{1-v/causal:.2%}（Causal）"
    if "variants" in m:
        variants = m["variants"]
        shape += "（默认）；可选 " + "/".join(variants["dtypes"]) + "，长度见[分档表](docs/CASE_VARIANTS.md)"
        rate += "（默认档）"
    return "| " + " | ".join([case, survey["scene"], survey["source_rule"], survey["structure"],
        shape, rate, m["mask"]["encoding"], survey["reproduce"],
        f"[上游]({m['source']['reference']}) · [用例](metadata/{case}/meta.json)",m["purpose"]]) + " |"

def update(path, rows, write):
    text = path.read_text()
    start, tail = text.split("<!-- cases:start -->\n")
    _, end = tail.split("<!-- cases:end -->")
    header = "| 用例 ID | 场景 / 模态 | 来源（输入 / 规则） | 掩码结构 | 典型 Shape | 元素稀疏率 | 原始表示 | 获取 / 复现方式 | 上游 / 用例链接 | 要验证什么 |"
    body = "\n".join([header, "|" + "---|"*10, *rows])
    result = start + "<!-- cases:start -->\n" + body + "\n<!-- cases:end -->" + end
    if write:
        path.write_text(result)
    elif text != result:
        raise ValueError("首页表 2 已过期，请运行 --write-index")


def update_variants(root, cases, write):
    lines = ["# 按长度比较掩码", "",
             "每行按一个样本、一个 query head 计数。FP16 与 BF16 共享可见集合，但数值参考应使用对应精度的输入。", "",
             "| 用例 | Q × KV | 精度 | 可见元素数 | 跳过比例（Full） | 跳过比例（Causal） |",
             "|---|---:|---|---:|---:|---:|"]
    for case, meta in sorted(cases.items()):
        v = meta.get("variants")
        if not v:
            continue
        for length in v["lengths"]:
            q = 1 if v["layout"] == "last_query" else length
            start = length - q
            count = v["by_length"][str(length)]["visible_elements"]
            lines.append(f"| [{case}](../metadata/{case}/meta.json) | {q} × {length} | "
                         f"{', '.join(v['dtypes'])} | {count:,} | {1-count/(q*length):.2%} | "
                         f"{1-count/(q*(2*start+q+1)//2):.2%} |")
    target = root / "docs/CASE_VARIANTS.md"
    content = "\n".join(lines) + "\n"
    if write:
        target.write_text(content)
    elif not target.exists() or target.read_text() != content:
        raise ValueError("按长度统计表已过期，请运行 --write-index")
