"""同一张表用于首页及报告；候选来源没有用例 ID。"""
import json


def render(root, cases):
    scenes = json.loads((root / "scenes.json").read_text())
    rows = ["| 场景 ID / 场景 | 阶段与代表方法 | 掩码与表示 | 来源及用例 |",
            "|---|---|---|---|"]
    ids, linked = set(), set()
    for scene in scenes:
        sid = scene["id"]
        if sid in ids:
            raise ValueError(f"重复场景 {sid}")
        ids.add(sid)
        sources = []
        for name, url, case in scene["sources"]:
            status = "候选"
            if case is not None:
                meta = cases.get(case)
                if not meta or meta["mask"]["family"] not in scene["families"]:
                    raise ValueError(f"{sid}: 用例 {case} 不存在或掩码族不匹配")
                if "survey" not in meta or meta["mask"]["encoding"] == "survey_descriptor":
                    raise ValueError(f"{sid}: 教学或描述条目不能作为正式用例")
                linked.add(case)
                label = "合成规则用例" if meta["source"]["kind"] == "synthetic" else "用例"
                status = f"{label}：`{case}`"
            sources.append(f"[{name}]({url})（{status}）")
        rows.append(f"| `{sid}` {scene['name']} | {scene['methods']} | {scene['representation']} | {'；'.join(sources)} |")
    missing = {case for case, meta in cases.items() if "survey" in meta} - linked
    if missing:
        raise ValueError(f"表 2 用例未在场景表关联：{sorted(missing)}")
    return "\n".join(rows)


def update(root, cases, write):
    table = render(root, cases)
    path = root / "README.md"
    text = path.read_text()
    before, tail = text.split("## 表 1　主流稀疏注意力场景\n\n")
    _, after = tail.split("\n\n## 表 2　")
    outputs = {path: before + "## 表 1　主流稀疏注意力场景\n\n" + table + "\n\n## 表 2　" + after,
               root / "docs/SCENE_TABLE.md": "# 稀疏注意力场景、表示与数据来源\n\n" + table + "\n"}
    for path, content in outputs.items():
        if write:
            path.write_text(content)
        elif not path.exists() or path.read_text() != content:
            raise ValueError(f"{path.name} 场景表过期，请运行 --write-index")
