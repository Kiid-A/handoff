import argparse
import json
import sys
from zipfile import BadZipFile

import survey_table
import scene_table
import jsonschema
from cases import ROOT, load_case, visible

def run(write_index, require_payloads):
    lines = ["# 算子用例", "", "| 用例 | 掩码 | 编码 | 来源 | Q × KV |", "|---|---|---|---|---|"]
    survey = []
    cases = {}
    files = sorted((ROOT / "metadata").rglob("meta.json"))
    if not files:
        raise ValueError("metadata 中没有用例")
    for path in files:
        case = path.parent.name
        try:
            if path.parent.parent != ROOT / "metadata":
                raise ValueError("路径应为 metadata/<case_id>/meta.json")
            m, indices = load_case(case, require_payloads)
        except jsonschema.ValidationError as e:
            raise ValueError(f"{case} {e.json_path}: {e.message}") from e
        except (ValueError, OSError, BadZipFile) as e:
            raise ValueError(f"{case}: {e}") from e
        status = "纯规则" if "payload" not in m else ("附件未检查" if indices is None else "附件通过")
        if m["mask"]["encoding"] == "generated":
            status = "现场生成索引"
        if m["mask"]["encoding"] == "survey_descriptor":
            status = "调研描述"
        if "survey" in m:
            survey.append(survey_table.table_row(m))
        cases[case] = m
        print(case, status)
        shape, mask = m["shape"], m["mask"]
        lines.append(f"| [{case}]({case}/meta.json) | {mask['family']} | {mask['encoding']} | {m['source']['kind']} | {shape['L_q']} × {shape['L_kv']} |")
    m, _ = load_case("text_reference_sinkwindow_8")
    if visible(m, None, 0, 0, 5).nonzero()[0].tolist() != [0, 3, 4, 5]:
        raise ValueError("固定样例 query 5 应看到 [0, 3, 4, 5]")
    target = ROOT / "metadata/README.md"
    result = "\n".join(lines) + "\n"
    survey_table.update(ROOT / "README.md", survey, write_index)
    scene_table.update(ROOT, cases, write_index)
    survey_table.update_variants(ROOT, cases, write_index)
    if write_index:
        target.write_text(result)
    elif not target.exists() or target.read_text() != result:
        raise ValueError("用例表已过期，请运行 python scripts/validate_schema.py --write-index")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-payloads", action="store_true")
    parser.add_argument("--write-index", action="store_true")
    args = parser.parse_args()
    try:
        run(args.write_index, args.require_payloads)
    except (ValueError, OSError) as e:
        sys.exit(str(e))
