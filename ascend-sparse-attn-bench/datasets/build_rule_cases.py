"""Generate paired packed-prefill cases and an attention-sink decode case."""
import json
from pathlib import Path

from fineweb_pack import DEFAULT, boundaries


ROOT = Path(__file__).resolve().parents[1]
LENGTHS = [4096, 8192, 16384, 32768, 131072]
WINDOW = 1024
SINK = 4
REV = "9bb295ddab0e05d785b879661af7260fed5140fc"
REBUILD = "python datasets/build_rule_cases.py"


def packed_count(offsets, window):
    total = 0
    for a, b in zip(offsets, offsets[1:]):
        n = b - a
        w = min(n, window)
        total += w * (w + 1) // 2 + (n - w) * w
    return total


def make_cases(rows):
    offsets = {n: boundaries(rows, n) for n in LENGTHS}
    for mode in ("global", "local", "decode"):
        decode = mode == "decode"
        size = 131072 if decode else 32768
        doc = offsets[32768]
        mask = dict(semantics="visible", empty_rows="forbid")
        if decode:
            case_id = "text_streaming_sinkwindow_128k"
            source = dict(kind="synthetic", reference="https://arxiv.org/abs/2309.17453", revision="arXiv:2309.17453v1; rule-v1")
            mask.update(family="composite", encoding="parameters", combine_op="union",
                        components=[dict(kind="causal_sink", count=SINK),
                                    dict(kind="causal_window", width=WINDOW)])
            survey = dict(scene="文本 / 长上下文单步生成", source_rule="合成 KV 长度；StreamingLLM 的开头与近期位置规则",
                          structure="全序列首 4 个位置＋最近 1024 个位置", reproduce=REBUILD)
            purpose = "最后一个 query 的绝对位置、历史前缀和最近窗口的起点"
        else:
            source = dict(kind="corpus_derived", reference=f"https://huggingface.co/datasets/HuggingFaceFW/fineweb/tree/{REV}", revision=REV)
            if mode == "global":
                case_id = "text_fineweb_doc_32k"
                mask.update(family="document_causal", encoding="cu_seqlens", cu_seqlens=doc)
                survey = dict(scene="文本 / 打包训练", source_rule="FineWeb 文档长度 / 同文档内 causal",
                              structure="文档块对角＋因果", reproduce=REBUILD)
                purpose = "跨文档空块跳过与块内边界"
            else:
                case_id = "text_fineweb_docwindow_32k"
                mask.update(family="composite", encoding="parameters", combine_op="intersect",
                            components=[dict(kind="document", cu_seqlens=doc),
                                        dict(kind="causal_window", width=WINDOW)])
                survey = dict(scene="文本 / 打包训练局部层", source_rule="FineWeb 文档长度 / 同文档且在最近 1024 个位置",
                              structure="文档隔离与因果滑窗取交集", reproduce=REBUILD)
                purpose = "文档首行不跨界；从文档第 1025 个 token 起，窗口左端每步移动"
        counts = {
            str(n): {"visible_elements": min(n, SINK + WINDOW) if decode else
                     packed_count(offsets[n], WINDOW if mode == "local" else n)}
            for n in LENGTHS
        }
        yield {
            "schema_version": "1.1", "case_id": case_id, "source": source, "dtype": "bf16",
            "shape": dict(B=1, H_q=32, H_kv=8, L_q=1 if decode else size, L_kv=size, D_qk=128, D_v=128),
            "q_start": size - 1 if decode else 0, "mask": mask,
            "stats": {"sparsity_baseline": "dense_q_by_kv", **counts[str(size)]},
            "inputs": dict(seed=17, distribution="torch_cpu_standard_normal", dtype="bf16"),
            "purpose": purpose, "survey": survey,
            "variants": dict(dtypes=["fp16", "bf16"], lengths=LENGTHS, by_length=counts,
                             layout="last_query" if decode else "fineweb_prefix"),
        }


if __name__ == "__main__":
    for case in make_cases(json.loads(DEFAULT.read_text())):
        path = ROOT / "metadata" / case["case_id"] / "meta.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(case, ensure_ascii=False, indent=2) + "\n")
        print(path.relative_to(ROOT))
