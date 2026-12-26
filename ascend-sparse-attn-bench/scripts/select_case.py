"""输出一个指定长度和精度的可运行用例；不分配 Q/K/V。"""
import argparse
import json

from cases import load_case


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("--length", type=int, required=True, help="有效 KV token 数")
    p.add_argument("--dtype", choices=("bf16", "fp16"), required=True)
    args = p.parse_args()
    meta, _ = load_case(args.case, require_payloads=True, length=args.length, dtype=args.dtype)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
