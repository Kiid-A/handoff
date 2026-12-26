"""按 FineWeb 原始文档顺序打包，最后一篇仅取剩余所需的 token。"""
import argparse
import json
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent / "fineweb_lengths.json"

def boundaries(rows, length=32768):
    if type(length) is not int or length < 1:
        raise ValueError("目标长度应为正整数")
    offsets = [0]
    for row in rows:
        count = row["token_count"]
        if type(count) is not int or count < 1:
            raise ValueError("token_count 应为正整数")
        offsets.append(min(length, offsets[-1] + count))
        if offsets[-1] == length:
            return offsets
    raise ValueError(f"输入不足 {length} tokens，仅有 {offsets[-1]}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-file", type=Path, default=DEFAULT)
    parser.add_argument("--length", type=int, default=32768)
    args = parser.parse_args()
    data = json.loads(args.local_file.read_text())
    rows = [r["row"] for r in data["rows"]] if isinstance(data, dict) else data
    print(json.dumps(boundaries(rows, args.length)))
