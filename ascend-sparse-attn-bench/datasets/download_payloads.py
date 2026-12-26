"""从已挂载 NAS 或 obsutil 下载一个用例附件，校验后才写入缓存。"""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cases import ROOT, VALIDATOR
from make_fixture import CASE, build
import json

def fetch(case, mount):
    meta = json.loads((ROOT / "metadata" / case / "meta.json").read_text())
    VALIDATOR.validate(meta)
    if meta["case_id"] != case:
        raise ValueError("case_id 与目录不一致")
    if "payload" not in meta:
        print("纯规则用例")
        return
    ref = meta["payload"]
    addr = urlsplit(ref["uri"])
    dest = ROOT / ".cache" / case / "payload.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "payload.npz"
        if addr.scheme == "nas" and mount:
            source = (mount / addr.netloc / addr.path.lstrip("/")).resolve()
            if not source.is_relative_to(mount.resolve()):
                raise ValueError("附件不在指定挂载目录")
            shutil.copyfile(source, path)
        elif addr.scheme == "obs":
            subprocess.run(["obsutil", "cp", ref["uri"], str(path)], check=True)
        elif ref["uri"] == f"fixture://{CASE}/payload.npz":
            path = build(tmp)
        else:
            raise ValueError("NAS 附件需要 --nas-root，fixture 地址须对应已有生成器")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != ref["sha256"]:
                raise ValueError("下载附件摘要不符")
        path.replace(dest)
    print(dest)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("--nas-root", type=Path)
    args = parser.parse_args()
    fetch(args.case, args.nas_root)
