"""检查提交范围内每个新版本的文件，包括之后又删除的附件。"""
import subprocess
import sys
from pathlib import Path

def git(*args):
    return subprocess.check_output(["git", *args])

def check(base, tip):
    rev = tip if not base.strip("0") else f"{base}..{tip}"
    for commit in git("rev-list", rev).decode().splitlines():
        changes = git("diff-tree", "--root", "-m", "-r", "--no-commit-id", "--no-renames",
                      "--raw", "--no-abbrev", "-z", "--diff-filter=AMT", commit).split(b"\0")
        for info, path in zip(changes[0:-1:2], changes[1:-1:2]):
            mode, oid = info.split()[1], info.split()[3]
            name = path.decode(errors="replace")
            if mode == b"160000":
                continue
            if Path(name).suffix.lower() in {".npz", ".pt", ".bin", ".safetensors"} or int(git("cat-file", "-s", oid)) > 5_000_000:
                sys.exit(f"{commit[:8]} {name} 属于附件格式或超过 5 MB，请存入附件库")

if __name__ == "__main__":
    check(*sys.argv[1:])
