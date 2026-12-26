"""生成可离线重建的教学附件，不使用外部数据或 pickle。"""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo
import numpy as np

CASE = "text_dsa_selected_8"

def build(root):
    path = Path(root) / ".cache" / CASE / "payload.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array([[[[0, 3, -1], [1, 3, 4], [0, 4, 5], [2, 4, 6], [0, 6, 7]]]], dtype="<i4")
    buf = BytesIO()
    np.lib.format.write_array(buf, arr, version=(1, 0), allow_pickle=False)
    with ZipFile(path, "w") as z:
        info = ZipInfo("indices.npy", date_time=(1980, 1, 1, 0, 0, 0))
        info.create_system = 3
        z.writestr(info, buf.getvalue())
    return path

if __name__ == "__main__":
    print(build(Path(__file__).resolve().parents[1]))
