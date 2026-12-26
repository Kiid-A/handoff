import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR / "scripts"), str(ROOT_DIR / "datasets")]
from cases import ROOT, load_case, visible, check_indices
from make_fixture import CASE, build

class Cases(unittest.TestCase):
    def test_window_and_causal(self):
        m, a = load_case("text_reference_sinkwindow_8")
        self.assertEqual(np.flatnonzero(visible(m, a, 0, 2, 5)).tolist(), [0, 3, 4, 5])
        m, a = load_case("text_reference_causal_8")
        self.assertEqual(visible(m, a, 0, 3, 2).sum(), 3)

    def test_payload(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(ROOT / "metadata" / CASE, root / "metadata" / CASE)
            self.assertIsNone(load_case(CASE, root=root)[1])
            with self.assertRaisesRegex(ValueError, "缺少"):
                load_case(CASE, True, root)
            path = build(root)
            m, a = load_case(CASE, True, root)
            self.assertEqual(np.flatnonzero(visible(m, a, 0, 3, 0)).tolist(), [0, 3])
            for vals, error in [([0, 8, -1], "超出"), ([0, 4, -1], "未来"),
                                ([-1]*3, "为空"), ([3, 0, -1], "升序")]:
                a[0, 0, 0] = vals
                with self.assertRaisesRegex(ValueError, error):
                    check_indices(m, a)
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "sha256"):
                load_case(CASE, True, root)

    def test_payload_visible_elements_check(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. visible 语义索引附件：将 visible_elements 改错 1 必须报错
            shutil.copytree(ROOT / "metadata" / CASE, root / "metadata" / CASE)
            build(root)
            meta_p = root / "metadata" / CASE / "meta.json"
            meta = json.loads(meta_p.read_text())
            meta["stats"]["visible_elements"] = 14  # 实际有效槽位为 14
            meta_p.write_text(json.dumps(meta))
            load_case(CASE, True, root)
            meta["stats"]["visible_elements"] = 15
            meta_p.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "visible_elements"):
                load_case(CASE, True, root)

            # 2. masked 补集语义：将 visible_elements 改错 1 必须报错
            meta["mask"]["semantics"] = "masked"
            meta["mask"]["causal"] = False
            meta["stats"]["visible_elements"] = 5 * 8 - 14
            meta_p.write_text(json.dumps(meta))
            load_case(CASE, True, root)
            meta["stats"]["visible_elements"] += 1
            meta_p.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "visible_elements"):
                load_case(CASE, True, root)

    def test_video_sta_and_vlm_and_moba(self):
        # 1. Video STA small 3D tile window (256 tokens, 50% visible)
        m, _ = load_case("video_fastvideo_sta_small")
        row0 = visible(m, None, 0, 0, 0)
        self.assertEqual(int(row0.sum()), 128)
        self.assertTrue(row0[0] and row0[127] and not row0[128])
        # 2. VLM frame bidirectional + text causal
        vm, _ = load_case("vlm_video_framebi_4k")
        # Query 0 (first frame [0, 256)) sees full [0, 256)
        self.assertEqual(int(visible(vm, None, 0, 0, 0).sum()), 256)
        # Query 2048 (first text token) sees [0, 2049)
        self.assertEqual(int(visible(vm, None, 0, 0, 2048).sum()), 2049)
        # 3. MoBA selected_blocks payload
        mm, mind = load_case("text_moba_block_4k", require_payloads=True)
        self.assertEqual(mind.shape, (1, 8, 4096, 16))
        self.assertEqual(int(visible(mm, mind, 0, 0, 0).sum()), 1)
        self.assertEqual(int(visible(mm, mind, 0, 0, 4095).sum()), 16 * 64)
