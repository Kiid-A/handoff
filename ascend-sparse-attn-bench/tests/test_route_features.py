import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from route_features import summarize


def meta():
    return dict(
        case_id="example",
        q_start=0,
        shape=dict(B=1, H_q=4, H_kv=2, L_q=8, L_kv=128, D_qk=16, D_v=12),
        mask=dict(
            family="selected_tokens",
            head_axis="kv",
            encoding="npz",
            index_unit="token",
            semantics="visible",
        ),
    )


class RouteTest(unittest.TestCase):
    def test_head_weight_and_tail(self):
        ids = np.zeros((1, 2, 8, 2), dtype=np.int32)
        ids[:, 0, :, 1] = -1
        ids[:, 1, :, 1] = 64
        row = summarize(meta(), ids)
        self.assertEqual(row["W1"], 24)
        self.assertEqual(row["W4"], 6)
        self.assertEqual(row["active64"], 3)
        self.assertEqual(row["C4_pad64"], 2048)
        self.assertEqual(row["writers4_max"], 2)
        self.assertEqual(row["fan64_max"], 1)
        self.assertEqual(row["KV_MiB"], 3 * 64 * 2 * (16 + 12) / 2**20)

    def test_same_blocks_different_grouping(self):
        m = meta()
        m["mask"]["head_axis"] = "shared"
        a = np.array([0] * 4 + [1] * 4).reshape(1, 1, 8, 1)
        b = np.array([0, 1] * 4).reshape(1, 1, 8, 1)
        x, y = summarize(m, a), summarize(m, b)
        for key in ("W1", "fill64", "active64", "fan64_max"):
            self.assertEqual(x[key], y[key])
        self.assertEqual((x["W4"], y["W4"]), (4, 8))
        self.assertEqual((x["writers4_max"], y["writers4_max"]), (1, 2))
        self.assertEqual(x["C4_pad64"], y["C4_pad64"])
