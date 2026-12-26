import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "datasets")]
from build_rule_cases import make_cases
from fineweb_pack import DEFAULT
from cases import load_case, visible


class RuleWorkloads(unittest.TestCase):
    def test_generated_cases_match_checked_in(self):
        for m in make_cases(json.loads(DEFAULT.read_text())):
            path = ROOT / "metadata" / m["case_id"] / "meta.json"
            self.assertEqual(m, json.loads(path.read_text()))

    def test_doc_window_boundaries(self):
        m, _ = load_case("text_fineweb_docwindow_32k")
        for row, first in [(15322, 15322), (16345, 15322), (16346, 15323)]:
            np.testing.assert_array_equal(np.flatnonzero(visible(m, None, 0, 0, row)), np.arange(first, row + 1))
        full, _ = load_case("text_fineweb_doc_32k")
        self.assertEqual(full["variants"]["by_length"]["4096"], m["variants"]["by_length"]["4096"])
        self.assertLess(m["stats"]["visible_elements"], full["stats"]["visible_elements"])

    def test_decode_positions(self):
        m, _ = load_case("text_streaming_sinkwindow_128k")
        self.assertEqual(m["q_start"], 131071)
        np.testing.assert_array_equal(np.flatnonzero(visible(m, None, 0, 0, 0)),
                                      np.r_[0:4, 130048:131072])
