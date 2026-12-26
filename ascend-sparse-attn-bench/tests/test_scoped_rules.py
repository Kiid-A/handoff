import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cases import VALIDATOR, load_case, visible
from case_variants import rule_counts


class ScopedRule(unittest.TestCase):
    def test_second_document_restarts_sink(self):
        m, _ = load_case("text_reference_sinkwindow_8")
        inner = {"combine_op":"union", "components":[{"kind":"causal_window","width":2},
                                                      {"kind":"causal_sink","count":1}]}
        mask = m["mask"]
        outer = {"kind":"within_document","cu_seqlens":[0,4,8],"rule":inner}
        mask.update(combine_op="intersect",components=[outer])
        VALIDATOR.validate(m)
        self.assertEqual(np.flatnonzero(visible(m,None,0,0,7)).tolist(), [4,6,7])
        np.testing.assert_array_equal(rule_counts(mask,8,0,8),
                                      [1,2,3,3,1,2,3,3])
        mask["components"] = [{"kind":"document","cu_seqlens":[0,4,8]}, inner]
        self.assertEqual(np.flatnonzero(visible(m,None,0,0,7)).tolist(), [6,7])
