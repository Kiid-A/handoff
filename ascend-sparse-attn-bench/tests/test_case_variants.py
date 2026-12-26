import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cases import ROOT, load_case, visible
from case_variants import rule_counts


class Variants(unittest.TestCase):
    def test_pack_bounds_and_agreement(self):
        case = "text_test_doc_8"
        m = json.loads((ROOT / "metadata/text_reference_sinkwindow_8/meta.json").read_text())
        m.update(case_id=case, variants={
            "layout": "fineweb_prefix", "lengths": [4, 8], "dtypes": ["bf16", "fp16"],
            "by_length": {"4": {"visible_elements": 6}, "8": {"visible_elements": 13}}})
        m["stats"]["visible_elements"] = 13
        m["mask"].update(combine_op="intersect", components=[
            {"kind": "document", "cu_seqlens": [0, 2, 5, 8]}, {"kind": "causal_window", "width": 2}])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "datasets/fineweb_lengths.json"
            source.parent.mkdir()
            source.write_text(json.dumps([{"token_count": n} for n in [2, 3, 3]]))
            f = root / "metadata" / case / "meta.json"
            f.parent.mkdir(parents=True)
            f.write_text(json.dumps(m))
            pick, _ = load_case(case, length=4, dtype="fp16", root=root)
            self.assertEqual(pick["mask"]["components"][0]["cu_seqlens"], [0, 2, 4])
            self.assertEqual(pick["q_start"], 0)
            self.assertEqual(pick["inputs"]["dtype"], "fp16")
            with self.assertRaisesRegex(ValueError, "未在 variants"):
                load_case(case, length=7, root=root)
            m["variants"]["by_length"]["4"]["visible_elements"] = 5
            f.write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, "应为 6"):
                load_case(case, root=root)

    def test_decode_last_query(self):
        case = "text_test_decode_8"
        m = json.loads((ROOT / "metadata/text_reference_sinkwindow_8/meta.json").read_text())
        m["mask"]["components"][0]["width"] = 2
        m.update(case_id=case, q_start=7, variants={
            "layout": "last_query", "lengths": [8, 131072], "dtypes": ["bf16", "fp16"],
            "by_length": {str(n): {"visible_elements": 3} for n in [8, 131072]}})
        m["shape"]["L_q"] = 1
        m["stats"]["visible_elements"] = 3
        with TemporaryDirectory() as temp:
            root = Path(temp)
            f = root / "metadata" / case / "meta.json"
            f.parent.mkdir(parents=True)
            f.write_text(json.dumps(m))
            pick, _ = load_case(case, length=131072, root=root)
            self.assertEqual(pick["q_start"], 131071)
            np.testing.assert_array_equal(np.flatnonzero(visible(pick, None, 0, 0, 0)), [0, 131070, 131071])

    def test_negated_nested_intervals(self):
        m, _ = load_case("text_reference_sinkwindow_8")
        m["mask"].update(semantics="masked", components=[{"kind": "causal_sink", "count": 1},
            {"combine_op": "intersect", "components": [{"kind": "document", "cu_seqlens": [0, 3, 8]},
                                                      {"kind": "causal_window", "width": 2}]}])
        expected = [int(visible(m, None, 0, 0, i).sum()) for i in range(8)]
        np.testing.assert_array_equal(rule_counts(m["mask"], 8, 0, 8), expected)
