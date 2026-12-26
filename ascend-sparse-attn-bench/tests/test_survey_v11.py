import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "datasets")]
from cases import VALIDATOR, load_case, check_indices, visible
from fineweb_pack import DEFAULT, boundaries


class Survey(unittest.TestCase):
    def test_offline_pack(self):
        m, _ = load_case("text_fineweb_doc_32k")
        self.assertEqual(boundaries(json.loads(DEFAULT.read_text())), m["mask"]["cu_seqlens"])

    def test_block_indices(self):
        m, _ = load_case("text_dsa_selected_8")
        m["mask"].update(family="selected_blocks", index_unit="block", block_size=3, topk=1)
        VALIDATOR.validate(m)
        ids = np.ones((1, 1, 5, 1), dtype=np.int32)
        check_indices(m, ids)
        self.assertEqual(visible(m, ids, 0, 0, 0).nonzero()[0].tolist(), [3])
        ids[0, 0, -1, 0] = 2
        self.assertEqual(visible(m, ids, 0, 0, 4).nonzero()[0].tolist(), [6, 7])
        ids[0, 0, -1, 0] = 3
        with self.assertRaises(ValueError):
            check_indices(m, ids)

    def test_paged_kv_slot_forbids_causal(self):
        m, _ = load_case("text_dsa_selected_8")
        m["mask"].update(coordinate="paged_kv_slot", page_size=64, causal=True)
        VALIDATOR.validate(m)
        ids = np.array([[[[0, 3, -1], [1, 3, 4], [0, 4, 5], [2, 4, 6], [0, 6, 7]]]], dtype=np.int32)
        with self.assertRaisesRegex(ValueError, "paged_kv_slot"):
            check_indices(m, ids)

    def test_trace_stats_unified_tail_block(self):
        import trace_stats

        res = trace_stats.analyze_case("text_flashinfer_mla_ragged_3157", bsz=64)
        self.assertEqual(res["blocks"]["total_blocks"], 2500)
        self.assertEqual(res["blocks"]["empty"], 2401)
        self.assertEqual(res["blocks"]["partial"], 99)
        self.assertEqual(res["blocks"]["full"], 0)
        self.assertAlmostEqual(res["block_2d_mib"], 61.875, places=6)
        self.assertAlmostEqual(res["dense_2d_mib"], 1562.5, places=6)
        self.assertAlmostEqual(res["block_2d_vs_dense"], 99 / 2500, places=6)

    def test_descriptions(self):
        m, _ = load_case("text_reference_causal_8")
        for fields in [dict(family="rule_3d", grid_thw=[4,8,8], tile_thw=[1,2,2],
                            window_tiles_thw=[3,3,3], flatten_order="THW", rule="中心窗口"),
                       dict(family="multi_branch", branches=[dict(name=i,kv_source=i,selection="all")
                            for i in ["compressed","original"]],fusion="gated sum")]:
            meta = copy.deepcopy(m)
            meta["mask"] = dict(semantics="visible",encoding="survey_descriptor",**fields)
            VALIDATOR.validate(meta)
            with self.assertRaises(NotImplementedError):
                visible(meta,None,0,0,0)
