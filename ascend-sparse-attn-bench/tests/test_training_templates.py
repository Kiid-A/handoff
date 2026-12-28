import json
import sys
import unittest
from pathlib import Path

import jsonschema
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'datasets')]
from build_training_templates import DEFAULT, make_cases, packs
from case_variants import rule_counts
from cases import VALIDATOR, load_case, visible
from history_blocks import generate
from route_features import query_rows, summarize


def load(name):
    return load_case(f'text_train_{name}_4k', require_payloads=True)


class Templates(unittest.TestCase):
    def test_rebuild_and_counts(self):
        expected = {m['case_id']: m for m in make_cases()}
        self.assertEqual(set(expected), {p.name for p in (ROOT / 'metadata').glob('text_train_*')})
        for name, meta in expected.items():
            with self.subTest(name=name):
                m, ids = load_case(name, require_payloads=True)
                self.assertEqual(meta, m)
                if ids is None:
                    counts = rule_counts(m['mask'], 4096, 0, 4096)
                    self.assertTrue((counts > 0).all())
                    self.assertEqual(counts.sum(), m['stats']['visible_elements'])
                else:
                    self.assertEqual(ids.shape, (1, 32, 4096, 13))
                    self.assertEqual(ids.dtype, np.int32)
                    row = np.arange(4096)
                    self.assertTrue(((ids >= -1) & (ids <= (row//16)[:, None])).all())
                    self.assertTrue(((np.diff(ids) > 0) | (ids[..., 1:] == -1)).all())
                    self.assertTrue((ids.max(-1) == row//16).all())
                    counts = (ids >= 0).sum(-1) * 16 - (15 - row % 16)
                    np.testing.assert_equal(counts.sum(-1), 296960)
                    for start in (1984, 2048, 4032):
                        dense = query_rows(m, ids, 0, 4, 4, start, 64)
                        for h in range(4):
                            for i in (0, 1, 15, 63):
                                np.testing.assert_equal(dense[h, i], visible(m, ids, 0, 4+h, start+i))

    def test_pack_sampling_and_reset(self):
        ordered = packs(json.loads(DEFAULT.read_text()))
        self.assertEqual(len(ordered), 24)
        used = set()
        for _, n, _, first, lengths in ordered:
            self.assertEqual(sum(lengths), 4096)
            self.assertTrue(used.isdisjoint(range(first, first+n)))
            used.update(range(first, first+n))
        for i in range(4):
            m, _ = load(f'pack{i}_doc')
            w, _ = load(f'pack{i}_window')
            self.assertEqual(m['stats']['visible_elements'], ordered[6*i+3][0])
            self.assertEqual(m['mask']['cu_seqlens'], w['mask']['components'][0]['cu_seqlens'])
        m, _ = load('pack3_sink')
        np.testing.assert_equal(np.flatnonzero(visible(m, None, 0, 0, 4095)), np.r_[2044:2048, 3840:4096])

    def test_boundaries(self):
        for name, row, columns in [('band', 0, np.arange(128)), ('band', 4095, np.arange(3967, 4096)),
                                   ('prefixlm', 0, np.arange(1024)), ('prefixlm', 1024, np.arange(1025)),
                                   ('pair', 0, [0]), ('pair', 2560, np.r_[0:1024, 2560]),
                                   ('chunk', 255, np.arange(256)), ('chunk', 256, np.arange(512))]:
            m, _ = load(name)
            np.testing.assert_equal(np.flatnonzero(visible(m, None, 0, 0, row)), columns)

    def test_sharing(self):
        a, b = load('row4'), load('row1')
        def degrees(ids):
            return [np.bincount(x[x >= 0]) for x in ids[0]]
        np.testing.assert_equal(degrees(a[1]), degrees(b[1]))
        np.testing.assert_equal((a[1] >= 0).sum(-1), (b[1] >= 0).sum(-1))
        x, y = summarize(*a), summarize(*b)
        for key in ('W1', 'active64', 'density', 'fill64', 'fan64_max'):
            self.assertEqual(x[key], y[key])
        self.assertEqual(y['W4'] - x['W4'], 8 * (2048//4) * (32-8) * 16)
        for name, union in [('row4', 8), ('partial', 14), ('disjoint', 32)]:
            _, ids = load(name)
            self.assertEqual(len(np.unique(ids[0, :4, 2048, :8])), union)
        _, ids = load('ragged')
        np.testing.assert_equal((ids[0, 0, 2048:2052] >= 0).sum(-1), [5, 13, 5, 13])
        _, ids = load('hot')
        self.assertTrue((ids[0, :, 2048:, :8] == np.arange(8)).all())

    def test_invalid(self):
        m, _ = load('row4')
        m['mask']['topk'] = 8
        with self.assertRaises(ValueError):
            generate(m)
        m['mask']['coordinate'] = 'paged_kv_slot'
        with self.assertRaises(jsonschema.ValidationError):
            VALIDATOR.validate(m)
