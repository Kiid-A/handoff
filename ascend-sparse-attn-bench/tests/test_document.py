from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cases import load_case, visible

class PackedDocuments(unittest.TestCase):
    def test_boundary_rows(self):
        m, indices = load_case("text_doc_causal_32k", True)
        bounds = m["mask"]["cu_seqlens"]
        self.assertEqual(sum(n*(n+1)//2 for n in np.diff(bounds)), 29853966)
        for start, end in zip(bounds, bounds[1:]):
            for row in [start, end-1]:
                np.testing.assert_array_equal(np.flatnonzero(visible(m, indices, 0, 0, row)),
                                              np.arange(start, row+1))
