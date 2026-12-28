"""Small dense cross-check for the packed training reference generator."""
import unittest

import torch

from train_shapes import describe, reference


class PackedTraining(unittest.TestCase):
    def test_window_coverage(self):
        short = describe(4096, 'bf16')
        long = describe(32768, 'fp16')
        self.assertEqual(short['affected_rows'], 0)
        self.assertEqual(long['affected_rows'], 9560)
        self.assertEqual(long['visible_per_head'], dict(doc=49424037, window=17066802))

    def test_gqa_and_chunk_boundaries(self):
        # Single-token document, a chunk boundary at 128, unequal QK and V dimensions.
        n = 145
        gen = torch.Generator().manual_seed(7)
        def tensor(h, d):
            return torch.randn(1, h, n, d, generator=gen).bfloat16()
        x = dict(q=tensor(4, 8), k=tensor(2, 8), v=tensor(2, 5), do=tensor(4, 5),
                 cu_seqlens=torch.tensor([0, 1, 138, n], dtype=torch.int32))
        pos = torch.arange(n)
        doc = (pos >= 1).int() + (pos >= 138).int()
        for width in (n, 11):
            delta = pos[:, None] - pos
            keep = (doc[:, None] == doc) & (delta >= 0) & (delta < width)
            got = reference(x, width, int(keep.sum()))
            q, k, v = (x[key].double().requires_grad_() for key in ('q', 'k', 'v'))
            scores = q @ k.repeat_interleave(2, 1).transpose(-1, -2) / 8 ** .5
            scores = scores.masked_fill(~keep, -torch.inf)
            out = scores.softmax(-1) @ v.repeat_interleave(2, 1)
            dq, dk, dv = torch.autograd.grad(out, (q, k, v), x['do'].double())
            for key, want in dict(o=out, lse=scores.logsumexp(-1), dq=dq, dk=dk, dv=dv).items():
                torch.testing.assert_close(got[key], want.float(), atol=2e-6, rtol=2e-5)


if __name__ == '__main__':
    unittest.main()
