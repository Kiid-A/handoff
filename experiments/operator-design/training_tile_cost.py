"""Compare row-matched causal masks. Run with a training-pairs directory argument."""
import csv
from pathlib import Path
import sys

import numpy as np


def measure(mask, size):
    b, h, q, k = mask.shape
    if q % size or k % size:
        raise ValueError("This comparison uses full-size tiles only.")
    counts = mask.reshape(b, h, q // size, size, k // size, size).sum((3, 5))
    live = np.count_nonzero(counts)
    full = np.count_nonzero(counts == size * size)
    area = live * size * size
    return (int(counts.sum()), live, full, live - full, area, round(counts.sum() / area, 6))


def compare(root):
    for step in ('00', '07'):
        with np.load(root / f'token_token_{step}.npz') as z:
            selected = z['keep']
            assert selected.shape == (2, 4, 256, 256) and selected.dtype == np.bool_
            idx = z['indices']
            # Check the token selection against the saved visibility mask, including GQA.
            assert idx.shape == (2, 2, 256, 24)
            visible = np.zeros(idx.shape[:3] + (256,), dtype=bool)
            b, h, q, j = np.nonzero(idx >= 0)
            visible[b, h, q, idx[b, h, q, j]] = True
            np.testing.assert_array_equal(visible.repeat(2, axis=1), selected)
        t = np.arange(selected.shape[-1])
        delta = t[:, None] - t
        assert not selected[..., delta < 0].any()
        window = np.broadcast_to((delta >= 0) & (delta < 24), selected.shape)
        np.testing.assert_array_equal(window.sum(-1), selected.sum(-1))
        for size in (16, 32, 64, 128):
            for name, mask in [('window24', window), ('token', selected)]:
                yield (step, name, size, *measure(mask, size))


if __name__ == '__main__':
    root = (Path(sys.argv[1]) if len(sys.argv) > 1 else
            Path(__file__).resolve().parents[2] / 'ascend-sparse-attn-bench/.cache/training')
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['step', 'mask', 'tile', 'valid_pairs', 'active', 'full', 'partial',
                     'tile_area', 'fill'])
    writer.writerows(compare(root))
