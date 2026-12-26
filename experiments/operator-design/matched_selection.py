"""Paired causal masks with identical row and column degrees, different reuse.

For each of the last eight blocks, select one of the first eight history blocks
plus the causal part of the current block. Both patterns use each history block
exactly B times. Compare equal-position tasks, not a device-specific tile.
"""
import csv
import sys

import numpy as np

from index_census import census, project
from ownership_probe import aligned, tasks


def patterns(width):
    pos = np.arange(16 * width)
    block = pos // width
    for mode, choice in (("shared", block - 8), ("interleaved", pos % 8)):
        hist = np.where(block < 8, -1, choice)
        ids = np.stack((block, hist), axis=-1).astype(np.int32)
        visible = ((block[:, None] == block) & (pos[:, None] >= pos)) | (
            hist[:, None] == block
        )
        yield mode, ids[None, None], visible


def compare(width, g=4, d=128):
    degrees = None
    for mode, ids, visible in patterns(width):
        marginal = np.stack([visible.sum(0), visible.sum(1)])
        if degrees is not None:
            np.testing.assert_array_equal(marginal, degrees)
        degrees = marginal
        mask = np.repeat(visible, g, axis=0)
        estimates = project(*census(ids, width, width), width, g, d, d)
        for owner in ("Q", "KV"):
            qw = np.zeros(len(mask), int)
            kw = np.zeros(len(visible), int)
            slots = edges = count = 0
            for i, j, valid in tasks(mask, None, None, g, owner, width, "aligned"):
                qw[i] += 1
                kw[j] += 1
                edges += int(valid.sum())
                slots += aligned(len(i)) * aligned(len(j))
                count += 1
            q, kv = int(qw.sum() - len(qw)), int(kw.sum() - len(kw))
            np.testing.assert_equal(
                (count, edges, slots, 4 * d * (q + kv), 4 * d * (q + 2 * kv)),
                (
                    16,
                    int(mask.sum()),
                    estimates[owner + "_slots"],
                    estimates[owner + "_read"],
                    estimates[owner + "_grad"],
                ),
            )
        yield dict(pattern=mode, positions=width, G=g, D=d, edges=edges, **estimates)


if __name__ == "__main__":
    writer = None
    for width in (32, 128):
        for row in compare(width):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
