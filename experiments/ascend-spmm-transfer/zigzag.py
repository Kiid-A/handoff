"""Offline ordering experiment. One tick = one row issue per active AIV."""
import csv
import json
import numpy as np
from probe import BENCH, ROOT, N, fixed, load, overlap

WIDTH = 8
ROWS = 8
TRIALS = 20
MODES = (
    "forward",
    "block_zigzag",
    "block_rotate",
    "row_zigzag",
    "row_rotate",
    "row_xor",
    "batch_rotate",
    "batch_interleave",
)


def inputs():
    for n in (5, 124, 548):
        rows = load(n)
        raw = np.load(BENCH / ".cache" / f"text_flashinfer_dsa_q{n}" / "payload.npz")[
            "indices"
        ].reshape(n, -1)
        original = [r[r >= 0] for r in raw]
        assert all(set(r) == s for r, s in zip(original, rows))
        yield f"q{n}_raw", original
        yield f"q{n}_pack4", [
            np.array(sorted(set.union(*rows[a:b]))) for a, b in fixed(n, 4)
        ]
    # One KV head. Keep document boundaries; 16 positions x 4 heads per full task.
    meta = json.loads((BENCH / "metadata/text_fineweb_doc_32k/meta.json").read_text())
    ends = meta["mask"]["cu_seqlens"]
    assert (
        sum((b - a) * (b - a + 1) // 2 for a, b in zip(ends, ends[1:]))
        == meta["stats"]["visible_elements"]
    )
    yield "fineweb_pack16", [
        np.arange(start, min(i + 16, end))
        for start, end in zip(ends, ends[1:])
        for i in range(start, end, 16)
    ]


def order(size, rank, mode):
    idx = np.arange(size)
    if mode == "row_zigzag" and rank % 2:
        return idx[::-1]
    if mode == "row_rotate":
        return (idx + rank) % size
    if mode == "row_xor" and size == ROWS:
        return idx ^ rank
    return idx


def timeline(slots, rank, mode):
    # Each 64-slot tile splits into floor(n/2), ceil(n/2); both lanes issue in parallel.
    # Work on source offsets, not just destination IDs: payload and destination move together.
    tiles = list(range(0, len(slots), N))
    if mode == "block_zigzag" and rank % 2:
        tiles.reverse()
    if mode == "block_rotate":
        shift = rank * len(tiles) // WIDTH
        tiles = tiles[shift:] + tiles[:shift]
    issue = np.full(len(slots), -1, dtype=np.int32)
    tile_time = np.full(len(slots), -1, dtype=np.int32)
    for step, start in enumerate(tiles):
        end = min(start + N, len(slots))
        mid = (start + end) // 2
        for lo, hi in ((start, mid), (mid, end)):
            # Change workspace prefetch offsets, not ping-pong buffer lifetimes.
            # Use the original traversal for incomplete half-tiles.
            rotate = mode.startswith("batch_") and hi - lo == 4 * ROWS
            for k, i in enumerate(range(lo, hi, ROWS)):
                size = min(ROWS, hi - i)
                if rotate:
                    batch = (k + rank) % 4
                    start_row = 4 if mode == "batch_interleave" and rank >= 4 else 0
                    src = lo + batch * ROWS + order(size, start_row, "row_rotate")
                else:
                    src = i + order(size, rank, mode)
                issue[src] = step * (N // 2) + i - lo + np.arange(size)
                tile_time[src] = step
    assert (issue >= 0).all() and (tile_time >= 0).all()
    return tile_time, issue


def measure(tasks, mode):
    # For each pair of tasks, match the same slot and subtract the two issue times.
    # Jitter: independent start delay 0..7, then one extra tick with probability
    # 1/8 after each 8 ticks. Both AIVs in a task drift together. Same draws per mode.
    rng = np.random.default_rng(17)
    pairs = np.zeros(4, dtype=np.int64)
    noisy = np.zeros((TRIALS, 2), dtype=np.int64)
    all_pairs = 0
    distinct_reads = 0
    for i in range(0, len(tasks), WIDTH):
        wave = tasks[i : i + WIDTH]
        steps = (max(map(len, wave)) + N - 1) // N
        lo = min(s.min() for s in wave)
        span = int(max(s.max() for s in wave) - lo + 1)
        ts = np.full((len(wave), span), -1, dtype=np.int32)
        read = np.zeros((steps, span), dtype=bool)
        for rank, slots in enumerate(wave):
            tile, tick = timeline(slots, rank, mode)
            ts[rank, slots - lo] = tick
            read[tile, slots - lo] = True
        distinct_reads += int(read.sum())
        drift = (
            rng.integers(0, 8, (TRIALS, len(wave), steps * N // 2 // ROWS)) == 0
        ).astype(np.int32)
        drift[:, :, 0] = rng.integers(0, 8, (TRIALS, len(wave)))
        drift = drift.cumsum(axis=2, dtype=np.int32)
        for a in range(len(wave)):
            for b in range(a):
                common = (ts[a] >= 0) & (ts[b] >= 0)
                x, y = ts[a, common], ts[b, common]
                all_pairs += len(x)
                d = abs(x - y)
                pairs += [np.count_nonzero(d <= h) for h in (0, 1, 3, 7)]
                delta = abs(x - y + drift[:, a, x // ROWS] - drift[:, b, y // ROWS])
                noisy[:, 0] += np.count_nonzero(delta == 0, axis=1)
                noisy[:, 1] += np.count_nonzero(delta <= 3, axis=1)
    return [
        sum(map(len, tasks)),
        all_pairs,
        distinct_reads,
        *pairs,
        *np.median(noisy, axis=0),
    ]


def verify():
    for n in range(1, ROWS + 1):
        for r in range(WIDTH):
            for mode in MODES:
                assert sorted(order(n, r, mode)) == list(range(n))
    tasks = [np.arange(64)] * 8
    for mode, zero in (
        ("forward", 1792),
        ("row_zigzag", 768),
        ("row_rotate", 0),
        ("row_xor", 0),
        ("batch_rotate", 256),
        ("batch_interleave", 0),
    ):
        counts = measure(tasks, mode)
        assert counts[:4] == [512, 1792, 64, zero]
        if mode.startswith("row_"):
            assert counts[6] == 1792
        if mode == "batch_interleave":
            assert counts[5] == 0
    # Compare against brute-force counts for irregular tails and two waves.
    rng = np.random.default_rng(3)
    sample = [
        rng.choice(200, size=n, replace=False)
        for n in [1, 7, 14, 17, 63, 64, 65, 130, 9, 13]
    ]
    for mode in MODES:
        expected = np.zeros(4, dtype=int)
        for lo in range(0, len(sample), WIDTH):
            last = {}
            for r, slots in enumerate(sample[lo : lo + WIDTH]):
                for j, t in zip(slots, timeline(slots, r, mode)[1]):
                    for prev in last.get(j, []):
                        expected += abs(t - prev) <= np.array([0, 1, 3, 7])
                    last.setdefault(j, []).append(t)
        assert np.array_equal(measure(sample, mode)[3:7], expected)


if __name__ == "__main__":
    verify()
    with (ROOT / "zigzag.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "input",
                "order",
                "updates",
                "pairs_in_wave",
                "read_tile_union_sum",
                "same_tick",
                "within_1",
                "within_3",
                "within_7",
                "drift_same_median",
                "drift_within_3_median",
            ]
        )
        for name, tasks in inputs():
            assert all(len(s) == len(np.unique(s)) for s in tasks)
            ref = measure(tasks, "forward")
            assert (
                ref[2]
                == overlap(
                    [[s[i : i + N] for i in range(0, len(s), N)] for s in tasks],
                    WIDTH,
                    [0] * len(tasks),
                )[2]
            )
            for mode in MODES:
                result = ref if mode == "forward" else measure(tasks, mode)
                assert result[:2] == ref[:2]
                if not mode.startswith("block_"):
                    assert ref[2] == result[2]
                out.writerow([name, mode, *result])
            f.flush()
