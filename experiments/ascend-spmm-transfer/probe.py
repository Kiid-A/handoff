"""Offline cost bounds for query grouping. Run with Python >=3.10 and NumPy."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
BENCH = ROOT.parents[1] / "ascend-sparse-attn-bench"
P = 4
N = 64


def load(n):
    name = f"text_flashinfer_dsa_q{n}"
    meta = json.loads((BENCH / "metadata" / name / "meta.json").read_text())
    s = meta["shape"]
    assert (s["B"], s["H_q"], s["H_kv"], s["L_q"]) == (1, 16, 1, n)
    assert (
        meta["mask"]["coordinate"] == "paged_kv_slot"
        and meta["mask"]["head_axis"] == "shared"
    )
    with np.load(BENCH / ".cache" / name / "payload.npz", allow_pickle=False) as f:
        ids = f["indices"].reshape(n, -1)
    assert ids.min() >= -1 and ids.max() < s["L_kv"]
    rows = [set(map(int, r[r >= 0])) for r in ids]
    assert (
        all(rows)
        and sum(map(len, rows)) == (ids >= 0).sum() == meta["stats"]["visible_elements"]
    )
    return rows


def costs(rows):
    # w: paired slot contributions, c: score positions per head including column padding
    out = {}
    for a in range(len(rows)):
        union = set()
        for b in range(a + 1, min(a + P, len(rows)) + 1):
            union.update(rows[b - 1])
            u = len(union)
            out[a, b] = (u, (b - a) * N * ((u + N - 1) // N))
    return out


def fixed(n, p):
    return [(a, min(a + p, n)) for a in range(0, n, p)]


def best(n, cost, weight):
    # Lexicographic tie break: minimize W and then C for the same objective.
    dp = [(0, 0, 0, 0)]
    for b in range(1, n + 1):
        options = []
        for a in range(max(0, b - P), b):
            u, c = cost[a, b]
            w, slots = dp[a][1] + u, dp[a][2] + c
            options.append((slots + weight * w, w, slots, a))
        dp.append(min(options))
    path = []
    b = n
    while b:
        a = dp[b][3]
        path.append((a, b))
        b = a
    return path[::-1]


def evaluate(rows, path):
    assert [i for a, b in path for i in range(a, b)] == list(range(len(rows)))
    count = np.zeros(8192, dtype=np.int64)
    c = 0
    for a, b in path:
        assert 1 <= b - a <= P
        keys = set.union(*rows[a:b])
        count[list(keys)] += 1
        c += (b - a) * N * ((len(keys) + N - 1) // N)
    return int(count.sum()), c, int(count.max()), int((count * (count - 1) // 2).sum())


def overlap(tasks, width, delays):
    """One synthetic step per 64-slot chunk; no cache or hardware timing model."""
    total, peak, separate = 0, 0, 0
    for lo in range(0, len(tasks), width):
        wave = tasks[lo : lo + width]
        lag = delays[lo : lo + width]
        for t in range(max(map(len, wave)) + max(lag)):
            ids = [
                chunks[t - d]
                for chunks, d in zip(wave, lag)
                if 0 <= t - d < len(chunks)
            ]
            if not ids:
                continue
            freq = np.bincount(np.concatenate(ids))
            separate += np.count_nonzero(freq)
            total += int((freq * (freq - 1) // 2).sum())
            peak = max(peak, int(freq.max()))
    return total, peak, separate


def schedule(rows, n, out):
    tasks = []
    for a, b in fixed(n, 4):
        cols = np.array(sorted(set.union(*rows[a:b])))
        tasks.append([cols[i : i + N] for i in range(0, len(cols), N)])
    common = len(set.intersection(*(set(np.concatenate(t)) for t in tasks)))
    for width in (4, 8, 16, 32):
        for mode in ("aligned", "rotated", "random"):
            rng = np.random.default_rng(17)
            ordered = []
            for i, task in enumerate(tasks):
                shift = (i % width) * len(task) // width if mode == "rotated" else 0
                chunks = task[shift:] + task[:shift]
                if mode == "random":
                    chunks = [task[j] for j in rng.permutation(len(task))]
                assert sorted(map(id, chunks)) == sorted(map(id, task))
                ordered.append(chunks)
            pairs, peak, separate = overlap(ordered, width, [0] * len(tasks))
            jitter = []
            if width == 8:
                for limit in (2, 8, 32):
                    vals = [
                        overlap(
                            ordered,
                            width,
                            np.random.default_rng(s).integers(0, limit + 1, len(tasks)),
                        )[0]
                        for s in range(20)
                    ]
                    jitter.append(np.median(vals))
            out.writerow(
                [n, width, mode, common, pairs, peak, separate] + (jitter or [""] * 3)
            )


def verify():
    # Equal edge count, identical selected rows, same fan-in; only group membership changes.
    A, B = set(range(64)), set(range(64, 128))
    assert evaluate([A, B, A, B], fixed(4, 2))[:3] == (256, 512, 2)
    assert evaluate([A, A, B, B], fixed(4, 2))[:3] == (128, 256, 1)
    # Same selected edges, same union sizes, distinct destination concentration.
    blocks = {k: set(range(i * N, (i + 1) * N)) for i, k in enumerate("ABCDE")}
    support = [
        blocks[i] | blocks[j]
        for i, j in ("AD", "CD", "CD", "DE", "BC", "BE", "AC", "AE")
    ]
    assert evaluate(support, fixed(8, 2)) == (768, 1536, 4, 704)
    assert evaluate([support[i] for i in (0, 1, 2, 3, 4, 6, 5, 7)], fixed(8, 2)) == (
        768,
        1536,
        3,
        576,
    )
    a, b = np.array(sorted(A)), np.array(sorted(B))
    assert overlap([[a, b], [a, b]], 2, [0, 0]) == (128, 2, 128)
    assert overlap([[a, b], [b, a]], 2, [0, 0]) == (0, 1, 256)
    assert overlap([[a, b], [b, a]], 2, [0, 1]) == (64, 2, 192)
    rows = [A, B, A, B, A | B, A, B]
    cost = costs(rows)

    def all_cuts(i):
        if not i:
            yield []
        for j in range(max(0, i - P), i):
            for path in all_cuts(j):
                yield path + [(j, i)]

    for w in [0, 1, 2, 4, 8, 16]:

        def obj(path):
            u, c, *_ = evaluate(rows, path)
            return c + w * u, u, c

        assert obj(best(len(rows), cost, w)) == min(map(obj, all_cuts(len(rows))))


if __name__ == "__main__":
    verify()
    with (ROOT / "groups.csv").open("w", newline="") as f, (ROOT / "schedule.csv").open(
        "w", newline=""
    ) as g:
        sched = csv.writer(g)
        sched.writerow(
            [
                "queries",
                "wave",
                "order",
                "common_slots",
                "same_step_pairs",
                "max_same_step_writers",
                "step_union_sum",
                "pairs_lag2_median",
                "pairs_lag8_median",
                "pairs_lag32_median",
            ]
        )
        out = csv.writer(f)
        out.writerow(
            [
                "queries",
                "strategy",
                "sizes_1_2_3_4",
                "W",
                "C_per_head",
                "fill_pct",
                "max_writers",
                "writer_pairs",
                "W_lower_bound_p4",
            ]
        )
        for n in [5, 124, 548]:
            rows = load(n)
            schedule(rows, n, sched)
            z = sum(map(len, rows))
            deg = np.bincount([j for r in rows for j in r])
            lower = int(((deg + P - 1) // P).sum())
            cost = costs(rows)
            baseline = [(f"fixed-{p}", fixed(n, p)) for p in range(1, P + 1)]
            for tag, path in baseline + [
                (f"dp-{w}", best(n, cost, w))
                for w in [0, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 64]
            ]:
                W, C, M, pairs = evaluate(rows, path)
                assert lower <= W <= z <= C and M >= int((deg.max() + P - 1) // P)
                if tag.startswith("dp-"):
                    weight = float(tag[3:])

                    def objective(groups):
                        return sum(cost[g][1] + weight * cost[g][0] for g in groups)

                    base_tag, base = min(
                        baseline, key=lambda entry: objective(entry[1])
                    )
                    assert C + weight * W == objective(path) <= objective(base)
                    print(
                        n,
                        tag,
                        base_tag,
                        f"{100*(1-objective(path)/objective(base)):.3f}%",
                    )
                sizes = "/".join(
                    map(str, np.bincount([b - a for a, b in path], minlength=5)[1:])
                )
                out.writerow([n, tag, sizes, W, C, f"{100*z/C:.2f}", M, pairs, lower])
