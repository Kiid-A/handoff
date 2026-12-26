"""Compare grouping choices, without assigning a hardware winner."""
import csv
import sys
import numpy as np

from cases import ROOT, load_case, visible
from trace_stats import kv_bytes_per_slot


def summarize(meta, ids):
    s, mask = meta["shape"], meta["mask"]
    g = s["H_q"] // s["H_kv"]
    if mask.get("head_axis") == "query" and g > 1:
        raise ValueError("per-query-head masks need an explicit head grouping")
    nh = s["H_kv"] if mask.get("head_axis", "shared") != "shared" else 1
    copies = s["H_kv"] // nh
    nq, nk = s["L_q"], s["L_kv"]
    edges = work = coverage = active = slots = targets = max_fan = max_writers = 0
    # In tile-major STA a whole 64-row slice has one visibility pattern.
    broadcast = (
        mask.get("flatten_order") == "tile_first_THW"
        and np.prod(mask["tile_thw"]) % 64 == 0
        and meta["q_start"] % 64 == 0
    )
    for b in range(s["B"]):
        for h in range(nh):
            writers = np.zeros(nk, dtype=np.int64)
            fan = np.zeros((nk + 63) // 64, dtype=np.int64)
            cached_tile = -1
            for start in range(0, nq, 64):
                m = min(64, nq - start)
                if broadcast:
                    tile = (start + meta["q_start"]) // int(np.prod(mask["tile_thw"]))
                    if cached_tile != tile:
                        pattern = visible(meta, ids, b, h * g, start)
                        cached_tile = tile
                    rows = np.broadcast_to(pattern, (m, nk))
                else:
                    rows = np.stack(
                        [
                            visible(meta, ids, b, h * g, i)
                            for i in range(start, start + m)
                        ]
                    )
                edges += np.count_nonzero(rows)
                unions = np.logical_or.reduceat(rows, np.arange(0, m, 4), axis=0)
                writers += unions.sum(axis=0, dtype=np.int32)
                sizes = np.count_nonzero(unions, axis=1)
                work += int(sizes.sum())
                coverage += int(
                    np.minimum(4, m - np.arange(0, m, 4)) @ (((sizes + 63) // 64) * 64)
                )
                hit = np.logical_or.reduceat(unions.any(axis=0), np.arange(0, nk, 64))
                fan += hit
                slots += m * (64 * np.count_nonzero(hit) - (-nk % 64) * int(hit[-1]))
            active += int(fan.sum())
            targets += np.count_nonzero(fan)
            max_fan = max(max_fan, int(fan.max()))
            max_writers = max(max_writers, int(writers.max()))
    volume = active * copies * 64 * kv_bytes_per_slot(meta) // s["H_kv"]

    def ratio(x, y):
        return round(x / y, 6) if y else None

    return dict(
        case_id=meta["case_id"],
        family=mask["family"],
        G=g,
        W1=edges * copies,
        W4=work * copies,
        C4_pad64=coverage * copies * g,
        useful4=ratio(edges, coverage),
        writers4_max=max_writers,
        density=ratio(edges, nq * nk * nh * s["B"]),
        active64=active * copies,
        fill64=ratio(edges, slots),
        KV_MiB=volume / 2**20,
        F_per_KV_byte=ratio(2 * g * edges * copies * (s["D_qk"] + s["D_v"]), volume),
        fan64_mean=ratio(active, targets),
        fan64_max=max_fan,
    )


if __name__ == "__main__":
    writer = None
    for path in sorted((ROOT / "metadata").glob("*/meta.json")):
        row = summarize(*load_case(path.parent.name, require_payloads=True))
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
