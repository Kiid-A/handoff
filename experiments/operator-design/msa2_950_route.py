"""BF16 backward: work counts and a two-resource screening score, not timings.

Run python3 msa2_950_route.py --out results. Standard library only.
MiniMax Sparse Attention 2 §4.1, eq.23–26: one logical KV block per
KV owner, all non-owner updates atomic (8 logical bytes / FP32 element),
owner gradients stored once in BF16. Add active row counts to the *extra*
rows in the local replays. A task loads its opposite-side union once.
Shared KV means V aliases a suffix of K and its gradients merge on chip.

Hardware example: Huawei 昇腾950 NPU架构白皮书, table 3-1, maximum SKU.
Use aggregate dense BF16 TFLOP/s and decimal TB/s for steady-state work.
Weights multiply logical bytes: e.g. dkv=3 means 1/3 reference bandwidth
for read-modify-write. Not measurements. Logical IO excludes auxiliaries,
cache, zeroing, workspace, index conversion and final reduction/cast.
Tile counts separately include O/LSE reads for fused preprocessing.
"""
import argparse
import csv
from math import ceil
from pathlib import Path

from msa2_950_budget import evaluate

HERE = Path(__file__).resolve().parent
K = 1024
MIB = K * K


def read(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    rows = list(rows)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def inputs():
    # name, G, logical B, D, Dv, shared, Q span, KV span, unique KV rows,
    # KV rows visited by Q tasks, Q heads visited by KV tasks, padded areas.
    # Full-selection steady-state per Q position and KV head, Nq=Nk.
    for shared in (True, False):
        yield (
            "MSA2" if shared else "separate_control",
            128,
            16,
            256,
            192,
            shared,
            1,
            16,
            1,
            2048,
            128 * 128,
            128 * 2048,
            128 * 2048,
        )
    for r in read("matched_selection.csv"):
        b, g, d = map(int, (r["positions"], r["G"], r["D"]))
        u = 16 * b
        yield (
            r["pattern"],
            g,
            b,
            d,
            d,
            False,
            b,
            b,
            u,
            u + int(r["Q_read"]) // (4 * d),
            g * u + int(r["KV_read"]) // (4 * d),
            int(r["Q_slots"]),
            int(r["KV_slots"]),
        )
    # Small training masks, steps 00/07: 2 batches, 2 KV heads, 256 tokens.
    # Original layouts have all positions active. Replay shapes, not dtype.
    aligned = {
        (r["case"], int(r["positions"]), r["owner"]): r
        for r in read("ownership_probe.csv")
        if r["cut"] == "aligned"
    }
    for case, b in [("token_token", 1), ("gated_block", 16)]:
        for step in ("00", "07"):
            name = case + "_" + step
            for s in (16, 32, 64):
                q, kv = (aligned[name, s, o] for o in ("Q", "KV"))
                assert q["edges"] == kv["edges"] and int(q["tasks"]) * s == 1024
                yield (
                    name,
                    2,
                    b,
                    16,
                    12,
                    False,
                    s,
                    s,
                    1024,
                    1024 + int(q["extra_kv_rows"]),
                    2048 + int(kv["extra_q_rows"]),
                    int(q["padded_slots"]),
                    int(kv["padded_slots"]),
                )


def route(x, p, bw, kvread, qread, dkv, dq):
    name, g, b, d, v, shared, s, t, u, c, r, aq, ak = x
    w = d if shared else d + v
    # r/c reduces to G/B for one Q per task and one KV block per reverse task.
    qr, qa = 2 * c * w, 8 * c * w
    kr, ka = 2 * r * (d + v), 8 * r * d
    qi, ki = qr * kvread + qa * dkv, kr * qread + ka * dq
    qfixed, kfixed = 2 * g * u * (2 * d + v), 4 * u * w
    fq, fk = [2 * a * (3 * d + 2 * v) for a in (aq, ak)]
    # Compare in equivalent bytes. Max assumes overlap of Cube with GM;
    # sum within GM is a shared bandwidth budget. No L2 credit by default.
    balance = p / bw
    tq, tk = max(fq / balance, qfixed + qi), max(fk / balance, kfixed + ki)
    # At equal score, Q becomes more costly beyond this dKV penalty.
    # If Q compute alone exceeds the KV score, Q cannot win via cheaper dKV.
    cross = (tk - qfixed - qr * kvread) / qa
    return dict(
        case=name,
        G=g,
        Bk=b,
        D=d,
        Dv=v,
        shared=shared,
        Q_span=s,
        KV_span=t,
        G_over_Bk=g / b,
        KV_rows_by_Q=c,
        Q_heads_by_KV=r,
        effective_G_over_Bk=r / c,
        Q_read_B=qr,
        Q_atomic_B=qa,
        KV_read_B=kr,
        KV_atomic_B=ka,
        Q_fixed_B=qfixed,
        KV_fixed_B=kfixed,
        Q_Cube_FLOP=fq,
        KV_Cube_FLOP=fk,
        TFLOPs=p,
        TBs=bw,
        KVread_weight=kvread,
        Qread_weight=qread,
        dKV_weight=dkv,
        dQ_weight=dq,
        balance_FB=balance,
        R_inner=ki / qi,
        Q_score_equiv_B=tq,
        KV_score_equiv_B=tk,
        R_screen=tk / tq,
        dKV_weight_at_tie=cross if cross > 0 and fq / balance <= tk else "no_Q_win",
    )


def tile(k, n, p):
    # k complete 16-token blocks; final physical tile zero padded, no GM
    # read or scatter for inactive rows. M=G, P and dS are cast to BF16.
    m, d, v = 128, 256, 192
    width = 256 if n == 64 else 128
    cap = evaluate("candidate", "bwd", m, n, d, v, True, 3, width)
    assert cap["vector"] == "fits"
    valid = k * 16
    steps = ceil(valid / n)
    total = n * steps
    scores = m * total
    flops = [2 * scores * a for a in (d, v, d, d, v)]  # S,dP,dQ,dK,dV
    f = sum(flops)
    # Load from L1 once per GEMM operand, no L0 reuse across channel slices.
    # Q and dO each used twice per iteration. K twice and V once.
    # dQ uses a single 256-wide output with reduction split along N.
    qdo = steps * 4 * m * (d + v)
    kv = 2 * total * (2 * d + v)
    left = 2 * scores * (1 + ceil(d / width) + ceil(v / width))
    mte1 = qdo + kv + left
    # Per aggregate processor at peak Cube rate. Each 1C2V pair owns
    # one MxN tile. Only S/dP and P/dS counted for the two CV transfers.
    return dict(
        blocks=k,
        N=n,
        grad_slice=width,
        steps=steps,
        valid=valid,
        padded=total,
        L1_KiB=cap["L1_KiB"],
        L0C_KiB=cap["L0C_KiB"],
        UB_per_AIV_KiB=cap["UB_KiB"],
        S_FLOP=flops[0],
        dP_FLOP=flops[1],
        dQ_FLOP=flops[2],
        dK_FLOP=flops[3],
        dV_FLOP=flops[4],
        Cube_FLOP=f,
        vector_exp=scores,
        delta_dot_terms=m * v,
        GM_Q_dO_B=2 * m * (d + v),
        GM_O_LSE_B=2 * m * v + 4 * m,
        GM_KV_B=2 * valid * d,
        GM_dQ_B=2 * m * d,
        atomic_dKV_RMW_B=8 * valid * d,
        Fixpipe_S_dP_B=8 * scores,
        UB_L1_P_dS_B=4 * scores,
        L1_L0_Q_dO_B=qdo,
        L1_L0_K_V_B=kv,
        L1_L0_P_dS_B=left,
        L1_L0_MiB=mte1 / MIB,
        L1_L0_keep_left_MiB=(qdo + kv + 6 * scores) / MIB,
        TFLOPs=p,
        need_L1_L0_TBs=p * mte1 / f,
        need_Fixpipe_scores_TBs=p * 8 * scores / f,
        need_UB_L1_probs_TBs=p * 4 * scores / f,
        need_vector_Gscores_s=1000 * p * scores / f,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE)
    for name, default in [
        ("tflops", 486),
        ("tbs", 4),
        ("kvread", 1),
        ("qread", 1),
        ("dkv", 1),
        ("dq", 1),
    ]:
        ap.add_argument("--" + name, type=float, default=default)
    a = ap.parse_args()
    if min(a.tflops, a.tbs, a.kvread, a.qread, a.dkv, a.dq) <= 0:
        ap.error("rates and weights must be positive")
    a.out.mkdir(parents=True, exist_ok=True)
    write(
        a.out / "msa2_950_route.csv",
        (route(x, a.tflops, a.tbs, a.kvread, a.qread, a.dkv, a.dq) for x in inputs()),
    )
    write(a.out / "msa2_950_tile.csv", (tile(k, n, a.tflops) for k in range(1, 129) for n in (64, 128)))


if __name__ == "__main__":
    main()
