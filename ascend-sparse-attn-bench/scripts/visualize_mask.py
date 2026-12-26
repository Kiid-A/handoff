"""按块显示指定 batch、query head 的可见比例，边界按实际长度计。"""
import argparse
import numpy as np
from cases import load_case, visible

def summarize(m, idx, b, h, block):
    s = m["shape"]
    if block < 1 or not (0 <= b < s["B"] and 0 <= h < s["H_q"]):
        raise ValueError("块大小须为正，batch/head 须在有效范围内")
    rows, cols = s["L_q"], s["L_kv"]
    starts = np.arange(0, cols, block)
    counts = np.zeros(((rows + block - 1)//block, len(starts)), dtype=np.int64)
    for i in range(rows):
        counts[i//block] += np.add.reduceat(visible(m, idx, b, h, i), starts)
    area = np.minimum(block, rows - np.arange(0, rows, block))[:, None] * np.minimum(block, cols - starts)
    return counts / area

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--head", type=int, default=0)
    p.add_argument("--batch", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    fractions = summarize(*load_case(a.case, True), a.batch, a.head, a.block)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(layout="constrained")
    im = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues", interpolation="nearest", aspect="auto")
    fig.colorbar(im, ax=ax, label="Visible fraction")
    ax.set(xlabel="KV block", ylabel="Query block", title=f"{a.case} | {a.block} x {a.block}")
    fig.savefig(a.out)
    print(f"block={a.block} full={(fractions==1).sum()} partial={((fractions>0)&(fractions<1)).sum()} empty={(fractions==0).sum()}")
