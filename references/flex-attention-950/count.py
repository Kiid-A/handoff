"""Count logical mask work. No accelerator, timings or model weights needed."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT / "fineweb.json").read_text())
CU = np.asarray(META["mask"]["cu_seqlens"], dtype=np.int32)
N, HQ = META["shape"]["L_q"], META["shape"]["H_q"]
T = 128
MIB = 1024**2


def count():
    k = np.arange(N, dtype=np.int32)[None, :]
    doc = np.repeat(np.arange(len(CU) - 1, dtype=np.int32), np.diff(CU))
    start = CU[doc]
    names = ("causal", "document", "window2048", "stride17")
    rows = {name: [] for name in names}
    for lo in range(0, N, T):
        q = np.arange(lo, lo + T, dtype=np.int32)[:, None]
        causal = q >= k
        packed = causal & (doc[q] == doc[k])
        assert np.array_equal(packed, causal & (k >= start[q]))
        for name, mask in zip(names, (causal, packed, causal & (q-k < 2048),
                                      causal & ((q-k) % 17 == 0))):
            rows[name].append(mask.reshape(T, -1, T).sum((0, 2)))
    for name in names:
        a = np.stack(rows[name])
        full = int((a == T*T).sum())
        partial = int(((a > 0) & (a < T*T)).sum())
        elements = int(a.sum())
        if name == 'document':
            assert elements == META["stats"]["visible_elements"]
        if name == 'causal':
            assert elements == N*(N+1)//2 and partial == N//T
        p = partial*T*T
        yield [name, elements, a.size-full-partial, full, partial, N*N,
               p*HQ, p, p/MIB, p*HQ/MIB]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("case visible empty full partial build_positions inline_positions out_positions out_write_MiB out_read_MiB".split())
    writer.writerows(count())
