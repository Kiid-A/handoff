"""Verify direct interval construction against PyTorch CPU BlockMask, stripe by stripe."""
import torch
from torch.nn.attention.flex_attention import create_block_mask
from count import CU, N, T


def ranges(cu):
    # For query block r, active KV columns are [first,r]; full are [lo,r).
    starts = torch.repeat_interleave(cu[:-1], cu.diff().long())
    r = torch.arange(len(starts)//T, dtype=torch.int32)
    first = starts[::T] // T
    lo = torch.minimum(r, (starts[T-1::T] + T-1) // T)
    return starts, first, lo


def verify(cu, stripe=1024):
    assert cu[0] == 0 and cu[-1] % T == 0 and stripe % T == 0
    n = int(cu[-1])
    starts, first, lo = ranges(cu)
    doc = torch.repeat_interleave(torch.arange(len(cu)-1), cu.diff().long())
    p = f = 0
    for base in range(0,n,stripe):
        def by_doc(b,h,q,k):
            return (doc[q+base] == doc[k]) & (q+base >= k)
        rows = min(stripe, n-base)
        bm = create_block_mask(by_doc, None, None, rows, n, device="cpu", BLOCK_SIZE=T)
        for i in range(rows//T):
            r = base//T + i
            a, z = int(first[r]), int(lo[r])
            expect_full = list(range(z,r))
            expect_partial = list(range(a,z)) + [r]
            npart = int(bm.kv_num_blocks[0,0,i])
            nfull = int(bm.full_kv_num_blocks[0,0,i])
            assert sorted(bm.kv_indices[0,0,i,:npart].tolist()) == expect_partial, r
            assert sorted(bm.full_kv_indices[0,0,i,:nfull].tolist()) == expect_full, r
            p += npart
            f += nfull
    print(f"n={n} rows={n//T} full={f} partial={p} empty={(n//T)**2-f-p}; all block indices agree")
    return f,p


if __name__ == "__main__":
    print("PyTorch CPU",torch.__version__)
    torch.set_num_threads(4)
    for seq in ([0,512],[0,1,128,255,256,257,260,512],list(range(513))):
        verify(torch.tensor(seq,dtype=torch.int32))
    assert verify(torch.from_numpy(CU)) == (2674,713)
