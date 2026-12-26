"""Direct BlockMask from sorted document starts, square aligned self-attention only."""
import torch
from torch.nn.attention.flex_attention import BlockMask


def from_starts(start, mask_mod, t=128):
    n = start.numel()
    if start.ndim != 1 or n == 0 or n % t != 0:
        raise ValueError("Expected complete query blocks")
    first = start[::t] // t
    last = (start[t-1::t] + t-1) // t
    i = torch.arange(n//t, dtype=torch.int32, device=start.device)
    row, col = i[:,None], i[None,:]
    active = (col >= first[:,None]) & (col <= row)
    full = (col >= last[:,None]) & (col < row)

    def ordered(flags):
        x = flags[None,None].int()
        return x.sum(-1,dtype=torch.int32), x.argsort(dim=-1,descending=True,stable=True).int()

    return BlockMask.from_kv_blocks(*ordered(active & ~full), *ordered(full),
                                    BLOCK_SIZE=(t,t), mask_mod=mask_mod, seq_lengths=(n,n))


def check(lhs, rhs):
    # Compare active prefixes of all lists; values past the count are padding.
    for prefix in ("kv", "q", "full_kv", "full_q"):
        num, idx = prefix+"_num_blocks", prefix+"_indices"
        count = getattr(lhs,num).cpu()
        assert torch.equal(count, getattr(rhs,num).cpu()), num
        a,b = getattr(lhs,idx).cpu(), getattr(rhs,idx).cpu()
        used = torch.arange(a.size(-1)) < count.unsqueeze(-1)
        assert torch.equal(a[used],b[used]), idx
