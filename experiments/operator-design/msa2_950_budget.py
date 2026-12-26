"""MSA2 on Ascend 950: static capacity screen, not a timing or compilation test.

Run: python3 msa2_950_budget.py > msa2_950_budget.csv
M rows are heads of one query; N columns come from N/16 selected blocks.
BF16 operands, FP32 accumulators, one Cube + two Vector cores. One UB per AIV.
All sizes are in bytes internally. Allocations are 32-byte aligned in these cases.

Source anchors relative to sparse_flash_mla_grad/op_kernel/arch35, prefix
sparse_flash_mla_grad_: arch35_common.h:65-68,100; block_cube.h:235-280,
482,605,683; kernel_base.h:341-348; block_vec.h:253-271. The SMLAG reference
is BF16, sparse, non-deterministic, G64, KV64, non-SplitG, D=Dv=512.
The D256/Dv192 layouts are proposals, not supported SMLAG configurations.
Per-AIV UB budgets follow ascend_sparse_attn/budget.py. Platform queries and
compiler allocations must be checked on device. No GM workspace is counted.
"""
import csv
import sys

K = 1024
LIMIT = dict(L0A=64*K, L0B=64*K, L0C=256*K, L1=512*K, UB=248*K)


def bwd_ub(n):
    # Retain SMLAG's 64x128 AIV pitch even at KV64. dS/P queue storage
    # is time-shared with chunked gathers/scatter; no concurrent extra tile.
    return dict(mm1_mm2=4*64*128*4, mask_y_dy=64*128*(4+2),
                grad_stats=64*4, indices=4*n*4, sink_lse=6*64*4,
                ds_p=2*(64+1)*256+2*K, softmax_l1=128*4)


def fwd_ub(m, n, dv, kv_width):
    # Baseline in budget.py + separate PV result, 16 KV rows per staging
    # buffer, and a 1 KiB index allowance. Output updated in place.
    r = m//2
    return dict(scores=2*r*n*4, p_cast=2*r*n*2, row_state=4*r*4,
                o_acc=r*dv*4, pv_result=r*dv*4, gather=2*16*kv_width*2,
                indices=K)


def evaluate(name, phase, m, n, d, dv, shared, slots, width, ref=False):
    # L0A/B: split the reduction into <=128 BF16 elements (<=64 for
    # 256-wide outputs). Two 32 KiB slots each, not a full D-wide tile.
    bwd = phase == 'bwd'
    kv_width = d if shared else d+dv
    l1 = dict(q_do=2*m*(d+(dv if bwd else 0))*2,
              kv=slots*n*kv_width*2, p_ds=2*(128 if ref else m)*n*2)
    # Two L0C work slots. Wait for Fixpipe before reusing a slot.
    # For bwd one slot holds S, dP, a dK slice OR a dV slice, never all.
    # For fwd the PV output is emitted in Dv slices of at most 128.
    scratch = max(m*n, n*width if bwd else m*min(dv, width))*4
    dq = m*d*4 if bwd else 0
    ub = bwd_ub(n) if bwd else fwd_ub(m, n, dv, kv_width)
    # (M,N,K) of the widest subproducts after slicing output channels.
    products = [(m,n,d)]
    if bwd:
        products += [(m,n,dv), (m,min(256,d),n),
                     (n,min(width,d),m), (n,min(width,dv),m)]
    else:
        products += [(m,min(width,dv),n)]
    peaks = []
    for rows, cols, reduction in products:
        chunk = min(reduction, 64 if cols > 128 else 128)
        peaks.append((rows*chunk*2, cols*chunk*2))
    a, b = map(max,zip(*peaks))
    assert max(a,b) <= 32*K
    ab = 2*32*K
    used = dict(L0A=ab, L0B=ab, L0C=dq+2*scratch, L1=sum(l1.values()), UB=sum(ub.values()))
    def screen(reserve):
        excess = [key for key, val in used.items()
                  if val > LIMIT[key] - (reserve if key == 'UB' else 0)]
        return '+'.join(excess) or 'fits'
    details = {**used, 'A_peak_per_slot':a, 'B_peak_per_slot':b, 'resident_dQ':dq, 'one_L0C_slot':scratch,
               **{'L1_'+k:v for k,v in l1.items()},
               **{'UB_'+k:v for k,v in ub.items()}}
    return dict(case=name, phase=phase, M=m, N=n, D=d, Dv=dv,
                KV_slots=slots, out_slice_width=width, vector=screen(0),
                simt_reserve_32KiB=screen(32*K),
                **{k+'_KiB':v/K for k,v in details.items()})


def cases():
    yield evaluate('SMLAG_ref', 'bwd',64,64,512,512,True,3,256,ref=True)
    for shared in (True, False):
        tag = 'MSA2_shared' if shared else 'independent_K_V_control'
        for n in (64,128):
            yield evaluate(tag,'fwd',128,n,256,192,shared,2,128)
            for slots in (3,2):
                for width in (256,128):
                    yield evaluate(tag,'bwd',128,n,256,192,shared,slots,width)


if __name__ == '__main__':
    rows = list(cases())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
