"""OPENBLAS_NUM_THREADS=1 python tools/qgroup_replay.py
CPU replay, NumPy. Two FP16 causal GQA fixtures, FP32 accumulation and saved FP16 O.
One task per group of Q tokens with identical visible KV block lists.
Each task owns its dQ rows. dK+dV update bytes count only valid destinations
once per task, not atomic transactions. The Fixpipe proxy counts a full
FP32 128 x D result each for dK and dV, even on partial causal tiles.
No NPU timing or simulation of device casts, buffering, or index setup.
"""
from pathlib import Path
import csv, sys
import numpy as np

def measure(z, size):
    q,k,v,o,do,lse = [z[key][0].astype(np.float32) for key in ('q','k','v','o','do','lse')]
    k,v = k[0],v[0]
    g,n,d = q.shape
    w = 128
    assert (g,n,d)==(4,2048,128)
    groups = {}
    inv = np.zeros((n,n//w),bool)
    for b,count in enumerate(z['count1'][0,0]):
        inv[z['idx1'][0,0,b,:count],b] = True
    for i,count in enumerate(z['count0'][0,0]):
        blocks = list(z['idx0'][0,0,i,:count])
        if (i+1)%w:
            blocks.append(i//w)
        assert sorted(blocks) == np.flatnonzero(inv[i]).tolist()
        groups.setdefault(tuple(sorted(blocks)),[]).append(i)
    delta = (do*o).sum(-1,keepdims=True)
    dq,dk,dv = map(np.zeros_like,(q,k,v))
    tiles = writes = 0
    for blocks,rows in groups.items():
        assert len(rows)%size==0
        for start in range(0,len(rows),size):
            i = np.repeat(rows[start:start+size],g)
            h = np.tile(np.arange(g),size)
            x,y = q[h,i],do[h,i]
            acc = np.zeros_like(x)
            for b in blocks:
                j = np.arange(b*w,(b+1)*w)
                keep = i[:,None]>=j
                p = np.exp(np.where(keep, (x@k[j].T)*z['scale']-lse[h,i], -np.inf))
                ds = p*((y@v[j].T)-delta[h,i])
                acc += ds@k[j]
                u = keep.any(axis=0)
                dk[j[u]] += (ds.T@x)[u]*z['scale']
                dv[j[u]] += (p.T@y)[u]
                writes += u.sum()*d*2*4
                tiles += 1
            dq[h,i] = acc*z['scale']
    ref = (z['dq_ref'][0], z['dk_ref'][0,0], z['dv_ref'][0,0])
    errors = [np.linalg.norm(r-a)/np.linalg.norm(r) for r,a in zip(ref,(dq,dk,dv))]
    assert max(errors)<2e-4
    return (tiles, tiles*w*d*2*4/2**20, writes/2**20, dq.nbytes/2**20, *errors)

out = csv.writer(sys.stdout)
out.writerow(['case','q_tokens','tiles','dkv_fixpipe_MiB','dkv_updates_MiB','dq_once_MiB','dq_relL2','dk_relL2','dv_relL2'])
for case in ['shared','interleaved']:
    with np.load(Path(__file__).resolve().parents[1]/'fixtures'/(case+'.npz')) as f:
        z = dict(f)
    for size in (1,4,16):
        out.writerow([case,size,*measure(z,size)])
