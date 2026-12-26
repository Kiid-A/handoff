"""Run: python flex_train_probe.py PATH_TO_TRAINING (PyTorch 2.8 CPU, NumPy).
Counts logical BlockMask entries, not device tiles or timings.
"""
import csv
from pathlib import Path
import sys
import torch
import numpy as np
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

torch.set_num_threads(2)
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(['sample','B','Hq','Hkv','seq_len','tile','valid','causal_nonempty','partial','full','fill','fwd_max_abs','dq_max_abs','dk_max_abs','dv_max_abs'])
for s in ('00','07'):
    for name in ('token_token','gated_block','gated_window','document_document'):
        case = f'{name}_{s}'
        with np.load(Path(sys.argv[1])/(case+'.npz')) as z:
            q,k,v,do,ref,dq,dk,dv,keep = [torch.from_numpy(z[x]) for x in ('q','k','v','do','o','dq','dk','dv','keep')]
        B,H,L,D = q.shape
        assert L==256 and keep.shape==(B,H,L,L) and not keep.triu(1).any()
        def allowed(b,h,i,j):
            return keep[b,h,i,j]
        for tile in (32,64,128):
            bm = create_block_mask(allowed, B,H,L,L, device='cpu',BLOCK_SIZE=tile)
            p, f = int(bm.kv_num_blocks.sum()),int(bm.full_kv_num_blocks.sum())
            assert (p,f)==(int(bm.q_num_blocks.sum()),int(bm.full_q_num_blocks.sum()))
            n=L//tile
            counts=keep.view(B,H,n,tile,n,tile).sum((3,5))
            assert (p+f,f)==(int((counts>0).sum()),int((counts==tile**2).sum()))
            torch.testing.assert_close(bm.to_dense().bool(),counts>0)
            err=['']*4
            if tile==64:
                # Pad 12 DV columns to 16 for this version of eager FlexAttention.
                q.requires_grad_(); k.requires_grad_(); v.requires_grad_()
                padded_v=torch.nn.functional.pad(v,(0,D-v.size(-1)))
                o=flex_attention(q,k,padded_v,enable_gqa=True,block_mask=bm)[...,:v.size(-1)]
                grads=torch.autograd.grad(o,(q,k,v),do)
                err=[]
                for x,y in zip((o,*grads),(ref,dq,dk,dv)):
                    torch.testing.assert_close(x,y,atol=1e-10,rtol=1e-9)
                    err.append(float((x.detach()-y).abs().max()))
            out.writerow([case,B,H,k.shape[1],L,tile,int(keep.sum()),B*H*n*(n+1)//2,p,f,round(int(keep.sum())/((p+f)*tile**2),6),*err])
