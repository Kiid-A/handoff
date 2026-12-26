"""CPU only. Run from repo root with PYTHONPATH=ascend-sparse-attn/python.
Uses the PyTorch 2.8.0 internal graph builder, not an NPU compiler.
"""
import numpy as np
import torch
from torch._higher_order_ops.flex_attention import create_fw_bw_graph
from ascend_sparse_attn.tiled import plan_attention, sparse_attention, sparse_attention_backward

torch.set_num_threads(1)
print('CPU PyTorch',torch.__version__)
def transform(x,b,h,i,j):
    return torch.tanh(x)
sample=(torch.tensor(0.2,requires_grad=True),)+tuple(torch.tensor(0,dtype=torch.int32) for _ in range(4))
_, joint=create_fw_bw_graph(transform,sample,())
print('Generated score backward graph:',joint.code)
def generated_derivative(x,b,h,i,j):
    # Pointwise score transform: use a unit cotangent to get df/dx.
    t=torch.from_numpy(x)
    return joint(t,b,h,i,j,torch.ones_like(t))[0].numpy()

rng=np.random.default_rng(284)
B,H,G,L,D=1,4,2,31,8
q,k,v,do=[rng.normal(size=(B,heads,L,D)) for heads in (H,G,G,H)]
doc=np.repeat(np.arange(3),[7,11,13])
def mask(b,h,i,j):
    return (j<=i)&(doc[i]==doc[j])
vis=mask(0,0,np.arange(L)[:,None],np.arange(L)[None,:])
idx=np.full((B,1,L,vis.sum(-1).max()),-1,dtype=np.int32)
for i,row in enumerate(vis):
    idx[0,0,i,:row.sum()]=np.flatnonzero(row)[::-1]
plans={'mask_mod':plan_attention(q,k,v,mask_mod=mask,tile=(8,8)),
       'idx':plan_attention(q,k,v,indices=idx,tile=(8,8),packing='hybrid')}
qt,kt,vt=[torch.tensor(x,requires_grad=True) for x in (q,k,v)]
raw=qt@kt.repeat_interleave(H//G,dim=1).transpose(-2,-1)*D**-.5
logits=torch.tanh(raw).masked_fill(~torch.tensor(vis),-torch.inf)
out=logits.softmax(-1)@vt.repeat_interleave(H//G,dim=1)
grad=torch.autograd.grad(out,(qt,kt,vt),torch.tensor(do))
def errors(actual,expected):
    return np.array([np.abs(x-y.detach().numpy()).max() for x,y in zip(actual,expected,strict=True)])
for name,plan in plans.items():
    res=sparse_attention(q,k,v,plan,score_mod=lambda x,*_:np.tanh(x))
    for traversal in ['q_outer','kv_outer']:
        def compare(fn):
            grads=sparse_attention_backward(q,k,v,do,res,traversal=traversal,score_grad=fn)
            return errors([res.out,*grads],[out,*grad])
        ok=compare(generated_derivative)
        wrong=compare(lambda x,*_:np.ones_like(x))
        print(name,traversal,'max abs error [O, dQ, dK, dV]')
        print('  generated tanh derivative:',ok)
        print('  intentionally using df/dx=1:',wrong)
        assert ok.max()<1e-12 and wrong[1:3].min()>1e-3 and wrong[3]<1e-12
