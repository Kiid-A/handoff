"""CPU-only: trace actual FlexAttention graphs; backend counts Dynamo captures, not NPU binaries."""
import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
graphs=[]
def inspect(gm,inputs):
    graphs.append(gm)
    print('graph',len(graphs))
    for name,m in gm.named_children():
        if 'mask' in name:
            print(name,m.code)
    return gm.forward
def attention(q,k,v,mask):
    return flex_attention(q,k,v,block_mask=mask)
def mask_for(doc,variant):
    def by_doc(b,h,q,k):
        return (k <= q) & (doc[q] == doc[k])
    start = torch.where(doc==0,0,torch.arange(doc.numel(),dtype=torch.int32)[doc==1][0])
    def by_start(b,h,q,k):
        return (k<=q) & (k>=start[q])
    return create_block_mask(by_doc if variant=='doc' else by_start,None,None,256,256,device='cpu',BLOCK_SIZE=128)
print(torch.__version__)
torch.manual_seed(123)
q,k,v=torch.randn(3,1,4,256,32)
compiled=torch.compile(attention,backend=inspect,fullgraph=True)
for n,variant in [(80,'doc'),(96,'doc'),(96,'start'),(80,'start')]:
    doc=(torch.arange(256)>=n).int()
    bm=mask_for(doc,variant)
    y=compiled(q,k,v,bm)
    ref=torch.cat([torch.nn.functional.scaled_dot_product_attention(q[:,:,sl],k[:,:,sl],v[:,:,sl],is_causal=True) for sl in (slice(None,n),slice(n,None))],dim=2)
    torch.testing.assert_close(y,ref,atol=1e-5,rtol=1e-5)
    print(variant,n,'graphs so far:',len(graphs),'max error:',float((y-ref).abs().max()))
