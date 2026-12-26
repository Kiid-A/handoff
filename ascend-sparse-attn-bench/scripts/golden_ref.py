"""小尺寸 FP32 参考。PyTorch 是使用本模块时的可选依赖。"""
import torch
from cases import visible

def reference(meta, indices, q, k, v):
    s = meta["shape"]
    group = s["H_q"] // s["H_kv"]
    k = k.float().repeat_interleave(group, dim=1)
    v = v.float().repeat_interleave(group, dim=1)
    scores = (q.float() @ k.transpose(-1, -2)) / s["D_qk"] ** 0.5
    keep = torch.stack([
        torch.stack([torch.stack([torch.from_numpy(visible(meta, indices, b, h, i))
                                  for i in range(s["L_q"])]) for h in range(s["H_q"])])
        for b in range(s["B"])]).to(q.device)
    active = keep.any(dim=-1, keepdim=True)
    logits = torch.where(active, scores.masked_fill(~keep, -torch.inf), 0.)
    probs = logits.softmax(-1).masked_fill(~keep, 0.)
    return probs @ v, logits.logsumexp(-1).masked_fill(~active.squeeze(-1), -torch.inf)
