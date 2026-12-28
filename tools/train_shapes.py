"""Paired packed-training stress inputs, not captures. Never form an L x L mask."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ascend-sparse-attn-bench/scripts'))
from cases import load_case
CASES = ('text_fineweb_doc_32k', 'text_fineweb_docwindow_32k')


def describe(n, dtype):
    doc, window = [load_case(name, length=n, dtype=dtype)[0] for name in CASES]
    cu = doc['mask']['cu_seqlens']
    segments, rule = window['mask']['components']
    width = rule['width']
    if (cu != segments['cu_seqlens'] or doc['inputs'] != window['inputs']
            or doc['shape'] != window['shape'] or rule['kind'] != 'causal_window'
            or window['mask']['combine_op'] != 'intersect'):
        raise ValueError('expected same inputs and document boundaries plus a causal window')
    lengths = np.diff(cu)
    extra = np.maximum(lengths - width, 0)
    counts = [x['stats']['visible_elements'] for x in (doc, window)]
    if int((extra * (extra + 1) // 2).sum()) != counts[0] - counts[1]:
        raise ValueError('window count disagrees with metadata')
    return dict(source='synthetic', cases=list(CASES), shape=doc['shape'], dtype=dtype,
                layout='BHSD', seed=doc['inputs']['seed'], scale=doc['shape']['D_qk'] ** -0.5,
                reference='FP32, natural log LSE, no dropout', window_including_self=width,
                cu_seqlens=cu, docs=len(lengths), longest=int(lengths.max()),
                affected_docs=int((extra > 0).sum()), affected_rows=int(extra.sum()),
                visible_per_head=dict(doc=counts[0], window=counts[1]))


def reference(x, width, expected):
    """Direct masked softmax + autograd per query chunk; sum dK/dV across chunks."""
    import torch
    q, k, v, do = (x[key][0] for key in ('q', 'k', 'v', 'do'))
    h, n, d = q.shape
    hk = k.shape[0]
    out = torch.empty_like(do, dtype=torch.float32)
    lse = torch.empty(h, n)
    dq, dk, dv = [torch.zeros_like(t, dtype=torch.float32) for t in (q, k, v)]
    edges = 0
    cu = x['cu_seqlens'].tolist()
    for start, stop in zip(cu, cu[1:]):
        for i in range(start, stop, 128):
            end = min(i + 128, stop)
            left = max(start, i - width + 1)
            rows, cols = slice(i, end), slice(left, end)
            a, b, c = [t.float().detach().requires_grad_() for t in (q[:, rows], k[:, cols], v[:, cols])]
            delta = torch.arange(i, end)[:, None] - torch.arange(left, end)
            keep = (delta >= 0) & (delta < width)
            edges += int(keep.sum())
            scores = (a.reshape(hk, -1, d) @ b.transpose(1, 2)).reshape(h, end-i, -1)
            scores = (scores * (d ** -0.5)).masked_fill(~keep, -torch.inf)
            p = scores.softmax(-1).reshape(hk, -1, end-left)
            o = (p @ c).reshape(h, end-i, -1)
            da, db, dc = torch.autograd.grad(o, (a, b, c), do[:, rows].float())
            out[:, rows] = o.detach()
            lse[:, rows] = scores.detach().logsumexp(-1)
            dq[:, rows] = da
            dk[:, cols] += db
            dv[:, cols] += dc
    if edges != expected:
        raise ValueError((edges, expected))
    return {key: t.unsqueeze(0) for key, t in dict(o=out, lse=lse, dq=dq, dk=dk, dv=dv).items()}


def generate(spec, path):
    import torch
    path = path.resolve()
    if (ROOT / 'runs') not in path.parents or path.exists():
        raise SystemExit('--out 请指定 runs/ 下的新目录')
    path.mkdir(parents=True)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    rng = torch.Generator().manual_seed(spec['seed'])
    dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}[spec['dtype']]
    s = spec['shape']
    def tensor(heads, dim):
        return torch.randn(1, heads, s['L_q'], dim, generator=rng).to(dtype)
    x = dict(q=tensor(s['H_q'], s['D_qk']), k=tensor(s['H_kv'], s['D_qk']),
             v=tensor(s['H_kv'], s['D_v']), do=tensor(s['H_q'], s['D_v']),
             cu_seqlens=torch.tensor(spec['cu_seqlens'], dtype=torch.int32))
    torch.save(x, path / 'inputs.pt')
    for name, width in [('doc', s['L_q']), ('window', spec['window_including_self'])]:
        torch.save(reference(x, width, spec['visible_per_head'][name]), path / (name+'.pt'))
        print(name, 'OK', flush=True)
    (path / 'spec.json').write_text(json.dumps(dict(spec, torch=torch.__version__), indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--length', type=int, choices=[4096, 8192, 16384, 32768])
    parser.add_argument('--dtype', choices=['fp16', 'bf16'], default='bf16')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if bool(args.length) != bool(args.out):
        parser.error('--length 与 --out 必须一起使用')
    if args.out:
        generate(describe(args.length, args.dtype), args.out)
    else:
        print('length docs longest affected_docs affected_rows doc_scores/head window_scores/head')
        for length in (4096, 8192, 16384, 32768, 131072):
            s = describe(length, args.dtype)
            print(length, s['docs'], s['longest'], s['affected_docs'], s['affected_rows'],
                  *s['visible_per_head'].values())
