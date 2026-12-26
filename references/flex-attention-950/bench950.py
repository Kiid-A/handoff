"""Ascend 950 编译前向 A/B，使用阅读包所列 torch-npu + PyTorch 2.13 接口。
python bench950.py --case doc --length 4096
python bench950.py --case start --length 32768
python bench950.py --case causal --length 32768 --reverse

每个分支独立进程，强制内联仅在测试进程中关闭 Mask Out，检查实际 lowering。
build 和 direct_build 都从常驻设备的辅助数组开始，后者直接用行起点建表。
计时包含 Python 调用和同步，不含生成输入。首调含编译/执行，不等于纯编译时间。
两个分支分别使用上游与 NPU 模板，对比的是实现整体；不能将差值全归给掩码。
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent


def run(args):
    import torch
    import torch_npu
    if not torch.npu.is_available():
        raise RuntimeError("需要可用的 NPU")
    lower = importlib.import_module("torch_npu._inductor.kernel.flex_attention")
    from torch.nn.attention.flex_attention import AuxRequest, create_block_mask, flex_attention
    if not getattr(create_block_mask, "_npu_metadata_patch_applied", False):
        raise RuntimeError("未注册匹配的 NPU 建表入口，请检查版本")
    route = args.worker
    observed = set()
    mapping = lower._build_runtime_compact_sparse_mask_mapping
    inline = lower._lower_flex_attention_mask_in

    def trace_mapping(*a, **kw):
        if kw.get("context") == "forward":
            observed.add("out")
        return mapping(*a, **kw)

    def trace_inline(*a, **kw):
        observed.add("in")
        return inline(*a, **kw)

    lower._build_runtime_compact_sparse_mask_mapping = trace_mapping
    lower._lower_flex_attention_mask_in = trace_inline
    if route == "in":
        lower._supports_flex_attention_mask_out = lambda: False

    n = args.length
    torch.manual_seed(17)
    info = json.loads((ROOT / "fineweb.json").read_text())
    cu = torch.tensor(info["mask"]["cu_seqlens"], dtype=torch.int32)
    doc = torch.repeat_interleave(torch.arange(cu.numel()-1), cu.diff().long())[:n]
    start = cu[doc] if args.case != "causal" else torch.zeros(n,dtype=torch.int32)
    docs = doc.int().to("npu")
    starts = start.to("npu")

    def causal(b,h,q,k):
        return k <= q

    def by_doc(b,h,q,k):
        return (k <= q) & (docs[q] == docs[k])

    def by_start(b,h,q,k):
        return (k <= q) & (starts[q] <= k)

    mask = {"causal": causal, "doc": by_doc, "start": by_start}[args.case]
    def make_mask():
        return create_block_mask(mask, None, None, n, n, device="npu", BLOCK_SIZE=128)

    def timed(fn):
        torch.npu.synchronize()
        t = time.perf_counter()
        result = fn()
        torch.npu.synchronize()
        return (time.perf_counter()-t)*1000, result

    # 同一随机种子在 CPU 产生完全相同的输入，拷贝不计入计时。
    q,k,v = [torch.randn(1,h,n,128,dtype=torch.bfloat16).to("npu") for h in (32,8,8)]
    build_cold,bm = timed(make_mask)
    build = []
    for _ in range(3):
        del bm
        dt,bm = timed(make_mask)
        build.append(dt)
    from direct import from_starts, check
    direct_ms = []
    for trial in range(4):
        dt, direct = timed(lambda: from_starts(starts,mask))
        if trial:
            direct_ms.append(dt)
    check(bm,direct)
    del direct
    compiled = torch.compile(flex_attention,backend="inductor",fullgraph=True,dynamic=False)
    def fwd():
        return compiled(q,k,v,block_mask=bm,enable_gqa=True,
                        kernel_options={"BLOCK_M":64,"BLOCK_N":64},
                        return_aux=AuxRequest(lse=True))

    first,(out,aux) = timed(fwd)
    if observed != {route}:
        raise RuntimeError(f"未能确认指定分支：expected={route}, observed={observed}")
    # 抽查四个头的首尾、块界和文档边界；参考结果按 FP32 计算。
    rows = sorted({0,127,128,141,142,n//2,n-1})
    errors = [0.,0.]
    for h in (0,3,4,31):
        qi = q[0,h].cpu()[rows].float()
        score = qi @ k[0,h//4].cpu().float().T / (128**0.5)
        col = torch.arange(n)
        valid = (col >= start[rows,None]) & (col <= torch.tensor(rows)[:,None])
        score.masked_fill_(~valid,-torch.inf)
        ref = score.softmax(-1) @ v[0,h//4].cpu().float()
        for i,(actual,expected,tol) in enumerate((
            (out[0,h].cpu()[rows].float(),ref,0.025),
            (aux.lse[0,h].cpu()[rows].float(),score.logsumexp(-1),0.01))):
            errors[i] = max(errors[i], (actual-expected).abs().max().item())
            torch.testing.assert_close(actual,expected,rtol=0.01,atol=tol)
    del out,aux
    for _ in range(4):
        fwd()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    initial = torch.npu.memory_allocated()
    samples = [timed(fwd)[0] for _ in range(args.iters)]
    peak = torch.npu.max_memory_allocated() - initial
    print(json.dumps(dict(route=route,case=args.case,n=n,torch=torch.__version__,
                          torch_npu=torch_npu.__version__,device=torch.npu.get_device_name(0),
                          partial=int(bm.kv_num_blocks.sum().item()),
                          build_first_ms=build_cold,build_median_ms=statistics.median(build),
                          direct_build_median_ms=statistics.median(direct_ms),
                          first_call_ms=first,fwd_median_ms=statistics.median(samples),
                          fwd_samples_ms=samples,peak_extra_MiB=peak/2**20,
                          sample_max_abs_error_O_LSE=errors)),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case",choices=("doc","start","causal"),default="doc")
    p.add_argument("--length",type=int,choices=(4096,8192,16384,32768),default=4096)
    p.add_argument("--iters",type=int,default=20)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--worker",choices=("in","out"),help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.iters < 1:
        p.error("--iters must be positive")
    if args.worker:
        run(args)
    else:
        for route in (("out","in") if args.reverse else ("in","out")):
            with tempfile.TemporaryDirectory() as d:
                env = dict(os.environ,TORCHINDUCTOR_NPU_BACKEND="default",
                           TORCHINDUCTOR_CACHE_DIR=d,TRITON_CACHE_DIR=d+"/triton",
                           TORCHINDUCTOR_FX_GRAPH_CACHE="0",
                           TORCHINDUCTOR_ASCEND_FLEX_ATTENTION_FWD_MASK_WORKSPACE_BYTES="268435456")
                subprocess.run([sys.executable,__file__,*sys.argv[1:],"--worker",route],
                               env=env,check=True)
