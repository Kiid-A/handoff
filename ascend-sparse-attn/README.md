# ascend-sparse-attn

面向昇腾 950（`DAV_3510` / `arch35`）的通用块稀疏注意力（FlexAttention-like）算子库。

## CPU 前反向原型

[分块实现](python/ascend_sparse_attn/tiled.py) 接受布尔规则、MaskSpec、token / block 索引及其交集。它用 FP64 验证精确分块算法；下方的 950 Host 与 Kernel 为设计目标。

```python
import numpy as np
from ascend_sparse_attn import plan_attention, sparse_attention, sparse_attention_backward

rng = np.random.default_rng(17)
q = rng.normal(size=(1, 4, 8, 16))
k = rng.normal(size=(1, 2, 8, 16))
v = rng.normal(size=(1, 2, 8, 8))
plan = plan_attention(q, k, v, mask_mod=lambda b, h, i, j: (j <= i) & (i-j < 4),
                      tile=(4, 4))
state = sparse_attention(q, k, v, plan)
dq, dk, dv = sparse_attention_backward(q, k, v, np.ones_like(state.out), state,
                                        traversal="kv_outer")
```

将 mask_mod 换成 indices 即可执行逐行选择，形状为 [B,1 或 Hkv 或 Hq,Lq,T]，-1 填充。块索引另传 `index_unit="block", block_size=64`。packing 支持 seq_driven、head_packed、hybrid 和 auto。两次调用之间保持输入及可见性不变。traversal 可切换 q_outer / kv_outer，对照同一计划的两种归约顺序。

如有相邻的题库仓库、Python 3.11、PyTorch 和三份 DSA 缓存，可运行 [DSA 对照](scripts/probe_dsa.py)。默认只核对 q5 的梯度，追加 `--all-grads` 可核对三个完整尺寸。

```bash
OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  PYTHONPATH=python:../ascend-sparse-attn-bench/scripts python scripts/probe_dsa.py --all-grads
```

## 架构分层

采用 **Plan / Run 两阶段** 与三层抽象解耦：

1. **`MaskSpec`（语义真源）**：硬件无关的稀疏掩码定义（Causal、Sliding Window、Block-Sparse、STA、DSA、真实 Trace 等）。
2. **`BlockPlan`（表示与调度）**：将掩码降维为 `Empty / Partial / Full` 块表与 CSR 压缩索引，并在 Host 侧完成代价模型路由（`seq_driven` vs `head_packed`、反向 `q_outer` vs `kv_outer`、Split-KV 与负载均衡）。
3. **`PhysicalTile`（昇腾 950 执行）**：收敛至 2–3 套 `arch35` 核函数模板，面向 `1C:2V`、`L0C → UB` / `UB → L1` 片上直通、单 AIV 248 KB 独立 UB、SIMD-RegBase 与 SIMT 混合编程。

## 目录结构

```text
ascend-sparse-attn/
├── docs/abi/                  # BlockPlan 与 TilingData 版本化 ABI 契约
├── python/ascend_sparse_attn/   # MaskSpec / BlockPlan / 248 KB UB 预算校验 / 参考实现
├── csrc/
│   ├── common/                # Host/Device 共享 ABI 头文件
│   ├── arch35/                # Ascend 950 (DAV_3510) Host Tiling 与 Kernel
│   ├── standalone/            # 轻量 C++ 直调入口（单算子调试 / CPU Debug / msprof）
│   └── torch_ext/             # torch.library (PrivateUse1) 注册与 Autograd 桥接
├── tests/
│   ├── unit/                  # L0 无卡单测（契约、压缩、UB 预算、Golden 自洽）
│   ├── accuracy/              # L1/L2 精度门禁（对接 ascend-sparse-attn-bench）
│   └── bench/                 # L2 950 真机性能与时延采集（含 P90/P99、TTFT/TPOT）
└── .github/workflows/         # 无卡 CI
```

## 三级验证流程

- **L0（本地 / GitHub CI，无卡）**：`pytest tests/unit -q`，验证 `MaskSpec → BlockPlan` 压缩正确性、路由策略、248 KB UB 预算与参考实现。
- **L1（CPU Debug / 仿真）**：基于 `csrc/standalone/` 触发 `ASCENDC_CPU_DEBUG` 参数断言（如 Fixpipe 对齐与双目标检查）及流水仿真。
- **L2（昇腾 950PR / 950DT 真机）**：对接 [ascend-sparse-attn-bench](https://github.com/ParCIS/ascend-sparse-attn-bench) 跑精度门禁与 `msprof` 性能回归。

## 快速开始（L0 无卡验证）

```bash
pip install -e ".[dev]"
pytest tests/unit -q
```
