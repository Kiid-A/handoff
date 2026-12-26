# BlockPlan & TilingData ABI 契约（v0）

本文件定义前端（Python `BlockPlan`）与后端（Ascend 950 `arch35` Host/Kernel）之间的唯一数据契约。对应 C++ 头文件见 `csrc/common/block_plan_abi.h`。

## 1. 块类型编码（`BlockType`）

| 枚举名 | 值 (`uint8_t`) | 语义 |
| :--- | :---: | :--- |
| `BLOCK_EMPTY` | `0` | 全掩码块，不进入压缩表、直接跳过计算 |
| `BLOCK_PARTIAL` | `1` | 部分有效块，需在 UB 内逐元素施加掩码（含 Causal / 局部窗口 / 边界尾块） |
| `BLOCK_FULL` | `2` | 全有效块，跳过逐元素掩码构造，直接进入 Online Softmax |

## 2. 压缩块表（CSR-like Per-Head / Per-Group）

令有效调度头数为 `H_plan`（共享掩码时 `H_plan = 1`，逐头异构时 `H_plan = H_q` 或 `H_kv`），Q 方向块数为 `N_qb = ceil(L_q / B_q)`，活跃非空块总数为 `NNZ_blk`：

| 字段 | dtype | shape | 说明 |
| :--- | :--- | :--- | :--- |
| `kv_block_offsets` | `int32` | `[H_plan * N_qb + 1]` | 每个 `(h, q_blk)` 在 `kv_block_indices` 中的起止偏移，单调非递减 |
| `kv_block_indices` | `int32` | `[NNZ_blk]` | 活跃 KV 块编号（若启用 `score_desc`，按重要性降序排列以支持 Speculative Online Softmax） |
| `block_types` | `uint8` | `[NNZ_blk]` | 与 `kv_block_indices` 一一对应，仅含 `1 (PARTIAL)` 或 `2 (FULL)` |

## 3. 路由与执行元数据（`BlockPlanTilingData`）

- **核函数模板路由（`kernel_family`）**：
  - `0 = SEQ_DRIVEN`：序列驱动模板（适用于 MHA/GQA Prefill 与训练）。
  - `1 = HEAD_PACKED`：Head 打包模板（适用于 GQA/MQA/MLA/MSA2 Decode 及大 `G` 小块场景）。
- **反向遍历路由（`bwd_mode`）**：
  - `0 = KV_OUTER`：高 KV 扇入 / `G / B_k` 较小时优先，减少原子累加冲突。
  - `1 = Q_OUTER`：大 `G / B_k`（如 DSA、MSA2）且低 KV 扇入时优先，降低 KV 重复读取。
- **顺序标记（`order_mode`）**：`0 = ASCENDING`，`1 = SCORE_DESC`。
- **Phase 2 量化预留钩子（当前 Phase 1 默认为 `0` / `nullptr`）**：
  - `kv_quant_mode`：`0 = NONE (BF16/FP16)`、`1 = FP8_SYMMETRIC`、`2 = INT4_ASYMMETRIC`。
  - 预留 `k_scale / v_scale` 及可选 `k_offset / v_offset` 指针位，隔离在 `PhysicalTile` 层。

## 4. 昇腾 950（`DAV_3510`）硬性约束

1. 所有进入片上的块行宽须满足 32B 对齐（或显式通过 `DataCopyPad` / RegBase 非对齐加载处理尾块）。
2. 单 AIV 可用 UB 上限以运行时 `GetCoreMemSize(UB)` 为准（典型 248 KB；混用 SIMT 时为 DCache 预留 ≥32 KB，上限 ≤216 KB）。
3. 全空行（`kv_block_offsets[r] == kv_block_offsets[r + 1]`）必须直接写回 `O = 0` 与约定哨兵 `LSE`，禁止进入 `Exp / Div` 触发 Subnormal 或 `NaN`。
