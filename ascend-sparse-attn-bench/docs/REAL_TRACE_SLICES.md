# 真实上游 Trace 切片说明与实测稀疏率

本文档说明仓库中来自真实上游 workload 的稀疏注意力切片用例、按需本地缓存拉取方式、坐标语义约束，以及实测的元素级与块级稀疏率统计。

## 1. 按需拉取与本地缓存机制

为避免二进制附件膨胀 Git 仓库，所有 `.npz` 附件均被 `.gitignore` 忽略，仓库仅提交 `metadata/<case_id>/meta.json`（含固定上游 commit 与 SHA-256 摘要）及确定性提取脚本：

1. **首次拉取（或新机器复现）**：
   ```bash
   python datasets/extract_flashinfer_dsa.py
   ```
   脚本固定从 `flashinfer-ai/flashinfer-trace` commit `da915083d4c7c5e61aa3005e3d17ae488e0fc71c` 下载原始 `.safetensors`，在 `.cache/<case_id>/` 下的临时目录生成确定性压缩 `.npz`，**与 `meta.json` 中的 `payload.sha256` 比对通过后**才原子替换到 `.cache/<case_id>/payload.npz`。
2. **纯 JSON 边界用例**：`text_flashinfer_mla_ragged_3157` 的 `cu_seqlens`（63 个整数）直接内联在 `meta.json` 中，无需额外 `.npz`。
3. **无外网昇腾测试机迁移**：直接拷贝已生成的 `.cache/` 目录即可，调用 `scripts/cases.py:load_case(..., require_payloads=True)` 时会自动校验 SHA-256。

## 2. 坐标语义与口径说明（重要）

* **DSA 分页槽位坐标（`coordinate: paged_kv_slot`, `page_size: 64`）**：
  * 上游 `dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64` 定义的 `sparse_indices` 编码为 `page_idx * 64 + offset`，指向展平后的分页 KV cache，**不是逻辑 token 位置**。
  * 因此这两条用例（`text_flashinfer_dsa_q5`、`text_flashinfer_dsa_q124`）用于验证**按指定槽位取 KV 的正确性与访存行为**，不得声明 `causal=true`，也不宜直接用于分析“模型关注多远以前的历史 token”。
  * 上游记录给出的是 `num_tokens=5/124`、`num_pages=6419`（总 KV 池容量 `410,816` 槽位），未标注 prefill/decode；`meta.json` 中的 `L_kv=8192` 是为容纳两份附件最大槽位（`6532` / `6349`）而选定的**派生本地测试容量**，不是真实请求上下文长度。
* **MLA 变长打包边界（`family: document_causal`）**：
  * `text_flashinfer_mla_ragged_3157` 直接取自 `mla_ragged_prefill_causal_h16_qk192_vo128`（`qo_indptr == kv_indptr`，62 段序列打包，总长 `3157`），属于逻辑序列内的严格文档因果掩码。

## 3. 实测稀疏率与结构统计

以下数据均由 `scripts/cases.py` 加载真实切片后实测得出（Q/K/V 为本地标准正态占位）：

| 用例 ID | 掩码族 / 坐标 | 形状 (`B, H_q, H_kv, L_q, L_kv`) | 有效可见元素数 | 元素密度（稀疏率） | 块级密度 `64×64` / `128×128` | 附件体积（`.npz`） |
| :--- | :--- | :--- | ---: | :--- | :--- | ---: |
| `text_flashinfer_dsa_q5` | `selected_tokens` / `paged_kv_slot` (`ps=64`) | `(1, 16, 1, 5, 8192*)` | `2,994` | 派生 8192：`7.31%`（`92.69%`）<br>上游 KV 池 410816：`0.15%`（`99.85%`） | `79.69%` / `81.25%`（基于 8192） | `4.9 KB` |
| `text_flashinfer_dsa_q124` | `selected_tokens` / `paged_kv_slot` (`ps=64`) | `(1, 16, 1, 124, 8192*)` | `225,385` | 派生 8192：`22.19%`（`77.81%`）<br>上游 KV 池 410816：`0.44%`（`99.56%`） | `69.53%` / `70.31%`（基于 8192） | `157.6 KB` |
| `text_flashinfer_mla_ragged_3157` | `document_causal` / `cu_seqlens` | `(1, 16, 16, 3157, 3157)` | `82,519` | Full：`0.83%`（`99.17%`）<br>Causal：`1.66%`（`98.34%`） | `3.96%` / `7.84%` | `0 B`（内联 JSON） |

> `*` `L_kv=8192` 为容纳最大槽位（`6532` / `6349`）的派生测试容量；上游 `num_pages=6419` 对应展平 KV 池总容量 `410,816`。

### 关键结构观察与按拉取方式核算的访存压力
表中读取量均为理论估算（MiB），统一由 `python scripts/trace_stats.py` 生成：2D 整块路径与 Dense 对比均按完整 64 个 KV 槽位块核算（统一尾块口径），逐行路径假设每个有效索引读取一次。不计缓存命中、事务对齐或调度，不代表实测 HBM 流量或运行速度。

按块读取时，**元素稀疏率高不代表按块执行一定省**；更准确的做法是按具体算子的**拉取方式（2D BlockMask 块共享 vs 逐 query 索引 Gather）**分别核算 `Empty / Partial / Full` 三态块分布与理论 KV 读取量（以下均按 `BF16`、单 batch 全 KV head 核算，DSA 按 MLA latent `576` 维 = `1,152 B/slot`、MLA ragged 按 `(192+128)*2*16`）：

| 用例 ID | `64×64` 三态块 (`Empty / Partial / Full`) | 非空块内填充率 | 2D BlockMask KV 估算 | 逐 Query Slot Gather 估算 | 关键结论 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `text_flashinfer_dsa_q5` | `26 / 102 / 0`（共 128） | `9.17%` | `7.17 MiB` | **`3.29 MiB`**（`0.46×`） | 仅 5 个 query 且选中页较分散；按估算读取量计，逐 query gather 比 2D 块少 **54%** |
| `text_flashinfer_dsa_q124` | `78 / 178 / 0`（共 256） | `31.92%` | **`12.52 MiB`** | `247.62 MiB`（`19.78×`） | 124 个 query 大量复用同一批 KV 槽位；若不做跨 query 块共享，朴素逐 query gather 的估算读取量约为整块路径的 **19.78×** |
| `text_flashinfer_mla_ragged_3157` | `2401 / 99 / 0`（共 2500） | `20.68%` | **`61.88 MiB`**（Dense 整块 `1,562.50 MiB`） | — | 跳过 96.04% 空块，KV 读取量估算降为 Dense 整块的 **`3.96%`**；因单段 44~59 < 64，99 个非空块全为 `Partial`，应优先检查块内掩码开销 |

**对块稀疏格式设计与昇腾亲和性的直接启发**：
1. **不能只看元素稀疏率，必须按拉取方式算访存**：当 `L_q` 很小且 query 间命中页重叠低（`dsa_q5`），2D 块膨胀严重（块内填充率仅 `9.17%`），**逐 query 索引 Gather** 访存更省；当 `L_q` 增大且 query 间高度复用同一批 KV（`dsa_q124`），**跨 query 块共享（2D BlockMask / Q-tile 复用）** 可比朴素逐 query Gather 节省近 **20×** KV 访存。
2. **三态块（`Empty / Partial / Full`）直接决定 Vector 压力**：`mla_ragged_3157` 虽跳过 96% 空块但 99 个活跃块全为 `Partial`，格式与算子实现上需优先控制 Partial 块的块内掩码开销。

## 4. 已收集配置、待接入的其余复杂数据源

* **Video DiT 3D STA（`hao-ai-lab/FastVideo@a04639fa`）**：
  * 已核实官方 `fastvideo-kernel/tests/test_sta.py` + `support_flex_sta.py` 参数：`grid_thw=[18, 48, 80]`（`L_q=L_kv=69,120`）、`tile_thw=[6, 8, 8]`（单 tile `384` token，共 `180` tile）、`window_tiles_thw=[3, 3, 5]`（`H_q=H_kv=24, D=128`）。
  * 因 `kernel_center` 边界夹紧，每个 query tile 精确可见 `3×3×5 = 45/180` 个 tile，**元素密度精确为 `25.00%`（稀疏率 `75.00%`）**；且 `384` 为 `64` 与 `128` 的整数倍，在 tile-first 展平序下 **`64×64` 与 `128×128` 块级密度均为 `25.00%`（0% 块膨胀）**。
* **NSA（`NextTransformer/NSA-49B-Tokens@27f5b979`）**：
  * 已核实该开源权重为 **1.38B 参数**（`model.safetensors = 4.02 GB`，"49B" 指训练 token 数），`width=1536, heads=12, layers=23, sequence_len=2048, block_size=32, compression_size=32, local_window=512, sparse_topk=256`。
  * 公开仓库无静态导出的 `block_indices`；后续可在具备单卡 GPU（≥8 GB 显存）的环境中拉取该 4.02 GB 权重，Hook 前向导出 1~2 条真实 `block_indices` 后按 `.cache/<case_id>/payload.npz` + SHA-256 模式接入 `selected_blocks`。
* **AscendGYM（`SLAI-AITP/AscendGYM@2b8c80c6` `sparse_flash_attention`）**：
  * 公开 GitHub 仓库仅含任务元信息 `task.json`，其 `ops_src/ops_transformer` 黄金张量位于独立子模块中未公开托管，暂无法直接免鉴权拉取。
