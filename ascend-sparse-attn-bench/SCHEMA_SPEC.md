# 怎样填写一个注意力用例

## 先选最接近的例子

| 已知输入 | family / encoding | 完整 JSON |
|---|---|---|
| 每个 query 能看到当前位置和之前的位置 | causal / parameters | [8 个 token 的因果掩码](metadata/text_reference_causal_8/meta.json) |
| 同一份 KV 上，最近三个位置加上开头一个位置 | composite / parameters | [滑窗与 sink 取并集](metadata/text_reference_sinkwindow_8/meta.json) |
| 每行已选好若干历史 token，需按索引访问 | selected_tokens / npz | [DSA 形式的合成索引](metadata/text_dsa_selected_8/meta.json) |

范围覆盖单一原始 KV 空间、等长 batch。FlashMask 区间、NSA 多分支、变长打包、物理页号等新输入请随 PR 提供原始格式样例、增加 schema 分支和独立参考，保留它们自己的坐标或分支语义。

## 填写字段

字段类型、枚举和必填关系以 [schema.json](schema.json) 为准。未定义的字段会报错。

| 字段 | 怎么填 |
|---|---|
| schema_version / case_id | 新增条目用 1.1。名称与目录相同，按 模态_来源_掩码_规模 命名。如 text_reference_sinkwindow_8。 |
| source | kind 取 synthetic、upstream_fixture、corpus_derived 或 model_export。reference 填生成脚本、上游文件链接或模型标识，revision 写对应的生成器版本、commit 或模型 revision。 |
| shape / dtype | B、H_q、H_kv、L_q、L_kv、D_qk、D_v 均为正整数。每组连续 H_q/H_kv 个 query head 共享同一个 KV head。dtype 是待测输入精度。 |
| q_start | 第一行 query 在逻辑 KV 序列的零基位置。第 i 行的位置为 q_start+i。L_q 和 L_kv 都是有效长度，本版输入无序列 padding。 |
| mask.semantics | visible 表示规则命中或索引列出的位置可见。masked 表示命中的位置屏蔽，取补集的范围是整行有效 KV。 |
| mask.empty_rows | forbid 表示每行至少一个可见位置。zero 允许空行，约定 O 为零，LSE 为负无穷。 |
| stats.sparsity_baseline | dense_q_by_kv，即分母为 L_q × L_kv，包含因果上三角。块统计另报 Q/K 块大小，边缘块按有效元素计。 |

### 窗口与索引

窗口宽度包含当前 token。causal_sink 也受因果约束。例二的 query 5 可见位置为 0、3、4、5。例三的 query 0 位于逻辑位置 3，只选 0 和 3。

动态附件只含一个名为 indices 的有符号 int32 或 int64 数组，形状为 [B, H_index, L_q, topk]。head_axis 为 shared、kv、query 时，H_index 分别为 1、H_kv、H_q。coordinate 为 `logical_kv` 时索引指向逻辑 token；为 `paged_kv_slot` 时索引指向展平后的分页 KV cache 槽位（`page_idx * page_size + offset`，可附 `page_size` 字段），仅用于验证按指定槽位取 KV，不代表逻辑 token 距离，且不得声明 `causal=true`。-1 表示未填满的槽位，有效位置不得重复。index_asc 会检查有效索引严格递增。score_desc 保留上游给出的分数顺序，仅凭索引无法核实分数。causal 为真时，校验最终可见位置不能晚于 query。

### 训练模板：双向窗口与合成块索引

`composite` 新增叶子 `{"kind":"band","left":128,"right":127}`。第 `pos` 行可见闭区间 `[pos−left, pos+right]` 与有效 KV 范围的交集，左右宽度不计自身。见[双向窗口](metadata/text_train_band_4k/meta.json)。

`selected_blocks` 可用 `encoding=generated` 替代外部附件。只接受合成全序列、`logical_kv`、`head_axis=query`、`index_asc`、`causal=true`。见[四行共享](metadata/text_train_row4_4k/meta.json)和[生成器](scripts/history_blocks.py)。`load_case` 直接返回 int32 索引 `[B,H_q,L_q,topk]`，同一规则应用于每个 batch，未用位置填 −1。

- `generator.kind=cyclic_history`。前 `history_blocks` 块构成历史池。每一行都选当前块，块内做因果裁剪。历史池内的行不额外选块。
- 历史池之后从 `r=0` 开始计行，`h` 为同一 KV 头下的 Q 头局部编号。从 `(floor(r/group_rows) × step + h × head_shift) mod history_blocks` 开始，循环选取 `counts[r mod len(counts)]` 个连续历史块，再将有效块号升序排列。`counts` 的最大值不能超过池大小，`topk` 至少再多 1 个槽位存当前块。
- 规则只生成索引；分组读取后仍按各头各行的原索引计算。[训练模板清单和比较方式](docs/TRAINING_TEMPLATES.md)。

### 附件怎么找

payload.uri 使用版本稳定的 obs:// 或 nas:// 地址，payload.sha256 是整个文件的 SHA-256。教学用 fixture:// 由仓库内生成器提供。把附件放到 .cache/<case_id>/payload.npz 后运行严格校验。元数据中不得写个人目录、密钥或临时签名链接。用例来自受限存储时，先取得数据访问权限。

参考结果直接从原始规则或索引计算。训练正向核对 O，算子返回 LSE 时一起核对自然对数口径的 LSE。

### 多文档因果掩码

`source.kind=corpus_derived` 表示用例由语料派生。对于 `family=document_causal`，将累计 token 边界写在 `mask.cu_seqlens`。这些数按 int32 解释，从 0 严格递增至 L_kv。每个区间左闭右开，该区间内的 query 可见从区间起点到自身的所有位置。相同的边界适用于本用例的所有 head 和 batch。[32K 实例](metadata/text_doc_causal_32k/README.md)

## 1.1 增量规范

每条新记录填写 purpose 和 inputs。inputs 包含 seed、distribution 和 dtype。torch_cpu_standard_normal 表示用一个指定种子的 CPU torch.Generator，按 Q、K、V 顺序，以对应的 [B,H,L,D] 生成 FP32 标准正态张量，再转到声明精度。两个 dtype 字段须一致。调研表所列正式用例附 survey，填写 scene、source_rule、structure、reproduce。stats.visible_elements 表示单个 batch、单个 head 的可见元素数。运行 validate_schema.py --write-index 将同时更新首页表 2 和用例索引。

| 场景 | 字段约定 | 目前可用范围 |
|---|---|---|
| 规则组合 | components 中的规则可取 union（任一命中）或 intersect（全部命中）。document 判断是否同篇，causal 判断能否看到未来；窗口和 sink 自带因果限制。 | 可加载并展开，见[组合实例](docs/MASK_COMPOSITION.md) |
| 逐 query 选块 | selected_blocks 使用 index_unit=block、block_size；selected_tokens 使用 token。逻辑块编号从 0 起，末块截到 L_kv，因果块内只保留过去与当前位置。 | 可加载并展开 |
| 多个 KV 空间 | multi_branch 的 branches 逐条记录 name、kv_source 和 selection，fusion 说明输出融合方式。 | survey_descriptor，供调研登记 |
| 视频三维规则 | rule_3d 的 grid_thw、tile_thw、window_tiles_thw 分别用 token、token、tile 作单位。flatten_order=THW，rule 描述边界和可见规则。 | survey_descriptor，供调研登记 |

附件可用 layer_id、step_id 记录从模型导出索引的位置，均从 0 计数。旧版 1.0 元数据沿用原有读取方式。

## 场景登记与报告引用

`scenes.json` 的 id 是跨报告使用的稳定场景名。families 填可归入该场景的掩码族；representation 说明规则、索引或边界怎样存。sources 每项依次填来源名称、上游链接、正式用例 ID。尚未取得可加载数据时第三项填 null，并在名称中区分提示集、模型输入、方法或索引。来源是否为真实模型导出，以关联用例的 source.kind、固定版本和导出记录为准。

单空间元素稀疏率主报 Full（分母 L_q × L_kv）；因果任务可另报 Causal（分母为有效因果位置数）。Decode 的 q_start 按历史长度填写；当只有最后一个 query 时，不能使用方阵下三角作分母。多空间分支分别报告，不把压缩条目与原始 token 直接相加。块统计注明块大小。没有样本时不估算百分比。

运行 `python scripts/validate_schema.py --write-index` 从场景登记表与用例元数据生成首页表 1、表 2 和报告可引用的 [场景表](docs/SCENE_TABLE.md)。报告原有的结构、表示、编码与布局分类继续保留。

## 一份规则测试多个长度和精度

shape、dtype 和 stats 是默认档。variants.dtypes 与 lengths 列出可选精度和 KV 长度；by_length 按长度保存每个 head 的可见元素数。选档时同步更新输入精度、Q/KV 长度、query 起点、文档边界和统计值。FineWeb 使用同一批有序记录的前缀；单步 decode 的 query 始终位于最后一个位置。两个精度只共用掩码，不共用低精度输入或其数值答案。

运行 `python scripts/select_case.py text_streaming_sinkwindow_128k --length 131072 --dtype bf16` 可查看完整输入描述。该用例应为 1 个 query 对 131072 个 KV，实际可见 1028 个位置。所有长度和精度见[分档表](docs/CASE_VARIANTS.md)。
