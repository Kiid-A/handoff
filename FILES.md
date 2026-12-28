# 文件与版本

主仓库能独立完成首轮。所附实现均为本次整理时的工作区快照；历史文档中的“尚无机器”、旧测试次序按本次 TODO 更新。第三方源码使用各自目录的许可证。源码选段用于对照，不是完整 CANN 构建树，不要加入 PYTHONPATH 冒充安装包。

## 主仓库

| 路径 | 用途 |
|---|---|
| [.agents/skills/research-discovery](.agents/skills/research-discovery/SKILL.md) · [systems-research-audit](.agents/skills/systems-research-audit/SKILL.md) | 用 `$research-discovery` 选对照、查反例；用 `$systems-research-audit` 核对性能归因。两份 H100 示例表随主仓库提供 |
| [DATASETS.md](DATASETS.md)、[datasets.csv](datasets.csv) | 按实验选数据。以 `(suite,id)` 区分同名场景与训练快照。`tools/datasets.py --write-catalog` 用两份训练清单和题库重建表；`tools/train_shapes.py` 生成文档打包的训练性能输入，`tools/head_groups.py` 检查同组各头独立选择 |
| fixtures/、tools/ | 4 份合成 FP16 测试、FP32 参考梯度；数据检查、官方 Python 接口调用与结果统计 |
| ascend-sparse-attn/ | 项目工作副本（基于 eaf1156，含本地改动）。python/ 下有 FP64 分块前反向，支持两种遍历顺序；csrc/ 只有 ABI 和目录骨架，没有已完成的自研设备核 |
| ascend-sparse-attn-bench/ | 题库工作副本（基于 7ca74c7，含本地改动），场景元数据、构造脚本、训练样本说明。附件另放扩展包 |
| experiments/operator-design/ | [早期设计](experiments/operator-design/README.md)、[影响因素](experiments/operator-design/training-cost.md)、[候选分工与预算](experiments/operator-design/msa2_950_route.md)、[待改进项](experiments/operator-design/research-discovery-review.md)和配套统计。脚本的旧默认输出可能覆盖已有表，应另传输出路径 |
| experiments/ascendc-backward/ops-transformer/attention/ | CANN 反向摘录，提交 8768a14a377d1724d43018c65fe6d7dd2c159c4c。generic_block_sparse_attention_grad 下先读 torch_extension、docs 和 examples，再读 op_kernel/arc35 的 qsag_kernel.h、gsag_vec_op.h、generic_block_sparse_attention_grad_kernel.h。反向 Metadata 是同级独立算子 |
| references/flex-attention-950/ | [编译分支说明](references/flex-attention-950/README.md)及 Ascend/pytorch 38ecce8、PyTorch v2.13.0 摘录。bench950.py 只测前向且依赖内部接口；先检查版本和设备号。flex_train_probe.py、flex_grad_probe.py 是另一个版本的 CPU 研究脚本 |
| experiments/ascend-spmm-transfer/、papers.csv | 读缓存和写冲突的控制实验、历史阅读线索，不是首轮依赖 |

可选的无卡复算（从根目录运行；原型测试需 pytest，枚举需 CPU PyTorch）：

~~~bash
(cd ascend-sparse-attn && python3 -B -m pytest -q tests/unit)
PYTHONPATH=ascend-sparse-attn/python python3 -B experiments/operator-design/same_blocks.py
OPENBLAS_NUM_THREADS=1 python3 -B tools/qgroup_replay.py
python3 -B experiments/operator-design/msa2_950_route.py --out runs/offline-route
~~~

## 扩展包

| 路径 | 内容和使用限制 |
|---|---|
| ascend-sparse-attn-bench/.cache/training/ | 12 份短样本，第 0、7 步，小模型同一步的 Q/K/V、O、LSE、dO 和三个梯度；packed/ 再含两份 32K 文档打包（含/不含窗口）。来源与重算见 docs/TRAINING_PAIRS.md。短样本 B=2、Hq/Hkv=4/2、D/Dv=16/12，FP64；只迁移索引另造 D128 输入时须标合成并重算参考 |
| ascend-sparse-attn-bench/.cache/ 其他目录 | 42 个场景中有 7 个依赖 payload.npz，均已收录。FlashInfer DSA q5/q124/q548 为推理索引，无对应训练梯度 |
| experiments/ascendc-backward/annotated/ | 从这里开始.md、稀疏注意力反向流程.md、流程图与带 [950: 标记的前反向源码，供逐行阅读。以安装版核对代码分支 |
| references/gbsa-forward/ | GBSA 前向及 Metadata，提交 97178c84edd13fb4d4684a7dca6bcde4ac87aeaf，和反向快照非同一版本。replay.py 是 CPU Union 对照 |
| references/kv-backward/、outer-dispatch/、outer-pipeline/、qsag-ub/ | 反表恢复、调度与容量探针。one-result-slot.patch 仅为消融草案，不自动应用；qsag-ub 的额外输入可用其 fixtures.py 生成 |
| references/h100/ | 除主仓库的 head_summary.csv 和 equal_summary.csv 外，扩展包另含 6 份小模型训练索引、指令与耗时统计、分组计数脚本。只保留索引和汇总，不含 GPU 运行栈 |
| experiments/msa2/ | MSA2 报告 3418b9c 与社区 nv_dev 04d9606 训练代码摘录、许可和学习笔记。用于对照共享 KV 与分块思路，不是昇腾核 |

若只需要跑 P0/P1，不解压这些资料。原始记录有些链接指向当时的外部论文或完整上游工程；本次操作以主仓库相对路径为准。
