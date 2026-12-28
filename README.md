# 昇腾 950 · 稀疏注意力训练实验交接

**第一轮只回答一个问题：同一份输入按 Q 算和按 KV 算，梯度是否都对？相邻查询选中同一块或不同块时，两种实现的耗时排序会不会变？** 先测已有 CANN 算子，不写新核。这个结果决定下一轮要不要花时间做反向索引和分流。

把 [这段话](AGENT_PROMPT.md) 发给服务器 Agent，另告诉它分配的**逻辑卡号**。读 [讨论结论](CONTEXT.md) 和 [任务顺序](TODO.md) 即可开始。首轮四份输入、CPU 参考、调用脚本、CANN 源码摘录都在主包内，不需要下载模型。扩展资料仅在后续实验中用到。

多人轮班先看[现场协作与交接](TEAM.md)：按时段报人数，到场用空闲账号，执行 `work m01` 进入自己的副本。换人接手时交任务分支、提交号和共享结果路径；`runs/` 不随 Git 同步。

## 训练数据怎么选

首轮用仓库里的合成对照。后续按 [训练数据指南](DATASETS.md) 选样本：[清单](datasets.csv) 将 4 份反向对照、14 份同一步训练快照和 42 个场景定义分开列出。新增的 [21 个 4K 训练模板](ascend-sparse-attn-bench/docs/TRAINING_TEMPLATES.md) 可直接在本地生成掩码。`python3 -B tools/datasets.py` 可检查本地文件。缺扩展包不影响首轮，也不影响生成 4K、32K 文档打包的合成训练输入。

## 首次执行

在仓库根运行。CPU 校验只依赖 Python 3 和 NumPy。设备入口按随包 CANN 源码编写，待在目标安装版核对。先用服务器既有的 PyTorch、torch_npu、CANN 环境；脚本不自动安装依赖。

~~~bash
python3 -B tools/check_inputs.py
# 可选：CPU PyTorch 重算四组 O、自然对数 LSE 和 FP32 参考梯度
python3 -B tools/check_inputs.py --reference
~~~

四行均应为 OK，具体数字见 [controls.csv](fixtures/controls.csv)。确认逻辑卡已分配后，将 DEVICE 设为该进程内的卡号。不要把物理号直接当逻辑号。以下命令每次换新输出目录。

~~~bash
python3 -B tools/run_gbsag.py --device "${DEVICE:?请先指定已分配的逻辑卡}" --probe --out runs/01-probe
~~~

先看探测结果和安装版文档。**在看本批误差之前**记录项目验收阈值，或用独立样本和可信同精度实现确定阈值，写明依据。若已有三份梯度通用的两项上限，在 shell 中设置 MAX_ABS、REL_L2、CRITERIA 后执行：

~~~bash
python3 -B tools/run_gbsag.py --device "${DEVICE:?}" --out runs/02-ready \
  --max-abs "${MAX_ABS:?}" --rel-l2 "${REL_L2:?}" --criteria "${CRITERIA:?}" --bench
~~~

计时成功后运行 `python3 -B tools/paired.py runs/02-ready`，看同轮 GSAG 减 QSAG 的耗时差。负值表示 GSAG 用时较短。

每个输入对两种分工各跑一次检查，12 项梯度全部通过后开始计时。若项目要求逐梯度不同上限，先适配检查函数。缺少判据时只采原始误差，不调宽阈值追求通过：

~~~bash
python3 -B tools/run_gbsag.py --device "${DEVICE:?}" --out runs/02-errors
~~~

- 每次输出独立的 `run.json`。失败时保留已完成项、阶段和异常类型，另保存脱敏后的标准错误。探测只看导出符号，首次调用的编译或设备错误仍需记录。
- `--bench` 额外输出 `samples.csv`。预热 10 轮，固定种子随机交错 50 轮，每次同步。ready 计 Python 调用至设备同步完成，含调用及返回分配开销，不含输入上传、反表生成、外部 Metadata 和 CPU 核对。metadata 单测 GSAG 的分核表生成。首次调用另列，可能含 JIT。**这两列都不能直接当作完整反向时间。**
- 若 Python 包不可用，查 [封装约束](experiments/ascendc-backward/ops-transformer/attention/generic_block_sparse_attention_grad/docs/torchapi_generic_block_sparse_attention_grad.md)、[aclnn 联合示例](experiments/ascendc-backward/ops-transformer/attention/generic_block_sparse_attention_grad/examples/test_aclnn_generic_block_sparse_attention_grad.cpp) 和安装版头文件。可在用户目录适配，沿用原始数组、参数和对照。返回结果按 [REPORT.md](REPORT.md) 整理。

## 文件怎么找

| 想做什么 | 入口 |
|---|---|
| 弄清历史决策、还缺什么 | [CONTEXT.md](CONTEXT.md) · [TODO.md](TODO.md) · [详细实验备选](上机测试清单.md) |
| 查当前支持范围、对照实现、资料版本 | [目录与来源](FILES.md) · [逐文件清单](MANIFEST.tsv) |
| 检查参考答案 | [生成前两组](experiments/operator-design/cann_pair.py) · [补充对照](experiments/operator-design/locality_controls.py) |
| 看已有工程 | [CPU 原型](ascend-sparse-attn/README.md) · [同一步训练样本说明](ascend-sparse-attn-bench/docs/TRAINING_PAIRS.md) |
| 查测量结果 | 新建的 runs/ 目录，模板 [首轮记录.csv](首轮记录.csv)；未测字段留空 |

扩展包名为 `ascend950-extras.zip`，需要时在仓库根执行 `unzip -n /path/to/ascend950-extras.zip`（替换为实际文件）。它只补充目录，不覆盖主包。若已解压完整版则无需再解压。Git 不跟踪扩展内容和本地运行目录。
