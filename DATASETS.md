# 昇腾 950 训练实验：按问题选数据

**首轮上卡只用 `shared` 和 `interleaved` 核对训练反向。** 后续测训练性能，先用 4K 验证加窗口前后结果相同，再用 32K 测窗口能否缩短前向和反向耗时。这两轮都只需主仓库。若要用同一次损失回传的梯度查错，再取小模型快照。

## 首轮：按 Q 和按 KV 算反向

看第 1024、1025 行（从 0 编号）：两行在 `shared` 都选历史块 0，在 `interleaved` 分别选块 0、1。两份合成 FP16 输入共用 Q、K、V、dO，每行、每列可见数相同，四个 Q 头合计都有 1,052,672 个有效分数。分别按 Q 找 KV（QSAG）和按 KV 找 Q（GSAG）算反向，看相邻行的选择改变后，哪种实现更快。

在交接仓库根运行 `python3 -B tools/check_inputs.py`。P0 离线检查 `fixtures/` 全部四份，预期四行 `OK`；P1 只把上面两份送到设备。按 [README](README.md) 探测已分配的逻辑卡，提前确定误差上限，再运行 `tools/run_gbsag.py`，不加 `--extra`。

- **先核对梯度。** 每份输入用自己的 O、自然对数 LSE 和参考梯度。两份输入 × 两种实现的 dQ、dK、dV 共 12 项全部通过后才计时。没有验收阈值就只报误差。
- **再比耗时。** 用 `python3 -B tools/paired.py runs/02-ready` 分别看两份输入同轮 GSAG−QSAG 的 P25/P50/P75（μs），负值表示 GSAG 更快。按 [REPORT.md](REPORT.md) 回报误差、就绪时间、分核表生成时间和原始记录，首轮到此停止。

两份输入的非空 128×128 块数也从 24 变成了 80。仅凭耗时差无法判定是缓存复用起作用。就绪时间也没计入在线生成反向索引和分核表的成本。

若要分清原因，按 [P2](TODO.md) 加 `--extra`。两种实现都比较 `striped16` 和 `interleaved`：对应的 128×128 块内有效分数一样多，历史块每 16 行换一次或每行换一次。另用 GSAG 比较 `shared` 和 `shared_stride8`：掩码和答案完全相同，只改反向索引顺序。若接口要求有序，记录限制。

## 后续训练性能：先做 4K 负对照，再测 32K

同样是文档内因果注意力，`doc` 看本篇从开头到当前的位置，`window` 再限最近 1,024 个位置（含自身）。**窗口能减少多少有效分数，取决于每篇文档有多长。** 长度为 L 的一篇文档，只有最后 `max(L−1024, 0)` 行会少看历史。按 [FineWeb 长度表](ascend-sparse-attn-bench/datasets/FINEWEB.md) 顺序打包：

| 总长度 | 窗口改变多少行 | 每个 Q 头有效分数：doc → window | 用途 |
|---|---:|---:|---|
| 4K | 0 | 1,150,720 → 1,150,720 | 9 篇最长仅 708。两种规则应给出相同结果，若耗时不同，先查两条实现路径。 |
| 8K | 24 | 2,493,154 → 2,492,854 | 有效分数仅少 300 个，不适合测窗口收益。 |
| 32K | 9,560 | 49,424,037 → 17,066,802 | 54 篇中仅 5 篇超过窗口，最长 8,990。用这组测前向和反向耗时。 |

以下命令在仓库根运行，只做离线统计、生成输入和参考结果。**上卡计时需另接目标算子。** 查看统计需要 NumPy 和 jsonschema；生成张量还需 PyTorch。第一条只列 4/8/16/32/128K 的统计；前四种长度可生成 `bf16` 或 `fp16` 输入。32K 的输入和两份参考合计约 3.13 GiB，先确认磁盘空间。

```bash
python3 -B tools/train_shapes.py
python3 -B tools/train_shapes.py --length 4096 --dtype bf16 --out runs/doc-4k
python3 -B tools/train_shapes.py --length 32768 --dtype bf16 --out runs/doc-32k
```

这是 BHSD 布局的合成训练输入，B=1，Q/KV 头数 32/8，头维 128。每个目录里，`inputs.pt` 存两种规则共用的 Q/K/V、dO 和文档边界 `cu_seqlens`；`doc.pt`、`window.pt` 分别存两种规则下的 FP32 参考结果，LSE 形状为 `[B,Hq,S]`。配置见 `spec.json`。需按目标算子适配掩码和张量布局，不能直接传给首轮 GBSAG 脚本。

32K 两种规则的答案会不同。先按各自参考核对 O、自然对数 LSE、dQ、dK、dV，通过后再计时。**测窗口收益**，固定实现和输入，分别比较 `doc` 与 `window` 的前向耗时和完整反向耗时。**测实现差异**，固定规则和输入，只换实现。完整反向从输入就绪计到三个梯度可用，含必要的建表、归约和写回。若比不同布局，计入转换并单列耗时。

## 用同一步训练快照查错

| 要查什么 | 选哪组 | 固定什么，检查什么 |
|---|---|---|
| 反向有没有漏加、越界？ | `short`：6 类 × 第 0、7 步 | 固定每份的选择和上游梯度 dO。用 `document` 查跨文档，`token` 查多头累加，`gated` 三分支查块、窗口和池化坐标，`sta` 查双向时空邻域。 |
| 长序列是否正确叠加窗口？ | `packed`：两份 32K，第 0 步 | Q/K/V 和 54 段文档边界相同，分别用上面的两种规则。这里每份有自己的 dO 和答案。输入是《Opticks》字节，FineWeb 只提供长度。 |

`short` 和 `packed` 都是单层小模型的训练快照。每份的前向张量和损失回传梯度来自同一步。按[样本说明](ascend-sparse-attn-bench/docs/TRAINING_PAIRS.md)先对齐 O、LSE，再对齐 dQ、dK、dV。原数据为 FP64，Q/K 维度 16、V 维度 12。改精度要按舍入后的输入重算参考；只保留索引、另造 D128 张量时，标为合成性能用例并重算参考。

这 14 份快照中，共用一个 KV 头的 Q 头都选相同位置。要查**同组不同选法**，运行 `python3 -B tools/head_groups.py`。这个 CPU 合成实验不调用 GBSAG。每个查询位置上，同组 4 个 Q 头各选 4 个 token。各头选择相同、部分重叠、互斥时，合并后分别需读 4、7、16 个不同的 KV 位置。每个头仍只能看自己选的 4 个位置，四头原有的 16 个有效分数不能变。

要检验分工选择，可以用 `short` 第 0 步定方案，留第 7 步做初验。两步小模型样本无法给出目标模型各类选择的出现频率。在目标模型上，应跨层、跨步采集成对的索引和前反向张量，留出未参与调参的层和步，按实际频次比较含建表、归约和写回的完整反向时间。

## 新增 4K 训练模板：先看哪一对

[21 份模板](ascend-sparse-attn-bench/docs/TRAINING_TEMPLATES.md) 都在主仓库。用 `python3 -B ascend-sparse-attn-bench/scripts/route_features.py --training` 查看分组统计。按问题选一对：

- **相邻 Q 能否合并读取？** `row4` 和 `row1` 的行列可见数、64×64 块填充率相同。每 4 行一组，前者需准备 606,208 行 KV，后者为 2,179,072 行。
- **反向是否集中写同一位置？** `row4` 和 `hot` 要准备的 KV 行数相同，最热位置分别被 36 和 516 个任务引用。
- **同一长度是否代表相同计算量？** FineWeb 长度表按文档因果面积分四档，各有篇内因果和 256 窗口两份。另有同组 Q 头部分重叠或互斥、逐行变长、偏好训练双回答、双向前缀等对照。

## 只有场景定义时能测什么

[题库](ascend-sparse-attn-bench/metadata/README.md) 的 42 份 `meta.json` 中，29 份直接给规则或段界，6 份按参数生成块索引，7 份另需索引附件。它们描述谁能看谁，都没有配套训练梯度。

- 查规则：文档样例看段界，STA 看三维邻域和块优先展平，VLM 看视觉帧内双向与后续文本因果能否同时满足。
- 查分页：FlashInfer DSA 的 q5、q124、q548 记录推理时的物理槽位，GQA 分页记录页号。可统计重复访问和负载偏斜；槽位距离不表示两个 token 相隔多远。
- 查分头选块：MoBA 和 SVG 都是合成索引。SVG 前 4 个 KV 头各可见 8/128 块（6.25%），后 4 个各可见 16/128 块（12.5%），等权平均 **9.375%**。每个 KV 头下的 3 个 Q 头仍共享选择。

## 按需补数据并离线回放

逐文件路径见 [datasets.csv](datasets.csv)。在仓库根执行。`datasets.py` 默认只用 Python 标准库检查文件是否齐全；`--require` 可指定 `metadata`、`short`、`packed` 或 `all`。只解压需要的包；已有旧版 `ascend950-extras.zip` 可用 `unzip -n ascend950-extras.zip` 代替两次解压。

```bash
python3 -B tools/datasets.py
unzip -n handoff-small.zip    # 7 份索引附件和 12 份短样本
python3 -B tools/datasets.py --require metadata
# 核对场景定义和索引内容
(cd ascend-sparse-attn-bench && python3 -B scripts/validate_schema.py --require-payloads)
python3 -B tools/datasets.py --require short
unzip -n handoff-packed.zip   # 两份 32K
python3 -B tools/datasets.py --require packed
```

CPU 回放需要 NumPy、jsonschema 和 PyTorch。以下命令调用题库的 `verify`，保留原始附件，每次换新输出目录。回报样本名、步数、输入精度、五个张量的误差及输出目录中的 `errors.json`。

```bash
python3 -B tools/datasets.py --replay short  --out runs/short-01
python3 -B tools/datasets.py --replay packed --out runs/packed-01
```
