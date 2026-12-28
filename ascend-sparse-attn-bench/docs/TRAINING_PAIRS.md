# 同一步训练的前向和反向数据

要检查算子，先跑短样本，再跑两份 32K。**每份样本同时保存前向输入和同一次损失回传的 dO**，因此能检查输出和三个输入梯度。只拿推理索引配随机 dO 可以做压力测试，不能回答训练时梯度长什么样。

## 已有样本

| 文件或分支 | 数据从哪里来 | 要检出的错误 |
|---|---|---|
| document | 字节预测；两个 batch 的文档边界分别为 0/57/142/256 和 0/1/128/256 | 错用同一组边界，越过文档，长度 1 和对齐边界处理错误 |
| token | 同一 KV 头下对 Q 头取均值，按内容选最多 23 个历史 token，另保留自身 | 头映射、索引填充及多行共用 KV 时漏加梯度 |
| gated / block | 宽 16 的历史块用平均 K 打分，最多选 3 个，加上当前块的因果部分 | 把块号当 token，或当前块泄漏未来位置 |
| gated / window | 最近 32 个位置，含自身 | 窗口端点及分支梯度 |
| gated / pooled | 完整的 16 token 块做均值池化，首槽为零哨兵，KV 长 17 | 错用原始 KV 坐标、漏掉短 KV 尾块 |
| sta | 题库 video_fastvideo_sta_small 的 4×8×8 规则；四张手写数字图组成合成帧序列，做去噪 | 给双向邻域误加因果条件，或把 tile 优先顺序当成逐帧展平 |
| packed / text_fineweb_doc_32k | 54 段 FineWeb 长度，文档内因果，每头 49,424,037 个有效位置 | 长文档跨多块的在线归一化及 dK/dV 累加 |
| packed / text_fineweb_docwindow_32k | 同一输入，再限制最近 1024 个位置，每头 17,066,802 个有效位置 | 组合条件遗漏、窗口越过文档起点 |

短样本取第 0 和第 7 步，共 12 份。每个任务均为本地单层小模型，文本用下一字节交叉熵，去噪用均方误差。三条 gated 分支来自同一次训练，分别归一化再按门控权重相加；保存各分支入口的梯度，池化分支的 dK、dV 对应池化后的张量。索引选择停止求导，回放固定选中集合。模型采用简化的块均值和门控，不能按官方模型的选择分布解读。

两份 32K 使用同一初始参数、同一输入和目标，各取一次第 0 步前反向。**只复用 FineWeb 的文档长度和规则**，实际输入是《Opticks》字节。保留 32K 和头比 4，缩小头数与维度以便在 CPU 上运行。两份记录的 Q/K/V 逐元素相同；移除窗口后，O 的最大绝对差为 0.07826，dV 为 7.82×10⁻⁶。该对照能检出漏用窗口。文档末位不跨文档计算预测损失。

## 打开和回放

采集输出位于题库的 `.cache/training/`；解压已有数据时，将其中的 `manifest.json` 放在这个目录下，长序列清单在 `packed/manifest.json`。这两份清单独立于题库原有的随机输入用例。只读数组需要 NumPy。

~~~python
import numpy as np
with np.load(".cache/training/gated_block_07.npz", allow_pickle=False) as z:
    q, k, v, do = (z[key] for key in ("q", "k", "v", "do"))
    expected = {key: z[key] for key in ("o", "lse", "dq", "dk", "dv")}
    print(q.shape, z["indices"].shape, expected["dk"].shape)
~~~

- 文件名、来源、层号、步数、形状、损失见清单。张量布局为 [batch, head, length, dim]，LSE 无最后一维，用自然对数；scale=0.25。短样本 B=2、Q/KV 头数 4/2、长度 256，长样本 B=1、头数 4/1。D_qk=16，D_v=12。
- 短样本 keep 为最终可见关系，True 表示可见。动态 indices 是 [B,H_kv,L_q,K] 的 int32，-1 为填充，按清单中的单位解释，块展开后还要取因果交集。长样本只存 cu_seqlens；由窗口与文档边界还原掩码。
- 在 handoff 中请用[训练数据指南](../../DATASETS.md)的 `tools/datasets.py --replay`，把结果单独写进 `runs/`。以下原始命令会在数据目录写入结果，只用于独立的可写副本。需要题库依赖、PyTorch 和同级算子仓库中的 CPU 原型。进入题库根目录：

~~~sh
export PYTHONPATH=../ascend-sparse-attn/python
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/training_pairs.py verify
python scripts/packed_training.py verify
~~~

需要重新采集时，把 verify 换成 capture，建议另传 `--dir .cache/training-new`，再用同一目录验证。短样本采集使用 scikit-learn 1.4.2。默认语料取 apache-tvm-ffi 0.1.13.post3 随附的 libbacktrace/Isaac.Newton-Opticks.txt，从偏移 8192 字节起读取。也可用 `--text FILE` 传本地副本（两套全跑需至少 40,961 字节）。采集环境为 Python 3.11、PyTorch 2.8、NumPy 1.26.4。固定 seed=17；并列分数的 Top-k 顺序可能随实现变化，对比时直接使用保存的索引。

## 已核对的结果

CPU 原型计算块上限为 64×64。短样本分别按位置、按头、按头与位置混合组行；长样本使用混合组行。[短样本各分组的实际计划](training_plans.csv)记录任务数、列数、分数面积与最热槽位的贡献任务数。前向计算 O、LSE；反向分别按 Q 和按 KV 遍历。每次核对五个张量，逐文件最大绝对误差记在对应目录的 errors.json。

| 样本 | 参考实现 | O 和 LSE 最大绝对误差 | 三个梯度最大绝对误差 |
|---|---|---:|---:|
| 12 份短样本 | 稠密掩码 + PyTorch 自动求导；原始 FP64、输入舍入到 FP16 或 BF16 三组 | 2.22×10⁻¹⁵ | 3.90×10⁻¹⁸ |
| 2 份 32K | 按文档分段，每次最多 128 行 Q 做直接 softmax 和自动求导；原始 FP64 | 4.15×10⁻¹⁴ | 4.41×10⁻²⁰ |

短样本舍入的是 Q、K、V 和 dO，索引保持不变，随后双方都用 FP64 计算，重新生成参考值。这里检查遍历与归约的数学结果。950 的混合精度误差和设备耗时需单独测量。

## 数据来源与后续采集

- [Opticks，Project Gutenberg #33504](https://www.gutenberg.org/ebooks/33504)；[采集使用的文本版本](https://github.com/ianlancetaylor/libbacktrace/blob/master/Isaac.Newton-Opticks.txt)。[手写数字](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) 取前 64 张，仅用于构造小模型训练输入。
- [题库已有的推理记录](REAL_TRACE_SLICES.md) 适合核算索引重叠、分页放大和负载偏斜。FlashInfer 的 q5、q124、q548 不含对应损失和梯度。
- [NextTransformer 的 NSA 权重](https://huggingface.co/NextTransformer/NSA-49B-Tokens) 可用于下一轮外部模型采集。模型卡记录 1,381,293,832 个参数、上下文 2048、块宽 32。需在选块、压缩、局部三处分别截取同层同一步的索引与张量。当前包未收录该权重、生产 DSA 或视频 DiT 的原始训练记录。
