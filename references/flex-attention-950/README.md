# 昇腾 950 上的 FlexAttention：建完块表，为什么还要算掩码？

从[官方中文示例 L30–63](Ascend-pytorch/torch_npu/_inductor/docs/feature/flex_attention/overview.md#L30-L63)看，`create_block_mask` 在编译区外先建表，`flex_attention` 再用表。**表告诉算子哪些块要算。块里哪些分数要屏蔽，还得看 `mask_mod`。**

示例中的 256×256 分数矩阵可分成四个 128×128 的块。因果规则是 `k <= q`：右上块全不可见（Empty），跳过；左下块全可见（Full），直接算。两个对角块都部分可见（Partial）。看左上块第 7 行（从 0 开始），只有列 0–7 可见。单凭 Partial 这个标记，算子不知道要在 softmax 前把列 8–127 置为负无穷。

## 沿着一次前向读源码

1. **建表。** [flex_attention.py L665–769](Ascend-pytorch/torch_npu/_inductor/kernel/flex_attention.py#L665-L769) 沿 Q 分段，每段对全部 K 求值，记录 Partial 和 Full 的分布后释放逐点掩码。分段降低峰值内存，仍要遍历全部位置对。
2. **选分支。** [L2245–2305](Ascend-pytorch/torch_npu/_inductor/kernel/flex_attention.py#L2245-L2305) 优先尝试短 Q 解码。普通编译前向有稀疏块表且没有有效的 `score_mod` 时选 Mask Out，显式传入原样返回分数的函数也一样；否则选 Mask In。这里不比较两者耗时。
3. **处理 Partial。** 看两条路径怎样得到同一个布尔值：

| 路径 | 去哪里看 | 执行方式 |
| --- | --- | --- |
| Mask In（内联） | [L1797–1804](Ascend-pytorch/torch_npu/_inductor/kernel/flex_attention.py#L1797-L1804) 传入子图，进入上游 [common.py.jinja L79–104](pytorch-v2.13.0/torch/_inductor/kernel/flex/templates/common.py.jinja#L79-L104) | 每个 Q 头在注意力核内计算规则，再用 `tl.where` 屏蔽分数 |
| Mask Out（提前算） | [flexattention_template.py L183–248](Ascend-pytorch/torch_npu/_inductor/kernel/flexattention_template.py#L183-L248) 独立核写出 int8 掩码，[L425–518](Ascend-pytorch/torch_npu/_inductor/kernel/flexattention_template.py#L425-L518) 读回 | 规则与头无关时可只生成一份，各 Q 头读回后用 `tl.where` 屏蔽分数 |

[模板 L835–873](Ascend-pytorch/torch_npu/_inductor/kernel/flexattention_template.py#L835-L873) 将 Mask Out 的掩码生成并行度限制在 Vector 核数以内，注意力主计算的并行度上限则是 Cube 核数。内联省去独立核，但可能增加主核的向量运算和临时空间占用。

掩码规则、规则依赖的数据和形状不变时可跨层复用块表。Mask Out 的逐点掩码随前向调用生成，不跨层缓存，[反向另建](Ascend-pytorch/torch_npu/_inductor/kernel/flex_attention.py#L3375-L3425)。

## 32 个头共享掩码，少做多少判断、多读写多少数据？

[FineWeb 样例](fineweb.json) 将文档连续拼到 32,768 个位置，要求同文档且满足因果关系。`H=None` 让 32 个 Q 头共用一张表。通用建表一次检查 32,768² ≈ 10.74 亿个位置对。[counts.csv](counts.csv) 的 `document` 行有 713 个 Partial 块，单次前向的逻辑工作量为：

- 内联：713 × 128² × 32 = 373,817,344 次逐点判断。
- 提前算：判断 11,681,792 次，写 11.14 MiB，32 个头合计读 356.5 MiB。

按标准索引容量预留掩码要 256² × 128² 字节，即 1 GiB。超过[默认静态预算 256 MiB](Ascend-pytorch/torch_npu/_inductor/config.py#L481-L482)后，代码[按实际 Partial 块数分配](Ascend-pytorch/torch_npu/_inductor/kernel/flex_attention.py#L2441-L2480)。

取舍取决于少做 31 份判断能否抵消独立核启动和读写开销。比如 `stride17` 每隔 17 个位置看一个历史 token，约 3157 万个可见位置，分散在 32,896 个 Partial 块里，逻辑读取量反而达到 16,448 MiB。

## 同文档因果掩码能跳过全矩阵扫描吗？

能。连续拼接时，[count.py](count.py) 逐点验证了 `doc[q] == doc[k] 且 k <= q` 等价于 `start[q] <= k <= q`。每行只需取一次文档起点，不用逐对比较文档 ID。

设第 `r` 个 Q 块（从 0 开始）的首尾 token 所在文档分别从 `s0`、`s1` 开始。首行能看到最早的列 `s0`，末行的文档起点 `s1` 最晚。所有行都能看到的列必须从 `s1` 起，且不超过首行的因果上限 `128 × r`。换成 KV 块号：

- 非空块：`floor(s0/128)` 到 `r`，含两端。
- Full：`ceil(s1/128)` 到 `r-1`，含两端。下界大于上界时没有 Full，其余非空块都是 Partial。

[verify_ranges.py](verify_ranges.py) 在 PyTorch 2.8.0 CPU 上与分段调用 `create_block_mask` 的结果[逐行比对](verify_ranges_result.txt)：32K 样例的 256 行全部吻合，共 2,674 个 Full、713 个 Partial。

在 950 上运行 `python bench950.py --case doc --length 32768`，分别测建表和前向。[脚本](bench950.py) 尚未在 NPU 上运行；两条路径使用不同模板，耗时差反映两套前向实现的整体差异，不能单独归因于内联指令。

源码选段：[Ascend/pytorch 38ecce8 · 中文示例](https://github.com/Ascend/pytorch/blob/38ecce8181c630d90b8e5a7fab491e3dbace92d5/torch_npu/_inductor/docs/feature/flex_attention/overview.md#L30-L63) · [前向分支](https://github.com/Ascend/pytorch/blob/38ecce8181c630d90b8e5a7fab491e3dbace92d5/torch_npu/_inductor/kernel/flex_attention.py#L2245-L2305) · [PyTorch v2.13.0 · 内联模板](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/_inductor/kernel/flex/templates/common.py.jinja#L79-L104)
