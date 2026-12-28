# 4K 训练掩码：同样的输入，换一种可见关系

先比较 `row4` 和 `row1`。从第 2048 行起，前者连续 4 行选相同的 8 个历史块，后者每行换 8 个块。两者每行、每列的可见数相同，64×64 非空块也都是 8,704 个，填充率同为 6.6636%。把相邻 4 行放进同一任务，整个输入要准备的 KV 行数却从 **606,208 变成 2,179,072**。这对样例适合检验只看密度和块填充率会遗漏什么。

## 如何取用

在 `ascend-sparse-attn-bench/` 下运行。21 个模板都随主仓库提供，依赖 NumPy 和 jsonschema。名称统一为 `text_train_<简称>_4k`。默认 BF16，B=1，Q/KV 头数 32/8，Q 和 KV 各 4096 行，头维 128，Q/K/V 随机种子 41。

```bash
python3 -B scripts/route_features.py --training
PYTHONPATH=scripts python3 -B - <<'PY'
from cases import load_case, visible
for name in ('row4', 'row1'):
    meta, ids = load_case(f'text_train_{name}_4k', require_payloads=True)
    print(name, ids[0, 0, 2049], visible(meta, ids, 0, 0, 2049).sum())
PY
```

第 2049 行在 `row4` 选历史块 0–7，在 `row1` 选 8–15，都还要看当前块 128 的前两个 token，共 130 个位置。`load_case` 对规则返回 `(meta, None)`，对生成式选块返回 `(meta, indices)`。`visible` 返回一行的布尔可见集合，可查错。上卡时按目标接口转换块编号、因果尾块和索引共享范围，不能直接套用首轮 128 列的 GBSAG 输入。

## 固定每头有效分数，改变共享关系

六份合成索引每个 Q 头都算 296,960 个有效分数。每行看当前 16 列块的因果部分，后 2048 行额外从前 128 块中选历史。`topk=13` 是包含当前块的容量。`ragged` 用交替长短行测负载差异，不运行 Top-p 选择器。

| 简称 | 相对 `row4` 改什么 | 每 4 行合并后的 KV 行数 | 同一 KV 位置最多被多少任务引用 |
|---|---|---:|---:|
| [row4](../metadata/text_train_row4_4k/meta.json) | 每 4 行换一次历史块，组内 4 头同选 | 606,208 | 36 |
| [row1](../metadata/text_train_row1_4k/meta.json) | 每行换一次 | 2,179,072 | 132 |
| [hot](../metadata/text_train_hot_4k/meta.json) | 历史块固定为 0–7 | 606,208 | 516 |
| [ragged](../metadata/text_train_ragged_4k/meta.json) | 每行选 4 或 12 个历史块，均值 8 | 868,352 | 68 |
| [partial](../metadata/text_train_partial_4k/meta.json) | 同组相邻头错开 2 块，4 头合计选中 14 个不同历史块 | 999,424 | 68 |
| [disjoint](../metadata/text_train_disjoint_4k/meta.json) | 同组相邻头错开 8 块，合计选中 32 个不同历史块 | 2,179,072 | 132 |

表中是[结构统计](route_features.csv)的 `W4` 和 `writers4_max`。每个任务负责一个 KV 头、连续 4 个位置及其 4 个 Q 头，任务内相同的 KV 位置只准备一次。计算 softmax 时仍保留各行各头自己的可见集合。`hot` 与 `row4` 的准备总量相同，最热位置的引用次数差别很大，适合单独观察反向归约和长尾；同时记录非空块数，避免把块覆盖范围变化误算成写冲突。

## 固定总长度，改变文档切分

[生成器](../datasets/build_training_templates.py) 按 [FineWeb 长度表](../datasets/FINEWEB.md) 顺序拼出 24 个 4K 样本。最后一篇截短，多余部分舍弃，下一份从新文档开始。按每篇的 `L×(L+1)/2` 之和排序，同值再看篇数、最长篇和起始行。每 6 份一档，取第 4 份。下面四档只描述这张长度表，不能当作生产训练频率。

| 简称 | 篇数 | 最长篇 | 篇内因果 `_doc` | 加 256 窗口 `_window` |
|---|---:|---:|---:|---:|
| pack0 | 11 | 865 | 1,107,021 | 722,417 |
| pack1 | 11 | 1,438 | 1,539,631 | 737,274 |
| pack2 | 7 | 1,414 | 1,973,425 | 839,254 |
| pack3 | 6 | 2,052 | 2,690,551 | 868,244 |

后两列按单个 Q 头计数。同档共用文档边界，例如 `text_train_pack3_doc_4k` 和 `text_train_pack3_window_4k`。`pack3_sink` 再让每行看到本篇开头最多 4 个因果位置。每头只增加 11,052 个分数，最热位置的任务引用数却从 65 增至 513。

## 其余六种规则

| 简称 | 可见范围 | 先查哪里 |
|---|---|---|
| `causal` / `window` | 单篇全因果 / 最近 256 个位置，含自身 | 第 256 行是否排除位置 0 |
| `band` | 左 128、自身、右 127；两端截断 | 第 0 行应看到 0–127 |
| `prefixlm` | 前 1024 个位置双向，之后因果 | 第 0 行可见 1023，不可见 1024 |
| `pair` | 1024 个因果提示位置，后接两条各 1536 个位置的独立回答 | 第 2560 行只能读提示和自身；两条回答对提示的 dK/dV 都要累加 |
| `chunk` | 每 256 个位置内双向，段间因果 | 第 255 行看不到 256，第 256 行可以看到 511 |

这些模板给出可见关系。比较实现时固定 Q/K/V 和 dO，按各自掩码重算 O、LSE、dQ、dK、dV。要检查同一次损失回传的数据，使用[训练快照](TRAINING_PAIRS.md)。
