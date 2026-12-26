# 哪些掩码可以组合

先问两个问题：两条规则看的是否是同一份 KV？位置 0 是序列开头，还是当前文档开头？两个答案都确定后，才适合写“同时满足”或“满足其一”。

| 场景和来源 | 输入能提供什么 | 用例怎么表示 |
|---|---|---|
| [Attention Gym 文档包装器](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/masks/document_mask.py)；FineWeb 打包 | 语料提供各篇长度。包装器判断文档相同，再将 Q、KV 坐标减去文档起点。 | 全局因果窗口与同文档条件可直接取交集，因为距离不受平移影响。每篇开头的 sink 则必须在文档内重新编号。 |
| [StreamingLLM 的起始和近期缓存](https://github.com/mit-han-lab/streaming-llm/blob/main/streaming_llm/kv_cache.py) | 方法规定两段位置；上下文长度就够生成一个逻辑可见集合。 | 取开头与近期窗口的并集。仓库的单步用例只是这种选择规则，不复现缓存搬运、RoPE 调整或模型精度。 |
| [MoBA 的朴素实现](https://github.com/MoonshotAI/MoBA/blob/master/moba/moba_naive.py)；DSA | 真实选择依赖 Q/K 或索引器输出。同一个 RULER 长度可以对应完全不同的选择。 | 已有逐 query 的块列表和 token 列表可分别回放；块大小、最后一块有效长度与因果裁剪都影响结果。当前规则组合不内嵌动态附件。 |
| [NSA](https://arxiv.org/html/2502.11089) | 压缩 KV、选中的原始块和窗口是不同分支。 | 记录各分支的 KV 来源及融合方法。把它们画在同一张布尔掩码上会丢掉各分支独立归一化的信息；目前仅登记。 |
| [视频 STA](https://arxiv.org/html/2502.04507)；VBench | 提示词不决定三维邻域。还需要模型实际 token 网格、tile 尺寸、窗口和边界规则。 | 当前能登记三维描述，尚不能从这个条目回放 STA。按一维 token 距离做滑窗不能代替三维邻域。 |

例如两篇文档分别占位置 0–3、4–7。对位置 7 的 query，若规则是“本篇首个 token 或最近两个”，正确位置是 **4、6、7**。如果先按全序列选首个 token，再与同文档条件取交集，只剩 **6、7**。两种规则都合理，但对应不同的算子测试。

第一种写法在 composite 的 components 中放入如下节点。rule 内的编号从本篇第一个 token 重新开始。

```json
{"kind":"within_document","cu_seqlens":[0,4,8],
 "rule":{"combine_op":"union","components":[
   {"kind":"causal_sink","count":1},{"kind":"causal_window","width":2}]}}
```
