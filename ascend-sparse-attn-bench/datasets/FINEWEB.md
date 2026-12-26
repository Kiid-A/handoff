# 用同一批 FineWeb 文档生成不同长度的 pack

在仓库根目录运行 `python datasets/fineweb_pack.py --length 131072`，输出从 0 开始的累计 token 边界。默认长度为 32,768。脚本离线工作，顺序拼接文档，只截短最后一篇；原始数据不够长时直接报错。

[fineweb_lengths.json](fineweb_lengths.json) 记录 [Hugging Face FineWeb 固定版本](https://huggingface.co/datasets/HuggingFaceFW/fineweb/tree/9bb295ddab0e05d785b879661af7260fed5140fc) 的 `sample-10BT/train` 第 0 至 197 行，仅含文档 ID 和上游 GPT-2 token 数。取数时按 [rows 接口](https://datasets-server.huggingface.co/rows?dataset=HuggingFaceFW%2Ffineweb&config=sample-10BT&split=train&offset=0&length=100) 的顺序读 offset 0、100 两页，均核对响应头 `X-Revision` 等于上述版本，并检查行号连续。访问同版本本地镜像时，可用 `--local-file` 传入同样的有序记录。署名和使用条款见[上游数据卡](https://huggingface.co/datasets/HuggingFaceFW/fineweb/blob/9bb295ddab0e05d785b879661af7260fed5140fc/README.md)。

| pack 长度（token） | 文档数 | 最后一篇实际取用（token） | 打包后最长文档（token） |
|---:|---:|---:|---:|
| 4,096 | 9 | 319 | 708 |
| 8,192 | 19 | 530 | 1,048 |
| 16,384 | 39 | 1,062 | 1,484 |
| 32,768 | 54 | 241 | 8,990 |
| 65,536 | 101 | 634 | 8,990 |
| 131,072 | 198 | 47 | 8,990 |

原始 198 篇合计 131,124 tokens，最短 66，长度中位数 456.5，最长 8,990。各档用同一段连续样本的前缀，适合比较两种掩码在相同输入上的差异；这些前缀不是六次独立抽样，不能用来估计全库文档长度分布。32K 档稀疏率的回落来自加入一篇原长 8,990 token 的文档。
