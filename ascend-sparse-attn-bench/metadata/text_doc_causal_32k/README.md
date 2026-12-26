# 32K 多文档打包训练

取固定 ShareGPT 分片开头的 23 个会话片段，每条记录作为一个文档，用换行连接各轮 value。使用 tiktoken 0.9.0 的 cl100k_base 分词，省略角色模板和特殊 token。前 22 段共 32,481 token，第 23 段从 1,967 截到 287，刚好装满 32,768。这样得到一组可复现的边界。BF16、32 个 Q 头、8 个 KV 头和头维 128 是本用例的测试配置。[固定版本语料与全量文件](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca) · [Attention Gym 文档掩码](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/masks/document_mask.py)

可见元素数为各文档长度 n 的 n(n+1)/2 之和，共 29,853,966。相对完整矩阵的稀疏率为 97.22%，相对标准因果下三角为 94.44%。按 128×128 分块，Full / Partial / Empty 分别为 1,461 / 729 / 63,346。第一处边界在位置 1,838，落在 tile 内部。该位置的 query 只能看自己，而前一个 query 能看到位置 0 至 1,837。

![横轴为 KV 块，纵轴为 query 块，颜色表示可见元素比例](mask.png)

直接读取 meta.json 中的 cu_seqlens 并转成 int32 即可使用。若要从原文重建，在仓库根目录运行以下命令，输出应与 meta.json 的 24 个边界一致。

```sh
python -m pip install tiktoken==0.9.0
python datasets/sharegpt_pack.py
```
