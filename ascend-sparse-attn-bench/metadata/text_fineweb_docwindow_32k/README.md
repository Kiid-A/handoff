# 同文档内的 1024-token 窗口

此用例与[文档内完整因果对照](../text_fineweb_doc_32k/README.md)共用 FineWeb 原始顺序、文档边界和 Q/K/V 种子，只有可见规则不同。位置 i 能看到的第一个 token 是 max(本文档起点, i−1023)，最后一个是 i 自己。

4K 样本中最长的一篇不满 1024 token，两个用例逐行应当相同。32K 样本中，位置 15322 是一篇 8990-token 文档的开头；位置 16345 还能看见 15322，位置 16346 已经看不到。两个断言分别检查文档边界和窗口宽度。

从仓库根目录运行 `python datasets/build_rule_cases.py` 可离线重建五个长度档的元数据。语料出处和许可见[FineWeb 数据卡](https://huggingface.co/datasets/HuggingFaceFW/fineweb/blob/9bb295ddab0e05d785b879661af7260fed5140fc/README.md)。这是以真实文档长度构造的算子测试，不是特定模型的训练轨迹。
