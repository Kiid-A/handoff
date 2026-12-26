# FineWeb 多文档打包训练

从 Hugging Face FineWeb 的 sample-10BT/train 开头顺序取 54 篇文档，使用上游提供的 GPT-2 token_count，最后一篇截到总长 32768。分词长度来自语料，BF16、32/8 个头和头维 128 是算子测试配置。参考来源为 Hugging Face FineWeb，固定版本 9bb295ddab0e05d785b879661af7260fed5140fc。数据集采用 ODC-By 1.0，并适用 Common Crawl 的使用条款。[数据卡及署名](https://huggingface.co/datasets/HuggingFaceFW/fineweb/blob/9bb295ddab0e05d785b879661af7260fed5140fc/README.md)

仓库只保存文档 ID 和长度。运行 `python datasets/fineweb_pack.py` 可离线重建全部边界。`--local-file` 接受来自同版本镜像的有序长度 JSON 或 Hugging Face first-rows 响应。[原始行接口](https://datasets-server.huggingface.co/first-rows?dataset=HuggingFaceFW%2Ffineweb&config=sample-10BT&split=train) · [长度记录](../../datasets/fineweb_lengths.json)

![128×128 块的可见比例](mask.png)

默认图对应 32K。4K、8K、16K、32K、128K 均由同一长度表从开头打包到指定长度。与[同文档内 1024-token 窗口](../text_fineweb_docwindow_32k/README.md)对照，便于区分文档隔离和局部窗口各自贡献的跳过比例。
