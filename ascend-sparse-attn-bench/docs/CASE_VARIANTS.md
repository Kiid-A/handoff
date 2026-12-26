# 按长度比较掩码

每行按一个样本、一个 query head 计数。FP16 与 BF16 共享可见集合，但数值参考应使用对应精度的输入。

| 用例 | Q × KV | 精度 | 可见元素数 | 跳过比例（Full） | 跳过比例（Causal） |
|---|---:|---|---:|---:|---:|
| [text_fineweb_doc_32k](../metadata/text_fineweb_doc_32k/meta.json) | 4096 × 4096 | fp16, bf16 | 1,150,720 | 93.14% | 86.29% |
| [text_fineweb_doc_32k](../metadata/text_fineweb_doc_32k/meta.json) | 8192 × 8192 | fp16, bf16 | 2,493,154 | 96.28% | 92.57% |
| [text_fineweb_doc_32k](../metadata/text_fineweb_doc_32k/meta.json) | 16384 × 16384 | fp16, bf16 | 5,429,318 | 97.98% | 95.96% |
| [text_fineweb_doc_32k](../metadata/text_fineweb_doc_32k/meta.json) | 32768 × 32768 | fp16, bf16 | 49,424,037 | 95.40% | 90.79% |
| [text_fineweb_doc_32k](../metadata/text_fineweb_doc_32k/meta.json) | 131072 × 131072 | fp16, bf16 | 121,673,059 | 99.29% | 98.58% |
| [text_fineweb_docwindow_32k](../metadata/text_fineweb_docwindow_32k/meta.json) | 4096 × 4096 | fp16, bf16 | 1,150,720 | 93.14% | 86.29% |
| [text_fineweb_docwindow_32k](../metadata/text_fineweb_docwindow_32k/meta.json) | 8192 × 8192 | fp16, bf16 | 2,492,854 | 96.29% | 92.57% |
| [text_fineweb_docwindow_32k](../metadata/text_fineweb_docwindow_32k/meta.json) | 16384 × 16384 | fp16, bf16 | 5,322,247 | 98.02% | 96.03% |
| [text_fineweb_docwindow_32k](../metadata/text_fineweb_docwindow_32k/meta.json) | 32768 × 32768 | fp16, bf16 | 17,066,802 | 98.41% | 96.82% |
| [text_fineweb_docwindow_32k](../metadata/text_fineweb_docwindow_32k/meta.json) | 131072 × 131072 | fp16, bf16 | 67,897,739 | 99.60% | 99.21% |
| [text_streaming_sinkwindow_128k](../metadata/text_streaming_sinkwindow_128k/meta.json) | 1 × 4096 | fp16, bf16 | 1,028 | 74.90% | 74.90% |
| [text_streaming_sinkwindow_128k](../metadata/text_streaming_sinkwindow_128k/meta.json) | 1 × 8192 | fp16, bf16 | 1,028 | 87.45% | 87.45% |
| [text_streaming_sinkwindow_128k](../metadata/text_streaming_sinkwindow_128k/meta.json) | 1 × 16384 | fp16, bf16 | 1,028 | 93.73% | 93.73% |
| [text_streaming_sinkwindow_128k](../metadata/text_streaming_sinkwindow_128k/meta.json) | 1 × 32768 | fp16, bf16 | 1,028 | 96.86% | 96.86% |
| [text_streaming_sinkwindow_128k](../metadata/text_streaming_sinkwindow_128k/meta.json) | 1 × 131072 | fp16, bf16 | 1,028 | 99.22% | 99.22% |
