# 算子用例

| 用例 | 掩码 | 编码 | 来源 | Q × KV |
|---|---|---|---|---|
| [text_doc_causal_32k](text_doc_causal_32k/meta.json) | document_causal | cu_seqlens | corpus_derived | 32768 × 32768 |
| [text_dsa_selected_8](text_dsa_selected_8/meta.json) | selected_tokens | npz | synthetic | 5 × 8 |
| [text_fineweb_doc_32k](text_fineweb_doc_32k/meta.json) | document_causal | cu_seqlens | corpus_derived | 32768 × 32768 |
| [text_fineweb_docwindow_32k](text_fineweb_docwindow_32k/meta.json) | composite | parameters | corpus_derived | 32768 × 32768 |
| [text_flashinfer_dsa_q124](text_flashinfer_dsa_q124/meta.json) | selected_tokens | npz | upstream_fixture | 124 × 8192 |
| [text_flashinfer_dsa_q5](text_flashinfer_dsa_q5/meta.json) | selected_tokens | npz | upstream_fixture | 5 × 8192 |
| [text_flashinfer_dsa_q548](text_flashinfer_dsa_q548/meta.json) | selected_tokens | npz | upstream_fixture | 548 × 8192 |
| [text_flashinfer_gqa_paged16](text_flashinfer_gqa_paged16/meta.json) | selected_blocks | npz | upstream_fixture | 16 × 707776 |
| [text_flashinfer_mla_ragged_3157](text_flashinfer_mla_ragged_3157/meta.json) | document_causal | cu_seqlens | upstream_fixture | 3157 × 3157 |
| [text_moba_block_4k](text_moba_block_4k/meta.json) | selected_blocks | npz | synthetic | 4096 × 4096 |
| [text_mooncake_conv_32k](text_mooncake_conv_32k/meta.json) | document_causal | cu_seqlens | corpus_derived | 32378 × 32378 |
| [text_mooncake_prefix_8k](text_mooncake_prefix_8k/meta.json) | composite | parameters | corpus_derived | 8644 × 8644 |
| [text_reference_causal_8](text_reference_causal_8/meta.json) | causal | parameters | synthetic | 8 × 8 |
| [text_reference_sinkwindow_8](text_reference_sinkwindow_8/meta.json) | composite | parameters | synthetic | 8 × 8 |
| [text_serving_longtail_8k](text_serving_longtail_8k/meta.json) | document_causal | cu_seqlens | synthetic | 8192 × 8192 |
| [text_streaming_prefill_32k](text_streaming_prefill_32k/meta.json) | composite | parameters | synthetic | 32768 × 32768 |
| [text_streaming_sinkwindow_128k](text_streaming_sinkwindow_128k/meta.json) | composite | parameters | synthetic | 1 × 131072 |
| [video_fastvideo_sta_720p](video_fastvideo_sta_720p/meta.json) | rule_3d | parameters | upstream_fixture | 69120 × 69120 |
| [video_fastvideo_sta_small](video_fastvideo_sta_small/meta.json) | rule_3d | parameters | synthetic | 256 × 256 |
| [video_svg_hetero_8k](video_svg_hetero_8k/meta.json) | selected_blocks | npz | synthetic | 8192 × 8192 |
| [vlm_video_framebi_4k](vlm_video_framebi_4k/meta.json) | composite | parameters | synthetic | 4096 × 4096 |
