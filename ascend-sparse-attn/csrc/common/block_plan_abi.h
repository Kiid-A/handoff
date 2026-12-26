#ifndef ASCEND_SPARSE_ATTN_BLOCK_PLAN_ABI_H_
#define ASCEND_SPARSE_ATTN_BLOCK_PLAN_ABI_H_

#include <cstdint>

namespace ascend_sparse_attn {

enum class BlockType : uint8_t {
    kEmpty = 0,
    kPartial = 1,
    kFull = 2,
};

enum class KernelFamily : uint8_t {
    kSeqDriven = 0,
    kHeadPacked = 1,
};

enum class BackwardMode : uint8_t {
    kKvOuter = 0,
    kQOuter = 1,
};

enum class OrderMode : uint8_t {
    kAscending = 0,
    kScoreDesc = 1,
};

enum class KvQuantMode : uint8_t {
    kNone = 0,
    kFp8Symmetric = 1,
    kInt4Asymmetric = 2,
};

// Host -> Device shared tiling & plan metadata (v0).
struct BlockPlanTilingData {
    uint32_t batch_size = 0;
    uint32_t num_q_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t plan_heads = 0;
    uint32_t seq_len_q = 0;
    uint32_t seq_len_kv = 0;
    uint32_t head_dim_qk = 0;
    uint32_t head_dim_v = 0;

    uint32_t block_q = 64;
    uint32_t block_k = 64;
    uint32_t num_q_blocks = 0;
    uint32_t num_kv_blocks = 0;
    uint32_t nnz_blocks = 0;

    uint32_t num_aic = 0;
    uint32_t num_aiv = 0;
    uint32_t ub_bytes_per_aiv = 0;
    uint32_t split_kv = 1;

    float softmax_scale = 0.0f;

    uint8_t kernel_family = static_cast<uint8_t>(KernelFamily::kSeqDriven);
    uint8_t bwd_mode = static_cast<uint8_t>(BackwardMode::kKvOuter);
    uint8_t order_mode = static_cast<uint8_t>(OrderMode::kAscending);
    uint8_t kv_quant_mode = static_cast<uint8_t>(KvQuantMode::kNone);
};

}  // namespace ascend_sparse_attn

#endif  // ASCEND_SPARSE_ATTN_BLOCK_PLAN_ABI_H_
