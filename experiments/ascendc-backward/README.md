# 对照昇腾 950 的 PPT，跟一行 dQ 读 Ascend C

打开 [SFAG 的 `IterateMmDsKNopeRope`，第 409–477 行](ops-transformer/attention/sparse_flash_attention_grad/op_kernel/arch35/sparse_flash_attention_grad_block_cube_nle64.h#L409)，旁边放 PPT 第 11 页。先找第 445、474 行的两次 `Fixpipe`：它负责把矩阵乘的结果搬出去。**同一行 dQ 要算两个 KV 块，为什么前 512 列只写一次，后 64 列却写两次？** 可以边读边点[离线步进页](walkthrough.html)。

## 第一课：SFAG 的第一块算完后，6 留在哪儿？

固定一个查询位置、一个头，只看这一行的第 0 列和第 512 列（从 0 数）。前者属于普通部分，后者是额外的旋转位置编码部分（RoPE）。为了手算，取缩放系数为 1，每块只列出一个有贡献的 KV 位置，其他位置贡献为 0。

| 这次处理的块 | dS | K 的两列 | 对 dQ 两列的贡献 |
|---|---:|---:|---:|
| A | 2 | (3, 1) | (6, 2) |
| B | −2 | (1, 4) | (−2, −8) |

先把结果写在纸上：`(6 − 2, 2 − 8) = (4, −6)`。现在只追第 0 列。第一块算出的 **6 留在矩阵核的片上累加区 L0C**。第二块直接在这里加上 −2，得到 4，才把 4 搬到全局内存（GM）的临时工作区。

### 顺着这 69 行走一遍

本课选 `arch35`、非确定性、带 RoPE、每个 KV 头对应的查询头数 `G ≤ 64`。一次处理同一查询位置的 G 个头，一头一行。取 G=64、每轮 64 个 KV 位置为例，普通部分的矩阵乘 `dS × K` 是 `[64,64] × [64,512] → [64,512]`，RoPE 部分换成 `[64,64] × [64,64] → [64,64]`。这里的“块”指一轮计算，可能[合并多个稀疏索引块](ops-transformer/attention/sparse_flash_attention_grad/op_kernel/arch35/sparse_flash_attention_grad_kernel_base.h#L466)。

- **413–420：取数据。** `dSL1Buf.Get()` 取 L1（矩阵核存放输入的片上存储）里 dS 的缓冲槽，`kvL1Buf[taskIdMod2]` 按任务奇偶选 K 的槽。`GetTensor<INPUT_TYPE>()` 让代码按输入类型访问这段存储。数据已经在 L1；从 GM 搬 K 的是前面的 [`DataCopy`](ops-transformer/attention/sparse_flash_attention_grad/op_kernel/arch35/sparse_flash_attention_grad_block_cube_nle64.h#L207)。
- **421–432：从零算，还是接着加？** `!` 表示取反。`!runInfo.isS1IdxNoChange` 读成“换了查询位置吗？”第一块为真，第二块为假。`MMParam` 前三个值是行数 G、输出列数 512、这轮参与求和的 KV 位置数 `s2RealSize`。第 430 行把首块标记传入[第七个字段 `isOutKFisrt`](ops-transformer/attention/common/op_kernel/matmul.h#L42)，[矩阵乘据此决定是否清零累加区](ops-transformer/attention/common/op_kernel/matmul.h#L1023)。
- **433–448：现在能写了吗？** `!runInfo.isNextS1IdxNoChange` 读成“这个查询算完了吗？”A 后还有 B，跳过整段；B 后没有下一块，执行第 445 行。两个判断的[赋值就在一起](ops-transformer/attention/sparse_flash_attention_grad/op_kernel/arch35/sparse_flash_attention_grad_kernel_base.h#L516)。
- **450–477：再追第 512 列。** `ropeBuf` 是临时槽，每一块都从零算。第 473–476 行让这次写入执行原子加，即把结果加到目标原值上。工作区[预先清零](ops-transformer/attention/sparse_flash_attention_grad/op_kernel/arch35/sparse_flash_attention_grad_pre_regbase.h#L139)，所以这一列在 GM 中是 `0 → 2 → −6`。第 417 行的 `nopeN` 是 512，第 474 行的 `+ nopeN` 跳过前 512 列；两段的行距都是 576。[后处理](ops-transformer/attention/sparse_flash_attention_grad/op_kernel/arch35/sparse_flash_attention_grad_post_regbase.h#L136)再做缩放、类型转换，分开输出 `dq` 和 `dq_rope`。

### 反过来读等待：谁要用这块数据？

PPT **P11 上半页**的矩阵核（AIC）负责矩阵乘。沿 K 走一遍：`GM → MTE2 → L1 → MTE1 → L0B → Cube`。MTE2、MTE1 负责搬运；另一个输入 dS 经 L1 进 L0A。第 431 行的 `MatmulBase<…>(…)` 把[搬入 L0A/B 和矩阵乘](ops-transformer/attention/common/op_kernel/matmul.h#L989)包在一起，结果进 L0C。尖括号里是编译时选定的类型、块大小等，圆括号里才是本次调用传入的数据和参数。

| 看到的信号 | 谁等谁 | 省掉会出什么错 |
|---|---|---|
| [`SYNC_V3_TO_C3_FLAG`](ops-transformer/attention/sparse_flash_attention_grad/op_kernel/arch35/sparse_flash_attention_grad_kernel.h#L133)（P40） | G=64 时，两个向量核（AIV）[各负责 32 个头](ops-transformer/attention/sparse_flash_attention_grad/op_kernel/arch35/sparse_flash_attention_grad_kernel_base.h#L509)，在各自的片上缓冲区 UB 算出 32 行 dS，用 MTE3 [搬到 L1](ops-transformer/attention/sparse_flash_attention_grad/op_kernel/arch35/sparse_flash_attention_grad_block_vec.h#L797)后发信号。AIC 在第 147、148 行等的是这两份 dS；K 早已在 L1 | 读到还没搬完的 dS |
| `M_FIX`，434–435（P34、P52） | Cube 算完发信号，Fixpipe 等它 | 搬走未完成的和 |
| `FIX_M`，447 → 下次 422（P35） | Fixpipe 读完旧结果发信号，下个查询的 Cube 等它 | 新结果覆盖还没读完的旧结果 |

`Set` 和 `Wait` 紧挨着也有意义：两条命令发给不同的执行单元。第一次到 422 行，谁发了信号？[初始化缓冲槽时](ops-transformer/attention/common/op_kernel/attn_buffer.h#L207)就标记了它可用。看向量细节时再翻 P11 下半页和 P94–95，对照 [`BroadcastSubMulVF64`](ops-transformer/attention/sparse_flash_attention_grad/op_kernel/arch35/vector_api/vf_broadcast_sub_mul_sfag.h#L33)。

**为什么只留 512 列？** 对照 P15–16、P27 和[分配代码](ops-transformer/attention/sparse_flash_attention_grad/op_kernel/arch35/sparse_flash_attention_grad_block_cube_nle64.h#L255)。G=64 时，普通部分占 `64 × 512 × 4 B = 128 KiB`，因为累加用 FP32。256 KiB 的 L0C 还剩两个 64 KiB 工作槽，轮流给其他矩阵乘用。若连 64 列 RoPE 也常驻，还要 16 KiB，就得调整工作槽。这里可以算出容量代价，哪种分法更快要测。

## 第二课：SMLAG 的下一块能提前多久搬？

先查 [CPU 端（Host）的分块条件](ops-transformer/attention/sparse_flash_mla_grad/op_host/arch35/sparse_flash_mla_grad_tiling_bs1_regbase.cpp#L205)：只看非确定性、`CUBE_BASEN == 64`。这里的 64 指 **KV 分块宽度**。例如满足 `oriSparseShape` 的稀疏原始 KV 输入，G=128 时拆成两组 64 个头，G=64 时反倒选宽度 128，走另一条路。

[每组头先算完所有 KV 块](ops-transformer/attention/sparse_flash_mla_grad/op_kernel/arch35/sparse_flash_mla_grad_kernel.h#L587)，再换组，因为 L0C 只有[一份 64 × 512 的 dQ 累加区](ops-transformer/attention/sparse_flash_mla_grad/op_kernel/arch35/sparse_flash_mla_grad_block_cube.h#L265)。在 [`IterateMmDsKNormal`](ops-transformer/attention/sparse_flash_mla_grad/op_kernel/arch35/sparse_flash_mla_grad_block_cube.h#L673) 找熟悉的两个判断：首块清零，还有下一块就 `continue` 跳过写回。这里整行共 512 列。稀疏原始 KV 分支写 FP32 工作区；[满足直接输出条件](ops-transformer/attention/sparse_flash_mla_grad/op_kernel/arch35/sparse_flash_mla_grad_arch35_common.h#L55)时，才在写出时缩放并转成 BF16。

这里的一个任务由**一个查询位置、一组查询头、一个 KV 计算块**组成。例如，固定第一个查询位置和前 64 个头，把选中的 256 个 KV 位置按处理顺序分成四块，每块 64 个位置。任务 0、1、2、3 依次处理这四块，给同一组 dQ 累加四次。

打开 [`AdvanceKvPrefetch`](ops-transformer/attention/sparse_flash_mla_grad/op_kernel/arch35/sparse_flash_mla_grad_kernel.h#L170)，把 `taskId` 代成 3。`& 3` 对非负任务号等价于取模 4，四份任务记录循环用。按源码调用顺序读：

| 这一步处理谁 | 函数 | 做什么 |
|---|---|---|
| 任务 3 | [`ProcessKVPrefetch`](ops-transformer/attention/sparse_flash_mla_grad/op_kernel/arch35/sparse_flash_mla_grad_kernel.h#L112) | 收集所选 KV，提前搬到 L1 |
| 任务 2 | [`ProcessCube12`](ops-transformer/attention/sparse_flash_mla_grad/op_kernel/arch35/sparse_flash_mla_grad_kernel.h#L135) | 算 dO × Vᵀ 和 Q × Kᵀ，给向量核用 |
| 任务 1 | [`ProcessNotFirst`](ops-transformer/attention/sparse_flash_mla_grad/op_kernel/arch35/sparse_flash_mla_grad_kernel.h#L196) | 算 P、dS，再按 [dK → dQ → dV](ops-transformer/attention/sparse_flash_mla_grad/op_kernel/arch35/sparse_flash_mla_grad_kernel.h#L261) 的顺序做矩阵乘 |
| 任务 0 | [`ScatterAddUnDeter`](ops-transformer/attention/sparse_flash_mla_grad/op_kernel/arch35/sparse_flash_mla_grad_kernel.h#L317) | 稀疏路径按索引把 KV 梯度加回原位置 |

四行对应四个任务，能重叠多少取决于等待时间。换查询位置或头组时，函数末尾才预取新 Q、dO（代码叫 dY），让旧任务先发出最后一次读取。开头没有旧任务就跳过相应阶段，结尾由[收尾代码](ops-transformer/attention/sparse_flash_mla_grad/op_kernel/arch35/sparse_flash_mla_grad_kernel.h#L626)补完。

**为什么四份任务记录，只配三个 KV 槽？** 任务 0 到了第四阶段，已经不再读 L1 的 K，任务 3 可以复用槽 0。GM 里收集 KV 的[两个槽](ops-transformer/attention/sparse_flash_mla_grad/op_kernel/arch35/sparse_flash_mla_grad_kernel_base.h#L547)更早就能交还：搬进 L1 即可。P82 的双缓冲要按每块数据的最后一次读取来算。相比之下，[SFAG 这条路径](ops-transformer/attention/sparse_flash_attention_grad/op_kernel/arch35/sparse_flash_attention_grad_kernel.h#L404)把收集和前两次矩阵乘放在同一阶段，换查询时先做完旧任务。

## 回到入口，找自己的分支

对照 PPT P64–65：Host 按输入选择分块，用一个编号（tiling key）指定程序版本；设备端（Device）在昇腾上执行。`__global__ __aicore__` 标记设备入口，`__aicore__ inline` 是设备内调用的函数。`if constexpr` 在编译时选分支，普通 `if` 可以逐轮判断。

| 算子 | Host | Device |
|---|---|---|
| SFAG | [记录 G 和总列数](ops-transformer/attention/sparse_flash_attention_grad/op_host/arch35/sparse_flash_attention_grad_tiling_bs1_regbase.cpp#L691) → [生成 tiling key](ops-transformer/attention/sparse_flash_attention_grad/op_host/arch35/sparse_flash_attention_grad_tiling_bs1_regbase.cpp#L215) | [入口](ops-transformer/attention/sparse_flash_attention_grad/op_kernel/sparse_flash_attention_grad.cpp#L63) → [预处理、主循环、后处理](ops-transformer/attention/sparse_flash_attention_grad/op_kernel/arch35/sparse_flash_attention_grad_entry_regbase.h#L32) → [选 G ≤ 64 的分支](ops-transformer/attention/sparse_flash_attention_grad/op_kernel/arch35/sparse_flash_attention_grad_kernel_base.h#L767) |
| SMLAG | [选择 singleN](ops-transformer/attention/sparse_flash_mla_grad/op_host/arch35/sparse_flash_mla_grad_tiling_bs1_regbase.cpp#L219) → [生成 tiling key](ops-transformer/attention/sparse_flash_mla_grad/op_host/arch35/sparse_flash_mla_grad_tiling_bs1_regbase.cpp#L321) | [入口](ops-transformer/attention/sparse_flash_mla_grad/op_kernel/sparse_flash_mla_grad.cpp#L34) → [选择确定性模式](ops-transformer/attention/sparse_flash_mla_grad/op_kernel/arch35/sparse_flash_mla_grad_kernel.h#L352) → [选择四阶段分支](ops-transformer/attention/sparse_flash_mla_grad/op_kernel/arch35/sparse_flash_mla_grad_kernel.h#L649) |

迁移到通用块稀疏反向时，先画一张只有两条边的图：Q₀ 看 KV₀ 和 KV₁。按 [QSAG](ops-transformer/attention/generic_block_sparse_attention_grad/op_kernel/generic_block_sparse_attention_grad.cpp#L79) 的 Q → KV 表，能把这两项 dQ 交给一个核；按 [GSAG](ops-transformer/attention/generic_block_sparse_attention_grad/op_kernel/generic_block_sparse_attention_grad.cpp#L116) 的 KV → Q 表，若两个 KV 块分给不同核，它们都会更新 Q₀，此时直接覆盖就会丢一项（P92）。对照[索引表形状](ops-transformer/attention/generic_block_sparse_attention_grad/docs/aclnnGenericBlockSparseAttentionGrad_en.md#L225)和[接口要求](ops-transformer/attention/generic_block_sparse_attention_grad/docs/aclnnGenericBlockSparseAttentionGrad_en.md#L567)，先确定哪个核负责合并梯度。

**怎么验证驻留是否值得？** 在完整工程里固定同一批输入、分核、分块、精度和缓冲区预留，只改前 512 列的累加方式：逐块写 GM 原子加，或留在 L0C 到末块再写。分别测每行 1、2、8 个计算块；每组先对齐 dQ、dK、dV 和 RoPE 梯度，再比较 GM 写入量与算子耗时。预期每行有多块时写入减少；若耗时不降，就要查等待时间。驻留和预取是这份源码已有的实现，研究问题是它们在什么负载下有收益。

**自测：** 只有一个 KV 块时，第 421、433 行各进几次？若 SMLAG 把 L1 的 KV 槽改成两个，任务 2 预取时谁还要读槽 0？

<details>
<summary>核对答案</summary>

两个条件都成立，各进一次：同一块既是首块，也是末块。两个槽按任务号轮换时，任务 2 会选槽 0，但任务 0 的 dQ 还要读它；要么等待读完，要么保留第三个槽。

</details>

源码选自 GitCode `cann/ops-transformer`，提交 `97178c84edd13fb4d4684a7dca6bcde4ac87aeaf`。本目录供对照阅读，不可独立编译。
