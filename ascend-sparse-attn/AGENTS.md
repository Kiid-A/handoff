# Repository Guidelines

## 协作与提交规范

- **ABI 优先**：修改 `BlockPlan` 布局或 `TilingData` 字段前，必须同步更新 `docs/abi/block_plan_v0.md`、`csrc/common/block_plan_abi.h` 与 `python/ascend_sparse_attn/block_plan.py`。
- **严禁硬编码硬件参数**：Host/Tiling 代码必须通过 `PlatformAscendC`（`GetCoreNumAic` / `GetCoreNumAiv` / `GetCoreMemSize`）运行时获取核数与 Buffer 容量；UB 预算一律按单 AIV 独立容量（248 KB，启用 SIMT 时扣除 ≥32 KB DCache）核算，禁止按组共享 512 KB 规划。
- **收敛核函数模板**：`csrc/arch35/kernels/` 控制在 2–3 套核心模板内，通过 `BlockPlan` 与 Tiling 参数化调度，避免按特定 shape 复制大量重复代码。
- **优化特性可回退**：新增 950 特性优化（如 Speculative Online Softmax、SIMT 索引解析、NDDMA）须保留编译/运行开关，并附带精度与性能 A/B 实测记录。
- **无卡门禁**：提交 PR 前须通过 `pytest tests/unit -q`。
- **禁止泄露环境信息**：仓库内严禁残留本机绝对路径、个人用户名、私有令牌或本机硬件信息。
