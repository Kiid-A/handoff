"""Ascend 950 block-sparse attention library."""

from .block_plan import (  # noqa: F401
    BLOCK_EMPTY,
    BLOCK_FULL,
    BLOCK_PARTIAL,
    BlockPlan,
    build_block_plan,
)
from .budget import UbBudgetReport, check_aiv_ub_budget  # noqa: F401
from .mask_spec import MaskSpec  # noqa: F401
from .reference import reference_sparse_attention  # noqa: F401
from .tiled import (  # noqa: F401
    AttentionPlan,
    AttentionResult,
    plan_attention,
    sparse_attention,
    sparse_attention_backward,
)
