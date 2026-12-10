"""Public facade for fixed-precision Decimal multi-position shard reduction."""

from .models import (
    DECIMAL_QUANTUM,
    PositionTotals,
    ShardAccumulator,
    ShardContribution,
    ShardReductionReport,
    merge_position_evidence,
    merge_position_totals,
    quantize_decimal,
)
from .service import FilatureShardSumService

__all__ = [
    "DECIMAL_QUANTUM",
    "FilatureShardSumService",
    "PositionTotals",
    "ShardAccumulator",
    "ShardContribution",
    "ShardReductionReport",
    "merge_position_evidence",
    "merge_position_totals",
    "quantize_decimal",
]
