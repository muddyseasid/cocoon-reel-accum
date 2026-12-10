"""Public facade for slub impulse outlier detection and overflow-safe weighting."""

from .models import (
    GuardedBatch,
    GuardedSample,
    PositionEvidence,
    PositionVerdict,
    SlubGuardPolicy,
)
from .service import (
    SlubOutlierGuardService,
    adjudicate_evidence,
    adjudicate_position,
    compute_stable_weights,
    safe_logistic,
)

__all__ = [
    "GuardedBatch",
    "GuardedSample",
    "PositionEvidence",
    "PositionVerdict",
    "SlubGuardPolicy",
    "SlubOutlierGuardService",
    "adjudicate_evidence",
    "adjudicate_position",
    "compute_stable_weights",
    "safe_logistic",
]
