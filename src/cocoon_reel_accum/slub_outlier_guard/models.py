"""Data contracts for slub impulse outlier guarding and stable confidence weighting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SlubGuardPolicy:
    """Epoch-scoped thresholds and temperature scaling for slub impulse guarding.

    The ``position_*`` fields drive cumulative position governance.  A position is
    adjudicated from evidence accumulated across *all* committed batches rather
    than from the composition of a single arrival batch, which keeps the verdict
    and the downstream denier weights invariant to split/micro/out-of-order
    submission.  Graduated suppression replaces the previous binary
    "quarantine the whole position" switch: a single jitter spike cannot kill a
    position (``position_min_outliers`` / ``position_min_samples``), while a
    sustained defect is progressively damped and only reaches zero once the
    sustained quarantine ratio is crossed.
    """

    epoch_version: int
    slub_threshold: float = 8.0
    tension_residual_cap: float = 6.0
    temp_scale: float = 1.5
    weight_floor: float = 1e-6
    shard_outlier_ratio_limit: float = 0.65
    quarantine_whole_position: bool = False
    adaptive_decay_factor: float = 1.0
    position_governance_enabled: bool = True
    position_min_samples: int = 6
    position_min_outliers: int = 2
    position_watch_ratio: float = 0.20
    position_degrade_ratio: float = 0.35
    position_quarantine_ratio: float = 0.60
    position_watch_factor: float = 0.85
    position_soft_floor: float = 0.05

    def __post_init__(self) -> None:
        if self.temp_scale <= 0.0:
            raise ValueError("temp_scale must be positive")
        if self.weight_floor < 0.0:
            raise ValueError("weight_floor must be non-negative")
        if not (0.0 < self.shard_outlier_ratio_limit <= 1.0):
            raise ValueError("shard_outlier_ratio_limit must be in (0, 1]")
        if self.position_min_samples < 1:
            raise ValueError("position_min_samples must be positive")
        if self.position_min_outliers < 1:
            raise ValueError("position_min_outliers must be positive")
        if not (0.0 <= self.position_watch_ratio < self.position_degrade_ratio
                < self.position_quarantine_ratio <= 1.0):
            raise ValueError("position ratios must satisfy 0 <= watch < degrade < quarantine <= 1")
        if not (0.0 < self.position_watch_factor <= 1.0):
            raise ValueError("position_watch_factor must be in (0, 1]")
        if not (0.0 <= self.position_soft_floor <= 1.0):
            raise ValueError("position_soft_floor must be in [0, 1]")

    def position_thresholds(self) -> dict[str, float | int]:
        """Return the auditable position-governance thresholds for evidence logs."""
        return {
            "min_samples": self.position_min_samples,
            "min_outliers": self.position_min_outliers,
            "watch_ratio": self.position_watch_ratio,
            "degrade_ratio": self.position_degrade_ratio,
            "quarantine_ratio": self.position_quarantine_ratio,
            "watch_factor": self.position_watch_factor,
            "soft_floor": self.position_soft_floor,
            "slub_threshold": self.slub_threshold,
            "tension_residual_cap": self.tension_residual_cap,
        }


@dataclass(frozen=True)
class PositionEvidence:
    """Cumulative, merge-order-independent evidence for one reeling position."""

    position_id: str
    active_count: int = 0
    clean_count: int = 0
    slub_outlier_count: int = 0
    tension_outlier_count: int = 0
    shard_quarantined_count: int = 0
    masked_count: int = 0
    broken_count: int = 0
    missing_count: int = 0

    @property
    def outlier_count(self) -> int:
        """Total active samples adjudicated as anomalous for this position."""
        return self.slub_outlier_count + self.tension_outlier_count + self.shard_quarantined_count

    @property
    def outlier_ratio(self) -> float:
        """Anomaly share among active samples (0.0 when no active evidence exists)."""
        return (self.outlier_count / self.active_count) if self.active_count > 0 else 0.0

    def merged(self, other: PositionEvidence) -> PositionEvidence:
        """Additive evidence merge; order-independent by construction."""
        if self.position_id != other.position_id:
            raise ValueError("cannot merge evidence for different positions")
        return PositionEvidence(
            position_id=self.position_id,
            active_count=self.active_count + other.active_count,
            clean_count=self.clean_count + other.clean_count,
            slub_outlier_count=self.slub_outlier_count + other.slub_outlier_count,
            tension_outlier_count=self.tension_outlier_count + other.tension_outlier_count,
            shard_quarantined_count=self.shard_quarantined_count + other.shard_quarantined_count,
            masked_count=self.masked_count + other.masked_count,
            broken_count=self.broken_count + other.broken_count,
            missing_count=self.missing_count + other.missing_count,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize cumulative evidence for audit logs and API responses."""
        return {
            "position_id": self.position_id,
            "active_count": self.active_count,
            "clean_count": self.clean_count,
            "outlier_count": self.outlier_count,
            "slub_outlier_count": self.slub_outlier_count,
            "tension_outlier_count": self.tension_outlier_count,
            "shard_quarantined_count": self.shard_quarantined_count,
            "masked_count": self.masked_count,
            "broken_count": self.broken_count,
            "missing_count": self.missing_count,
            "outlier_ratio": self.outlier_ratio,
        }


@dataclass(frozen=True)
class PositionVerdict:
    """Auditable adjudication outcome for one position under a given policy."""

    position_id: str
    epoch_version: int
    status: str
    suppression_factor: float
    evidence: PositionEvidence
    thresholds: dict[str, float | int]

    @property
    def is_quarantined(self) -> bool:
        """Whether the position is fully excluded from downstream gradients."""
        return self.status == "quarantined"

    def to_dict(self) -> dict[str, Any]:
        """Serialize verdict together with the evidence that produced it."""
        return {
            "position_id": self.position_id,
            "epoch_version": self.epoch_version,
            "status": self.status,
            "suppression_factor": self.suppression_factor,
            "outlier_ratio": self.evidence.outlier_ratio,
            "evidence": self.evidence.to_dict(),
            "thresholds": dict(self.thresholds),
        }


@dataclass(frozen=True)
class GuardedSample:
    """Normalized reeling sample annotated with outlier status and bounded reliability weight."""

    sample_id: str
    basin_id: str
    position_id: str
    event_ts_ms: int
    sample_seq: int
    active_mask: bool
    is_outlier: bool
    isolation_reason: str
    norm_tension: float
    norm_sericin: float
    denier_error: float
    effective_slub_score: float
    reliability_weight: float
    attention_share: float


@dataclass(frozen=True)
class GuardedBatch:
    """Batch after slub outlier isolation and overflow-safe weight normalization."""

    batch_id: str
    epoch_version: int
    samples: tuple[GuardedSample, ...]
    isolated_sample_ids: tuple[str, ...]
    flagged_positions: tuple[str, ...]
    active_clean_count: int
    outlier_count: int
    masked_count: int
    attention_sum: float
    slot_offsets: tuple[int, ...]
    position_evidence: tuple[PositionEvidence, ...] = ()
    position_verdicts: tuple[PositionVerdict, ...] = ()
    broken_count: int = 0
    missing_count: int = 0

    def evidence_map(self) -> dict[str, PositionEvidence]:
        """Return per-position evidence keyed by position id for cumulative merging."""
        return {item.position_id: item for item in self.position_evidence}

    def summary(self) -> dict[str, Any]:
        """Return compact telemetry summary for slub outlier isolation."""
        return {
            "batch_id": self.batch_id,
            "epoch_version": self.epoch_version,
            "active_clean_count": self.active_clean_count,
            "outlier_count": self.outlier_count,
            "masked_count": self.masked_count,
            "broken_count": self.broken_count,
            "missing_count": self.missing_count,
            "flagged_positions": list(self.flagged_positions),
            "attention_sum": self.attention_sum,
            "position_verdicts": [v.to_dict() for v in self.position_verdicts],
        }
