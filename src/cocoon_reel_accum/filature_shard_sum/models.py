"""Data contracts for quantized fixed-precision Decimal shard accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Any

from cocoon_reel_accum.slub_outlier_guard.models import PositionEvidence

DECIMAL_PREC = 28
DECIMAL_QUANTUM = Decimal("0.000000000000000001")


def quantize_decimal(value: float | Decimal | str) -> Decimal:
    """Convert scalar to a fixed-precision 18-decimal-place Decimal."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = ROUND_HALF_EVEN
        dec = value if isinstance(value, Decimal) else Decimal(repr(float(value)) if isinstance(value, float) else str(value))
        return dec.quantize(DECIMAL_QUANTUM)


@dataclass(frozen=True)
class PositionTotals:
    """Exact quantified contribution totals for a single reeling position.

    Kept separately from batch totals so position-level governance can be
    applied *after* all evidence is known.  Scaling every sample weight of a
    position by ``s`` scales these totals by ``s`` exactly, which lets the
    final verdict be a pure function of cumulative evidence and therefore
    independent of submission batching or arrival order.
    """

    position_id: str
    clean_count: int
    weight_mass: Decimal
    grad_tension: Decimal
    grad_sericin: Decimal
    grad_bias: Decimal
    weighted_loss: Decimal

    @classmethod
    def zero(cls, position_id: str) -> PositionTotals:
        """Construct an empty position accumulator."""
        zero = quantize_decimal(Decimal("0"))
        return cls(position_id, 0, zero, zero, zero, zero, zero)

    def added(self, other: PositionTotals) -> PositionTotals:
        """Add two position totals with exact Decimal arithmetic."""
        if self.position_id != other.position_id:
            raise ValueError("cannot merge totals for different positions")
        return PositionTotals(
            position_id=self.position_id,
            clean_count=self.clean_count + other.clean_count,
            weight_mass=quantize_decimal(self.weight_mass + other.weight_mass),
            grad_tension=quantize_decimal(self.grad_tension + other.grad_tension),
            grad_sericin=quantize_decimal(self.grad_sericin + other.grad_sericin),
            grad_bias=quantize_decimal(self.grad_bias + other.grad_bias),
            weighted_loss=quantize_decimal(self.weighted_loss + other.weighted_loss),
        )

    def scaled(self, factor: float) -> PositionTotals:
        """Scale every quantized total by a position suppression factor."""
        dec_factor = quantize_decimal(Decimal(repr(float(factor))))
        return PositionTotals(
            position_id=self.position_id,
            clean_count=self.clean_count,
            weight_mass=quantize_decimal(self.weight_mass * dec_factor),
            grad_tension=quantize_decimal(self.grad_tension * dec_factor),
            grad_sericin=quantize_decimal(self.grad_sericin * dec_factor),
            grad_bias=quantize_decimal(self.grad_bias * dec_factor),
            weighted_loss=quantize_decimal(self.weighted_loss * dec_factor),
        )

    def to_storage_dict(self) -> dict[str, Any]:
        """Serialize position totals as exact decimal strings."""
        return {
            "position_id": self.position_id,
            "clean_count": self.clean_count,
            "weight_mass": str(self.weight_mass),
            "grad_tension": str(self.grad_tension),
            "grad_sericin": str(self.grad_sericin),
            "grad_bias": str(self.grad_bias),
            "weighted_loss": str(self.weighted_loss),
        }

    @classmethod
    def from_storage_dict(cls, payload: dict[str, Any]) -> PositionTotals:
        """Reconstruct position totals from persisted exact decimal strings."""
        return cls(
            position_id=str(payload["position_id"]),
            clean_count=int(payload["clean_count"]),
            weight_mass=quantize_decimal(str(payload["weight_mass"])),
            grad_tension=quantize_decimal(str(payload["grad_tension"])),
            grad_sericin=quantize_decimal(str(payload["grad_sericin"])),
            grad_bias=quantize_decimal(str(payload["grad_bias"])),
            weighted_loss=quantize_decimal(str(payload["weighted_loss"])),
        )


def merge_position_totals(
    left: tuple[PositionTotals, ...],
    right: tuple[PositionTotals, ...],
) -> tuple[PositionTotals, ...]:
    """Merge two position-total sets deterministically in position-id order.

    Fully zeroed totals are pruned so a retraction leaves no phantom position
    behind; pruning is a pure function of the merged sums, so it stays
    order-independent.
    """
    merged: dict[str, PositionTotals] = {}
    for item in (*left, *right):
        existing = merged.get(item.position_id)
        merged[item.position_id] = item if existing is None else existing.added(item)
    return tuple(
        merged[key] for key in sorted(merged) if not _totals_are_zero(merged[key])
    )


def merge_position_evidence(
    left: tuple[PositionEvidence, ...],
    right: tuple[PositionEvidence, ...],
) -> tuple[PositionEvidence, ...]:
    """Merge cumulative position evidence deterministically in position-id order.

    Fully zeroed evidence is pruned (e.g. after retracting the only shard that
    touched a position) so governance sees only surviving evidence.
    """
    merged: dict[str, PositionEvidence] = {}
    for item in (*left, *right):
        existing = merged.get(item.position_id)
        merged[item.position_id] = item if existing is None else existing.merged(item)
    return tuple(
        merged[key] for key in sorted(merged) if not _evidence_is_zero(merged[key])
    )


def _totals_are_zero(totals: PositionTotals) -> bool:
    return (
        totals.clean_count == 0
        and totals.weight_mass == 0
        and totals.grad_tension == 0
        and totals.grad_sericin == 0
        and totals.grad_bias == 0
        and totals.weighted_loss == 0
    )


def _evidence_is_zero(evidence: PositionEvidence) -> bool:
    return (
        evidence.active_count == 0
        and evidence.clean_count == 0
        and evidence.slub_outlier_count == 0
        and evidence.tension_outlier_count == 0
        and evidence.shard_quarantined_count == 0
        and evidence.masked_count == 0
        and evidence.broken_count == 0
        and evidence.missing_count == 0
    )


@dataclass(frozen=True)
class ShardContribution:
    """Exact quantized gradient and loss contribution from one committed shard or micro-batch."""

    shard_key: str
    epoch_version: int
    clean_count: int
    outlier_count: int
    masked_count: int
    weight_mass: Decimal
    grad_tension: Decimal
    grad_sericin: Decimal
    grad_bias: Decimal
    weighted_loss: Decimal
    slot_offsets: tuple[int, ...] = (0, 0)
    position_totals: tuple[PositionTotals, ...] = ()
    position_evidence: tuple[PositionEvidence, ...] = ()

    def as_mean_gradients(self) -> tuple[float, float, float]:
        """Compute normalized mean gradient vector safely when weight_mass > 0."""
        if self.clean_count <= 0 or self.weight_mass <= Decimal("0"):
            return (0.0, 0.0, 0.0)
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            return (
                float(self.grad_tension / self.weight_mass),
                float(self.grad_sericin / self.weight_mass),
                float(self.grad_bias / self.weight_mass),
            )

    def mean_loss(self) -> float:
        """Compute normalized weighted squared error loss."""
        if self.clean_count <= 0 or self.weight_mass <= Decimal("0"):
            return 0.0
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            return float(self.weighted_loss / self.weight_mass)

    def to_storage_dict(self) -> dict[str, Any]:
        """Serialize exact quantized Decimal strings for SQLite ledger persistence."""
        return {
            "shard_key": self.shard_key,
            "epoch_version": self.epoch_version,
            "clean_count": self.clean_count,
            "outlier_count": self.outlier_count,
            "masked_count": self.masked_count,
            "weight_mass": str(self.weight_mass),
            "grad_tension": str(self.grad_tension),
            "grad_sericin": str(self.grad_sericin),
            "grad_bias": str(self.grad_bias),
            "weighted_loss": str(self.weighted_loss),
            "position_totals": [p.to_storage_dict() for p in self.position_totals],
            "position_evidence": [e.to_dict() for e in self.position_evidence],
        }

    @classmethod
    def from_storage_dict(cls, payload: dict[str, Any]) -> ShardContribution:
        """Reconstruct exact quantized contribution from persisted string fields."""
        evidence_payload = payload.get("position_evidence") or []
        totals_payload = payload.get("position_totals") or []
        return cls(
            shard_key=str(payload["shard_key"]),
            epoch_version=int(payload["epoch_version"]),
            clean_count=int(payload["clean_count"]),
            outlier_count=int(payload["outlier_count"]),
            masked_count=int(payload["masked_count"]),
            weight_mass=quantize_decimal(str(payload["weight_mass"])),
            grad_tension=quantize_decimal(str(payload["grad_tension"])),
            grad_sericin=quantize_decimal(str(payload["grad_sericin"])),
            grad_bias=quantize_decimal(str(payload["grad_bias"])),
            weighted_loss=quantize_decimal(str(payload["weighted_loss"])),
            position_totals=tuple(PositionTotals.from_storage_dict(p) for p in totals_payload),
            position_evidence=tuple(_evidence_from_dict(e) for e in evidence_payload),
        )


def _evidence_from_dict(payload: dict[str, Any]) -> PositionEvidence:
    return PositionEvidence(
        position_id=str(payload["position_id"]),
        active_count=int(payload.get("active_count", 0)),
        clean_count=int(payload.get("clean_count", 0)),
        slub_outlier_count=int(payload.get("slub_outlier_count", 0)),
        tension_outlier_count=int(payload.get("tension_outlier_count", 0)),
        shard_quarantined_count=int(payload.get("shard_quarantined_count", 0)),
        masked_count=int(payload.get("masked_count", 0)),
        broken_count=int(payload.get("broken_count", 0)),
        missing_count=int(payload.get("missing_count", 0)),
    )


@dataclass(frozen=True)
class ShardAccumulator:
    """Order-invariant fixed-precision accumulator across micro-batches and position shards."""

    epoch_version: int
    shard_count: int
    retracted_count: int
    clean_count: int
    outlier_count: int
    masked_count: int
    weight_mass: Decimal
    grad_tension: Decimal
    grad_sericin: Decimal
    grad_bias: Decimal
    weighted_loss: Decimal
    position_totals: tuple[PositionTotals, ...] = ()
    position_evidence: tuple[PositionEvidence, ...] = ()

    @classmethod
    def empty(cls, epoch_version: int) -> ShardAccumulator:
        """Construct zeroed accumulator anchored to an epoch version."""
        zero = quantize_decimal(Decimal("0"))
        return cls(
            epoch_version=epoch_version,
            shard_count=0,
            retracted_count=0,
            clean_count=0,
            outlier_count=0,
            masked_count=0,
            weight_mass=zero,
            grad_tension=zero,
            grad_sericin=zero,
            grad_bias=zero,
            weighted_loss=zero,
        )

    def mean_gradients(self) -> tuple[float, float, float]:
        """Compute normalized mean gradient vector across all accumulated shards."""
        if self.clean_count <= 0 or self.weight_mass <= Decimal("0"):
            return (0.0, 0.0, 0.0)
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            return (
                float(self.grad_tension / self.weight_mass),
                float(self.grad_sericin / self.weight_mass),
                float(self.grad_bias / self.weight_mass),
            )

    def mean_loss(self) -> float:
        """Compute weighted average loss across all accumulated shards."""
        if self.clean_count <= 0 or self.weight_mass <= Decimal("0"):
            return 0.0
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            return float(self.weighted_loss / self.weight_mass)

    def to_dict(self) -> dict[str, Any]:
        """Serialize accumulator summary for API responses and audits."""
        return {
            "epoch_version": self.epoch_version,
            "shard_count": self.shard_count,
            "retracted_count": self.retracted_count,
            "clean_count": self.clean_count,
            "outlier_count": self.outlier_count,
            "masked_count": self.masked_count,
            "weight_mass": str(self.weight_mass),
            "mean_gradients": list(self.mean_gradients()),
            "mean_loss": self.mean_loss(),
            "position_evidence": [e.to_dict() for e in self.position_evidence],
        }


@dataclass(frozen=True)
class ShardReductionReport:
    """Result of comparing two accumulators or reconciling shards."""

    epoch_version: int
    reconciled: bool
    max_abs_delta: float
    left_clean_count: int
    right_clean_count: int
    snapshot_seq: int = 0
