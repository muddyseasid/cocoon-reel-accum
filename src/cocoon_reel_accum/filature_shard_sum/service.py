"""Fixed-precision Decimal shard reducer with bounded history and exact retraction."""

from __future__ import annotations

from collections import deque
from decimal import Decimal, localcontext
from typing import Iterable, Mapping

from cocoon_reel_accum.slub_outlier_guard.models import (
    GuardedBatch,
    PositionEvidence,
    PositionVerdict,
    SlubGuardPolicy,
)
from cocoon_reel_accum.slub_outlier_guard.service import adjudicate_evidence

from .models import (
    DECIMAL_PREC,
    PositionTotals,
    ShardAccumulator,
    ShardContribution,
    ShardReductionReport,
    merge_position_evidence,
    merge_position_totals,
    quantize_decimal,
)


class FilatureShardSumService:
    """Performs permutation-invariant quantized Decimal reduction and shard retraction."""

    def __init__(self, max_history_shards: int = 128) -> None:
        if max_history_shards <= 0:
            raise ValueError("max_history_shards must be positive")
        self._max_history_shards = max_history_shards
        self._history_order: deque[str] = deque()
        self._history_map: dict[str, ShardContribution] = {}

    @property
    def retained_history_size(self) -> int:
        """Return number of recent shard contributions currently retained in memory."""
        return len(self._history_map)

    def reset_history(self) -> None:
        """Clear retained rolling shard summaries on epoch switch or rollback."""
        self._history_order.clear()
        self._history_map.clear()

    def get_retained_shard(self, shard_key: str) -> ShardContribution | None:
        """Look up a recently accumulated shard contribution if still in bounded window."""
        return self._history_map.get(shard_key)

    def _record_bounded(self, contrib: ShardContribution) -> None:
        if contrib.shard_key in self._history_map:
            return
        if len(self._history_order) >= self._max_history_shards:
            evicted = self._history_order.popleft()
            self._history_map.pop(evicted, None)
        self._history_order.append(contrib.shard_key)
        self._history_map[contrib.shard_key] = contrib

    def compute_contribution(
        self,
        batch: GuardedBatch,
        weights: tuple[float, float, float],
        shard_key: str | None = None,
    ) -> ShardContribution:
        """Compute exact quantized per-sample gradients and sum them in fixed-precision Decimal.

        Totals are kept per position (unscaled, i.e. before position-level
        suppression).  Because every sample term is quantized to the fixed
        quantum first and Decimal addition is exact at this magnitude, grouping
        by position and re-summing the groups yields bit-identical totals to a
        straight batch sum.  That is what lets governance be applied *after*
        all evidence is known without breaking five-mode equivalence.
        """
        if len(weights) != 3:
            raise ValueError("weights must be a tuple (w_tension, w_sericin, w_bias)")
        w0, w1, w2 = weights
        zero = quantize_decimal(Decimal("0"))
        mass = zero
        g0_sum = zero
        g1_sum = zero
        g2_sum = zero
        loss_sum = zero
        pos_mass: dict[str, Decimal] = {}
        pos_g0: dict[str, Decimal] = {}
        pos_g1: dict[str, Decimal] = {}
        pos_g2: dict[str, Decimal] = {}
        pos_loss: dict[str, Decimal] = {}
        pos_clean: dict[str, int] = {}

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            d_w0 = Decimal(repr(float(w0)))
            d_w1 = Decimal(repr(float(w1)))
            d_w2 = Decimal(repr(float(w2)))
            half = Decimal("0.5")

            for sample in batch.samples:
                if not sample.active_mask or sample.is_outlier or sample.reliability_weight <= 0.0:
                    continue
                pid = sample.position_id
                x_t = Decimal(repr(float(sample.norm_tension)))
                x_s = Decimal(repr(float(sample.norm_sericin)))
                target = Decimal(repr(float(sample.denier_error)))
                rel_w = Decimal(repr(float(sample.reliability_weight)))

                pred = d_w0 * x_t + d_w1 * x_s + d_w2
                residual = pred - target

                m = quantize_decimal(rel_w)
                q0 = quantize_decimal(rel_w * residual * x_t)
                q1 = quantize_decimal(rel_w * residual * x_s)
                q2 = quantize_decimal(rel_w * residual)
                ql = quantize_decimal(rel_w * half * residual * residual)

                mass += m
                g0_sum += q0
                g1_sum += q1
                g2_sum += q2
                loss_sum += ql
                pos_mass[pid] = pos_mass.get(pid, zero) + m
                pos_g0[pid] = pos_g0.get(pid, zero) + q0
                pos_g1[pid] = pos_g1.get(pid, zero) + q1
                pos_g2[pid] = pos_g2.get(pid, zero) + q2
                pos_loss[pid] = pos_loss.get(pid, zero) + ql
                pos_clean[pid] = pos_clean.get(pid, 0) + 1

        position_totals = tuple(
            PositionTotals(
                position_id=pid,
                clean_count=pos_clean[pid],
                weight_mass=quantize_decimal(pos_mass[pid]),
                grad_tension=quantize_decimal(pos_g0[pid]),
                grad_sericin=quantize_decimal(pos_g1[pid]),
                grad_bias=quantize_decimal(pos_g2[pid]),
                weighted_loss=quantize_decimal(pos_loss[pid]),
            )
            for pid in sorted(pos_mass)
        )

        return ShardContribution(
            shard_key=shard_key or batch.batch_id,
            epoch_version=batch.epoch_version,
            clean_count=batch.active_clean_count,
            outlier_count=batch.outlier_count,
            masked_count=batch.masked_count,
            weight_mass=quantize_decimal(mass),
            grad_tension=quantize_decimal(g0_sum),
            grad_sericin=quantize_decimal(g1_sum),
            grad_bias=quantize_decimal(g2_sum),
            weighted_loss=quantize_decimal(loss_sum),
            slot_offsets=batch.slot_offsets,
            position_totals=position_totals,
            position_evidence=tuple(batch.position_evidence),
        )

    def add_contribution(
        self,
        acc: ShardAccumulator,
        contrib: ShardContribution,
        retain: bool = True,
    ) -> ShardAccumulator:
        """Fold a quantized shard contribution into the epoch accumulator."""
        if acc.epoch_version != contrib.epoch_version:
            raise ValueError(
                f"epoch mismatch: accumulator {acc.epoch_version} != contribution {contrib.epoch_version}"
            )
        if retain:
            self._record_bounded(contrib)
        return ShardAccumulator(
            epoch_version=acc.epoch_version,
            shard_count=acc.shard_count + 1,
            retracted_count=acc.retracted_count,
            clean_count=acc.clean_count + contrib.clean_count,
            outlier_count=acc.outlier_count + contrib.outlier_count,
            masked_count=acc.masked_count + contrib.masked_count,
            weight_mass=quantize_decimal(acc.weight_mass + contrib.weight_mass),
            grad_tension=quantize_decimal(acc.grad_tension + contrib.grad_tension),
            grad_sericin=quantize_decimal(acc.grad_sericin + contrib.grad_sericin),
            grad_bias=quantize_decimal(acc.grad_bias + contrib.grad_bias),
            weighted_loss=quantize_decimal(acc.weighted_loss + contrib.weighted_loss),
            position_totals=merge_position_totals(acc.position_totals, contrib.position_totals),
            position_evidence=merge_position_evidence(acc.position_evidence, contrib.position_evidence),
        )

    def merge_accumulators(
        self,
        left: ShardAccumulator,
        right: ShardAccumulator,
    ) -> ShardAccumulator:
        """Combine two independent position-shard accumulators with exact Decimal addition."""
        if left.epoch_version != right.epoch_version:
            raise ValueError(
                f"epoch mismatch: left {left.epoch_version} != right {right.epoch_version}"
            )
        return ShardAccumulator(
            epoch_version=left.epoch_version,
            shard_count=left.shard_count + right.shard_count,
            retracted_count=left.retracted_count + right.retracted_count,
            clean_count=left.clean_count + right.clean_count,
            outlier_count=left.outlier_count + right.outlier_count,
            masked_count=left.masked_count + right.masked_count,
            weight_mass=quantize_decimal(left.weight_mass + right.weight_mass),
            grad_tension=quantize_decimal(left.grad_tension + right.grad_tension),
            grad_sericin=quantize_decimal(left.grad_sericin + right.grad_sericin),
            grad_bias=quantize_decimal(left.grad_bias + right.grad_bias),
            weighted_loss=quantize_decimal(left.weighted_loss + right.weighted_loss),
            position_totals=merge_position_totals(left.position_totals, right.position_totals),
            position_evidence=merge_position_evidence(left.position_evidence, right.position_evidence),
        )

    def retract_contribution(
        self,
        acc: ShardAccumulator,
        contrib: ShardContribution,
    ) -> ShardAccumulator:
        """Subtract a late-faulty shard exactly from the epoch accumulator."""
        if acc.epoch_version != contrib.epoch_version:
            raise ValueError(
                f"epoch mismatch: accumulator {acc.epoch_version} != retraction {contrib.epoch_version}"
            )
        if acc.clean_count < contrib.clean_count:
            raise ValueError("cannot retract more clean samples than currently accumulated")
        self._history_map.pop(contrib.shard_key, None)
        return ShardAccumulator(
            epoch_version=acc.epoch_version,
            shard_count=max(0, acc.shard_count - 1),
            retracted_count=acc.retracted_count + 1,
            clean_count=acc.clean_count - contrib.clean_count,
            outlier_count=max(0, acc.outlier_count - contrib.outlier_count),
            masked_count=max(0, acc.masked_count - contrib.masked_count),
            weight_mass=quantize_decimal(acc.weight_mass - contrib.weight_mass),
            grad_tension=quantize_decimal(acc.grad_tension - contrib.grad_tension),
            grad_sericin=quantize_decimal(acc.grad_sericin - contrib.grad_sericin),
            grad_bias=quantize_decimal(acc.grad_bias - contrib.grad_bias),
            weighted_loss=quantize_decimal(acc.weighted_loss - contrib.weighted_loss),
            position_totals=merge_position_totals(
                acc.position_totals,
                tuple(t.scaled(-1.0) for t in contrib.position_totals),
            ),
            position_evidence=merge_position_evidence(
                acc.position_evidence,
                tuple(_negated_evidence(e) for e in contrib.position_evidence),
            ),
        )

    def adjudicate(self, acc: ShardAccumulator, policy: SlubGuardPolicy) -> tuple[PositionVerdict, ...]:
        """Adjudicate every position from the accumulator's cumulative evidence."""
        if acc.epoch_version != policy.epoch_version:
            raise ValueError(
                f"epoch mismatch: accumulator {acc.epoch_version} != policy {policy.epoch_version}"
            )
        return adjudicate_evidence(acc.position_evidence, policy)

    def apply_position_governance(
        self,
        acc: ShardAccumulator,
        policy: SlubGuardPolicy,
        verdicts: tuple[PositionVerdict, ...] | None = None,
    ) -> ShardAccumulator:
        """Recompute governed totals by scaling each position by its suppression factor.

        The result depends only on cumulative evidence and per-position exact
        totals, never on how the stream was split, so single/micro/full/
        shuffled/position-sharded submissions converge to identical weights.
        """
        if acc.epoch_version != policy.epoch_version:
            raise ValueError(
                f"epoch mismatch: accumulator {acc.epoch_version} != policy {policy.epoch_version}"
            )
        if verdicts is None:
            verdicts = self.adjudicate(acc, policy)
        factors: Mapping[str, float] = {v.position_id: v.suppression_factor for v in verdicts}

        # Legacy ledgers written before position totals existed carry batch totals
        # but no per-position breakdown; there is no safe way to apportion them, so
        # preserve the ungoverned accumulator rather than silently zeroing it.
        if not acc.position_totals and acc.weight_mass != 0:
            return acc

        mass = quantize_decimal(Decimal("0"))
        g0 = quantize_decimal(Decimal("0"))
        g1 = quantize_decimal(Decimal("0"))
        g2 = quantize_decimal(Decimal("0"))
        loss = quantize_decimal(Decimal("0"))
        for totals in acc.position_totals:
            scaled = totals.scaled(factors.get(totals.position_id, 1.0))
            mass = quantize_decimal(mass + scaled.weight_mass)
            g0 = quantize_decimal(g0 + scaled.grad_tension)
            g1 = quantize_decimal(g1 + scaled.grad_sericin)
            g2 = quantize_decimal(g2 + scaled.grad_bias)
            loss = quantize_decimal(loss + scaled.weighted_loss)
        return ShardAccumulator(
            epoch_version=acc.epoch_version,
            shard_count=acc.shard_count,
            retracted_count=acc.retracted_count,
            clean_count=acc.clean_count,
            outlier_count=acc.outlier_count,
            masked_count=acc.masked_count,
            weight_mass=mass,
            grad_tension=g0,
            grad_sericin=g1,
            grad_bias=g2,
            weighted_loss=loss,
            position_totals=acc.position_totals,
            position_evidence=acc.position_evidence,
        )

    def reduce_all(
        self,
        epoch_version: int,
        contributions: Iterable[ShardContribution],
        retain: bool = False,
    ) -> ShardAccumulator:
        """Fold an iterable of shard contributions into a fresh accumulator."""
        acc = ShardAccumulator.empty(epoch_version)
        for contrib in contributions:
            acc = self.add_contribution(acc, contrib, retain=retain)
        return acc

    def compare_accumulators(
        self,
        left: ShardAccumulator,
        right: ShardAccumulator,
        tolerance: float = 1e-12,
        snapshot_seq: int = 0,
    ) -> ShardReductionReport:
        """Verify exact numerical parity between two independently reduced accumulators."""
        if left.epoch_version != right.epoch_version:
            return ShardReductionReport(
                epoch_version=left.epoch_version,
                reconciled=False,
                max_abs_delta=float("inf"),
                left_clean_count=left.clean_count,
                right_clean_count=right.clean_count,
                snapshot_seq=snapshot_seq,
            )
        lg = left.mean_gradients()
        rg = right.mean_gradients()
        deltas = [
            abs(lg[0] - rg[0]),
            abs(lg[1] - rg[1]),
            abs(lg[2] - rg[2]),
            abs(left.mean_loss() - right.mean_loss()),
            float(abs(left.weight_mass - right.weight_mass)),
        ]
        max_delta = max(deltas) if deltas else 0.0
        ok = (left.clean_count == right.clean_count) and (max_delta <= tolerance)
        return ShardReductionReport(
            epoch_version=left.epoch_version,
            reconciled=ok,
            max_abs_delta=max_delta,
            left_clean_count=left.clean_count,
            right_clean_count=right.clean_count,
            snapshot_seq=snapshot_seq,
        )


def _negated_evidence(evidence: PositionEvidence) -> PositionEvidence:
    """Return an additive inverse of evidence counts for exact shard retraction."""
    return PositionEvidence(
        position_id=evidence.position_id,
        active_count=-evidence.active_count,
        clean_count=-evidence.clean_count,
        slub_outlier_count=-evidence.slub_outlier_count,
        tension_outlier_count=-evidence.tension_outlier_count,
        shard_quarantined_count=-evidence.shard_quarantined_count,
        masked_count=-evidence.masked_count,
        broken_count=-evidence.broken_count,
        missing_count=-evidence.missing_count,
    )
