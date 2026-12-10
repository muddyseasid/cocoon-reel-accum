"""Slub impulse outlier quarantine and overflow/underflow-safe weight normalization."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence

from cocoon_reel_accum.sericin_mask_norm.models import NormalizedBatch, NormalizedSample

from .models import (
    GuardedBatch,
    GuardedSample,
    PositionEvidence,
    PositionVerdict,
    SlubGuardPolicy,
)

MASK_BROKEN_REASON = "filament_broken"
MISSING_REASONS = frozenset(
    {
        "missing_tension_sentinel",
        "missing_sericin_sentinel",
        "missing_denier_sentinel",
        "non_finite_slub_score",
    }
)


def safe_logistic(logit: float, floor: float = 1e-6) -> float:
    """Evaluate bounded logistic reliability weight without exp overflow or underflow."""
    if math.isnan(logit):
        return floor
    if logit >= 0.0:
        z = -min(logit, 700.0)
        val = 1.0 / (1.0 + math.exp(z))
    else:
        z = max(logit, -700.0)
        ez = math.exp(z)
        val = ez / (1.0 + ez)
    return val if val >= floor else floor


def compute_stable_weights(
    logits: Sequence[float],
    temperature: float = 1.0,
    weight_floor: float = 1e-12,
) -> tuple[float, ...]:
    """Compute shifted-max normalized exponential weights immune to extreme magnitudes."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if not logits:
        return ()

    max_logit = max(logits)
    exps: list[float] = []
    for raw in logits:
        shifted = (raw - max_logit) / temperature
        clamped = max(min(shifted, 0.0), -700.0)
        val = math.exp(clamped)
        exps.append(val if val >= weight_floor else weight_floor)

    total = math.fsum(exps)
    if total <= 0.0 or math.isnan(total) or math.isinf(total):
        uniform = 1.0 / len(logits)
        return tuple(uniform for _ in logits)
    return tuple(val / total for val in exps)


def adjudicate_position(
    evidence: PositionEvidence,
    policy: SlubGuardPolicy,
) -> PositionVerdict:
    """Grade a position from cumulative evidence using hysteresis thresholds.

    The verdict is a pure function of ``evidence`` and ``policy``; because
    evidence accumulates additively across batches, the same sample stream
    yields the same verdict whether it arrives whole, in micro-batches, singly,
    out of order, or sharded by position.

    Guard rails:
    * ``position_min_samples`` / ``position_min_outliers`` prevent a couple of
      jittery readings from condemning a healthy position.
    * Graduated suppression (``watch`` -> ``degrade`` -> ``quarantined``) damps
      a drifting position instead of either leaving full bias or hard-killing
      it, so a transient spike stays near full weight.
    * Quarantine requires the highest sustained ratio, keeping false kills rare.
    """
    thresholds = policy.position_thresholds()
    if not policy.position_governance_enabled or evidence.active_count <= 0:
        return PositionVerdict(evidence.position_id, policy.epoch_version, "clean", 1.0, evidence, thresholds)

    ratio = evidence.outlier_ratio
    enough_samples = evidence.active_count >= policy.position_min_samples
    enough_outliers = evidence.outlier_count >= policy.position_min_outliers

    if enough_samples and enough_outliers and ratio >= policy.position_quarantine_ratio:
        status, factor = "quarantined", 0.0
    elif enough_samples and enough_outliers and ratio >= policy.position_degrade_ratio:
        status = "degraded"
        span = policy.position_quarantine_ratio - policy.position_degrade_ratio
        progress = (ratio - policy.position_degrade_ratio) / span if span > 0.0 else 1.0
        factor = 1.0 - (1.0 - policy.position_soft_floor) * min(max(progress, 0.0), 1.0)
    elif enough_samples and enough_outliers and ratio >= policy.position_watch_ratio:
        status, factor = "watch", policy.position_watch_factor
    else:
        status, factor = "clean", 1.0

    return PositionVerdict(
        position_id=evidence.position_id,
        epoch_version=policy.epoch_version,
        status=status,
        suppression_factor=factor,
        evidence=evidence,
        thresholds=thresholds,
    )


def adjudicate_evidence(
    evidence_items: Sequence[PositionEvidence],
    policy: SlubGuardPolicy,
) -> tuple[PositionVerdict, ...]:
    """Adjudicate every position in deterministic position-id order."""
    ordered = sorted(evidence_items, key=lambda item: item.position_id)
    return tuple(adjudicate_position(item, policy) for item in ordered)


class SlubOutlierGuardService:
    """Detects filament slub/break spikes, isolates bad shards, and assigns bounded weights."""

    def effective_score(self, sample: NormalizedSample) -> float:
        """Combine raw slub impulse score with normalized tension excursion."""
        return sample.slub_score + 0.35 * abs(sample.norm_tension) + 0.15 * abs(sample.norm_sericin)

    def evaluate_batch(
        self,
        normalized: NormalizedBatch,
        policy: SlubGuardPolicy,
    ) -> GuardedBatch:
        """Isolate slub outliers and assign overflow-safe reliability & attention weights.

        Per-sample impulse isolation is applied immediately.  Position-level
        governance is *not* decided from this batch alone: the returned
        ``position_evidence`` carries this batch's contribution so callers can
        accumulate it across all commits and adjudicate once (see
        :func:`adjudicate_evidence`).  ``position_verdicts`` here reflects only
        the batch-local evidence and is meant for incremental telemetry.
        """
        if normalized.epoch_version != policy.epoch_version:
            raise ValueError(
                f"epoch mismatch: normalized batch {normalized.epoch_version} != policy {policy.epoch_version}"
            )

        evidence: dict[str, PositionEvidence] = {}
        prelim: list[tuple[NormalizedSample, bool, str, float]] = []
        broken_count = 0
        missing_count = 0

        for sample in normalized.samples:
            if not sample.active_mask:
                if sample.mask_reason == MASK_BROKEN_REASON:
                    broken_count += 1
                elif sample.mask_reason in MISSING_REASONS:
                    missing_count += 1
                prior = evidence.get(sample.position_id, PositionEvidence(sample.position_id))
                evidence[sample.position_id] = PositionEvidence(
                    position_id=prior.position_id,
                    active_count=prior.active_count,
                    clean_count=prior.clean_count,
                    slub_outlier_count=prior.slub_outlier_count,
                    tension_outlier_count=prior.tension_outlier_count,
                    shard_quarantined_count=prior.shard_quarantined_count,
                    masked_count=prior.masked_count + 1,
                    broken_count=prior.broken_count + (sample.mask_reason == MASK_BROKEN_REASON),
                    missing_count=prior.missing_count + (sample.mask_reason in MISSING_REASONS),
                )
                prelim.append((sample, False, sample.mask_reason, 0.0))
                continue

            prior = evidence.get(sample.position_id, PositionEvidence(sample.position_id))
            eff_score = self.effective_score(sample)
            if eff_score > policy.slub_threshold:
                evidence[sample.position_id] = self._with_active(
                    prior, "slub"
                )
                prelim.append((sample, True, "slub_impulse_outlier", eff_score))
            elif abs(sample.norm_tension) > policy.tension_residual_cap:
                evidence[sample.position_id] = self._with_active(prior, "tension")
                prelim.append((sample, True, "tension_excursion_outlier", eff_score))
            else:
                evidence[sample.position_id] = self._with_active(prior, "clean")
                prelim.append((sample, False, "clean", eff_score))

        evidence_items = tuple(evidence[key] for key in sorted(evidence))
        verdicts = adjudicate_evidence(evidence_items, policy)
        flagged_positions = tuple(v.position_id for v in verdicts if v.status in ("degraded", "quarantined"))

        # Legacy compatibility path: an explicit per-batch binary quarantine.  This is
        # retained for callers that opt in via ``quarantine_whole_position`` but is NOT
        # used by the pipeline, which always adjudicates from cumulative evidence so
        # that batch splitting cannot change the verdict.
        legacy_flagged: frozenset[str] = frozenset()
        if policy.quarantine_whole_position:
            active_by_pos: dict[str, int] = defaultdict(int)
            outliers_by_pos: dict[str, int] = defaultdict(int)
            for sample, is_outlier, _, _ in prelim:
                if sample.active_mask:
                    active_by_pos[sample.position_id] += 1
                    if is_outlier:
                        outliers_by_pos[sample.position_id] += 1
            legacy_flagged = frozenset(
                pos
                for pos, cnt in active_by_pos.items()
                if cnt > 0 and (outliers_by_pos[pos] / cnt) >= policy.shard_outlier_ratio_limit
            )
            if legacy_flagged:
                merged = set(flagged_positions) | legacy_flagged
                flagged_positions = tuple(sorted(merged))

        clean_indices: list[int] = []
        clean_logits: list[float] = []
        for idx, (sample, is_outlier, _, eff_score) in enumerate(prelim):
            if not sample.active_mask or is_outlier:
                continue
            clean_indices.append(idx)
            clean_logits.append(-eff_score)

        attention_weights = compute_stable_weights(
            clean_logits,
            temperature=policy.temp_scale,
            weight_floor=policy.weight_floor,
        )
        attention_by_idx = dict(zip(clean_indices, attention_weights))

        guarded_samples: list[GuardedSample] = []
        isolated_ids: list[str] = []
        active_clean_count = 0
        outlier_count = 0
        masked_count = 0

        for idx, (sample, is_outlier, reason, eff_score) in enumerate(prelim):
            if not sample.active_mask:
                masked_count += 1
                guarded_samples.append(
                    GuardedSample(
                        sample_id=sample.sample_id,
                        basin_id=sample.basin_id,
                        position_id=sample.position_id,
                        event_ts_ms=sample.event_ts_ms,
                        sample_seq=sample.sample_seq,
                        active_mask=False,
                        is_outlier=False,
                        isolation_reason=reason,
                        norm_tension=0.0,
                        norm_sericin=0.0,
                        denier_error=0.0,
                        effective_slub_score=0.0,
                        reliability_weight=0.0,
                        attention_share=0.0,
                    )
                )
                continue

            legacy_quarantined = policy.quarantine_whole_position and sample.position_id in legacy_flagged
            final_outlier = is_outlier or legacy_quarantined
            final_reason = "position_shard_quarantined" if (legacy_quarantined and not is_outlier) else reason

            if final_outlier:
                outlier_count += 1
                isolated_ids.append(sample.sample_id)
                rel_weight = 0.0
                attn = 0.0
            else:
                active_clean_count += 1
                margin = (policy.slub_threshold - eff_score) / policy.temp_scale
                # Per-sample weight is a function of this sample and the epoch policy only;
                # position-level suppression is applied later from cumulative evidence so
                # that split/order cannot change the final denier conclusion.
                rel_weight = safe_logistic(margin, floor=policy.weight_floor) * policy.adaptive_decay_factor
                attn = attention_by_idx.get(idx, 0.0)

            guarded_samples.append(
                GuardedSample(
                    sample_id=sample.sample_id,
                    basin_id=sample.basin_id,
                    position_id=sample.position_id,
                    event_ts_ms=sample.event_ts_ms,
                    sample_seq=sample.sample_seq,
                    active_mask=True,
                    is_outlier=is_outlier,
                    isolation_reason=reason,
                    norm_tension=sample.norm_tension,
                    norm_sericin=sample.norm_sericin,
                    denier_error=sample.denier_error,
                    effective_slub_score=eff_score,
                    reliability_weight=rel_weight,
                    attention_share=attn,
                )
            )

        return GuardedBatch(
            batch_id=normalized.batch_id,
            epoch_version=normalized.epoch_version,
            samples=tuple(guarded_samples),
            isolated_sample_ids=tuple(isolated_ids),
            flagged_positions=flagged_positions,
            active_clean_count=active_clean_count,
            outlier_count=outlier_count,
            masked_count=masked_count,
            attention_sum=math.fsum(attention_weights) if attention_weights else 0.0,
            slot_offsets=normalized.slot_offsets,
            position_evidence=evidence_items,
            position_verdicts=verdicts,
            broken_count=broken_count,
            missing_count=missing_count,
        )

    @staticmethod
    def _with_active(prior: PositionEvidence, kind: str) -> PositionEvidence:
        return PositionEvidence(
            position_id=prior.position_id,
            active_count=prior.active_count + 1,
            clean_count=prior.clean_count + (kind == "clean"),
            slub_outlier_count=prior.slub_outlier_count + (kind == "slub"),
            tension_outlier_count=prior.tension_outlier_count + (kind == "tension"),
            shard_quarantined_count=prior.shard_quarantined_count,
            masked_count=prior.masked_count,
            broken_count=prior.broken_count,
            missing_count=prior.missing_count,
        )
