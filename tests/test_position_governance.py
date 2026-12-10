"""Position-governance acceptance tests: invariant verdicts, kill-vs-bias, evidence, cost."""

from __future__ import annotations

import random
import unittest
from dataclasses import replace

from cocoon_reel_accum.basin_batch_feed import ReelSample, generate_synthetic_samples
from cocoon_reel_accum.pipeline import CocoonReelingPipeline
from cocoon_reel_accum.slub_outlier_guard import (
    PositionEvidence,
    SlubGuardPolicy,
    adjudicate_position,
)

WM = 1_700_000_000_000


def _sample(sid: str, pos: str, slub: float, ts: int = WM - 100, **kw: object) -> ReelSample:
    return ReelSample(
        sample_id=sid,
        basin_id="basin-01",
        position_id=pos,
        event_ts_ms=ts,
        sample_seq=int(sid.split("-")[-1]),
        tension_cn=kw.get("tension_cn", 1_000_018.5),  # type: ignore[arg-type]
        sericin_ratio=0.24,
        denier_error=0.5,
        slub_score=slub,
        filament_broken=bool(kw.get("broken", False)),
        is_padding=bool(kw.get("padding", False)),
    )


def _stream(seed: int = 11, count: int = 48) -> list[ReelSample]:
    """One sustained-defect position (pos-bad) and one healthy position (pos-good)."""
    base = generate_synthetic_samples(count=count, seed=seed, include_faults=False)
    out: list[ReelSample] = []
    for idx, sample in enumerate(base):
        if idx % 4 == 0:
            out.append(replace(sample, position_id="pos-bad", slub_score=30.0))
        elif idx % 4 == 1:
            out.append(replace(sample, position_id="pos-bad", slub_score=7.6))
        else:
            out.append(replace(sample, position_id="pos-good"))
    return out


def _run(chunks: list[list[ReelSample]]) -> tuple[tuple[float, float, float], tuple, int]:
    pipe = CocoonReelingPipeline(db_path=":memory:")
    try:
        outcome = None
        for idx, chunk in enumerate(chunks):
            outcome = pipe.ingest_batch(f"c-{idx}", chunk)
        assert outcome is not None
        return outcome.weights, pipe._position_verdicts, outcome.governed_clean_count
    finally:
        pipe.close()


class TestPositionGovernance(unittest.TestCase):
    # --- Acceptance 1: single / micro / full / shuffled / position-sharded agree ---
    def test_verdict_and_weights_invariant_across_all_submission_modes(self) -> None:
        stream = _stream(seed=11)
        ref_w, ref_v, ref_clean = _run([stream])

        shuffled = list(stream)
        random.Random(5).shuffle(shuffled)
        by_pos: dict[str, list[ReelSample]] = {}
        for s in stream:
            by_pos.setdefault(s.position_id, []).append(s)

        modes = {
            "single": [[s] for s in stream],
            "micro4": [stream[i:i + 4] for i in range(0, len(stream), 4)],
            "micro7": [stream[i:i + 7] for i in range(0, len(stream), 7)],
            "shuffled": [shuffled[i:i + 5] for i in range(0, len(shuffled), 5)],
            "position": [by_pos[p] for p in sorted(by_pos)],
        }
        for name, chunks in modes.items():
            w, v, clean = _run(chunks)
            self.assertEqual(v, ref_v, f"{name} verdict drifted")
            self.assertEqual(clean, ref_clean, f"{name} governed clean count drifted")
            self.assertLessEqual(max(abs(a - b) for a, b in zip(w, ref_w)), 1e-12, f"{name} weights drifted")

    def test_no_verdict_flip_between_whole_and_one_by_one_when_split_changes_ratio(self) -> None:
        # 3 spikes + 4 clean on pos-X; 1 spike + 7 clean on pos-Y.  A batch-local
        # ratio test flips pos-Y to flagged when it is submitted alone; the
        # cumulative rule must not.
        stream = [_sample(f"x-{i}", "pos-X", 20.0 if i < 3 else 0.5) for i in range(7)]
        stream += [_sample(f"y-{i}", "pos-Y", 20.0 if i == 0 else 0.5) for i in range(8)]
        _, whole_v, _ = _run([stream])
        _, single_v, _ = _run([[s] for s in stream])
        self.assertEqual(whole_v, single_v)
        self.assertEqual({v.position_id for v in whole_v}, {"pos-X", "pos-Y"})

    # --- Acceptance 2: sustained bad position no longer distorts basin at full weight ---
    def test_sustained_bad_position_is_damped_not_full_weight(self) -> None:
        # 6 anomalies out of 16 samples (37.5%) on the bad position: a sustained
        # defect inside the degrade band that must be damped below full weight
        # but not hard-killed.
        stream = [_sample(f"bad-{i}", "pos-bad", 30.0 if i < 6 else 0.5) for i in range(16)]
        stream += [_sample(f"ok-{i}", "pos-good", 0.5) for i in range(16)]
        _, verdicts, _ = _run([stream])
        bad = next(v for v in verdicts if v.position_id == "pos-bad")
        good = next(v for v in verdicts if v.position_id == "pos-good")
        self.assertEqual(bad.status, "degraded")
        self.assertLess(bad.suppression_factor, 1.0)
        self.assertGreater(bad.suppression_factor, 0.0)
        self.assertEqual(good.status, "clean")
        self.assertEqual(good.suppression_factor, 1.0)

    def test_isolated_jitter_is_protected_from_wrongful_kill(self) -> None:
        stream = [_sample(f"j-{i}", "pos-ok", 22.0 if i == 0 else 0.4) for i in range(20)]
        _, verdicts, _ = _run([stream])
        self.assertEqual(verdicts[0].status, "clean")
        self.assertEqual(verdicts[0].suppression_factor, 1.0)
        self.assertFalse(verdicts[0].is_quarantined)

    def test_min_evidence_gate_blocks_premature_condemnation(self) -> None:
        # Two anomalies among only three samples: ratio is high but below the
        # minimum sample/outlier evidence gate, so the position must survive.
        ev = PositionEvidence("pos-new", active_count=3, clean_count=1,
                              slub_outlier_count=2, masked_count=0)
        pol = SlubGuardPolicy(epoch_version=1)
        verdict = adjudicate_position(ev, pol)
        self.assertEqual(verdict.status, "clean")
        self.assertEqual(verdict.suppression_factor, 1.0)

    # --- Acceptance 3: extreme slub / whole-basin break judged correctly ---
    def test_extreme_slub_position_is_fully_quarantined(self) -> None:
        stream = [_sample(f"e-{i}", "pos-hot", 500.0) for i in range(10)]
        _, verdicts, clean = _run([stream])
        self.assertEqual(verdicts[0].status, "quarantined")
        self.assertEqual(verdicts[0].suppression_factor, 0.0)
        self.assertEqual(clean, 0)

    def test_whole_basin_broken_is_fully_masked_without_nan(self) -> None:
        stream = [_sample(f"b-{i}", f"pos-{i % 3}", 0.2, broken=True) for i in range(12)]
        pipe = CocoonReelingPipeline(db_path=":memory:")
        try:
            outcome = pipe.ingest_batch("broken", stream)
            self.assertEqual(outcome.active_clean_count, 0)
            self.assertEqual(outcome.masked_count, 12)
            self.assertEqual(outcome.weights, (0.0, 0.0, 0.0))
            self.assertEqual(outcome.mean_gradients, (0.0, 0.0, 0.0))
        finally:
            pipe.close()

    def test_steady_state_rerun_is_bit_reproducible(self) -> None:
        stream = [_sample(f"z-{i}", "pos-z", 0.5) for i in range(30)]
        a = _run([stream[i:i + 6] for i in range(0, 30, 6)])
        b = _run([stream[i:i + 6] for i in range(0, 30, 6)])
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1], b[1])

    # --- Acceptance 4: evidence retained and auditable; ledger reconciliation intact ---
    def test_verdict_carries_auditable_evidence_and_thresholds(self) -> None:
        stream = _stream()
        pipe = CocoonReelingPipeline(db_path=":memory:")
        try:
            outcome = pipe.ingest_batch("audit", stream)
            bad = next(v for v in outcome.position_verdicts if v.position_id == "pos-bad")
            payload = bad.to_dict()
            self.assertEqual(payload["evidence"]["position_id"], "pos-bad")
            self.assertGreater(payload["evidence"]["outlier_count"], 0)
            self.assertIn("quarantine_ratio", payload["thresholds"])
            status = pipe.ledger_status()
            self.assertIn("position_verdicts", status)
            self.assertIn("governed_accumulator", status)
        finally:
            pipe.close()

    def test_retraction_readjudicates_from_surviving_evidence(self) -> None:
        good = [_sample(f"g-{i}", "pos-good", 0.5) for i in range(8)]
        bad = [_sample(f"q-{i}", "pos-bad", 40.0) for i in range(8)]
        pipe = CocoonReelingPipeline(db_path=":memory:")
        try:
            pipe.ingest_batch("good", good)
            after_bad = pipe.ingest_batch("bad", bad)
            self.assertTrue(any(v.position_id == "pos-bad" and v.is_quarantined
                                for v in after_bad.position_verdicts))
            pipe.retract_shard("bad", reason="sensor_fault")
            status = pipe.ledger_status()
            self.assertFalse(any(v["position_id"] == "pos-bad" for v in status["position_verdicts"]))
            self.assertTrue(pipe.reconcile_ledger()["reconciled"])
        finally:
            pipe.close()

    def test_governance_probe_all_passed_and_cost_bounded(self) -> None:
        pipe = CocoonReelingPipeline(db_path=":memory:")
        try:
            report = pipe.run_governance_probe(seed=11, count=48)
            self.assertTrue(report["all_passed"])
            self.assertTrue(report["split_order_invariant"])
            self.assertTrue(report["jitter_position_alive"])
            self.assertTrue(report["extreme_position_quarantined"])
            self.assertTrue(report["whole_basin_broken_safe"])
            self.assertTrue(report["steady_state_reproducible"])
            self.assertLessEqual(report["governed_cost_ratio_2x_vs_1x"], 2.6)
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
