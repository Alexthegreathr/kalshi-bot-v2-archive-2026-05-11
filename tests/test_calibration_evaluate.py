"""Tests for kalshi_bot.calibration.evaluate.

Test-set scoring: climate baseline pooled by contract shape, Brier
skill score with bootstrap CI, reliability diagram with Wilson 95%
CIs per bin, sharpness distribution, and the sharpness criterion.
"""

from __future__ import annotations

from datetime import date, timedelta
import math
import random

import pytest

from kalshi_bot.calibration.contracts import SyntheticContract
from kalshi_bot.calibration.evaluate import (
    BinReliability,
    ClimateBaseline,
    EvaluationResult,
    PredictionRecord,
    bootstrap_brier_skill_score_ci,
    compute_climate_baseline,
    evaluate_test_set,
    generate_predictions,
    reliability_bins,
    sharpness_criterion_met,
    wilson_ci,
)
from kalshi_bot.calibration.loader import DayData


# ===== fixture helpers =====


def _day(*, day_index: int, mean: float, obs: int) -> DayData:
    base = date(2026, 4, 8)
    return DayData(
        target_date=base + timedelta(days=day_index),
        members={
            "best_match_gfs": mean,
            "ecmwf_ifs025": mean,
            "icon_seamless": mean,
            "gem_seamless": mean,
        },
        observed_high_f=obs,
    )


# ===== climate baseline =====


class TestClimateBaseline:
    def test_pools_by_contract_shape_using_synthetic_universe(self) -> None:
        # On any day with a 31-threshold envelope: 16 YES / 31 ≈ 0.516.
        # On any day with a 30-range envelope: 2 YES / 30 ≈ 0.067.
        days = (
            _day(day_index=0, mean=60.0, obs=60),
            _day(day_index=1, mean=58.0, obs=60),
            _day(day_index=2, mean=70.0, obs=70),
        )
        baseline = compute_climate_baseline(days)
        assert isinstance(baseline, ClimateBaseline)
        assert baseline.threshold_yes_rate == pytest.approx(16.0 / 31.0)
        assert baseline.range_yes_rate == pytest.approx(2.0 / 30.0)
        assert baseline.threshold_count == 3 * 31
        assert baseline.range_count == 3 * 30


# ===== Wilson CI =====


class TestWilsonCI:
    def test_wilson_ci_at_zero_and_one_does_not_explode(self) -> None:
        lo, hi = wilson_ci(successes=0, trials=10, z=1.96)
        assert lo == pytest.approx(0.0, abs=1e-12)
        assert 0.0 < hi < 1.0
        lo, hi = wilson_ci(successes=10, trials=10, z=1.96)
        assert 0.0 < lo < 1.0
        assert hi == pytest.approx(1.0, abs=1e-12)

    def test_wilson_ci_brackets_observed_proportion(self) -> None:
        lo, hi = wilson_ci(successes=5, trials=10, z=1.96)
        assert lo < 0.5 < hi
        # Wilson 95% CI for 5/10 is approx [0.237, 0.763].
        assert lo == pytest.approx(0.2366, abs=1e-3)
        assert hi == pytest.approx(0.7634, abs=1e-3)

    def test_wilson_ci_rejects_zero_trials(self) -> None:
        with pytest.raises(ValueError):
            wilson_ci(successes=0, trials=0, z=1.96)


# ===== reliability bins =====


class TestReliabilityBins:
    def test_ten_bins_cover_zero_to_one(self) -> None:
        # Ten predictions spread evenly across [0, 1) — one per bin.
        records = [
            PredictionRecord(
                contract_id=f"T-{i}",
                kind="threshold",
                model_p=(i + 0.5) / 10,
                outcome=False,
            )
            for i in range(10)
        ]
        bins = reliability_bins(records, n_bins=10)
        assert len(bins) == 10
        for i, b in enumerate(bins):
            assert isinstance(b, BinReliability)
            assert b.lo == pytest.approx(i / 10)
            assert b.hi == pytest.approx((i + 1) / 10)
            assert b.count == 1

    def test_observed_yes_rate_matches_input_outcomes(self) -> None:
        records = [
            PredictionRecord(
                contract_id=f"T-{i}",
                kind="threshold",
                model_p=0.55,
                outcome=(i % 2 == 0),
            )
            for i in range(10)
        ]
        bins = reliability_bins(records, n_bins=10)
        # All records fall in bin index 5 ([0.5, 0.6)).
        five = bins[5]
        assert five.count == 10
        assert five.observed_yes == 5
        assert five.observed_yes_rate == pytest.approx(0.5)
        assert five.lower_ci < 0.5 < five.upper_ci

    def test_predictions_at_one_land_in_top_bin(self) -> None:
        records = [
            PredictionRecord(
                contract_id="T-1",
                kind="threshold",
                model_p=1.0,
                outcome=True,
            ),
        ]
        bins = reliability_bins(records, n_bins=10)
        assert bins[-1].count == 1


# ===== sharpness =====


class TestSharpnessCriterion:
    def test_criterion_passes_when_20pct_of_predictions_are_far_from_climate(
        self,
    ) -> None:
        # 20 records: 5 thresholds at p=0.95 (>10pp from 0.516)
        # plus 15 at p=0.516 (right on climate). 5/20 = 25%.
        far = [
            PredictionRecord(
                contract_id=f"far-{i}", kind="threshold",
                model_p=0.95, outcome=True,
            )
            for i in range(5)
        ]
        near = [
            PredictionRecord(
                contract_id=f"near-{i}", kind="threshold",
                model_p=0.516, outcome=False,
            )
            for i in range(15)
        ]
        baseline = ClimateBaseline(
            threshold_yes_rate=0.516,
            range_yes_rate=0.067,
            threshold_count=999,
            range_count=999,
        )
        assert sharpness_criterion_met(
            records=far + near,
            climate=baseline,
            min_far_fraction=0.2,
            far_threshold_pp=10.0,
        ) is True

    def test_criterion_fails_when_predictions_clump_at_climate(
        self,
    ) -> None:
        records = [
            PredictionRecord(
                contract_id=f"near-{i}", kind="threshold",
                model_p=0.516, outcome=False,
            )
            for i in range(20)
        ]
        baseline = ClimateBaseline(
            threshold_yes_rate=0.516,
            range_yes_rate=0.067,
            threshold_count=999,
            range_count=999,
        )
        assert sharpness_criterion_met(
            records=records,
            climate=baseline,
            min_far_fraction=0.2,
            far_threshold_pp=10.0,
        ) is False


# ===== Brier skill score CI =====


class TestBSSBootstrap:
    def test_bootstrap_returns_three_numbers_with_lo_below_estimate_below_hi(
        self,
    ) -> None:
        # Mix of records with different (p, outcome) combos so the
        # bootstrap actually surfaces variance between resamples.
        rng = random.Random(7)
        records = []
        for i in range(60):
            # Model picks 0.6 for YES, 0.4 for NO mostly, but with
            # ~20% noise.
            outcome = rng.random() < 0.5
            mistaken = rng.random() < 0.2
            base = 0.6 if outcome else 0.4
            p = (1.0 - base) if mistaken else base
            records.append(
                PredictionRecord(
                    contract_id=f"T-{i}",
                    kind="threshold",
                    model_p=p,
                    outcome=outcome,
                )
            )
        baseline = ClimateBaseline(
            threshold_yes_rate=0.5,
            range_yes_rate=0.0,
            threshold_count=999,
            range_count=999,
        )
        ci = bootstrap_brier_skill_score_ci(
            records=records,
            climate=baseline,
            n_bootstrap=200,
            seed=42,
        )
        assert ci.lower < ci.estimate < ci.upper
        assert ci.estimate > 0  # better than baseline


# ===== integration =====


class TestEvaluateTestSet:
    def test_evaluate_returns_a_complete_result(self) -> None:
        days = tuple(
            _day(day_index=i, mean=60.0 + i, obs=60 + i)
            for i in range(5)
        )
        baseline = ClimateBaseline(
            threshold_yes_rate=0.516,
            range_yes_rate=0.067,
            threshold_count=5 * 31,
            range_count=5 * 30,
        )
        result = evaluate_test_set(
            test=days,
            base_sigma_f=2.0,
            k=1.0,
            climate=baseline,
            n_bootstrap=100,
            seed=42,
        )
        assert isinstance(result, EvaluationResult)
        assert 0.0 <= result.brier_score <= 1.0
        assert isinstance(result.bss_ci.lower, float)
        assert isinstance(result.bss_ci.upper, float)
        assert len(result.reliability_threshold) == 10
        assert len(result.reliability_range) == 10


class TestGeneratePredictions:
    def test_generates_one_prediction_per_synthetic_contract_per_day(
        self,
    ) -> None:
        days = (
            _day(day_index=0, mean=60.0, obs=60),
            _day(day_index=1, mean=70.0, obs=70),
        )
        records = generate_predictions(
            days=days, base_sigma_f=2.0, k=1.0,
        )
        # 61 contracts per day × 2 days = 122
        assert len(records) == 2 * 61
        kinds = {r.kind for r in records}
        assert kinds == {"threshold", "range"}
