"""Tests for kalshi_bot.calibration.fit Stage 2 (k sweep) plus the
synthetic-universe Brier helpers that drive it.

These tests construct deterministic small datasets so the Brier
arithmetic can be verified by hand. A larger end-to-end determinism
test runs the full pipeline against a fixture.
"""

from __future__ import annotations

from datetime import date

import pytest

from kalshi_bot.calibration.fit import (
    BrierBreakdown,
    SweepResult,
    day_brier_breakdown,
    fit_base_sigma,
    sweep_k,
)
from kalshi_bot.calibration.loader import DayData


def _day(*, target_date: date, mean_f: float, observed_high_f: int) -> DayData:
    """Build a DayData where every member equals ``mean_f``.

    With identical members, sample stdev (ensemble_spread) is zero and
    σ = base_sigma_f exactly — useful for Brier-by-hand verification.
    """
    return DayData(
        target_date=target_date,
        members={
            "best_match_gfs": mean_f,
            "ecmwf_ifs025": mean_f,
            "icon_seamless": mean_f,
            "gem_seamless": mean_f,
        },
        observed_high_f=observed_high_f,
    )


class TestDayBrierBreakdown:
    def test_brier_zero_when_model_predicts_outcome_perfectly(self) -> None:
        # If σ is tiny and mean exactly equals observed high, the
        # model assigns ~1.0 to thresholds where observed_high >= T
        # and ~0.0 to thresholds where it doesn't. Brier should be
        # ~0 for both shapes.
        day = _day(
            target_date=date(2026, 1, 28), mean_f=60.0, observed_high_f=60,
        )
        breakdown = day_brier_breakdown(
            day=day, base_sigma_f=0.01, k=0.0,
        )
        assert breakdown.threshold_brier == pytest.approx(0.0, abs=1e-3)
        assert breakdown.range_brier == pytest.approx(0.0, abs=1e-3)
        assert breakdown.threshold_count == 31
        assert breakdown.range_count == 30

    def test_brier_at_constant_climate_baseline_matches_closed_form(self) -> None:
        # If σ is huge, model_p ≈ 0.5 for every threshold and ≈ 0 for
        # every range (a 1°F window vanishes against a 1000°F σ). On
        # threshold contracts the Brier reduces to (0.5 - outcome)^2,
        # which is 0.25 for every contract regardless of outcome.
        day = _day(
            target_date=date(2026, 1, 28), mean_f=60.0, observed_high_f=60,
        )
        breakdown = day_brier_breakdown(
            day=day, base_sigma_f=100_000.0, k=0.0,
        )
        assert breakdown.threshold_brier == pytest.approx(0.25, abs=1e-3)
        # 2/30 contracts are YES, 28/30 NO; model_p ≈ 0 for all → Brier ≈ 2/30.
        assert breakdown.range_brier == pytest.approx(2.0 / 30.0, abs=1e-3)


class TestSweepK:
    def test_sweep_returns_one_result_per_grid_point(self) -> None:
        days = (
            _day(target_date=date(2026, 1, 28), mean_f=60.0, observed_high_f=60),
            _day(target_date=date(2026, 1, 29), mean_f=58.0, observed_high_f=60),
        )
        sweep = sweep_k(
            training=days,
            base_sigma_f=2.0,
            k_grid=(0.0, 0.5, 1.0, 1.5),
        )
        assert isinstance(sweep, SweepResult)
        assert len(sweep.per_k_brier) == 4
        assert tuple(sorted(sweep.per_k_brier.keys())) == (0.0, 0.5, 1.0, 1.5)

    def test_sweep_picks_minimum_brier(self) -> None:
        days = (
            _day(target_date=date(2026, 1, 28), mean_f=60.0, observed_high_f=60),
            _day(target_date=date(2026, 1, 29), mean_f=58.0, observed_high_f=60),
        )
        sweep = sweep_k(
            training=days,
            base_sigma_f=2.0,
            k_grid=(0.0, 1.0, 3.0),
        )
        # For identical members, ensemble_spread = 0, so k has no
        # effect on σ. All three Brier scores must be equal, and the
        # tie-breaker rule (lowest k wins) picks 0.0.
        assert sweep.best_k == 0.0

    def test_sweep_distinguishes_k_when_members_diverge(self) -> None:
        # Construct a case where the ensemble mean misses the
        # observation and the ensemble spread is informative about
        # how much it missed: a small base_sigma_f leaves the model
        # overconfident in a wrong direction; widening σ via k helps.
        from datetime import timedelta
        base = date(2026, 1, 28)
        days = []
        # Each day: members straddle the observation symmetrically
        # but the mean is offset by 5°F. Spread ≈ 5°F. Without k,
        # σ=0.1 → model_p ≈ 0/1 with mean far from observed. With
        # k=1, σ ≈ 5 → model_p softens correctly.
        for i, obs in enumerate([60, 65, 70, 55, 50, 75]):
            mean_offset = 5.0
            days.append(
                DayData(
                    target_date=base + timedelta(days=i),
                    members={
                        "best_match_gfs": obs + mean_offset - 5.0,
                        "ecmwf_ifs025": obs + mean_offset + 5.0,
                        "icon_seamless": obs + mean_offset - 4.0,
                        "gem_seamless": obs + mean_offset + 4.0,
                    },
                    observed_high_f=obs,
                )
            )
        sweep = sweep_k(
            training=tuple(days),
            base_sigma_f=0.1,
            k_grid=(0.0, 1.0, 2.0, 3.0),
        )
        # k=0 gives extreme overconfidence on a biased mean → terrible
        # Brier; some k > 0 should win.
        assert sweep.best_k != 0.0


class TestFitBaseSigmaIntegration:
    def test_fit_then_sweep_produces_a_locked_pair(self) -> None:
        # Smoke test: chain Stage 1 → Stage 2 with a tiny dataset.
        days = (
            _day(target_date=date(2026, 1, 28), mean_f=60.0, observed_high_f=62),
            _day(target_date=date(2026, 1, 29), mean_f=58.0, observed_high_f=60),
            _day(target_date=date(2026, 1, 30), mean_f=70.0, observed_high_f=70),
        )
        base_sigma = fit_base_sigma(days)
        sweep = sweep_k(
            training=days,
            base_sigma_f=base_sigma,
            k_grid=(0.0, 1.0, 2.0),
        )
        assert sweep.best_k in {0.0, 1.0, 2.0}
        assert base_sigma > 0
