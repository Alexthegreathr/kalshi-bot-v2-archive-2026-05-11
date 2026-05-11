"""Tests for kalshi_bot.calibration.contracts.

The synthetic ±15°F contract universe is the load-bearing assumption
of the calibration tool. These tests pin down its construction so a
future change is forced to update the documented contract counts and
base-rate expectations.
"""

from __future__ import annotations

from datetime import date

import pytest

from kalshi_bot.calibration.contracts import (
    SyntheticContract,
    build_synthetic_universe,
    threshold_yes,
    range_yes,
)


class TestUniverseShape:
    def test_universe_contains_31_thresholds_and_30_ranges(self) -> None:
        universe = build_synthetic_universe(observed_high_f=60)
        thresholds = [c for c in universe if c.kind == "threshold"]
        ranges = [c for c in universe if c.kind == "range"]
        assert len(thresholds) == 31
        assert len(ranges) == 30

    def test_threshold_contracts_span_obs_minus_15_to_obs_plus_15_inclusive(
        self,
    ) -> None:
        universe = build_synthetic_universe(observed_high_f=60)
        threshold_values = sorted(
            c.threshold_f for c in universe if c.kind == "threshold"
        )
        assert threshold_values == list(range(45, 76))

    def test_range_contracts_have_one_degree_buckets_at_every_integer_endpoint(
        self,
    ) -> None:
        universe = build_synthetic_universe(observed_high_f=60)
        ranges = sorted(
            (c.lo_f, c.hi_f) for c in universe if c.kind == "range"
        )
        # 30 buckets [n, n+1] for n in 45..74 inclusive.
        expected = [(n, n + 1) for n in range(45, 75)]
        assert ranges == expected

    def test_each_contract_has_a_deterministic_synthetic_ticker(self) -> None:
        universe = build_synthetic_universe(observed_high_f=60)
        tickers = [c.synthetic_id for c in universe]
        # The ID encodes shape and strike so reports can disambiguate.
        assert "T-45" in tickers
        assert "T-75" in tickers
        assert "B-45-46" in tickers
        assert "B-74-75" in tickers
        # Every ID is unique.
        assert len(set(tickers)) == len(tickers)


class TestOutcomeRules:
    def test_threshold_yes_iff_observed_high_meets_threshold(self) -> None:
        # "≥ 70" is YES at 70, 71, …; NO at 69, 50, …
        assert threshold_yes(observed_high_f=70, threshold_f=70) is True
        assert threshold_yes(observed_high_f=71, threshold_f=70) is True
        assert threshold_yes(observed_high_f=69, threshold_f=70) is False
        assert threshold_yes(observed_high_f=50, threshold_f=70) is False

    def test_range_yes_iff_observed_high_in_inclusive_interval(self) -> None:
        assert range_yes(observed_high_f=66, lo_f=66, hi_f=67) is True
        assert range_yes(observed_high_f=67, lo_f=66, hi_f=67) is True
        assert range_yes(observed_high_f=65, lo_f=66, hi_f=67) is False
        assert range_yes(observed_high_f=68, lo_f=66, hi_f=67) is False


class TestEnvelopeYesCounts:
    """Pin down the per-day base rates so reports can quote them."""

    def test_threshold_contracts_have_16_yes_and_15_no_per_day(self) -> None:
        universe = build_synthetic_universe(observed_high_f=60)
        thresholds = [c for c in universe if c.kind == "threshold"]
        yes = sum(
            1 for c in thresholds
            if threshold_yes(
                observed_high_f=60,
                threshold_f=c.threshold_f,  # type: ignore[arg-type]
            )
        )
        no = len(thresholds) - yes
        assert (yes, no) == (16, 15)

    def test_range_contracts_have_two_yes_and_28_no_per_day(self) -> None:
        universe = build_synthetic_universe(observed_high_f=60)
        ranges = [c for c in universe if c.kind == "range"]
        yes = sum(
            1 for c in ranges
            if range_yes(
                observed_high_f=60,
                lo_f=c.lo_f,  # type: ignore[arg-type]
                hi_f=c.hi_f,  # type: ignore[arg-type]
            )
        )
        no = len(ranges) - yes
        assert (yes, no) == (2, 28)


class TestModelProbability:
    """Hooking the synthetic universe into the ensemble math."""

    def test_synthetic_contract_probability_matches_ensemble_module(
        self,
    ) -> None:
        from kalshi_bot.calibration.contracts import (
            synthetic_model_probability,
        )
        from kalshi_bot.ensemble import (
            range_probability, threshold_probability,
        )

        thr = SyntheticContract(
            kind="threshold",
            synthetic_id="T-70",
            threshold_f=70,
            lo_f=None,
            hi_f=None,
        )
        rng = SyntheticContract(
            kind="range",
            synthetic_id="B-66-67",
            threshold_f=None,
            lo_f=66,
            hi_f=67,
        )
        mu, sigma = 65.0, 3.0

        thr_p = synthetic_model_probability(thr, mu_f=mu, sigma_f=sigma)
        rng_p = synthetic_model_probability(rng, mu_f=mu, sigma_f=sigma)

        assert thr_p == pytest.approx(
            threshold_probability(
                mu_f=mu, sigma_f=sigma, threshold_f=70, direction="ge",
            )
        )
        assert rng_p == pytest.approx(
            range_probability(mu_f=mu, sigma_f=sigma, lo_f=66, hi_f=67)
        )
