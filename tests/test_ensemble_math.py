"""Probability-math regression tests for ``kalshi_bot.ensemble``.

Verifies the Gaussian CDF (math.erf-backed) and the boundary-shift
formulas the Phase 3d brief specifies. The brief asks for a 1e-9
tolerance against scipy.stats.norm.cdf; we carry ``scipy`` as an
optional cross-check (skipped if unavailable) and otherwise rely on
known closed-form values that don't need scipy.
"""

from __future__ import annotations

import math

import pytest

from kalshi_bot.ensemble import (
    GFS_CANONICAL,
    INDEPENDENT_MEMBERS,
    canonicalize_members,
    contract_probability,
    ensemble_mean,
    ensemble_sigma,
    is_after_hard_cutoff,
    lead_time_in_window,
    normal_cdf,
    parse_ticker,
    range_probability,
    threshold_probability,
)


# ===== Gaussian CDF =====


class TestNormalCDF:
    """The math.erf-backed Φ(x) must match a higher-precision reference
    to within 1e-9 across the regions we actually evaluate (μ ± 5σ)."""

    def test_phi_zero_is_exactly_one_half(self) -> None:
        assert normal_cdf(0.0) == 0.5

    def test_phi_one_matches_known_value(self) -> None:
        # Φ(1) = 0.8413447460685429... (from any reference table).
        assert math.isclose(
            normal_cdf(1.0), 0.8413447460685429, abs_tol=1e-12
        )

    def test_phi_negative_one_matches_known_value(self) -> None:
        # Φ(-1) = 0.1586552539314571 = 1 - Φ(1).
        assert math.isclose(
            normal_cdf(-1.0), 0.15865525393145707, abs_tol=1e-12
        )

    def test_phi_two_matches_known_value(self) -> None:
        # Φ(2) = 0.9772498680518208.
        assert math.isclose(
            normal_cdf(2.0), 0.9772498680518208, abs_tol=1e-12
        )

    def test_phi_symmetric_around_zero(self) -> None:
        for x in (0.5, 1.5, 2.5, 3.5):
            assert math.isclose(
                normal_cdf(x) + normal_cdf(-x), 1.0, abs_tol=1e-15
            )

    def test_phi_extreme_tails_saturate_cleanly(self) -> None:
        # Double-precision underflow: Φ(-10) is far below 1e-22 and
        # collapses to exactly 0.0 via math.erf. That is the correct
        # behaviour and downstream callers handle 0/1 fine; we just
        # want to verify no NaN / no overflow.
        v_lo = normal_cdf(-10.0)
        v_hi = normal_cdf(10.0)
        assert 0.0 <= v_lo < 1e-15
        assert 1.0 - 1e-15 < v_hi <= 1.0
        # Φ(±50) saturates without error.
        assert normal_cdf(50.0) == 1.0
        assert normal_cdf(-50.0) == 0.0

    def test_against_scipy_if_available(self) -> None:
        """1e-9 agreement with scipy across a representative grid.
        Skips if scipy isn't installed (it isn't a Phase 3d runtime
        dep)."""
        try:
            from scipy.stats import norm  # type: ignore[import-not-found]
        except ImportError:
            pytest.skip("scipy not installed; using closed-form only")
        for x in (-3.0, -1.5, -0.5, 0.0, 0.25, 1.0, 2.0, 3.7):
            assert math.isclose(
                normal_cdf(x), float(norm.cdf(x)), abs_tol=1e-9
            )


# ===== threshold contract probability =====


class TestThresholdProbability:
    """``P(high >= T)`` and ``P(high <= T)`` with the boundary shift."""

    def test_ge_at_mu_is_close_to_one_half(self) -> None:
        # T - 0.5 = μ → 1 - Φ(0) = 0.5. Boundary-shifted threshold
        # equal to the mean lands at exactly 50%.
        assert math.isclose(
            threshold_probability(
                mu_f=70.5, sigma_f=3.0, threshold_f=71, direction="ge",
            ),
            0.5,
            abs_tol=1e-12,
        )

    def test_le_at_mu_is_close_to_one_half(self) -> None:
        # T + 0.5 = μ → Φ(0) = 0.5.
        assert math.isclose(
            threshold_probability(
                mu_f=70.5, sigma_f=3.0, threshold_f=70, direction="le",
            ),
            0.5,
            abs_tol=1e-12,
        )

    def test_ge_far_below_mu_approaches_one(self) -> None:
        p = threshold_probability(
            mu_f=70.0, sigma_f=2.0, threshold_f=50, direction="ge",
        )
        assert p > 0.999_999

    def test_ge_far_above_mu_approaches_zero(self) -> None:
        p = threshold_probability(
            mu_f=70.0, sigma_f=2.0, threshold_f=100, direction="ge",
        )
        assert p < 1e-6

    def test_zero_sigma_rejected(self) -> None:
        with pytest.raises(ValueError):
            threshold_probability(
                mu_f=70.0, sigma_f=0.0, threshold_f=70, direction="ge",
            )

    def test_unknown_direction_rejected(self) -> None:
        with pytest.raises(ValueError):
            threshold_probability(
                mu_f=70.0,
                sigma_f=2.0,
                threshold_f=70,
                direction="up",  # type: ignore[arg-type]
            )


# ===== range contract probability =====


class TestRangeProbability:
    """The brief's degenerate "57 to 57" case must produce
    P(observed_high == 57) — the integer-rounding probability the
    boundary shift was designed to capture."""

    def test_degenerate_57_to_57_gives_integer_pmf(self) -> None:
        # μ = 57, σ small → reported high almost surely 57.
        # μ = 57, σ = 1 → P(56.5 < X < 57.5) = Φ(0.5) - Φ(-0.5)
        #              ≈ 0.6915 - 0.3085 = 0.3829.
        p = range_probability(mu_f=57.0, sigma_f=1.0, lo_f=57, hi_f=57)
        expected = normal_cdf(0.5) - normal_cdf(-0.5)
        assert math.isclose(p, expected, abs_tol=1e-12)
        # Sanity: sharper σ → tighter peak → larger P(==57).
        p_sharp = range_probability(
            mu_f=57.0, sigma_f=0.25, lo_f=57, hi_f=57
        )
        assert p_sharp > p

    def test_two_wide_range_is_three_integers_when_endpoints_inclusive(
        self,
    ) -> None:
        # B66.5 → [66, 67] inclusive. Watchlist comment says "66° or
        # 67°", i.e. two integer outcomes. The boundary shift gives
        # us [65.5, 67.5] = a 2-σ wide window in real space.
        # μ = 66.5 (midpoint), σ = 1 → Φ(1) - Φ(-1) ≈ 0.6827.
        p = range_probability(
            mu_f=66.5, sigma_f=1.0, lo_f=66, hi_f=67
        )
        expected = normal_cdf(1.0) - normal_cdf(-1.0)
        assert math.isclose(p, expected, abs_tol=1e-12)

    def test_range_probabilities_sum_to_one_across_partition(self) -> None:
        # P(<=49) + P([50,80]) + P(>=81) should sum to 1 for any
        # μ, σ.
        mu_f, sigma_f = 65.0, 5.0
        below = threshold_probability(
            mu_f=mu_f, sigma_f=sigma_f, threshold_f=49, direction="le",
        )
        middle = range_probability(
            mu_f=mu_f, sigma_f=sigma_f, lo_f=50, hi_f=80,
        )
        above = threshold_probability(
            mu_f=mu_f, sigma_f=sigma_f, threshold_f=81, direction="ge",
        )
        assert math.isclose(below + middle + above, 1.0, abs_tol=1e-12)

    def test_inverted_range_rejected(self) -> None:
        with pytest.raises(ValueError):
            range_probability(mu_f=70.0, sigma_f=2.0, lo_f=70, hi_f=60)


# ===== ensemble σ and μ =====


class TestEnsembleSigma:
    def test_zero_spread_gives_base_sigma(self) -> None:
        # Three identical members → spread = 0 → σ = base.
        s = ensemble_sigma(
            base_sigma_f=2.5,
            k=1.0,
            member_values_f=[70.0, 70.0, 70.0, 70.0],
        )
        assert math.isclose(s, 2.5, abs_tol=1e-12)

    def test_known_sample_stdev_is_added_with_k(self) -> None:
        # 4 members with sample stdev exactly 1.0:
        # values [69, 70, 71, 70]. Mean = 70, deviations
        # [-1, 0, 1, 0], variance = 2/3, sample stdev = sqrt(2/3) ≈
        # 0.8165. We use this exact value for the assertion.
        members = [69.0, 70.0, 71.0, 70.0]
        spread = math.sqrt(2.0 / 3.0)
        s = ensemble_sigma(
            base_sigma_f=2.0, k=1.5, member_values_f=members,
        )
        assert math.isclose(s, 2.0 + 1.5 * spread, abs_tol=1e-12)

    def test_one_member_rejected(self) -> None:
        with pytest.raises(ValueError):
            ensemble_sigma(
                base_sigma_f=2.0, k=1.0, member_values_f=[70.0],
            )

    def test_negative_base_sigma_rejected(self) -> None:
        with pytest.raises(ValueError):
            ensemble_sigma(
                base_sigma_f=-1.0,
                k=1.0,
                member_values_f=[70.0, 71.0],
            )

    def test_negative_k_rejected(self) -> None:
        with pytest.raises(ValueError):
            ensemble_sigma(
                base_sigma_f=2.0,
                k=-0.5,
                member_values_f=[70.0, 71.0],
            )


class TestEnsembleMean:
    def test_simple_mean(self) -> None:
        assert ensemble_mean([70.0, 72.0, 71.0, 73.0]) == 71.5

    def test_empty_rejected(self) -> None:
        with pytest.raises(ValueError):
            ensemble_mean([])


# ===== member canonicalization =====


class TestCanonicalizeMembers:
    def test_best_match_wins_when_both_present(self) -> None:
        canon = canonicalize_members(
            {
                "best_match": 70.0,
                "gfs_seamless": 70.0,
                "ecmwf_ifs025": 71.0,
                "icon_seamless": 69.5,
                "gem_seamless": 70.5,
            },
        )
        assert canon[GFS_CANONICAL] == 70.0
        # All four canonical slots filled.
        assert set(canon.keys()) == {GFS_CANONICAL, *INDEPENDENT_MEMBERS}

    def test_gfs_fallback_used_when_best_match_absent(self) -> None:
        canon = canonicalize_members(
            {
                "gfs_seamless": 68.5,
                "ecmwf_ifs025": 71.0,
                "icon_seamless": 69.5,
                "gem_seamless": 70.5,
            },
        )
        assert canon[GFS_CANONICAL] == 68.5

    def test_gfs_slot_omitted_when_neither_present(self) -> None:
        canon = canonicalize_members(
            {
                "ecmwf_ifs025": 71.0,
                "icon_seamless": 69.5,
                "gem_seamless": 70.5,
            },
        )
        assert GFS_CANONICAL not in canon
        # 3 members still — caller is the one who decides whether 3
        # is enough.
        assert len(canon) == 3

    def test_unknown_models_silently_dropped(self) -> None:
        # An unrecognised model name should NOT propagate to the
        # canonical mapping (this is the equivalence-class boundary;
        # callers rely on it to enumerate ``CANONICAL_MEMBERS``).
        canon = canonicalize_members(
            {
                "best_match": 70.0,
                "ecmwf_ifs025": 71.0,
                "some_new_model": 72.0,
                "icon_seamless": 69.5,
                "gem_seamless": 70.5,
            },
        )
        assert "some_new_model" not in canon
        assert set(canon.keys()) == {GFS_CANONICAL, *INDEPENDENT_MEMBERS}

    def test_best_match_wins_even_when_values_differ(self) -> None:
        # The byte-equivalence is a TECHDEBT trigger but we must
        # still canonicalize on the documented rule rather than
        # silently averaging — that would mask divergence.
        canon = canonicalize_members(
            {"best_match": 70.0, "gfs_seamless": 71.0},
        )
        assert canon[GFS_CANONICAL] == 70.0


# ===== contract_probability dispatch =====


class TestContractProbabilityDispatch:
    def test_threshold_dispatch_matches_threshold_probability(self) -> None:
        spec = parse_ticker("KXHIGHNY-26APR27-T69")
        # T69 → threshold = 70, direction = ge.
        p = contract_probability(spec, mu_f=72.0, sigma_f=2.0)
        assert math.isclose(
            p,
            threshold_probability(
                mu_f=72.0, sigma_f=2.0, threshold_f=70, direction="ge",
            ),
            abs_tol=1e-15,
        )

    def test_range_dispatch_matches_range_probability(self) -> None:
        spec = parse_ticker("KXHIGHNY-26APR27-B66.5")
        p = contract_probability(spec, mu_f=66.5, sigma_f=1.0)
        assert math.isclose(
            p,
            range_probability(
                mu_f=66.5, sigma_f=1.0, lo_f=66, hi_f=67,
            ),
            abs_tol=1e-15,
        )


# ===== lead-time helper =====


class TestLeadTimeInWindow:
    @pytest.mark.parametrize("lt", [6, 12, 18, 24])
    def test_in_window_inclusive_endpoints(self, lt: int) -> None:
        assert lead_time_in_window(lt)

    @pytest.mark.parametrize("lt", [-1, 0, 5, 25, 48])
    def test_out_of_window(self, lt: int) -> None:
        assert not lead_time_in_window(lt)

    def test_none_is_out_of_window(self) -> None:
        assert not lead_time_in_window(None)


# ===== hard cutoff helper =====


class TestIsAfterHardCutoff:
    """14:00 ET cutoff on the contract's settlement date.

    The cutoff handles DST: 14:00 ET on a March DST-spring-forward
    date is UTC-4, on a November DST-fall-back date is UTC-5.
    """

    def test_just_before_cutoff_is_false(self) -> None:
        # 13:59:59 ET on 2026-04-27 → UTC 17:59:59 (DST in effect).
        # 2026-04-27 17:59:59 UTC = 1777737599000 ms epoch.
        # We compute it locally to avoid hardcoding mistakes.
        from datetime import datetime
        from zoneinfo import ZoneInfo

        ny = ZoneInfo("America/New_York")
        before = datetime(
            2026, 4, 27, 13, 59, 59, tzinfo=ny,
        )
        from datetime import date

        assert not is_after_hard_cutoff(
            now_ms=int(before.timestamp() * 1000),
            settlement_date=date(2026, 4, 27),
        )

    def test_at_cutoff_is_true(self) -> None:
        from datetime import date, datetime
        from zoneinfo import ZoneInfo

        ny = ZoneInfo("America/New_York")
        at = datetime(2026, 4, 27, 14, 0, 0, tzinfo=ny)
        assert is_after_hard_cutoff(
            now_ms=int(at.timestamp() * 1000),
            settlement_date=date(2026, 4, 27),
        )

    def test_after_cutoff_is_true(self) -> None:
        from datetime import date, datetime
        from zoneinfo import ZoneInfo

        ny = ZoneInfo("America/New_York")
        after = datetime(2026, 4, 27, 18, 0, 0, tzinfo=ny)
        assert is_after_hard_cutoff(
            now_ms=int(after.timestamp() * 1000),
            settlement_date=date(2026, 4, 27),
        )

    def test_morning_of_settlement_day_is_false(self) -> None:
        from datetime import date, datetime
        from zoneinfo import ZoneInfo

        ny = ZoneInfo("America/New_York")
        morning = datetime(2026, 4, 27, 9, 0, 0, tzinfo=ny)
        assert not is_after_hard_cutoff(
            now_ms=int(morning.timestamp() * 1000),
            settlement_date=date(2026, 4, 27),
        )

    def test_after_settlement_day_still_returns_true(self) -> None:
        # Day after the settlement date — strategy should still abstain.
        from datetime import date, datetime
        from zoneinfo import ZoneInfo

        ny = ZoneInfo("America/New_York")
        next_day = datetime(2026, 4, 28, 10, 0, 0, tzinfo=ny)
        assert is_after_hard_cutoff(
            now_ms=int(next_day.timestamp() * 1000),
            settlement_date=date(2026, 4, 27),
        )

    def test_dst_fall_back_date(self) -> None:
        # November 1 2026 is the DST fall-back day in NY. 14:00 ET is
        # UTC-5 that afternoon. The helper must compute the cutoff in
        # NY-local wall-clock, not UTC.
        from datetime import date, datetime
        from zoneinfo import ZoneInfo

        ny = ZoneInfo("America/New_York")
        before = datetime(2026, 11, 1, 13, 59, 0, tzinfo=ny)
        at = datetime(2026, 11, 1, 14, 0, 0, tzinfo=ny)
        sd = date(2026, 11, 1)
        assert not is_after_hard_cutoff(
            now_ms=int(before.timestamp() * 1000), settlement_date=sd,
        )
        assert is_after_hard_cutoff(
            now_ms=int(at.timestamp() * 1000), settlement_date=sd,
        )
