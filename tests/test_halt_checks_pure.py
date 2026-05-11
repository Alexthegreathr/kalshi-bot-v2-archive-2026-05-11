"""Pure-function tests for the four halt checks.

Each check is tested in isolation against synthetic inputs. The class
adapter tests (test_halt_check_adapters.py) wire these to the executor
context. These pure tests pin the decision logic directly so a
regression here surfaces without any context plumbing in the way.

Each test references its DEPLOYMENT_COMMITMENT.md clause explicitly.
"""

from __future__ import annotations

from kalshi_bot.execution.halt_checks import (
    CHECK_NAME_CAPITAL_FLOOR,
    CHECK_NAME_CAPITAL_UNCHANGED,
    CHECK_NAME_EDGE_EVIDENCE_AGE,
    CHECK_NAME_THRESHOLD_UNMODIFIED,
    DEFAULT_CAPITAL_FLOOR_CENTS,
    DEFAULT_CAPITAL_UNCHANGED_TOLERANCE_CENTS,
    DEFAULT_MAX_TRIAL_DAYS,
    check_capital_floor,
    check_capital_unchanged,
    check_edge_evidence_age,
    check_threshold_unmodified,
)


# ============================================================================
# CRITERION 1 — Capital floor
# DEPLOYMENT_COMMITMENT.md: "If the account balance drops below $80 at any
# point, trading stops immediately."
# ============================================================================


def test_capital_floor_default_is_8000_cents() -> None:
    """The default floor is exactly $80 = 8000 cents per CRITERION 1."""
    assert DEFAULT_CAPITAL_FLOOR_CENTS == 8000


def test_capital_floor_passes_when_total_above_floor() -> None:
    r = check_capital_floor(cash_cents=10000, positions_value_cents=2000)
    assert r.check_name == CHECK_NAME_CAPITAL_FLOOR
    assert r.should_halt is False
    assert r.reason is None


def test_capital_floor_passes_when_exactly_at_floor() -> None:
    """At-floor is OK; only strictly below halts."""
    r = check_capital_floor(cash_cents=4000, positions_value_cents=4000)
    assert r.should_halt is False


def test_capital_floor_halts_below() -> None:
    r = check_capital_floor(cash_cents=3000, positions_value_cents=4000)
    assert r.should_halt is True
    assert r.reason is not None
    assert "70.00" in r.reason  # total
    assert "80.00" in r.reason  # floor


def test_capital_floor_halts_when_cash_alone_below_with_no_positions() -> None:
    r = check_capital_floor(cash_cents=7000, positions_value_cents=0)
    assert r.should_halt is True


def test_capital_floor_uses_combined_cash_and_positions() -> None:
    """A bot with little cash but lots of value-in-positions should
    NOT halt. CRITERION 1 is about total account value."""
    r = check_capital_floor(cash_cents=1000, positions_value_cents=10000)
    assert r.should_halt is False  # total = 11000 > 8000


def test_capital_floor_custom_floor_param() -> None:
    """Tests can override the floor for synthetic scenarios."""
    r = check_capital_floor(
        cash_cents=5000, positions_value_cents=0, floor_cents=4000,
    )
    assert r.should_halt is False
    r2 = check_capital_floor(
        cash_cents=3000, positions_value_cents=0, floor_cents=4000,
    )
    assert r2.should_halt is True


# ============================================================================
# CRITERION 2 — Edge evidence age
# DEPLOYMENT_COMMITMENT.md: "After 30 calendar days of live operation, run
# the market-baseline analysis on accumulated live data. If the Brier
# skill score is not statistically distinguishable from zero, trading
# stops..."
# ============================================================================


def test_edge_evidence_age_default_is_30_days() -> None:
    """Default trial length is 30 calendar days per CRITERION 2."""
    assert DEFAULT_MAX_TRIAL_DAYS == 30


def test_edge_evidence_age_passes_at_day_zero() -> None:
    r = check_edge_evidence_age(
        deployment_started_at_ms=1_700_000_000_000,
        now_ms=1_700_000_000_000,
    )
    assert r.check_name == CHECK_NAME_EDGE_EVIDENCE_AGE
    assert r.should_halt is False


def test_edge_evidence_age_passes_at_29_days_23_hours() -> None:
    """Just under the limit must NOT halt."""
    start = 1_700_000_000_000
    elapsed = (29 * 86400 + 23 * 3600) * 1000
    r = check_edge_evidence_age(
        deployment_started_at_ms=start, now_ms=start + elapsed,
    )
    assert r.should_halt is False


def test_edge_evidence_age_passes_at_exactly_30_days() -> None:
    """30 days exactly is the boundary — implementation halts on
    strictly greater than max_ms, so exact-30-days passes."""
    start = 1_700_000_000_000
    r = check_edge_evidence_age(
        deployment_started_at_ms=start,
        now_ms=start + 30 * 86400 * 1000,
    )
    assert r.should_halt is False


def test_edge_evidence_age_halts_just_past_30_days() -> None:
    start = 1_700_000_000_000
    r = check_edge_evidence_age(
        deployment_started_at_ms=start,
        now_ms=start + 30 * 86400 * 1000 + 1,
    )
    assert r.should_halt is True
    assert "30" in r.reason  # type: ignore[union-attr]
    assert "market-baseline analysis" in r.reason  # type: ignore[union-attr]


def test_edge_evidence_age_halts_loudly_on_negative_elapsed() -> None:
    """Clock skew or DB corruption — fail closed."""
    r = check_edge_evidence_age(
        deployment_started_at_ms=1_700_000_000_000,
        now_ms=1_600_000_000_000,
    )
    assert r.should_halt is True
    assert "clock skew or corruption" in r.reason  # type: ignore[union-attr]


def test_edge_evidence_age_custom_max_days() -> None:
    """Tests can override max_days for synthetic scenarios."""
    start = 1_700_000_000_000
    r = check_edge_evidence_age(
        deployment_started_at_ms=start,
        now_ms=start + 5 * 86400 * 1000,
        max_days=3,
    )
    assert r.should_halt is True


# ============================================================================
# CRITERION 3 — No threshold loosening
# DEPLOYMENT_COMMITMENT.md: "The live threshold of max(2× fee, 5pp) is fixed
# for the duration of the trial. Lowering it in response to losses or low
# trade volume is not permitted."
# ============================================================================


def test_threshold_unmodified_passes_when_both_match() -> None:
    r = check_threshold_unmodified(
        active_backtest_sha256="aaaa",
        locked_backtest_sha256="aaaa",
        active_calibration_sha256="bbbb",
        locked_calibration_sha256="bbbb",
    )
    assert r.check_name == CHECK_NAME_THRESHOLD_UNMODIFIED
    assert r.should_halt is False
    assert r.reason is None


def test_threshold_unmodified_halts_on_backtest_drift() -> None:
    r = check_threshold_unmodified(
        active_backtest_sha256="zzzz",
        locked_backtest_sha256="aaaaaaaaaaaaa",
        active_calibration_sha256="bbbb",
        locked_calibration_sha256="bbbb",
    )
    assert r.should_halt is True
    assert "config/backtest.yaml has changed" in r.reason  # type: ignore[union-attr]
    assert "CRITERION 3" in r.reason  # type: ignore[union-attr]


def test_threshold_unmodified_halts_on_calibration_drift() -> None:
    r = check_threshold_unmodified(
        active_backtest_sha256="aaaa",
        locked_backtest_sha256="aaaa",
        active_calibration_sha256="zzzz",
        locked_calibration_sha256="bbbbbbbbbbbbb",
    )
    assert r.should_halt is True
    assert "calibration_config.yaml has changed" in r.reason  # type: ignore[union-attr]
    assert "base_sigma_f, k" in r.reason  # type: ignore[union-attr]


def test_threshold_unmodified_halts_when_locked_hashes_empty() -> None:
    """Empty locked hashes mean deployment_state never captured them.
    Fail closed — this is a configuration error, not a halt condition,
    but failing closed is the right default."""
    r = check_threshold_unmodified(
        active_backtest_sha256="aaaa",
        locked_backtest_sha256="",
        active_calibration_sha256="bbbb",
        locked_calibration_sha256="bbbb",
    )
    assert r.should_halt is True
    assert "locked threshold hashes not populated" in r.reason  # type: ignore[union-attr]


def test_threshold_unmodified_halts_on_either_locked_empty() -> None:
    r = check_threshold_unmodified(
        active_backtest_sha256="aaaa",
        locked_backtest_sha256="aaaa",
        active_calibration_sha256="bbbb",
        locked_calibration_sha256="",
    )
    assert r.should_halt is True
    assert "locked threshold hashes not populated" in r.reason  # type: ignore[union-attr]


# ============================================================================
# CRITERION 4 — No additional capital
# DEPLOYMENT_COMMITMENT.md: "The $150 first tranche is the entire risk
# budget for the trial period. Adding more capital ... is not permitted."
# ============================================================================


def test_capital_unchanged_default_tolerance_is_10_cents() -> None:
    assert DEFAULT_CAPITAL_UNCHANGED_TOLERANCE_CENTS == 10


def test_capital_unchanged_passes_at_starting_with_no_activity() -> None:
    r = check_capital_unchanged(
        deployment_starting_balance_cents=15000,
        actual_balance_cents=15000,
        sum_realized_pnl_cents=0,
        sum_fees_paid_cents=0,
    )
    assert r.check_name == CHECK_NAME_CAPITAL_UNCHANGED
    assert r.should_halt is False


def test_capital_unchanged_passes_when_actual_below_expected() -> None:
    """Losses are expected, not halt-worthy. Holding unsettled buys
    pulls actual cash below expected — that's fine."""
    r = check_capital_unchanged(
        deployment_starting_balance_cents=15000,
        actual_balance_cents=10000,  # paid 5000 to open positions
        sum_realized_pnl_cents=0,
        sum_fees_paid_cents=20,
    )
    assert r.should_halt is False


def test_capital_unchanged_passes_within_tolerance() -> None:
    """Tolerance is 10 cents — actual=15010 with expected=15000 is OK."""
    r = check_capital_unchanged(
        deployment_starting_balance_cents=15000,
        actual_balance_cents=15010,
        sum_realized_pnl_cents=0,
        sum_fees_paid_cents=0,
    )
    assert r.should_halt is False


def test_capital_unchanged_halts_when_actual_exceeds_expected_plus_tolerance() -> None:
    """Deposit detection: actual = 15050, expected = 15000, delta = 50 > 10."""
    r = check_capital_unchanged(
        deployment_starting_balance_cents=15000,
        actual_balance_cents=15050,
        sum_realized_pnl_cents=0,
        sum_fees_paid_cents=0,
    )
    assert r.should_halt is True
    assert "additional deposits forbidden by CRITERION 4" in r.reason  # type: ignore[union-attr]
    assert "150.50" in r.reason  # type: ignore[union-attr]
    assert "150.00" in r.reason  # type: ignore[union-attr]


def test_capital_unchanged_with_realized_pnl_settlement_passes() -> None:
    """After a winning settlement: starting=15000, fees=20, realized_pnl=+250.
    Expected = 15230. Actual cash should be at most 15230 (less if positions
    still open)."""
    r = check_capital_unchanged(
        deployment_starting_balance_cents=15000,
        actual_balance_cents=15230,
        sum_realized_pnl_cents=250,
        sum_fees_paid_cents=20,
    )
    assert r.should_halt is False


def test_capital_unchanged_halts_after_settlement_plus_deposit() -> None:
    """If actual exceeds expected even after accounting for realized_pnl,
    a deposit happened."""
    r = check_capital_unchanged(
        deployment_starting_balance_cents=15000,
        actual_balance_cents=20000,  # +5000 unexplained
        sum_realized_pnl_cents=250,
        sum_fees_paid_cents=20,
    )
    assert r.should_halt is True


def test_capital_unchanged_fails_closed_when_realized_pnl_unknown() -> None:
    """sum_realized_pnl_cents=None means settlement tracking is not
    yet wired. Fail closed — the check can't be evaluated correctly,
    so safer to halt than to silently miss a deposit detection."""
    r = check_capital_unchanged(
        deployment_starting_balance_cents=15000,
        actual_balance_cents=15000,
        sum_realized_pnl_cents=None,
        sum_fees_paid_cents=0,
    )
    assert r.should_halt is True
    assert "settlement P&L tracking is required" in r.reason  # type: ignore[union-attr]


def test_capital_unchanged_custom_tolerance() -> None:
    """Tests can override tolerance for synthetic scenarios."""
    # 100c over with 50c tolerance → halt
    r = check_capital_unchanged(
        deployment_starting_balance_cents=15000,
        actual_balance_cents=15100,
        sum_realized_pnl_cents=0,
        sum_fees_paid_cents=0,
        tolerance_cents=50,
    )
    assert r.should_halt is True
    # Same values with 200c tolerance → pass
    r2 = check_capital_unchanged(
        deployment_starting_balance_cents=15000,
        actual_balance_cents=15100,
        sum_realized_pnl_cents=0,
        sum_fees_paid_cents=0,
        tolerance_cents=200,
    )
    assert r2.should_halt is False
