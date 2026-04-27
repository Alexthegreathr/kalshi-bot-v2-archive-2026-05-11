"""Tests for kalshi_bot.metrics.

Each metric is exercised on hand-crafted BacktestResult fixtures with
known expected outputs. Per the brief, NullStrategy → all-zeros and
MidPriceStrategy → nonzero fee drag and roughly flat calibration get
tested in step 13 (e2e). Here we cover the math directly with
constructed fixtures.
"""

from __future__ import annotations

from kalshi_bot.backtest.config import BacktestConfig, ThresholdSet
from kalshi_bot.backtest.fills import FillResult
from kalshi_bot.backtest.result import (
    BacktestResult,
    FillRecord,
    SettlementRecord,
)
from kalshi_bot.backtest.thresholds import ClassificationResult
from kalshi_bot.metrics import (
    compute_brier,
    compute_calibration,
    compute_fee_drag,
    compute_hit_rate_by_edge,
    compute_max_drawdown,
    compute_pnl,
    _wilson_ci,
)
from kalshi_bot.strategy import (
    PortfolioState,
    Position,
    TradeIntent,
)


# ===== Wilson CI primitive =====


def test_wilson_ci_zero_n_returns_none() -> None:
    assert _wilson_ci(0, 0) == (None, None)


def test_wilson_ci_perfect_success_at_low_n_has_wide_interval() -> None:
    """3/3 successes — point estimate 1.0 but CI is wide."""
    lo, hi = _wilson_ci(3, 3)
    assert lo is not None and hi is not None
    assert lo < 0.5  # honestly wide bound
    assert hi == 1.0  # capped at 1


def test_wilson_ci_at_50_percent_is_symmetric_around_half() -> None:
    """50/100 successes — CI roughly [0.40, 0.60]."""
    lo, hi = _wilson_ci(50, 100)
    assert lo is not None and hi is not None
    # symmetric within rounding
    assert abs((lo + hi) / 2 - 0.5) < 0.005


# ===== fixtures =====


def _config(bankroll_cents: int = 10000) -> BacktestConfig:
    return BacktestConfig(
        cadence_seconds=60,
        fill_model="pessimistic",
        bankroll_cents=bankroll_cents,
        max_position_pct_bankroll=0.50,
        max_total_exposure_pct=1.0,
        live_threshold=ThresholdSet(2.0, 5.0, 5, 95),
        shadow_threshold=ThresholdSet(1.2, 2.0, 3, 97),
    )


def _intent(
    ticker: str,
    *,
    side: str = "yes",
    direction: str = "buy",
    price: int = 50,
    size: int = 10,
    prob: float = 0.55,
) -> TradeIntent:
    return TradeIntent(
        ticker=ticker,
        side=side,  # type: ignore[arg-type]
        direction=direction,  # type: ignore[arg-type]
        size_contracts=size,
        limit_price_cents=price,
        model_probability=prob,
        reason="test",
    )


def _classification(
    *,
    category: str = "live",
    edge_pp: float = 5.0,
) -> ClassificationResult:
    return ClassificationResult(
        category=category,  # type: ignore[arg-type]
        edge_pp=edge_pp,
        edge_multiple_of_fees=5.0,
        fee_cents=10,
        live_passed=category == "live",
        shadow_passed=category in ("live", "shadow_only"),
        rejection_reasons=(),
    )


def _fill(
    intent: TradeIntent,
    *,
    cls: ClassificationResult | None = None,
    fee_cents: int = 10,
    at_ms: int = 1_000_000,
    event_id: int = 1,
) -> FillRecord:
    if cls is None:
        cls = _classification()
    fr = FillResult(
        intent=intent,
        filled_contracts=intent.size_contracts,
        fill_price_cents=intent.limit_price_cents,
        fill_at_ms=at_ms,
        fill_event_id=event_id,
        is_maker=True,
    )
    return FillRecord(
        tick_now_ms=at_ms,
        intent=intent,
        classification=cls,
        fill=fr,
        fee_cents=fee_cents,
        is_live=cls.category == "live",
    )


def _settlement(
    ticker: str,
    *,
    result: str = "yes",
    contracts: int = 10,
    cost_basis_cents: int = 500,
    side: str = "yes",
    at_ms: int = 1_000_500,
) -> SettlementRecord:
    val = (
        100 if (side == "yes" and result == "yes")
        or (side == "no" and result == "no")
        else 0
    )
    realized = (
        cost_basis_cents if result == "void"
        else contracts * val - cost_basis_cents
    )
    return SettlementRecord(
        settled_at_ms=at_ms,
        ticker=ticker,
        side=side,  # type: ignore[arg-type]
        contracts=contracts,
        cost_basis_cents=cost_basis_cents,
        settlement_result=result,
        settlement_value_cents=val,
        realized_pnl_cents=realized - cost_basis_cents if result == "void"
                            else realized,
        is_live=True,
    )


def _result(
    *,
    fills: list[FillRecord] | None = None,
    settlements: list[SettlementRecord] | None = None,
    final_portfolio: PortfolioState | None = None,
) -> BacktestResult:
    return BacktestResult(
        strategy_name="test",
        start_ms=1_000_000,
        end_ms=1_010_000,
        config=_config(),
        watchlist=("KXHIGHNY-26APR27-T1",),
        intents=(),
        fills=tuple(fills or []),
        settlements=tuple(settlements or []),
        final_portfolio=final_portfolio or PortfolioState(
            cash_cents=10000, realized_pnl_cents=0, bankroll_cents=10000,
        ),
    )


# ===== compute_pnl =====


def test_pnl_empty_result_is_all_zero() -> None:
    pnl = compute_pnl(_result())
    assert pnl.gross_pnl_cents == 0
    assert pnl.fees_paid_cents == 0
    assert pnl.net_pnl_cents == 0
    assert pnl.open_position_count == 0


def test_pnl_single_winning_settlement() -> None:
    """Buy 10 @ 40 (cost 400, fee 10), settles YES → payout 1000.
    Gross = 1000 - 400 = 600. Fees = 10. Net = 590."""
    intent = _intent("T1", price=40)  # 10 contracts @ 40 = 400, fee 10
    fill = _fill(intent, fee_cents=10, at_ms=1_000_100)
    sett = _settlement("T1", result="yes", contracts=10, cost_basis_cents=400)
    pnl = compute_pnl(_result(fills=[fill], settlements=[sett]))
    assert pnl.gross_pnl_cents == 600
    assert pnl.fees_paid_cents == 10
    assert pnl.net_pnl_cents == 590


def test_pnl_open_position_excluded() -> None:
    """Position not closed → not in P&L; reported separately."""
    intent = _intent("T1", price=40)
    fill = _fill(intent, fee_cents=10)
    open_pos = Position(
        ticker="T1", side="yes", contracts=10, cost_basis_cents=400,
    )
    portfolio = PortfolioState(
        cash_cents=9590, realized_pnl_cents=0, bankroll_cents=10000,
        positions={("T1", "yes"): open_pos},
    )
    pnl = compute_pnl(_result(
        fills=[fill], settlements=[], final_portfolio=portfolio,
    ))
    assert pnl.gross_pnl_cents == 0
    assert pnl.net_pnl_cents == -10  # only fees realized
    assert pnl.open_position_count == 1
    assert pnl.open_position_cost_basis_cents == 400


# ===== compute_fee_drag =====


def test_fee_drag_empty() -> None:
    drag = compute_fee_drag(_result())
    assert drag.total_fees_cents == 0
    assert drag.total_capital_deployed_cents == 0
    assert drag.drag_pct == 0.0


def test_fee_drag_single_fill() -> None:
    """Buy 10 @ 50 (deployed 500), fee 10 → drag = 0.02 (2%)."""
    intent = _intent("T1", price=50)
    fill = _fill(intent, fee_cents=10)
    drag = compute_fee_drag(_result(fills=[fill]))
    assert drag.total_fees_cents == 10
    assert drag.total_capital_deployed_cents == 500
    assert abs(drag.drag_pct - 0.02) < 1e-9


# ===== compute_calibration =====


def test_calibration_empty_returns_all_empty_bins() -> None:
    cal = compute_calibration(_result(), n_bins=10)
    assert len(cal.live) == 10
    assert all(b.n_trades == 0 for b in cal.live)
    assert all(b.avg_predicted is None for b in cal.live)


def test_calibration_perfect_prediction_at_50_percent() -> None:
    """4 fills at model_prob=0.55, 2 settled YES, 2 settled NO. The
    bin [0.5, 0.6) has avg_predicted ≈ 0.55, avg_observed = 0.5."""
    fills = [
        _fill(_intent("T1", side="yes", prob=0.55), at_ms=1_000_100),
        _fill(_intent("T2", side="yes", prob=0.55), at_ms=1_000_200),
        _fill(_intent("T3", side="yes", prob=0.55), at_ms=1_000_300),
        _fill(_intent("T4", side="yes", prob=0.55), at_ms=1_000_400),
    ]
    setts = [
        _settlement("T1", result="yes", cost_basis_cents=500),
        _settlement("T2", result="yes", cost_basis_cents=500),
        _settlement("T3", result="no", cost_basis_cents=500),
        _settlement("T4", result="no", cost_basis_cents=500),
    ]
    cal = compute_calibration(_result(fills=fills, settlements=setts))
    bin_5 = cal.live[5]  # [0.5, 0.6)
    assert bin_5.n_trades == 4
    assert bin_5.avg_predicted == 0.55
    assert bin_5.avg_observed == 0.5
    assert bin_5.wilson_95_ci_lower is not None
    assert bin_5.wilson_95_ci_upper is not None


def test_calibration_voids_excluded() -> None:
    fills = [_fill(_intent("T1"))]
    setts = [_settlement("T1", result="void", cost_basis_cents=500)]
    cal = compute_calibration(_result(fills=fills, settlements=setts))
    # No bin should have any data — void excluded.
    assert all(b.n_trades == 0 for b in cal.live)


# ===== compute_brier =====


def test_brier_empty_returns_none() -> None:
    br = compute_brier(_result())
    assert br.live_brier_score is None
    assert br.live_n == 0


def test_brier_perfect_model_zero() -> None:
    """Model predicts 1.0 YES and YES happens → Brier 0."""
    fill = _fill(_intent("T1", side="yes", prob=1.0))
    sett = _settlement("T1", result="yes", cost_basis_cents=500)
    br = compute_brier(_result(fills=[fill], settlements=[sett]))
    assert br.live_brier_score == 0.0


def test_brier_worst_model_one() -> None:
    """Model says prob=1.0 YES, NO happens → squared error = 1.0."""
    fill = _fill(_intent("T1", side="yes", prob=1.0))
    sett = _settlement("T1", result="no", cost_basis_cents=500)
    br = compute_brier(_result(fills=[fill], settlements=[sett]))
    assert br.live_brier_score == 1.0


def test_brier_skill_score_positive_when_model_beats_naive() -> None:
    """Mix where model probabilities discriminate but naive uses base rate."""
    fills = [
        _fill(_intent("T1", side="yes", prob=0.9), at_ms=1_000_100),
        _fill(_intent("T2", side="yes", prob=0.9), at_ms=1_000_200),
        _fill(_intent("T3", side="yes", prob=0.1), at_ms=1_000_300),
        _fill(_intent("T4", side="yes", prob=0.1), at_ms=1_000_400),
    ]
    # Outcomes match predictions: YES, YES, NO, NO.
    setts = [
        _settlement("T1", result="yes", cost_basis_cents=500),
        _settlement("T2", result="yes", cost_basis_cents=500),
        _settlement("T3", result="no", cost_basis_cents=500),
        _settlement("T4", result="no", cost_basis_cents=500),
    ]
    br = compute_brier(_result(fills=fills, settlements=setts))
    # Model nearly-perfect → small Brier, naive (base rate=0.5) ≈ 0.25.
    assert br.live_brier_score is not None
    assert br.live_naive_baseline is not None
    assert br.live_brier_score < 0.05
    assert br.live_naive_baseline > 0.2
    assert br.live_brier_skill_score is not None
    assert br.live_brier_skill_score > 0


# ===== compute_hit_rate_by_edge =====


def test_hit_rate_empty_returns_empty_buckets() -> None:
    hr = compute_hit_rate_by_edge(_result())
    assert all(b.n_trades == 0 for b in hr.live)
    assert all(b.win_rate is None for b in hr.live)


def test_hit_rate_buckets_by_edge_pp() -> None:
    """3 trades with different edges → land in different buckets."""
    fills = [
        _fill(
            _intent("T1", side="yes", prob=0.55, price=50),
            cls=_classification(edge_pp=5.0),
            at_ms=1_000_100,
        ),  # bucket [5, 10)
        _fill(
            _intent("T2", side="yes", prob=0.60, price=50),
            cls=_classification(edge_pp=10.0),
            at_ms=1_000_200,
        ),  # bucket [10, 100]
        _fill(
            _intent("T3", side="yes", prob=0.515, price=50),
            cls=_classification(edge_pp=1.5),
            at_ms=1_000_300,
        ),  # bucket [1, 2)
    ]
    setts = [
        _settlement("T1", result="yes", cost_basis_cents=500),
        _settlement("T2", result="yes", cost_basis_cents=500),
        _settlement("T3", result="no", cost_basis_cents=500),
    ]
    hr = compute_hit_rate_by_edge(_result(fills=fills, settlements=setts))
    # Find buckets by their bounds
    buckets = {(b.edge_pp_lo, b.edge_pp_hi): b for b in hr.live}
    assert buckets[(5.0, 10.0)].n_trades == 1
    assert buckets[(5.0, 10.0)].win_rate == 1.0
    assert buckets[(10.0, 100.0)].n_trades == 1
    assert buckets[(1.0, 2.0)].n_trades == 1
    assert buckets[(1.0, 2.0)].win_rate == 0.0
    # Empty buckets present with n=0
    assert buckets[(0.5, 1.0)].n_trades == 0
    assert buckets[(0.5, 1.0)].win_rate is None


def test_hit_rate_avg_pnl_includes_fees() -> None:
    """Per-bucket avg_realized_pnl_cents is net of fees."""
    fill = _fill(
        _intent("T1", side="yes", prob=0.60, price=40, size=10),
        cls=_classification(edge_pp=20.0),  # bucket [10, 100]
        fee_cents=10,
    )
    sett = _settlement("T1", result="yes", contracts=10, cost_basis_cents=400)
    hr = compute_hit_rate_by_edge(_result(fills=[fill], settlements=[sett]))
    buckets = {(b.edge_pp_lo, b.edge_pp_hi): b for b in hr.live}
    # 10 contracts settle YES → payout 1000, cost 400, fee 10 → net 590.
    assert buckets[(10.0, 100.0)].avg_realized_pnl_cents == 590


# ===== compute_max_drawdown =====


def test_drawdown_empty_returns_zero_no_pct() -> None:
    dd = compute_max_drawdown(_result())
    assert dd.curve == []
    assert dd.max_drawdown_cents == 0
    assert dd.max_drawdown_pct_of_peak is None
    assert dd.peak_cents == 0


def test_drawdown_single_winning_trade() -> None:
    """Buy 10 @ 40 (fee 10), settle YES at 100. Curve: [-10, +590]."""
    intent = _intent("T1", price=40)
    fill = _fill(intent, fee_cents=10, at_ms=1_000_100)
    sett = _settlement("T1", result="yes", contracts=10, cost_basis_cents=400,
                        at_ms=1_000_500)
    dd = compute_max_drawdown(_result(fills=[fill], settlements=[sett]))
    assert len(dd.curve) == 2
    assert dd.curve[0].net_realized_pnl_cents == -10  # fee paid at fill
    assert dd.curve[1].net_realized_pnl_cents == 590  # settlement: 1000 - 400 - 10
    # Drawdown: peak was 590 (at end), no later drop. But running peak
    # before that point was -10, so the dip from 0 (before any event)
    # to -10 doesn't count (curve only starts at first event).
    # No trough below the running peak — drawdown = 0.
    assert dd.max_drawdown_cents == 0


def test_drawdown_loss_then_recovery_records_dip() -> None:
    """Two trades: first loses (NO outcome), second wins (YES outcome).
    Curve: -10, -510 (settle no), -520 (fee #2), +70 (settle yes).
    Peak at start of curve = -10. Trough = -520. Drawdown = 510."""
    f1 = _fill(_intent("T1", side="yes", price=50, size=10), fee_cents=10,
                at_ms=1_000_100, event_id=1)
    f2 = _fill(_intent("T2", side="yes", price=40, size=10), fee_cents=10,
                at_ms=1_000_300, event_id=2)
    s1 = _settlement("T1", result="no", contracts=10, cost_basis_cents=500,
                      at_ms=1_000_200)
    s2 = _settlement("T2", result="yes", contracts=10, cost_basis_cents=400,
                      at_ms=1_000_400)
    dd = compute_max_drawdown(_result(
        fills=[f1, f2], settlements=[s1, s2],
    ))
    assert len(dd.curve) == 4
    # Curve values:
    #  fill T1:        cash=9490, basis_open=500, net = 9990 - 10000 = -10
    #  settle T1 NO:   cash=9490, basis_open=0,   net = 9490 - 10000 = -510
    #  fill T2:        cash=9080, basis_open=400, net = 9480 - 10000 = -520
    #  settle T2 YES:  cash=9080+1000=10080, basis_open=0, net = 80 - 10 = ... wait
    # Let me recompute. After f1: cash = 10000 - 510 = 9490.
    # After s1 NO: cash += 0 = 9490. cb_open = 0. net = (9490+0) - 10000 = -510.
    # After f2: cash = 9490 - 410 = 9080. cb_open = 400. net = 9480 - 10000 = -520.
    # After s2 YES: cash = 9080 + 1000 = 10080. cb_open = 0. net = 10080 - 10000 = 80.
    assert dd.curve[3].net_realized_pnl_cents == 80
    # Running peak: starts at -10, never higher until the end (80).
    # Trough during run: -520.
    # Max drawdown from running peak: at -520 with running_peak=-10 → 510.
    assert dd.max_drawdown_cents == 510


def test_drawdown_peak_negative_returns_none_pct() -> None:
    """A pure-loss curve has peak ≤ 0 — pct_of_peak undefined."""
    fill = _fill(_intent("T1", price=50, size=10), fee_cents=10)
    sett = _settlement("T1", result="no", contracts=10, cost_basis_cents=500)
    dd = compute_max_drawdown(_result(fills=[fill], settlements=[sett]))
    # Peak = -10 (after fill, before settle). Trough = -510.
    assert dd.peak_cents <= 0
    assert dd.max_drawdown_pct_of_peak is None
