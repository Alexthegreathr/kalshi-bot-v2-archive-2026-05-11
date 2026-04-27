"""End-to-end test for examples.mid_price_strategy.MidPriceStrategy.

Synthetic event tape:
  - Ticker bid=41 ask=45 → spread=4, mid=43. Strategy emits a BUY at
    42¢ and a SELL at 44¢ on every tick.
  - One trade prints at 42¢ in tick-1 window → BUY fills. SELL on
    tick 1 hits 'no_position_to_close' (no position yet at tick start
    because settlements are drained BEFORE the strategy is called).
  - On subsequent ticks the SELL hits the position-close path (no
    trades cross 44¢ so it never fills).
  - Settlement YES at end of window with the position still open →
    SettlementRecord emitted (validates the harness's settlement-
    emission contract for held-at-settlement positions).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from examples.mid_price_strategy import MidPriceStrategy
from kalshi_bot.backtest.config import BacktestConfig, ThresholdSet
from kalshi_bot.backtest.harness import HarnessInputs, run
from kalshi_bot.backtest.report import write_report
from kalshi_bot.backtest.series_fees import SeriesFeeStore
from kalshi_bot.backtest.settlements import Settlement, SettlementsStore
from kalshi_bot.fees import SeriesFeeConfig
from kalshi_bot.metrics import (
    compute_calibration,
    compute_fee_drag,
    compute_pnl,
)


_TICKER = "KXHIGHNY-26APR27-T1"


# ===== fixture helpers =====


def _make_events_db(tmp_path: Path) -> Path:
    db = tmp_path / "events.db"
    conn = sqlite3.connect(db)
    conn.execute("""
        CREATE TABLE events (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            channel       TEXT NOT NULL,
            ticker        TEXT,
            payload_json  TEXT NOT NULL,
            received_at   INTEGER NOT NULL
        )
    """)
    conn.commit()
    return db


def _make_forecasts_db(tmp_path: Path) -> Path:
    db = tmp_path / "forecasts.db"
    conn = sqlite3.connect(db)
    conn.execute("""
        CREATE TABLE forecasts (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            fetched_at              INTEGER NOT NULL,
            model                   TEXT NOT NULL,
            target_date             TEXT NOT NULL,
            target_hour             INTEGER,
            variable                TEXT NOT NULL,
            value                   REAL NOT NULL,
            forecast_horizon_hours  INTEGER NOT NULL
        )
    """)
    conn.commit()
    return db


def _insert_ticker_event(
    db: Path, *, yes_bid: str, yes_ask: str, received_at: int
) -> None:
    payload = {
        "type": "ticker",
        "msg": {
            "market_ticker": _TICKER,
            "yes_bid_dollars": yes_bid,
            "yes_ask_dollars": yes_ask,
        },
    }
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO events(channel, ticker, payload_json, received_at) "
            "VALUES (?, ?, ?, ?)",
            ("ticker", _TICKER, json.dumps(payload), received_at),
        )


def _insert_trade_event(
    db: Path, *, yes_price: str, count: str, received_at: int
) -> None:
    payload = {
        "type": "trade",
        "msg": {
            "market_ticker": _TICKER,
            "yes_price_dollars": yes_price,
            "count_fp": count,
            "taker_side": "yes",
        },
    }
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO events(channel, ticker, payload_json, received_at) "
            "VALUES (?, ?, ?, ?)",
            ("trade", _TICKER, json.dumps(payload), received_at),
        )


def _seed_settlement(
    db: Path, *, result: str, settled_at_ms: int
) -> None:
    with SettlementsStore(db) as s:
        s.upsert(Settlement(
            ticker=_TICKER, series="KXHIGHNY",
            settled_at_ms=settled_at_ms, result=result,
            fetched_at_ms=settled_at_ms, source="test",
        ))


def _seed_fees(db: Path) -> None:
    with SeriesFeeStore(db) as s:
        s.upsert(SeriesFeeConfig(
            series_ticker="KXHIGHNY", fee_type="quadratic",
            fee_multiplier=1.0, base_rate=0.07,
            fetched_at_ms=0, source="test",
        ))


def _config() -> BacktestConfig:
    """Loose thresholds so MidPriceStrategy's 1pp-edge trades make it
    past the shadow gate. The strategy is deliberately bad and would
    be all-rejected under the shipping config — fine for production
    safety, but useless for an e2e test that wants to exercise fills."""
    return BacktestConfig(
        cadence_seconds=1,
        fill_model="pessimistic",
        bankroll_cents=10000,
        max_position_pct_bankroll=0.10,
        max_total_exposure_pct=0.20,
        live_threshold=ThresholdSet(
            min_edge_multiple_of_fees=2.0, min_edge_pp=5.0,
            price_min_cents=5, price_max_cents=95,
        ),
        shadow_threshold=ThresholdSet(
            min_edge_multiple_of_fees=0.5, min_edge_pp=0.5,
            price_min_cents=3, price_max_cents=97,
        ),
    )


@pytest.fixture
def inputs(tmp_path: Path) -> HarnessInputs:
    """Build a 5-tick (5s) backtest with a ticker event before tick 1
    establishing a 41/45 book, a trade at 42¢ in tick-1 window
    (fills our 42¢ buy), and a settlement YES at tick 5."""
    events_db = _make_events_db(tmp_path)
    forecasts_db = _make_forecasts_db(tmp_path)
    settlements_db = tmp_path / "settlements.db"
    series_fees_db = tmp_path / "series_fees.db"

    # start_ms intentionally precedes the ticker event so the event
    # is loaded by load_market_data (which filters BETWEEN start_ms
    # AND end_ms inclusive). The strategy still won't see the event
    # at tick 1 (now=999_000 < event_ts=999_500); it shows up at
    # tick 2 onward when the event satisfies received_at < now_ms.
    _insert_ticker_event(
        events_db,
        yes_bid="0.41", yes_ask="0.45",
        received_at=999_500,
    )
    # Trade in tick-2 window (1_000_000, 1_001_000] crosses our 42¢ buy.
    _insert_trade_event(
        events_db,
        yes_price="0.42", count="100.00", received_at=1_000_500,
    )
    # NO trades crossing the 44¢ sell — sell intents never fill.

    _seed_settlement(
        settlements_db, result="yes", settled_at_ms=1_004_500,
    )
    _seed_fees(series_fees_db)

    return HarnessInputs(
        strategy=MidPriceStrategy(),
        config=_config(),
        watchlist=(_TICKER,),
        start_ms=999_000,
        end_ms=1_005_000,
        events_db=events_db,
        forecasts_db=forecasts_db,
        settlements_db=settlements_db,
        series_fees_db=series_fees_db,
    )


# ===== strategy emits the right intents =====


def test_strategy_emits_two_intents_per_tick_when_book_qualifies(
    inputs: HarnessInputs,
) -> None:
    """5 ticks × 2 intents per tick (buy + sell) = 10 emitted intents
    while the book has spread=4 and mid=43."""
    result = run(inputs)
    assert len(result.intents) == 10  # 5 ticks * 2 intents


def test_strategy_uses_mid_minus_one_for_buy_and_mid_plus_one_for_sell(
    inputs: HarnessInputs,
) -> None:
    result = run(inputs)
    buys = [
        i.intent for i in result.intents if i.intent.direction == "buy"
    ]
    sells = [
        i.intent for i in result.intents if i.intent.direction == "sell"
    ]
    # mid = (41+45)//2 = 43 → buy at 42, sell at 44.
    assert all(b.limit_price_cents == 42 for b in buys)
    assert all(s.limit_price_cents == 44 for s in sells)


def test_strategy_sets_model_probability_to_mid_over_100(
    inputs: HarnessInputs,
) -> None:
    result = run(inputs)
    for rec in result.intents:
        # mid = 43 → prob = 0.43.
        assert rec.intent.model_probability == 0.43


# ===== rejection paths exercised =====


def test_first_tick_sell_is_rejected_no_position_to_close(
    inputs: HarnessInputs,
) -> None:
    result = run(inputs)
    # Find tick-1 records.
    tick_1 = [r for r in result.intents if r.tick_now_ms == 1_000_000]
    sells = [r for r in tick_1 if r.intent.direction == "sell"]
    assert len(sells) == 1
    assert sells[0].rejection_reason == "no_position_to_close"
    assert sells[0].classification is None


# ===== buy fills against the synthetic trade =====


def test_buy_fills_against_42_cent_trade(inputs: HarnessInputs) -> None:
    result = run(inputs)
    # Exactly one fill — only one trade crossed our 42¢ buy in the
    # tick-1 window. Subsequent buys (ticks 2-5) don't fill because
    # no further trades cross 42¢.
    assert len(result.fills) == 1
    fill_rec = result.fills[0]
    assert fill_rec.intent.direction == "buy"
    assert fill_rec.fill.fill_price_cents == 42
    assert fill_rec.fill.filled_contracts == 1


def test_subsequent_sells_are_position_close_attempts_not_no_position(
    inputs: HarnessInputs,
) -> None:
    """After tick 1's buy fills, ticks 2-5 each emit a sell. Those
    sells now have a matching position so the harness routes them
    to the fill simulator — they don't hit 'no_position_to_close'."""
    result = run(inputs)
    sells_after_tick_1 = [
        r for r in result.intents
        if r.intent.direction == "sell" and r.tick_now_ms > 1_000_000
    ]
    # 4 ticks * 1 sell each (ticks 2-5).
    assert len(sells_after_tick_1) == 4
    # None of these should be rejected — they should all be queued
    # for fill (and never fill in this fixture, since no trade
    # crosses 44¢).
    assert all(r.rejection_reason is None for r in sells_after_tick_1)


# ===== settlement emission contract =====


def test_settlement_emitted_when_position_held_through_settlement(
    inputs: HarnessInputs,
) -> None:
    """Per the harness's settlement-emission contract: a position
    held at settlement time produces a SettlementRecord. This is
    the regression check the user explicitly asked for."""
    result = run(inputs)
    # We held 1 contract YES through settlement. Settlement YES.
    assert len(result.settlements) == 1
    sett = result.settlements[0]
    assert sett.ticker == _TICKER
    assert sett.side == "yes"
    assert sett.contracts == 1
    assert sett.settlement_result == "yes"
    assert sett.settlement_value_cents == 100
    # Cost basis = 1 × 42¢ = 42¢. Realized = 100 − 42 = 58¢.
    assert sett.cost_basis_cents == 42
    assert sett.realized_pnl_cents == 58


def test_final_portfolio_reflects_settled_position(
    inputs: HarnessInputs,
) -> None:
    result = run(inputs)
    # Position closed by settlement.
    assert result.final_portfolio.positions == {}
    # Cash: 10000 − 42 (buy) − 1 (fee at 42¢: ~1.0164 → rounds to 1)
    # + 100 (settlement payout) = 10057.
    # Fee per contract at 42¢: 0.07 * 42 * 58 / 100 = 1.7052 → 2¢.
    # Total fee for 1 contract = 2¢. Cash = 10000 - 42 - 2 + 100 = 10056.
    assert result.final_portfolio.cash_cents == 10056
    # Realized P&L = settlement realized = 58¢ (fees aren't subtracted
    # in the harness's portfolio.realized_pnl_cents — they hit cash
    # at fill time but don't show in this field).
    assert result.final_portfolio.realized_pnl_cents == 58


# ===== metrics on the e2e run =====


def test_pnl_metrics_match_the_single_fill_outcome(
    inputs: HarnessInputs,
) -> None:
    result = run(inputs)
    pnl = compute_pnl(result)
    # Gross from 1 settlement: payout 100 - cost basis 42 = 58.
    assert pnl.gross_pnl_cents == 58
    # Fees: 2¢ from the buy.
    assert pnl.fees_paid_cents == 2
    assert pnl.net_pnl_cents == 56


def test_fee_drag_is_nonzero_on_filled_strategy(
    inputs: HarnessInputs,
) -> None:
    result = run(inputs)
    drag = compute_fee_drag(result)
    assert drag.total_fees_cents == 2
    assert drag.total_capital_deployed_cents == 42
    assert drag.drag_pct > 0.0


def test_calibration_is_populated(inputs: HarnessInputs) -> None:
    """One settled buy at model_prob=0.43 → bin 4 ([0.4, 0.5)) has 1
    trade. Other bins are empty. Calibration plot has structure but
    most cells are empty — exactly as the brief expects for
    MidPriceStrategy on a tiny tape."""
    result = run(inputs)
    cal = compute_calibration(result)
    bin_4 = cal.shadow_or_live[4]
    assert bin_4.n_trades == 1
    assert bin_4.avg_predicted == 0.43
    # YES outcome → observed = 1.0.
    assert bin_4.avg_observed == 1.0


# ===== report writing on a non-empty result =====


def test_report_writes_useful_summary(
    tmp_path: Path, inputs: HarnessInputs
) -> None:
    result = run(inputs)
    out_dir = tmp_path / "report"
    write_report(result, out_dir)
    summary = (out_dir / "summary.md").read_text()
    assert "MidPriceStrategy" in summary
    assert "**net_pnl: 56¢**" in summary
    # Calibration row for the populated bin
    assert "[0.4, 0.5)" in summary
    # Drawdown section is present
    assert "## Drawdown" in summary
