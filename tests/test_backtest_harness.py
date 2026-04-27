"""Wiring tests for kalshi_bot.backtest.harness.

Phase 3a step 10 only verifies the harness wires correctly:
  - Pre-flight cache assertions fire when expected
  - Empty strategy → empty result, untouched portfolio
  - Settlement application on a ticker we held a position on
  - Buy intent flow: classify → fill → portfolio update
  - Sell intent with no position → 'no_position_to_close'
  - Position-cap rejection

The deeper end-to-end behaviour with real strategies + live event
streams gets exercised in steps 12-13 (NullStrategy + MidPriceStrategy
e2e tests against synthetic event tapes). The replay-determinism
test that runs the same backtest twice and asserts byte-equal JSON
is in step 16.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from kalshi_bot.backtest.config import BacktestConfig, ThresholdSet
from kalshi_bot.backtest.harness import HarnessInputs, run
from kalshi_bot.backtest.series_fees import SeriesFeeStore
from kalshi_bot.backtest.settlements import (
    Settlement,
    SettlementMissingError,
    SettlementsStore,
)
from kalshi_bot.fees import SeriesFeeConfig
from kalshi_bot.strategy import (
    Strategy,
    TickContext,
    TradeIntent,
)


# ===== fixtures =====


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
    db: Path,
    *,
    ticker: str,
    yes_bid: str,
    yes_ask: str,
    received_at: int,
) -> None:
    payload = {
        "type": "ticker",
        "msg": {
            "market_ticker": ticker,
            "yes_bid_dollars": yes_bid,
            "yes_ask_dollars": yes_ask,
        },
    }
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO events(channel, ticker, payload_json, received_at) "
            "VALUES (?, ?, ?, ?)",
            ("ticker", ticker, json.dumps(payload), received_at),
        )


def _insert_trade_event(
    db: Path,
    *,
    ticker: str,
    yes_price: str,
    count: str,
    received_at: int,
) -> None:
    payload = {
        "type": "trade",
        "msg": {
            "market_ticker": ticker,
            "yes_price_dollars": yes_price,
            "count_fp": count,
            "taker_side": "yes",
        },
    }
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO events(channel, ticker, payload_json, received_at) "
            "VALUES (?, ?, ?, ?)",
            ("trade", ticker, json.dumps(payload), received_at),
        )


def _seed_settlement(
    db_path: Path, *, ticker: str, result: str, settled_at_ms: int
) -> None:
    with SettlementsStore(db_path) as s:
        s.upsert(
            Settlement(
                ticker=ticker,
                series=ticker.split("-", 1)[0],
                settled_at_ms=settled_at_ms,
                result=result,  # type: ignore[arg-type]
                fetched_at_ms=settled_at_ms,
                source="test",
            )
        )


def _seed_fees(db_path: Path, *, series: str = "KXHIGHNY") -> None:
    with SeriesFeeStore(db_path) as s:
        s.upsert(
            SeriesFeeConfig(
                series_ticker=series,
                fee_type="quadratic",
                fee_multiplier=1.0,
                base_rate=0.07,
                fetched_at_ms=0,
                source="test",
            )
        )


def _config(
    *,
    cadence_seconds: int = 60,
    bankroll_cents: int = 10000,
    max_pos_pct: float = 0.10,
    max_total_pct: float = 0.30,
) -> BacktestConfig:
    return BacktestConfig(
        cadence_seconds=cadence_seconds,
        fill_model="pessimistic",
        bankroll_cents=bankroll_cents,
        max_position_pct_bankroll=max_pos_pct,
        max_total_exposure_pct=max_total_pct,
        live_threshold=ThresholdSet(2.0, 5.0, 5, 95),
        shadow_threshold=ThresholdSet(1.2, 2.0, 3, 97),
    )


def _build_inputs(
    tmp_path: Path,
    *,
    strategy: Strategy,
    start_ms: int = 1_000_000,
    end_ms: int = 1_300_000,  # ~5 ticks at cadence=60s
    config: BacktestConfig | None = None,
    seed_settlement: tuple[str, str, int] | None = None,
    skip_fees_seed: bool = False,
) -> HarnessInputs:
    events_db = _make_events_db(tmp_path)
    forecasts_db = _make_forecasts_db(tmp_path)
    settlements_db = tmp_path / "settlements.db"
    series_fees_db = tmp_path / "series_fees.db"

    # Always seed settlement for the watchlist ticker (or one explicit).
    if seed_settlement is not None:
        _seed_settlement(
            settlements_db,
            ticker=seed_settlement[0],
            result=seed_settlement[1],
            settled_at_ms=seed_settlement[2],
        )
    else:
        _seed_settlement(
            settlements_db,
            ticker="KXHIGHNY-26APR27-T1",
            result="no",
            settled_at_ms=end_ms + 1,
        )

    if not skip_fees_seed:
        _seed_fees(series_fees_db)

    return HarnessInputs(
        strategy=strategy,
        config=config or _config(cadence_seconds=1),  # 1-second ticks for tests
        watchlist=("KXHIGHNY-26APR27-T1",),
        start_ms=start_ms,
        end_ms=end_ms,
        events_db=events_db,
        forecasts_db=forecasts_db,
        settlements_db=settlements_db,
        series_fees_db=series_fees_db,
    )


# ===== test strategies =====


class _NoopStrategy:
    def name(self) -> str:
        return "noop"

    def on_tick(self, ctx: TickContext) -> list[TradeIntent]:
        return []


class _SingleBuyStrategy:
    """Place a single BUY YES intent on the first tick only."""

    def __init__(
        self,
        *,
        ticker: str,
        price: int,
        size: int,
        prob: float,
        direction: str = "buy",
    ) -> None:
        self._ticker = ticker
        self._price = price
        self._size = size
        self._prob = prob
        self._direction = direction
        self._fired = False

    def name(self) -> str:
        return "single-buy"

    def on_tick(self, ctx: TickContext) -> list[TradeIntent]:
        if self._fired:
            return []
        self._fired = True
        return [
            TradeIntent(
                ticker=self._ticker,
                side="yes",
                direction=self._direction,  # type: ignore[arg-type]
                size_contracts=self._size,
                limit_price_cents=self._price,
                model_probability=self._prob,
                reason="single-buy test",
            )
        ]


# ===== pre-flight =====


def test_run_raises_on_missing_settlement(tmp_path: Path) -> None:
    inputs = _build_inputs(tmp_path, strategy=_NoopStrategy())
    # Wipe the cache.
    inputs.settlements_db.unlink()
    with pytest.raises(SettlementMissingError):
        run(inputs)


def test_run_raises_on_missing_series_fee_config(tmp_path: Path) -> None:
    inputs = _build_inputs(
        tmp_path, strategy=_NoopStrategy(), skip_fees_seed=True
    )
    with pytest.raises(Exception, match="series fee config"):
        run(inputs)


# ===== empty path =====


def test_noop_strategy_produces_zero_intents_zero_fills(tmp_path: Path) -> None:
    inputs = _build_inputs(tmp_path, strategy=_NoopStrategy())
    result = run(inputs)
    assert result.intents == ()
    assert result.fills == ()
    assert result.settlements == ()
    assert result.final_portfolio.cash_cents == 10000
    assert result.final_portfolio.realized_pnl_cents == 0
    assert result.final_portfolio.positions == {}


def test_run_records_strategy_name_and_window(tmp_path: Path) -> None:
    inputs = _build_inputs(
        tmp_path, strategy=_NoopStrategy(),
        start_ms=2_000_000, end_ms=2_002_000,
    )
    result = run(inputs)
    assert result.strategy_name == "noop"
    assert result.start_ms == 2_000_000
    assert result.end_ms == 2_002_000


# ===== sell with no position =====


def test_sell_with_no_position_is_rejected(tmp_path: Path) -> None:
    """Sell intent on a ticker with no open position → 'no_position_to_close'."""
    strat = _SingleBuyStrategy(
        ticker="KXHIGHNY-26APR27-T1",
        price=40,
        size=10,
        prob=0.5,
        direction="sell",
    )
    inputs = _build_inputs(tmp_path, strategy=strat)
    result = run(inputs)
    assert len(result.intents) == 1
    rec = result.intents[0]
    assert rec.classification is None
    assert rec.rejection_reason == "no_position_to_close"
    assert result.fills == ()


# ===== position-cap rejection =====


def test_buy_above_position_cap_is_rejected(tmp_path: Path) -> None:
    """At bankroll=10000 cents and cap=10%, max position cost = 1000 cents.
    A 50-contract * 50¢ = 2500¢ intent must be rejected."""
    strat = _SingleBuyStrategy(
        ticker="KXHIGHNY-26APR27-T1", price=50, size=50, prob=0.6,
    )
    inputs = _build_inputs(tmp_path, strategy=strat)
    result = run(inputs)
    assert len(result.intents) == 1
    rec = result.intents[0]
    assert rec.classification is None
    assert rec.rejection_reason is not None
    assert "position_cap_exceeded" in rec.rejection_reason


# ===== buy → fill → portfolio update =====


def test_live_buy_fills_against_crossing_trade(tmp_path: Path) -> None:
    """Strategy places a YES BUY at 40¢ on first tick. A trade prints
    at 39¢ in the next-tick window, so the buy fills at 40¢ for 5
    contracts (limited by the trade size)."""
    strat = _SingleBuyStrategy(
        ticker="KXHIGHNY-26APR27-T1", price=40, size=5, prob=0.55,
    )
    # 1-second cadence (1000 ms); window 1_000_000 → 1_002_000 = 2 ticks.
    inputs = _build_inputs(
        tmp_path,
        strategy=strat,
        start_ms=1_000_000,
        end_ms=1_002_000,
        config=_config(cadence_seconds=1),
    )
    # Insert a trade in the (1_000_000, 1_001_000] window.
    _insert_trade_event(
        inputs.events_db,
        ticker="KXHIGHNY-26APR27-T1",
        yes_price="0.39",
        count="100.00",
        received_at=1_000_500,
    )
    result = run(inputs)

    # One intent, classified live.
    assert len(result.intents) == 1
    cls = result.intents[0].classification
    assert cls is not None
    assert cls.category == "live"

    # One fill at limit (40¢) for 5 contracts.
    assert len(result.fills) == 1
    fill = result.fills[0].fill
    assert fill.filled_contracts == 5
    assert fill.fill_price_cents == 40

    # Portfolio updated: position created, cash debited.
    pos = result.final_portfolio.positions[
        ("KXHIGHNY-26APR27-T1", "yes")
    ]
    assert pos.contracts == 5
    assert pos.cost_basis_cents == 200  # 5 contracts @ 40¢
    # Fee at 40¢/5 contracts: 0.07*40*60/100 = 1.68 → 2¢/contract → 10¢ total.
    # Cash = 10000 - (40*5 + 10) = 10000 - 210 = 9790.
    assert result.final_portfolio.cash_cents == 9790
    assert result.fills[0].fee_cents == 10


# ===== settlement application =====


def test_settlement_applied_to_held_yes_position_pays_yes_resolution(
    tmp_path: Path,
) -> None:
    """A YES position on a market that resolves YES pays 100¢/contract.
    Realized P&L = (100 - avg_entry) * contracts."""
    strat = _SingleBuyStrategy(
        ticker="KXHIGHNY-26APR27-T1", price=40, size=5, prob=0.55,
    )
    inputs = _build_inputs(
        tmp_path,
        strategy=strat,
        start_ms=1_000_000,
        end_ms=1_010_000,
        config=_config(cadence_seconds=1),
        seed_settlement=("KXHIGHNY-26APR27-T1", "yes", 1_005_000),
    )
    _insert_trade_event(
        inputs.events_db,
        ticker="KXHIGHNY-26APR27-T1",
        yes_price="0.39",
        count="100.00",
        received_at=1_000_500,
    )
    result = run(inputs)

    # Position closed by settlement.
    assert ("KXHIGHNY-26APR27-T1", "yes") not in result.final_portfolio.positions
    # Settlement record present.
    assert len(result.settlements) == 1
    s = result.settlements[0]
    assert s.settlement_value_cents == 100
    # Realized P&L per contract = 100 - 40 = 60. 5 contracts → 300.
    assert s.realized_pnl_cents == 300
    # Cash credited 5 * 100 = 500. Net cash from start (10000):
    #   -210 (fill) +500 (settlement) = 10290.
    assert result.final_portfolio.cash_cents == 10290
    # Realized P&L on the portfolio reflects only settlement-side delta
    # (the fill itself doesn't book realized P&L for opens).
    assert result.final_portfolio.realized_pnl_cents == 300


def test_settlement_applied_to_held_yes_position_pays_no_resolution_zeros_out(
    tmp_path: Path,
) -> None:
    """A YES position on a market that resolves NO pays 0/contract.
    Realized P&L = (0 - avg_entry) * contracts = -avg_entry * contracts."""
    strat = _SingleBuyStrategy(
        ticker="KXHIGHNY-26APR27-T1", price=40, size=5, prob=0.55,
    )
    inputs = _build_inputs(
        tmp_path,
        strategy=strat,
        start_ms=1_000_000,
        end_ms=1_010_000,
        config=_config(cadence_seconds=1),
        seed_settlement=("KXHIGHNY-26APR27-T1", "no", 1_005_000),
    )
    _insert_trade_event(
        inputs.events_db,
        ticker="KXHIGHNY-26APR27-T1",
        yes_price="0.39",
        count="100.00",
        received_at=1_000_500,
    )
    result = run(inputs)

    s = result.settlements[0]
    assert s.settlement_value_cents == 0
    assert s.realized_pnl_cents == -200  # 5 * (0 - 40)
    # Cash: 10000 - 210 + 0 = 9790. Realized: -200.
    assert result.final_portfolio.cash_cents == 9790
    assert result.final_portfolio.realized_pnl_cents == -200


# ===== cost-basis bias regression =====


class _ExtendThenCloseStrategy:
    """Two buys at different prices, then a sell to exhaust the position.

    Used by the bias regression test below: buy 3@47, buy 5@49, sell 8@100.
    """

    def __init__(self, ticker: str) -> None:
        self._ticker = ticker
        self._step = 0

    def name(self) -> str:
        return "extend-then-close"

    def on_tick(self, ctx: TickContext) -> list[TradeIntent]:
        self._step += 1
        if self._step == 1:
            return [
                TradeIntent(
                    ticker=self._ticker, side="yes", direction="buy",
                    size_contracts=3, limit_price_cents=47,
                    model_probability=0.99, reason="leg 1",
                ),
            ]
        if self._step == 2:
            return [
                TradeIntent(
                    ticker=self._ticker, side="yes", direction="buy",
                    size_contracts=5, limit_price_cents=49,
                    model_probability=0.99, reason="leg 2",
                ),
            ]
        if self._step == 3:
            return [
                TradeIntent(
                    ticker=self._ticker, side="yes", direction="sell",
                    size_contracts=8, limit_price_cents=99,
                    model_probability=0.99, reason="close all",
                ),
            ]
        return []


def test_cost_basis_avoids_avg_floor_bias_on_close(tmp_path: Path) -> None:
    """Regression: buy 3@47 + buy 5@49 = 8 contracts, exact cost basis 386¢.
    Close all at 99¢ → proceeds = 792¢, realized = 792 − 386 − fees = 406 − fees.

    Old (avg-floor) behavior would have stored avg = 386 // 8 = 48¢, then
    computed realized = (99 − 48) × 8 − fees = 408 − fees, OVERSTATING
    realized P&L by 2¢.

    The new design tracks cost_basis_cents exactly and floors only once
    at close, so the result is the unbiased 406 − fees.
    """
    # 1-second cadence with 100% fillable trades inside each tick window.
    strat = _ExtendThenCloseStrategy(ticker="KXHIGHNY-26APR27-T1")
    inputs = _build_inputs(
        tmp_path,
        strategy=strat,
        start_ms=1_000_000,
        end_ms=1_005_000,  # 5 ticks
        config=_config(cadence_seconds=1, bankroll_cents=100_000,
                       max_pos_pct=0.5,
                       max_total_pct=1.0),  # roomy caps so 5×49 is allowed
    )
    # Tick 1 window (1_000_000, 1_001_000]: trade at 46 fills our 47-buy.
    _insert_trade_event(
        inputs.events_db, ticker="KXHIGHNY-26APR27-T1",
        yes_price="0.46", count="100.00", received_at=1_000_500,
    )
    # Tick 2 window (1_001_000, 1_002_000]: trade at 48 fills our 49-buy.
    _insert_trade_event(
        inputs.events_db, ticker="KXHIGHNY-26APR27-T1",
        yes_price="0.48", count="100.00", received_at=1_001_500,
    )
    # Tick 3 window (1_002_000, 1_003_000]: trade at 99 crosses our 99-sell.
    _insert_trade_event(
        inputs.events_db, ticker="KXHIGHNY-26APR27-T1",
        yes_price="0.99", count="100.00", received_at=1_002_500,
    )

    result = run(inputs)

    # Three intents, three fills.
    assert len(result.intents) == 3
    assert len(result.fills) == 3

    # Position fully closed by the sell.
    assert result.final_portfolio.positions == {}

    # Compute fees (KXHIGHNY quadratic fee_type, multiplier=1.0):
    #   fee per contract @ 47 = round_half_up(0.07*47*53/100) = round(1.7437) = 2¢
    #     → 3 contracts × 2¢ = 6¢
    #   fee per contract @ 49 = round_half_up(0.07*49*51/100) = round(1.7493) = 2¢
    #     → 5 contracts × 2¢ = 10¢
    #   fee per contract @ 99 = round_half_up(0.07*99*1/100) = round(0.0693) = 0¢
    #     → 8 contracts × 0¢ = 0¢
    fee_buy_1 = result.fills[0].fee_cents
    fee_buy_2 = result.fills[1].fee_cents
    fee_sell = result.fills[2].fee_cents
    assert fee_buy_1 == 6
    assert fee_buy_2 == 10
    assert fee_sell == 0

    # Realized P&L = sell proceeds − cost basis closed − sell fee.
    # cost_basis = 3*47 + 5*49 = 386¢ for all 8 contracts.
    # proceeds = 8 * 99 = 792¢.
    # realized = 792 − 386 − 0 = 406¢.
    # The OLD avg-floor code would have produced 408¢ here; that 2¢
    # delta is exactly the residue this refactor eliminates.
    assert result.final_portfolio.realized_pnl_cents == 406, (
        "If this is 408 the avg-floor bias is back. "
        "Cost basis must flow through Position.cost_basis_cents directly."
    )


# ===== aggregate exposure (correlation-aware) =====


class _MultiBuyStrategy:
    """Place several BUY YES intents on tick 1 only, on the same ticker
    or across correlated tickers. Used to test aggregate-exposure
    cap enforcement.
    """

    def __init__(self, intents: list[TradeIntent]) -> None:
        self._intents = intents
        self._fired = False

    def name(self) -> str:
        return "multi-buy"

    def on_tick(self, ctx: TickContext) -> list[TradeIntent]:
        if self._fired:
            return []
        self._fired = True
        return list(self._intents)


def _buy(ticker: str, *, price: int, size: int) -> TradeIntent:
    return TradeIntent(
        ticker=ticker, side="yes", direction="buy",
        size_contracts=size, limit_price_cents=price,
        model_probability=0.95, reason="agg test",
    )


def test_aggregate_cap_rejects_intent_in_same_correlation_group(
    tmp_path: Path,
) -> None:
    """Two correlated tickers (same KXHIGHNY-26APR27 event), each
    well within per-position cap, but the second pushes group
    exposure past the aggregate cap."""
    # bankroll=10000 cents → per-position cap (10%) = 1000 cents,
    # aggregate cap (20%) = 2000 cents. Two 1000-cent buys in the
    # same group: first passes, second pushes total to 2000+1000=3000
    # which exceeds 2000. Wait — first is 1000, second is 1000 →
    # total 2000 = cap (allowed). So third 1000 would exceed. Use 3
    # intents.
    strat = _MultiBuyStrategy([
        _buy("KXHIGHNY-26APR27-T1", price=50, size=20),  # cost 1000
        _buy("KXHIGHNY-26APR27-T2", price=50, size=20),  # cost 1000 → total 2000
        _buy("KXHIGHNY-26APR27-T3", price=50, size=20),  # cost 1000 → total 3000 (over)
    ])
    inputs = _build_inputs(
        tmp_path, strategy=strat,
        config=_config(cadence_seconds=1,
                       max_pos_pct=0.10, max_total_pct=0.20),
    )
    inputs = HarnessInputs(
        strategy=inputs.strategy,
        config=inputs.config,
        watchlist=(
            "KXHIGHNY-26APR27-T1",
            "KXHIGHNY-26APR27-T2",
            "KXHIGHNY-26APR27-T3",
        ),
        start_ms=inputs.start_ms,
        end_ms=inputs.end_ms,
        events_db=inputs.events_db,
        forecasts_db=inputs.forecasts_db,
        settlements_db=inputs.settlements_db,
        series_fees_db=inputs.series_fees_db,
    )
    # Seed settlements for all 3 watchlist tickers (well after backtest end).
    for t in inputs.watchlist:
        _seed_settlement(
            inputs.settlements_db, ticker=t, result="no",
            settled_at_ms=inputs.end_ms + 1,
        )
    result = run(inputs)
    # 3 intents, last one rejected.
    assert len(result.intents) == 3
    assert result.intents[0].rejection_reason is None
    assert result.intents[1].rejection_reason is None
    assert result.intents[2].rejection_reason is not None
    assert "aggregate_exposure" in result.intents[2].rejection_reason


def test_aggregate_cap_counts_queued_buys_within_same_tick(
    tmp_path: Path,
) -> None:
    """A buy whose individual cost would pass aggregate cap on its own
    must STILL be rejected if previously-queued buys in the same
    correlation group within the same tick push the running total
    over the cap.

    Cap math: bankroll=10000, max_pos_pct=0.15 (cap=1500),
    max_total_pct=0.20 (aggregate cap=2000).
      - Intent 1: 1500¢ → existing=0, queued=0, this=1500 → 1500 ≤ 2000 ✓
      - Intent 2:  800¢ → without queued accounting, existing=0+800=800
                          ≤ 2000 → would BUG-pass.
                          With queued accounting,
                          existing=0+queued=1500+this=800 = 2300 > 2000
                          → correctly rejected.

    If this test fails, the harness is checking aggregate exposure
    only against already-applied positions, not against the buys
    queued earlier in the same tick — a strategy could sneak past
    the cap by emitting multiple intents per on_tick.
    """
    strat = _MultiBuyStrategy([
        _buy("KXHIGHNY-26APR27-T1", price=50, size=30),  # 1500¢
        _buy("KXHIGHNY-26APR27-T2", price=50, size=16),  # 800¢
    ])
    inputs = _build_inputs(
        tmp_path, strategy=strat,
        config=_config(cadence_seconds=1,
                       max_pos_pct=0.15, max_total_pct=0.20),
    )
    inputs = HarnessInputs(
        strategy=inputs.strategy,
        config=inputs.config,
        watchlist=("KXHIGHNY-26APR27-T1", "KXHIGHNY-26APR27-T2"),
        start_ms=inputs.start_ms,
        end_ms=inputs.end_ms,
        events_db=inputs.events_db,
        forecasts_db=inputs.forecasts_db,
        settlements_db=inputs.settlements_db,
        series_fees_db=inputs.series_fees_db,
    )
    for t in inputs.watchlist:
        _seed_settlement(
            inputs.settlements_db, ticker=t, result="no",
            settled_at_ms=inputs.end_ms + 1,
        )
    result = run(inputs)
    # First buy passes; second buy rejected by aggregate cap.
    assert len(result.intents) == 2
    assert result.intents[0].rejection_reason is None
    assert result.intents[1].rejection_reason is not None, (
        "second buy must be rejected — queued exposure from first buy "
        "should count against aggregate cap"
    )
    msg = result.intents[1].rejection_reason
    assert "aggregate_exposure_cap_exceeded" in msg
    assert "queued=1500" in msg
    assert "existing=0" in msg


def test_aggregate_cap_does_not_combine_across_correlation_groups(
    tmp_path: Path,
) -> None:
    """Two buys at the per-position cap on tickers with DIFFERENT
    settlement dates (different correlation groups) — both pass
    even though their sum would exceed the aggregate cap if naively
    aggregated across groups."""
    # bankroll=10000, per-position cap=1000, aggregate cap=2000.
    # A 1000 buy on KXHIGHNY-26APR27-T1 and a 1000 buy on
    # KXHIGHNY-26APR28-T1 are in different groups; aggregate is
    # checked per group, so each is fine.
    strat = _MultiBuyStrategy([
        _buy("KXHIGHNY-26APR27-T1", price=50, size=20),
        _buy("KXHIGHNY-26APR28-T1", price=50, size=20),
    ])
    inputs = _build_inputs(
        tmp_path, strategy=strat,
        config=_config(cadence_seconds=1,
                       max_pos_pct=0.10, max_total_pct=0.20),
    )
    inputs = HarnessInputs(
        strategy=inputs.strategy,
        config=inputs.config,
        watchlist=(
            "KXHIGHNY-26APR27-T1",
            "KXHIGHNY-26APR28-T1",
        ),
        start_ms=inputs.start_ms,
        end_ms=inputs.end_ms,
        events_db=inputs.events_db,
        forecasts_db=inputs.forecasts_db,
        settlements_db=inputs.settlements_db,
        series_fees_db=inputs.series_fees_db,
    )
    for t in inputs.watchlist:
        _seed_settlement(
            inputs.settlements_db, ticker=t, result="no",
            settled_at_ms=inputs.end_ms + 1,
        )
    result = run(inputs)
    # Both intents pass — no aggregate rejection.
    assert all(rec.rejection_reason is None for rec in result.intents)


def test_per_position_cap_uses_static_bankroll_after_settlements(
    tmp_path: Path,
) -> None:
    """The per-position cap is computed once at run start from
    bankroll_cents and does NOT float with realized P&L."""

    # Two-tick strategy: buy + close + buy again on a SECOND ticker
    # so we exercise the cap independently of position state.
    class _BuyAfterSettle:
        def __init__(self) -> None:
            self._step = 0

        def name(self) -> str:
            return "buy-after-settle"

        def on_tick(self, ctx: TickContext) -> list[TradeIntent]:
            self._step += 1
            if self._step == 1:
                # Modest buy: 5 contracts × 50¢ = 250¢, well under cap (1000¢).
                return [_buy("KXHIGHNY-26APR27-T1", price=50, size=5)]
            if self._step == 6:  # after settlement at tick 5
                # Realized P&L = +250 (5*100 - 250). New bankroll if it
                # floated would be 10250 → cap 1025. We try a 1010-cent
                # buy: should be REJECTED under the static-cap rule
                # (cap stays at int(10000*0.10) = 1000).
                return [_buy("KXHIGHNY-26APR28-T1", price=50, size=21)]
            return []

    strat = _BuyAfterSettle()
    inputs = _build_inputs(
        tmp_path, strategy=strat,
        start_ms=1_000_000, end_ms=1_010_000,
        config=_config(cadence_seconds=1, bankroll_cents=10000,
                       max_pos_pct=0.10, max_total_pct=0.30),
    )
    inputs = HarnessInputs(
        strategy=inputs.strategy,
        config=inputs.config,
        watchlist=("KXHIGHNY-26APR27-T1", "KXHIGHNY-26APR28-T1"),
        start_ms=inputs.start_ms,
        end_ms=inputs.end_ms,
        events_db=inputs.events_db,
        forecasts_db=inputs.forecasts_db,
        settlements_db=inputs.settlements_db,
        series_fees_db=inputs.series_fees_db,
    )
    # Tick 1 trade fills the buy at 50¢.
    _insert_trade_event(
        inputs.events_db, ticker="KXHIGHNY-26APR27-T1",
        yes_price="0.49", count="100.00", received_at=1_000_500,
    )
    # Settlement of T1 at tick 5 pays YES → +250 realized.
    _seed_settlement(
        inputs.settlements_db, ticker="KXHIGHNY-26APR27-T1",
        result="yes", settled_at_ms=1_005_000,
    )
    _seed_settlement(
        inputs.settlements_db, ticker="KXHIGHNY-26APR28-T1",
        result="no", settled_at_ms=1_020_000,  # after backtest end
    )

    result = run(inputs)
    # First buy filled; second buy on T2 should be rejected by static cap.
    assert len(result.intents) == 2
    second = result.intents[1]
    assert second.rejection_reason is not None
    assert "position_cap_exceeded" in second.rejection_reason
    # Bankroll on the result still reflects the static start value.
    assert result.final_portfolio.bankroll_cents == 10000


# ===== market data warmup window =====


class _ProbeStrategy:
    """Records every TickContext.market_state.snapshots size it sees."""

    def __init__(self) -> None:
        self.snapshot_counts: list[int] = []
        self.first_tick_ticker: str | None = None
        self.first_tick_bid: int | None = None
        self.first_tick_ask: int | None = None

    def name(self) -> str:
        return "probe"

    def on_tick(self, ctx: TickContext) -> list[TradeIntent]:
        n = len(ctx.market_state.snapshots)
        self.snapshot_counts.append(n)
        if self.first_tick_ticker is None and n > 0:
            ticker, snap = next(iter(ctx.market_state.snapshots.items()))
            self.first_tick_ticker = ticker
            self.first_tick_bid = snap.yes_bid_cents
            self.first_tick_ask = snap.yes_ask_cents
        return []


def test_warmup_window_populates_market_state_at_first_tick(
    tmp_path: Path,
) -> None:
    """Regression: a backtest where the only ticker activity is in the
    warmup window (no events within [start_ms, end_ms]). The strategy
    MUST see populated MarketState at the first tick.

    Setup:
      - start_ms = 2_000_000, end_ms = 2_010_000 (10s window)
      - market_data_warmup_seconds = 60 (60s warmup)
      - ticker event at 1_999_500 (in warmup, NOT in main window)
      - no events inside [2_000_000, 2_010_000]
    """
    probe = _ProbeStrategy()
    inputs = _build_inputs(
        tmp_path, strategy=probe,
        start_ms=2_000_000, end_ms=2_010_000,
        config=BacktestConfig(
            cadence_seconds=1,
            fill_model="pessimistic",
            bankroll_cents=10000,
            max_position_pct_bankroll=0.10,
            max_total_exposure_pct=0.20,
            live_threshold=ThresholdSet(2.0, 5.0, 5, 95),
            shadow_threshold=ThresholdSet(1.2, 2.0, 3, 97),
            market_data_warmup_seconds=60,  # 60s warmup
        ),
    )
    # Ticker event in warmup window (received_at < start_ms but
    # within start_ms - 60s).
    _insert_ticker_event(
        inputs.events_db,
        ticker="KXHIGHNY-26APR27-T1",
        yes_bid="0.41", yes_ask="0.45",
        received_at=1_999_500,
    )
    run(inputs)
    # First tick at start_ms=2_000_000 sees the warmup event because
    # 1_999_500 < 2_000_000.
    assert probe.first_tick_ticker == "KXHIGHNY-26APR27-T1"
    assert probe.first_tick_bid == 41
    assert probe.first_tick_ask == 45


def test_warmup_zero_means_no_lookback(tmp_path: Path) -> None:
    """Setting market_data_warmup_seconds=0 reverts to the old
    behavior: events before start_ms are not loaded."""
    probe = _ProbeStrategy()
    inputs = _build_inputs(
        tmp_path, strategy=probe,
        start_ms=2_000_000, end_ms=2_005_000,
        config=BacktestConfig(
            cadence_seconds=1,
            fill_model="pessimistic",
            bankroll_cents=10000,
            max_position_pct_bankroll=0.10,
            max_total_exposure_pct=0.20,
            live_threshold=ThresholdSet(2.0, 5.0, 5, 95),
            shadow_threshold=ThresholdSet(1.2, 2.0, 3, 97),
            market_data_warmup_seconds=0,
        ),
    )
    # Ticker event before start_ms — should NOT be loaded with warmup=0.
    _insert_ticker_event(
        inputs.events_db,
        ticker="KXHIGHNY-26APR27-T1",
        yes_bid="0.41", yes_ask="0.45",
        received_at=1_999_500,
    )
    run(inputs)
    # First tick (and every tick) has empty market_state — warmup
    # didn't pull the pre-start event.
    assert probe.first_tick_ticker is None


# ===== input validation =====


def test_run_raises_on_inverted_window(tmp_path: Path) -> None:
    inputs = _build_inputs(
        tmp_path, strategy=_NoopStrategy(),
        start_ms=2_000_000, end_ms=1_000_000,
    )
    with pytest.raises(ValueError, match="start_ms"):
        run(inputs)


def test_run_raises_on_empty_watchlist(tmp_path: Path) -> None:
    inputs = _build_inputs(tmp_path, strategy=_NoopStrategy())
    inputs = HarnessInputs(
        strategy=inputs.strategy,
        config=inputs.config,
        watchlist=(),  # empty
        start_ms=inputs.start_ms,
        end_ms=inputs.end_ms,
        events_db=inputs.events_db,
        forecasts_db=inputs.forecasts_db,
        settlements_db=inputs.settlements_db,
        series_fees_db=inputs.series_fees_db,
    )
    with pytest.raises(ValueError, match="watchlist"):
        run(inputs)
