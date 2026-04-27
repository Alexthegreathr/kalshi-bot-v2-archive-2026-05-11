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
) -> BacktestConfig:
    return BacktestConfig(
        cadence_seconds=cadence_seconds,
        fill_model="pessimistic",
        bankroll_cents=bankroll_cents,
        max_position_pct_bankroll=max_pos_pct,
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
    assert pos.avg_entry_price_cents == 40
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
