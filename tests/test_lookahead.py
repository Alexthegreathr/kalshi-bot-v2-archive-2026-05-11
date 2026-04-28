"""Integration tests for the lookahead-bias invariant.

Per Q6 in PHASE_3A_BRIEF.md, both test shapes are covered:

  (a) Direct TickContext construction with future-dated rows asserts
      ``__post_init__`` raises. (Type-level defence — second layer.)
  (b) Harness reconstruction (replay → TickContext build) rejects
      out-of-window data before TickContext is even constructed.
      (Replay-level defence — first layer.)

Both layers are tested independently so a regression in either is
caught. The lookahead invariant is the single most important
correctness property in the trust layer; if data with ts ≥ now_ms
ever leaks into a strategy's input, every backtest result becomes
suspect.

The defence-in-depth design means a strategy seeing future data
requires BOTH layers to break simultaneously. Test 4 below also
verifies that even if the replay layer were buggy, the
``TickContext.__post_init__`` invariant catches the leak.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest import mock

import pytest

from kalshi_bot.backtest.config import BacktestConfig, ThresholdSet
from kalshi_bot.backtest.harness import HarnessInputs, run
from kalshi_bot.backtest.replay import (
    TickerUpdate,
    forecast_state_at,
    market_state_at,
)
from kalshi_bot.backtest.series_fees import SeriesFeeStore
from kalshi_bot.backtest.settlements import Settlement, SettlementsStore
from kalshi_bot.fees import SeriesFeeConfig
from kalshi_bot.strategy import (
    ForecastState,
    MarketState,
    PortfolioState,
    TickContext,
    TickerSnapshot,
    TradeIntent,
)


# ===== shape (a): direct TickContext construction =====


def test_a_tick_context_rejects_market_data_at_now_ms() -> None:
    """ts == now_ms is excluded; ts must be strictly less than now_ms.

    A strategy receiving a snapshot with snapshot_at_ms == now_ms
    would have access to "what happened at exactly this instant" —
    indistinguishable in real-time terms from "data the strategy
    couldn't have known yet". Strict-less-than is the conservative
    choice and the only one that doesn't introduce a 1ms ambiguity.
    """
    snap = TickerSnapshot(
        ticker="T1",
        yes_bid_cents=41,
        yes_ask_cents=43,
        last_trade_price_cents=None,
        last_trade_at_ms=None,
        snapshot_at_ms=1_000_000,  # equals now_ms below
    )
    with pytest.raises(ValueError, match="lookahead-bias"):
        TickContext(
            now_ms=1_000_000,
            market_state=MarketState(snapshots={"T1": snap}),
            forecast_state=ForecastState(),
            portfolio=PortfolioState(
                cash_cents=10000, realized_pnl_cents=0, bankroll_cents=10000,
            ),
        )


def test_a_tick_context_rejects_market_data_after_now_ms() -> None:
    """A snapshot with ts > now_ms is unambiguously a leak."""
    snap = TickerSnapshot(
        ticker="T1",
        yes_bid_cents=41,
        yes_ask_cents=43,
        last_trade_price_cents=None,
        last_trade_at_ms=None,
        snapshot_at_ms=1_000_001,
    )
    with pytest.raises(ValueError, match="lookahead-bias"):
        TickContext(
            now_ms=1_000_000,
            market_state=MarketState(snapshots={"T1": snap}),
            forecast_state=ForecastState(),
            portfolio=PortfolioState(
                cash_cents=10000, realized_pnl_cents=0, bankroll_cents=10000,
            ),
        )


def test_a_tick_context_rejects_forecast_at_now_ms() -> None:
    fs = ForecastState(latest_fetched_at_ms=1_000_000)
    with pytest.raises(ValueError, match="lookahead-bias"):
        TickContext(
            now_ms=1_000_000,
            market_state=MarketState(),
            forecast_state=fs,
            portfolio=PortfolioState(
                cash_cents=10000, realized_pnl_cents=0, bankroll_cents=10000,
            ),
        )


def test_a_tick_context_rejects_forecast_after_now_ms() -> None:
    fs = ForecastState(latest_fetched_at_ms=1_000_001)
    with pytest.raises(ValueError, match="lookahead-bias"):
        TickContext(
            now_ms=1_000_000,
            market_state=MarketState(),
            forecast_state=fs,
            portfolio=PortfolioState(
                cash_cents=10000, realized_pnl_cents=0, bankroll_cents=10000,
            ),
        )


def test_a_tick_context_accepts_data_strictly_before_now_ms() -> None:
    """Sanity check: 1ms before now_ms is fine."""
    snap = TickerSnapshot(
        ticker="T1",
        yes_bid_cents=41,
        yes_ask_cents=43,
        last_trade_price_cents=None,
        last_trade_at_ms=None,
        snapshot_at_ms=999_999,
    )
    ctx = TickContext(
        now_ms=1_000_000,
        market_state=MarketState(snapshots={"T1": snap}),
        forecast_state=ForecastState(latest_fetched_at_ms=999_999),
        portfolio=PortfolioState(
            cash_cents=10000, realized_pnl_cents=0, bankroll_cents=10000,
        ),
    )
    assert ctx.now_ms == 1_000_000


# ===== shape (b): harness replay layer enforces strict-less-than =====


def test_b_replay_market_state_excludes_event_at_now_ms() -> None:
    updates = [
        TickerUpdate(
            received_at_ms=999_999, event_id=1, ticker="T1",
            yes_bid_cents=40, yes_ask_cents=42,
        ),
        TickerUpdate(
            received_at_ms=1_000_000, event_id=2, ticker="T1",
            yes_bid_cents=99, yes_ask_cents=99,  # would-be leak
        ),
    ]
    ms = market_state_at(updates, [], watchlist=["T1"], now_ms=1_000_000)
    # The 999_999 event is the latest visible; 1_000_000 is excluded.
    assert ms.snapshots["T1"].yes_bid_cents == 40
    assert ms.snapshots["T1"].snapshot_at_ms == 999_999


def test_b_replay_forecast_state_excludes_row_at_now_ms() -> None:
    from kalshi_bot.backtest.replay import ForecastRow

    rows = [
        ForecastRow(
            fetched_at_ms=999_000, row_id=1, model="g", target_date="d",
            target_hour=None, variable="t_max", value=60.0,
        ),
        ForecastRow(
            fetched_at_ms=1_000_000, row_id=2, model="g", target_date="d",
            target_hour=None, variable="t_max", value=99.0,  # would-be leak
        ),
    ]
    fs = forecast_state_at(rows, now_ms=1_000_000)
    assert fs.forecasts[("g", "d", None, "t_max")] == 60.0
    assert fs.latest_fetched_at_ms == 999_000


# ===== shape (b) end-to-end: harness rejects future events from DB =====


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


_TICKER = "KXHIGHNY-26APR27-T1"


def _seed_caches(tmp_path: Path) -> tuple[Path, Path]:
    settlements_db = tmp_path / "settlements.db"
    with SettlementsStore(settlements_db) as s:
        s.upsert(Settlement(
            ticker=_TICKER, series="KXHIGHNY",
            settled_at_ms=2_000_000, result="yes",
            fetched_at_ms=2_000_000, source="test",
        ))
    series_fees_db = tmp_path / "series_fees.db"
    with SeriesFeeStore(series_fees_db) as s:
        s.upsert(SeriesFeeConfig(
            series_ticker="KXHIGHNY", fee_type="quadratic",
            fee_multiplier=1.0, base_rate=0.07,
            fetched_at_ms=0, source="test",
        ))
    return settlements_db, series_fees_db


class _PriceProbe:
    """Records the bid seen at each tick."""

    def __init__(self) -> None:
        self.bids_per_tick: list[tuple[int, int | None]] = []

    def name(self) -> str:
        return "probe"

    def on_tick(self, ctx: TickContext) -> list[TradeIntent]:
        snap = ctx.market_state.snapshots.get(_TICKER)
        bid = snap.yes_bid_cents if snap else None
        self.bids_per_tick.append((ctx.now_ms, bid))
        return []


def test_b_harness_does_not_leak_future_event_through_replay(
    tmp_path: Path,
) -> None:
    """A 'future' ticker event sits in the events DB at ts=1_000_500.
    At tick now=1_000_000 the strategy must see ONLY the event at
    999_500. At tick now=1_001_000 (after the future event becomes
    past), it can be seen.

    Failure of this test means the replay-layer filter is wrong; the
    TickContext invariant alone wouldn't catch it because the replay
    layer would silently include the future event in the snapshot
    that gets passed to TickContext (which would then have the
    future ts and trigger the lookahead invariant — so actually
    BOTH layers act here, and we should see the right behaviour).
    """
    events_db = _make_events_db(tmp_path)
    forecasts_db = _make_forecasts_db(tmp_path)
    settlements_db, series_fees_db = _seed_caches(tmp_path)

    # Two ticker events: one at 999_500 (visible at tick 1) and one
    # at 1_000_500 (must NOT be visible at tick 1, only tick 2+).
    payload_a = {
        "type": "ticker",
        "msg": {
            "market_ticker": _TICKER,
            "yes_bid_dollars": "0.40", "yes_ask_dollars": "0.42",
        },
    }
    payload_b = {
        "type": "ticker",
        "msg": {
            "market_ticker": _TICKER,
            "yes_bid_dollars": "0.99", "yes_ask_dollars": "0.99",
        },
    }
    with sqlite3.connect(events_db) as conn:
        conn.execute(
            "INSERT INTO events(channel, ticker, payload_json, received_at) "
            "VALUES (?, ?, ?, ?)",
            ("ticker", _TICKER, json.dumps(payload_a), 999_500),
        )
        conn.execute(
            "INSERT INTO events(channel, ticker, payload_json, received_at) "
            "VALUES (?, ?, ?, ?)",
            ("ticker", _TICKER, json.dumps(payload_b), 1_000_500),
        )

    probe = _PriceProbe()
    inputs = HarnessInputs(
        strategy=probe,
        config=BacktestConfig(
            cadence_seconds=1, fill_model="pessimistic",
            bankroll_cents=10000,
            max_position_pct_bankroll=0.10,
            max_total_exposure_pct=0.20,
            live_threshold=ThresholdSet(2.0, 5.0, 5, 95),
            shadow_threshold=ThresholdSet(1.2, 2.0, 3, 97),
            market_data_warmup_seconds=10,
        ),
        watchlist=(_TICKER,),
        start_ms=1_000_000,
        end_ms=1_002_000,  # 2 ticks
        events_db=events_db,
        forecasts_db=forecasts_db,
        settlements_db=settlements_db,
        series_fees_db=series_fees_db,
    )
    run(inputs)
    # bids_per_tick: [(1_000_000, 40), (1_001_000, 99)]
    assert probe.bids_per_tick[0] == (1_000_000, 40)
    assert probe.bids_per_tick[1] == (1_001_000, 99)


# ===== defence in depth: TickContext invariant catches replay-layer bugs =====


def test_invariant_catches_replay_bug_via_monkey_patch(
    tmp_path: Path,
) -> None:
    """If the replay layer were buggy and emitted a snapshot with
    snapshot_at_ms >= now_ms, the TickContext.__post_init__ check is
    the second line of defence. This test deliberately patches
    market_state_at to return a future-dated snapshot and verifies
    the harness raises ValueError.

    A real-world version of this would be a regression where someone
    edits replay.py's filter to <= now_ms instead of < now_ms. Both
    layers acting catches it.
    """
    events_db = _make_events_db(tmp_path)
    forecasts_db = _make_forecasts_db(tmp_path)
    settlements_db, series_fees_db = _seed_caches(tmp_path)

    class _Strat:
        def name(self) -> str:
            return "x"

        def on_tick(self, ctx: TickContext) -> list[TradeIntent]:
            return []

    inputs = HarnessInputs(
        strategy=_Strat(),
        config=BacktestConfig(
            cadence_seconds=1, fill_model="pessimistic",
            bankroll_cents=10000,
            max_position_pct_bankroll=0.10,
            max_total_exposure_pct=0.20,
            live_threshold=ThresholdSet(2.0, 5.0, 5, 95),
            shadow_threshold=ThresholdSet(1.2, 2.0, 3, 97),
            market_data_warmup_seconds=10,
        ),
        watchlist=(_TICKER,),
        start_ms=1_000_000,
        end_ms=1_001_000,
        events_db=events_db,
        forecasts_db=forecasts_db,
        settlements_db=settlements_db,
        series_fees_db=series_fees_db,
    )

    def _bad_market_state_at(*args, **kwargs):
        """Pretend the replay layer leaked a future-dated snapshot."""
        now_ms = kwargs["now_ms"]
        return MarketState(snapshots={
            _TICKER: TickerSnapshot(
                ticker=_TICKER,
                yes_bid_cents=40,
                yes_ask_cents=42,
                last_trade_price_cents=None,
                last_trade_at_ms=None,
                # Deliberately equal-to or greater-than now_ms.
                snapshot_at_ms=now_ms,
            ),
        })

    with mock.patch(
        "kalshi_bot.backtest.harness.market_state_at",
        side_effect=_bad_market_state_at,
    ):
        with pytest.raises(ValueError, match="lookahead-bias"):
            run(inputs)
