"""Tests for kalshi_bot.backtest.replay.

Coverage:
  - dollar-string-to-cents parser (valid, edge cases, malformed)
  - load_market_data: filters channel + watchlist + time window,
    deterministic ordering by (received_at, id)
  - load_forecast_rows: time-window filter, deterministic ordering
  - market_state_at: strict-less-than filter, top-of-book per ticker,
    last-trade-per-ticker, latest per (ticker, channel) wins
  - forecast_state_at: latest-per-key wins, strict-less-than filter
  - End-to-end against an in-memory fixture DB that mirrors the real
    schema.
"""

from __future__ import annotations

import json
import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest

from kalshi_bot.backtest.replay import (
    ForecastRow,
    TickerUpdate,
    TradeEvent,
    _dollars_str_to_cents,
    forecast_state_at,
    load_forecast_rows,
    load_market_data,
    market_state_at,
)


# ===== dollar-string parsing =====


@pytest.mark.parametrize(
    "value,expected",
    [
        ("0.4100", 41),
        ("0.0100", 1),
        ("0.9900", 99),
        ("0.5000", 50),
        ("0.5", 50),  # tolerant of fewer decimals
    ],
)
def test_dollars_str_to_cents_valid(value: str, expected: int) -> None:
    assert _dollars_str_to_cents(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "0.0000",  # 0 cents = no resting order
        "1.0000",  # 100 cents = no resting order on ask
        "1.5000",  # out of range
        "-0.0100",  # negative
        "",
        None,
        "garbage",
        {"not": "a string"},
    ],
)
def test_dollars_str_to_cents_invalid_or_sentinel(value: object) -> None:
    assert _dollars_str_to_cents(value) is None  # type: ignore[arg-type]


# ===== fixture DB builders =====


def _make_events_db(tmp_path: Path) -> Path:
    """Build a tiny events_prod.db-shaped DB for replay tests."""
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


def _insert_ticker(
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


def _insert_trade(
    db: Path,
    *,
    ticker: str,
    yes_price: str,
    count: str,
    taker_side: str,
    received_at: int,
) -> None:
    payload = {
        "type": "trade",
        "msg": {
            "market_ticker": ticker,
            "yes_price_dollars": yes_price,
            "count_fp": count,
            "taker_side": taker_side,
        },
    }
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO events(channel, ticker, payload_json, received_at) "
            "VALUES (?, ?, ?, ?)",
            ("trade", ticker, json.dumps(payload), received_at),
        )


def _insert_orderbook_delta(
    db: Path,
    *,
    ticker: str,
    received_at: int,
) -> None:
    """Insert an orderbook_delta — replay must IGNORE these per Q4 design."""
    payload = {
        "type": "orderbook_delta",
        "msg": {"market_ticker": ticker, "delta_fp": "5.00"},
    }
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO events(channel, ticker, payload_json, received_at) "
            "VALUES (?, ?, ?, ?)",
            ("orderbook_delta", ticker, json.dumps(payload), received_at),
        )


# ===== load_market_data =====


def test_load_market_data_returns_only_ticker_and_trade(tmp_path: Path) -> None:
    db = _make_events_db(tmp_path)
    _insert_ticker(db, ticker="A", yes_bid="0.41", yes_ask="0.43", received_at=1000)
    _insert_orderbook_delta(db, ticker="A", received_at=1100)
    _insert_trade(db, ticker="A", yes_price="0.42", count="3.00",
                  taker_side="yes", received_at=1200)

    tickers, trades = load_market_data(
        events_db=db, watchlist=["A"], start_ms=0, end_ms=10_000
    )
    assert len(tickers) == 1
    assert len(trades) == 1
    assert tickers[0].yes_bid_cents == 41
    assert tickers[0].yes_ask_cents == 43
    assert trades[0].yes_price_cents == 42
    assert trades[0].contracts_fp == Decimal("3.00")
    assert trades[0].taker_side == "yes"


def test_load_market_data_filters_to_watchlist(tmp_path: Path) -> None:
    db = _make_events_db(tmp_path)
    _insert_ticker(db, ticker="A", yes_bid="0.50", yes_ask="0.52", received_at=1000)
    _insert_ticker(db, ticker="B", yes_bid="0.10", yes_ask="0.12", received_at=1000)

    tickers, _ = load_market_data(
        events_db=db, watchlist=["A"], start_ms=0, end_ms=10_000
    )
    assert {t.ticker for t in tickers} == {"A"}


def test_load_market_data_filters_to_time_window(tmp_path: Path) -> None:
    db = _make_events_db(tmp_path)
    _insert_ticker(db, ticker="A", yes_bid="0.50", yes_ask="0.52", received_at=500)
    _insert_ticker(db, ticker="A", yes_bid="0.51", yes_ask="0.53", received_at=1500)
    _insert_ticker(db, ticker="A", yes_bid="0.52", yes_ask="0.54", received_at=2500)

    tickers, _ = load_market_data(
        events_db=db, watchlist=["A"], start_ms=1000, end_ms=2000
    )
    assert len(tickers) == 1
    assert tickers[0].yes_bid_cents == 51


def test_load_market_data_orders_by_received_at_then_id(tmp_path: Path) -> None:
    """Ties on received_at must break by id for determinism."""
    db = _make_events_db(tmp_path)
    _insert_ticker(db, ticker="A", yes_bid="0.40", yes_ask="0.42", received_at=1000)
    _insert_ticker(db, ticker="A", yes_bid="0.41", yes_ask="0.43", received_at=1000)
    _insert_ticker(db, ticker="A", yes_bid="0.42", yes_ask="0.44", received_at=1000)

    tickers, _ = load_market_data(
        events_db=db, watchlist=["A"], start_ms=0, end_ms=10_000
    )
    bids = [t.yes_bid_cents for t in tickers]
    assert bids == [40, 41, 42]
    ids = [t.event_id for t in tickers]
    assert ids == sorted(ids)


def test_load_market_data_handles_zero_bid_as_none(tmp_path: Path) -> None:
    """yes_bid=0.0000 means 'no bid resting' — must come back as None."""
    db = _make_events_db(tmp_path)
    _insert_ticker(db, ticker="A", yes_bid="0.0000", yes_ask="0.43", received_at=1000)

    tickers, _ = load_market_data(
        events_db=db, watchlist=["A"], start_ms=0, end_ms=10_000
    )
    assert tickers[0].yes_bid_cents is None
    assert tickers[0].yes_ask_cents == 43


def test_load_market_data_skips_malformed_payload(tmp_path: Path) -> None:
    db = _make_events_db(tmp_path)
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO events(channel, ticker, payload_json, received_at) "
            "VALUES ('ticker', 'A', 'not-json', 1000)"
        )
    tickers, _ = load_market_data(
        events_db=db, watchlist=["A"], start_ms=0, end_ms=10_000
    )
    assert tickers == []


def test_load_market_data_empty_watchlist(tmp_path: Path) -> None:
    db = _make_events_db(tmp_path)
    _insert_ticker(db, ticker="A", yes_bid="0.41", yes_ask="0.43", received_at=1000)
    tickers, trades = load_market_data(
        events_db=db, watchlist=[], start_ms=0, end_ms=10_000
    )
    assert tickers == [] and trades == []


def test_load_market_data_missing_db_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_market_data(
            events_db=tmp_path / "absent.db",
            watchlist=["A"],
            start_ms=0,
            end_ms=10_000,
        )


# ===== market_state_at =====


def _u(
    ticker: str,
    bid: int | None,
    ask: int | None,
    received_at: int,
    event_id: int,
) -> TickerUpdate:
    return TickerUpdate(
        received_at_ms=received_at,
        event_id=event_id,
        ticker=ticker,
        yes_bid_cents=bid,
        yes_ask_cents=ask,
    )


def _t(
    ticker: str,
    price: int,
    received_at: int,
    event_id: int,
    contracts: str = "1.00",
    taker_side: str = "yes",
) -> TradeEvent:
    return TradeEvent(
        received_at_ms=received_at,
        event_id=event_id,
        ticker=ticker,
        yes_price_cents=price,
        contracts_fp=Decimal(contracts),
        taker_side=taker_side,
    )


def test_market_state_at_picks_latest_ticker_update_per_ticker() -> None:
    updates = [
        _u("A", 40, 42, received_at=1000, event_id=1),
        _u("A", 41, 43, received_at=2000, event_id=2),
        _u("B", 10, 12, received_at=2500, event_id=3),
    ]
    ms = market_state_at(updates, [], watchlist=["A", "B"], now_ms=3000)
    assert ms.snapshots["A"].yes_bid_cents == 41
    assert ms.snapshots["A"].yes_ask_cents == 43
    assert ms.snapshots["B"].yes_bid_cents == 10


def test_market_state_at_excludes_events_at_now_ms() -> None:
    """The lookahead invariant: ts == now_ms is excluded."""
    updates = [
        _u("A", 40, 42, received_at=1000, event_id=1),
        _u("A", 99, 99, received_at=3000, event_id=2),  # right at now_ms
    ]
    ms = market_state_at(updates, [], watchlist=["A"], now_ms=3000)
    assert ms.snapshots["A"].yes_bid_cents == 40


def test_market_state_at_excludes_events_after_now_ms() -> None:
    updates = [
        _u("A", 40, 42, received_at=1000, event_id=1),
        _u("A", 99, 99, received_at=4000, event_id=2),
    ]
    ms = market_state_at(updates, [], watchlist=["A"], now_ms=3000)
    assert ms.snapshots["A"].yes_bid_cents == 40


def test_market_state_at_records_last_trade() -> None:
    updates = [_u("A", 40, 42, received_at=1000, event_id=1)]
    trades = [
        _t("A", 41, received_at=1500, event_id=2),
        _t("A", 42, received_at=2000, event_id=3),
    ]
    ms = market_state_at(updates, trades, watchlist=["A"], now_ms=3000)
    snap = ms.snapshots["A"]
    assert snap.last_trade_price_cents == 42
    assert snap.last_trade_at_ms == 2000
    assert snap.snapshot_at_ms == 2000  # max(ticker_ts, trade_ts)


def test_market_state_at_omits_tickers_with_no_data() -> None:
    """A ticker on the watchlist with no events yet is absent from
    snapshots — the strategy can detect this with `ticker not in snapshots`."""
    ms = market_state_at([], [], watchlist=["A", "B"], now_ms=1000)
    assert ms.snapshots == {}


def test_market_state_at_ignores_tickers_outside_watchlist() -> None:
    updates = [
        _u("A", 40, 42, received_at=1000, event_id=1),
        _u("Z", 10, 12, received_at=1500, event_id=2),
    ]
    ms = market_state_at(updates, [], watchlist=["A"], now_ms=2000)
    assert "Z" not in ms.snapshots


# ===== load_forecast_rows + forecast_state_at =====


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


def _insert_forecast(
    db: Path,
    *,
    fetched_at: int,
    model: str,
    target_date: str,
    target_hour: int | None,
    variable: str,
    value: float,
) -> None:
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO forecasts(fetched_at, model, target_date, "
            "target_hour, variable, value, forecast_horizon_hours) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (fetched_at, model, target_date, target_hour, variable, value, 0),
        )


def test_load_forecast_rows_filters_time_window(tmp_path: Path) -> None:
    db = _make_forecasts_db(tmp_path)
    _insert_forecast(db, fetched_at=500, model="g", target_date="d",
                     target_hour=None, variable="t_max", value=60.0)
    _insert_forecast(db, fetched_at=1500, model="g", target_date="d",
                     target_hour=None, variable="t_max", value=66.0)
    _insert_forecast(db, fetched_at=2500, model="g", target_date="d",
                     target_hour=None, variable="t_max", value=68.0)

    rows = load_forecast_rows(
        forecasts_db=db, start_ms=1000, end_ms=2000
    )
    assert [r.value for r in rows] == [66.0]


def test_forecast_state_at_picks_latest_per_key() -> None:
    rows = [
        ForecastRow(fetched_at_ms=1000, row_id=1, model="g", target_date="d",
                    target_hour=None, variable="t_max", value=60.0),
        ForecastRow(fetched_at_ms=2000, row_id=2, model="g", target_date="d",
                    target_hour=None, variable="t_max", value=66.0),  # newer for same key
        ForecastRow(fetched_at_ms=1500, row_id=3, model="e", target_date="d",
                    target_hour=None, variable="t_max", value=64.0),
    ]
    fs = forecast_state_at(rows, now_ms=3000)
    assert fs.forecasts[("g", "d", None, "t_max")] == 66.0
    assert fs.forecasts[("e", "d", None, "t_max")] == 64.0
    assert fs.latest_fetched_at_ms == 2000


def test_forecast_state_at_excludes_at_or_after_now_ms() -> None:
    rows = [
        ForecastRow(fetched_at_ms=1000, row_id=1, model="g", target_date="d",
                    target_hour=None, variable="t_max", value=60.0),
        ForecastRow(fetched_at_ms=2000, row_id=2, model="g", target_date="d",
                    target_hour=None, variable="t_max", value=66.0),  # equals now_ms
        ForecastRow(fetched_at_ms=3000, row_id=3, model="g", target_date="d",
                    target_hour=None, variable="t_max", value=70.0),
    ]
    fs = forecast_state_at(rows, now_ms=2000)
    assert fs.forecasts[("g", "d", None, "t_max")] == 60.0
    assert fs.latest_fetched_at_ms == 1000


def test_forecast_state_at_empty_returns_none_watermark() -> None:
    fs = forecast_state_at([], now_ms=1000)
    assert fs.forecasts == {}
    assert fs.latest_fetched_at_ms is None


# ===== effective_lead_time_hours wiring =====
#
# Phase 3c-iii closing-task regression: TickContext.forecast_state must
# carry the lead time from the underlying row so Phase 3d strategies
# can enforce lead-time discipline. Two row sources need to round-trip
# correctly:
#   - 'live'     — per-row computed lead (target − fetched in NY local)
#   - 'backfill' — fixed 18 h tag from the Phase 3c-iii backfill
#
# The harness's loader-and-reducer chain
# (load_forecast_rows → forecast_state_at) must surface both.


def _make_forecasts_db_with_lead(tmp_path: Path) -> Path:
    """Schema matching post-Phase-3c-iii ``forecasts_prod.db``: source
    column + effective_lead_time_hours column."""
    db = tmp_path / "forecasts_post_3c_iii.db"
    conn = sqlite3.connect(db)
    conn.execute("""
        CREATE TABLE forecasts (
            id                          INTEGER PRIMARY KEY AUTOINCREMENT,
            fetched_at                  INTEGER NOT NULL,
            model                       TEXT NOT NULL,
            target_date                 TEXT NOT NULL,
            target_hour                 INTEGER,
            variable                    TEXT NOT NULL,
            value                       REAL NOT NULL,
            forecast_horizon_hours      INTEGER NOT NULL,
            source                      TEXT NOT NULL DEFAULT 'live',
            effective_lead_time_hours   INTEGER
        )
    """)
    conn.commit()
    return db


def _insert_forecast_with_lead(
    db: Path, *, fetched_at: int, model: str, target_date: str,
    target_hour: int | None, value: float, source: str,
    effective_lead_time_hours: int | None,
    variable: str = "temperature_2m",
) -> None:
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO forecasts (fetched_at, model, target_date, "
            "target_hour, variable, value, forecast_horizon_hours, "
            "source, effective_lead_time_hours) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (fetched_at, model, target_date, target_hour, variable,
             value, 0, source, effective_lead_time_hours),
        )


def test_load_forecast_rows_carries_lead_time_for_live_and_backfill(
    tmp_path: Path,
) -> None:
    """Loader round-trips effective_lead_time_hours for both sources."""
    db = _make_forecasts_db_with_lead(tmp_path)
    _insert_forecast_with_lead(
        db, fetched_at=1000, model="gfs_seamless",
        target_date="2026-04-26", target_hour=12, value=58.1,
        source="live", effective_lead_time_hours=24,
    )
    _insert_forecast_with_lead(
        db, fetched_at=9000, model="gfs_seamless",
        target_date="2026-04-26", target_hour=12, value=58.1,
        source="backfill", effective_lead_time_hours=18,
    )
    rows = load_forecast_rows(
        forecasts_db=db, start_ms=0, end_ms=10_000,
    )
    assert len(rows) == 2
    by_fetch = {r.fetched_at_ms: r for r in rows}
    assert by_fetch[1000].effective_lead_time_hours == 24
    assert by_fetch[9000].effective_lead_time_hours == 18


def test_load_forecast_rows_handles_pre_3c_iii_schema(
    tmp_path: Path,
) -> None:
    """Pre-Phase-3c-iii fixtures lack the column entirely. The loader
    must keep working and set effective_lead_time_hours=None on every
    row, not raise."""
    db = _make_forecasts_db(tmp_path)  # legacy fixture without column
    _insert_forecast(
        db, fetched_at=1000, model="g", target_date="d",
        target_hour=None, variable="t_max", value=60.0,
    )
    rows = load_forecast_rows(
        forecasts_db=db, start_ms=0, end_ms=10_000,
    )
    assert len(rows) == 1
    assert rows[0].effective_lead_time_hours is None


def test_forecast_state_at_carries_lead_for_winning_row() -> None:
    """The reducer must surface the lead time of the row that wins
    the (fetched_at, row_id) tiebreak — not aggregate or pick from a
    different fetch."""
    rows = [
        ForecastRow(
            fetched_at_ms=1000, row_id=1, model="g", target_date="d",
            target_hour=12, variable="t", value=50.0,
            effective_lead_time_hours=48,  # older fetch, larger lead
        ),
        ForecastRow(
            fetched_at_ms=2000, row_id=2, model="g", target_date="d",
            target_hour=12, variable="t", value=51.0,
            effective_lead_time_hours=24,  # newer fetch, shorter lead
        ),
    ]
    fs = forecast_state_at(rows, now_ms=3000)
    key = ("g", "d", 12, "t")
    assert fs.forecasts[key] == 51.0
    assert fs.lead_times[key] == 24


def test_forecast_state_at_carries_lead_for_both_sources() -> None:
    """Mixed live + backfill input: each row's lead survives to its
    own key. Two different keys → two different lead values."""
    rows = [
        ForecastRow(  # live, hourly, computed lead
            fetched_at_ms=1000, row_id=1, model="gfs_seamless",
            target_date="2026-04-26", target_hour=12,
            variable="temperature_2m", value=58.1,
            effective_lead_time_hours=24,
        ),
        ForecastRow(  # backfill, daily-max, fixed lead
            fetched_at_ms=2000, row_id=2, model="gfs_seamless",
            target_date="2026-04-26", target_hour=None,
            variable="temperature_2m_max", value=58.5,
            effective_lead_time_hours=18,
        ),
    ]
    fs = forecast_state_at(rows, now_ms=3000)
    assert fs.lead_times[
        ("gfs_seamless", "2026-04-26", 12, "temperature_2m")
    ] == 24
    assert fs.lead_times[
        ("gfs_seamless", "2026-04-26", None, "temperature_2m_max")
    ] == 18


def test_forecast_state_at_lead_time_none_when_absent() -> None:
    """Row source predates the lead-time backfill → state surfaces
    None, not raises. Strategies opt to filter or use anyway."""
    rows = [
        ForecastRow(
            fetched_at_ms=1000, row_id=1, model="g", target_date="d",
            target_hour=12, variable="t", value=50.0,
            effective_lead_time_hours=None,
        ),
    ]
    fs = forecast_state_at(rows, now_ms=2000)
    assert fs.forecasts[("g", "d", 12, "t")] == 50.0
    assert fs.lead_times[("g", "d", 12, "t")] is None


def test_forecast_state_at_round_trips_lead_through_db_load(
    tmp_path: Path,
) -> None:
    """End-to-end: write rows with both sources to a DB, load, reduce,
    verify both leads survive the entire harness pipeline."""
    db = _make_forecasts_db_with_lead(tmp_path)
    _insert_forecast_with_lead(
        db, fetched_at=1000, model="ecmwf_ifs025",
        target_date="2026-04-26", target_hour=12, value=58.0,
        source="live", effective_lead_time_hours=30,
    )
    _insert_forecast_with_lead(
        db, fetched_at=2000, model="ecmwf_ifs025",
        target_date="2026-02-15", target_hour=12, value=40.0,
        source="backfill", effective_lead_time_hours=18,
    )
    rows = load_forecast_rows(
        forecasts_db=db, start_ms=0, end_ms=10_000,
    )
    fs = forecast_state_at(rows, now_ms=10_000)
    assert fs.lead_times[
        ("ecmwf_ifs025", "2026-04-26", 12, "temperature_2m")
    ] == 30
    assert fs.lead_times[
        ("ecmwf_ifs025", "2026-02-15", 12, "temperature_2m")
    ] == 18
