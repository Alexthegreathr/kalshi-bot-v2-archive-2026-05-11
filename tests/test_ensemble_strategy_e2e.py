"""End-to-end test for examples.ensemble_strategy.EnsembleStrategy.

Drives the full Phase 3a harness with a synthetic event tape and
forecast snapshot, then verifies:

  - The strategy emits a deterministic buy intent at the expected
    limit price with the expected ``model_probability``.
  - The intent is classified ``live`` or ``shadow_only`` per the
    threshold logic the harness owns.
  - The fill simulator turns a crossing trade into a fill at the
    limit price.
  - A settlement on the held position emits the expected
    ``SettlementRecord``.
  - The whole run is byte-for-byte deterministic across two
    invocations on the same fixture.

This isolates regressions to the strategy <-> harness boundary.
Pure-strategy logic is covered in ``test_ensemble_strategy.py``;
pure-math is covered in ``test_ensemble_math.py``.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from examples.ensemble_strategy import EnsembleStrategy
from kalshi_bot.backtest.config import BacktestConfig, ThresholdSet
from kalshi_bot.backtest.harness import HarnessInputs, run
from kalshi_bot.backtest.series_fees import SeriesFeeStore
from kalshi_bot.backtest.settlements import Settlement, SettlementsStore
from kalshi_bot.fees import SeriesFeeConfig


_TICKER = "KXHIGHNY-26APR27-T58"  # threshold ≥ 59°F
_NY_TZ = ZoneInfo("America/New_York")


# ===== fixture builders =====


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
    """Forecast DB schema with the post-3c-iii ``effective_lead_time_hours``
    column. EnsembleStrategy abstains on rows whose lead time it can't
    verify, so the column must be present and populated for the e2e
    test to actually exercise the strategy's decision path."""
    db = tmp_path / "forecasts.db"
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


def _insert_ticker_event(
    db: Path, *, yes_bid: str, yes_ask: str, received_at: int,
    ticker: str = _TICKER,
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
    db: Path, *, yes_price: str, count: str, received_at: int,
    ticker: str = _TICKER,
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


def _insert_forecast_row(
    db: Path,
    *,
    model: str,
    target_date: str,
    value: float,
    fetched_at: int,
    lead_time_hours: int = 18,
) -> None:
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO forecasts(fetched_at, model, target_date, "
            "target_hour, variable, value, forecast_horizon_hours, "
            "source, effective_lead_time_hours) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                fetched_at, model, target_date, None,
                "temperature_2m_max", value, lead_time_hours, "live",
                lead_time_hours,
            ),
        )


def _seed_settlement(
    db: Path, *, result: str, settled_at_ms: int,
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


def _config_loose() -> BacktestConfig:
    """Loose thresholds so a small edge gets through. The strategy's
    decision is what we want to exercise; threshold tuning is separate."""
    return BacktestConfig(
        cadence_seconds=60,
        fill_model="pessimistic",
        bankroll_cents=10_000,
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


def _ny_ms(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    dt = datetime(year, month, day, hour, minute, tzinfo=_NY_TZ)
    return int(dt.timestamp() * 1000)


# ===== fixture =====


@pytest.fixture
def inputs(tmp_path: Path) -> HarnessInputs:
    """A 3-tick (3-minute) backtest with:

      - Bid 30 / Ask 40 established at 09:59 NY local on 2026-04-27
      - Forecast ensemble centered on 70°F (T58 → ≥59°F is essentially
        certain → high model probability, large edge vs. ~35¢ market)
      - One trade at 39¢ in the second-tick window crosses our 39¢
        buy → fills 1 contract
      - Settlement YES at 23:00 NY local

    Confirms strategy → harness wiring with a clean, easily-reasoned
    pass.
    """
    events_db = _make_events_db(tmp_path)
    forecasts_db = _make_forecasts_db(tmp_path)
    settlements_db = tmp_path / "settlements.db"
    series_fees_db = tmp_path / "series_fees.db"

    target_date = "2026-04-27"
    fetched_at = _ny_ms(2026, 4, 26, 18)  # 18h before 12:00 NY → 18h lead

    # Establish a book BEFORE the first tick.
    book_ts = _ny_ms(2026, 4, 27, 9, 59) + 500
    _insert_ticker_event(
        events_db, yes_bid="0.30", yes_ask="0.40", received_at=book_ts,
    )

    # 4 ensemble members forecasting ~70°F — well above the T58 (≥59°F)
    # threshold. Spread is small, so σ stays low and model_p ≈ 1.
    for model, value in {
        "best_match": 70.0,
        "ecmwf_ifs025": 71.0,
        "icon_seamless": 70.5,
        "gem_seamless": 70.0,
    }.items():
        _insert_forecast_row(
            forecasts_db,
            model=model,
            target_date=target_date,
            value=value,
            fetched_at=fetched_at,
            lead_time_hours=18,
        )

    # Trade at 39¢ in the second-tick window (10:00:00 → 10:01:00).
    trade_ts = _ny_ms(2026, 4, 27, 10, 0) + 30_000
    _insert_trade_event(
        events_db, yes_price="0.39", count="50.00", received_at=trade_ts,
    )

    # Settlement at 23:00 NY → after the end of our 3-tick window so
    # the position survives to the end of the backtest. We slot
    # settlement INSIDE the backtest window so the harness applies it.
    settle_ts = _ny_ms(2026, 4, 27, 10, 2) + 1
    _seed_settlement(
        settlements_db, result="yes", settled_at_ms=settle_ts,
    )
    _seed_fees(series_fees_db)

    return HarnessInputs(
        strategy=EnsembleStrategy.from_params(base_sigma_f=2.0, k=1.0),
        config=_config_loose(),
        watchlist=(_TICKER,),
        start_ms=_ny_ms(2026, 4, 27, 10, 0),
        end_ms=_ny_ms(2026, 4, 27, 10, 3),
        events_db=events_db,
        forecasts_db=forecasts_db,
        settlements_db=settlements_db,
        series_fees_db=series_fees_db,
    )


# ===== strategy emits the right intents =====


class TestStrategyIntegration:
    def test_strategy_emits_buy_intent_at_ask_minus_one(
        self, inputs: HarnessInputs,
    ) -> None:
        result = run(inputs)
        # Three ticks, each emits one intent (stable book, in-window
        # forecast, before cutoff).
        intent_recs = [r for r in result.intents]
        assert len(intent_recs) == 3
        for rec in intent_recs:
            assert rec.intent.direction == "buy"
            assert rec.intent.side == "yes"
            assert rec.intent.size_contracts == 1
            assert rec.intent.limit_price_cents == 39

    def test_model_probability_is_above_market_mid(
        self, inputs: HarnessInputs,
    ) -> None:
        result = run(inputs)
        # μ ≈ 70.4, σ ≈ small → P(high ≥ 59) is essentially 1.
        for rec in result.intents:
            assert rec.intent.model_probability > 0.99

    def test_intents_pass_live_threshold(
        self, inputs: HarnessInputs,
    ) -> None:
        result = run(inputs)
        for rec in result.intents:
            assert rec.classification is not None
            assert rec.classification.category == "live"

    def test_buy_fills_against_crossing_trade(
        self, inputs: HarnessInputs,
    ) -> None:
        """Trade at 39¢ in tick-window 1 (the second tick at 10:01)
        crosses our 39¢ buy. At most one fill — subsequent ticks emit
        the same intent but no further trades cross 39¢."""
        result = run(inputs)
        assert len(result.fills) == 1
        fill = result.fills[0]
        assert fill.fill.fill_price_cents == 39
        assert fill.fill.filled_contracts == 1

    def test_settlement_record_emitted_for_held_yes_position(
        self, inputs: HarnessInputs,
    ) -> None:
        result = run(inputs)
        assert len(result.settlements) == 1
        sett = result.settlements[0]
        assert sett.ticker == _TICKER
        assert sett.side == "yes"
        assert sett.settlement_result == "yes"
        # 1 contract bought at 39¢, paid out at 100¢ → realized 61¢.
        assert sett.cost_basis_cents == 39
        assert sett.realized_pnl_cents == 61


# ===== determinism =====


class TestDeterminism:
    """Two runs of the same harness with the same fixture must produce
    identical results. This is the trust-layer invariant from Phase 3a
    and EnsembleStrategy must not break it."""

    def test_two_runs_produce_identical_intents(
        self, inputs: HarnessInputs,
    ) -> None:
        a = run(inputs)
        b = run(inputs)
        assert len(a.intents) == len(b.intents)
        for ra, rb in zip(a.intents, b.intents):
            assert ra.intent == rb.intent
            assert ra.tick_now_ms == rb.tick_now_ms
            assert ra.rejection_reason == rb.rejection_reason
            if ra.classification is not None:
                assert rb.classification is not None
                assert ra.classification.category == rb.classification.category

    def test_two_runs_produce_identical_fills(
        self, inputs: HarnessInputs,
    ) -> None:
        a = run(inputs)
        b = run(inputs)
        assert len(a.fills) == len(b.fills)
        for fa, fb in zip(a.fills, b.fills):
            assert fa.fill.fill_price_cents == fb.fill.fill_price_cents
            assert fa.fill.filled_contracts == fb.fill.filled_contracts


# ===== abstention paths through the harness =====


class TestAbstentionThroughHarness:
    """The harness records zero intents when the strategy abstains —
    no intent rows, no fills, no settlements (other than passive
    settlement records for the held position, which there isn't one
    of in the abstention case)."""

    def test_after_cutoff_emits_no_intents(
        self, tmp_path: Path,
    ) -> None:
        events_db = _make_events_db(tmp_path)
        forecasts_db = _make_forecasts_db(tmp_path)
        settlements_db = tmp_path / "settlements.db"
        series_fees_db = tmp_path / "series_fees.db"

        target_date = "2026-04-27"
        fetched_at = _ny_ms(2026, 4, 26, 18)
        for model, value in {
            "best_match": 70.0,
            "ecmwf_ifs025": 71.0,
            "icon_seamless": 70.5,
            "gem_seamless": 70.0,
        }.items():
            _insert_forecast_row(
                forecasts_db,
                model=model,
                target_date=target_date,
                value=value,
                fetched_at=fetched_at,
                lead_time_hours=18,
            )
        # Book established before backtest start.
        _insert_ticker_event(
            events_db, yes_bid="0.30", yes_ask="0.40",
            received_at=_ny_ms(2026, 4, 27, 14, 0) + 1,
        )
        _seed_settlement(
            settlements_db, result="yes",
            settled_at_ms=_ny_ms(2026, 4, 27, 23),
        )
        _seed_fees(series_fees_db)

        # Backtest window starts AT the cutoff so every tick is at or
        # after 14:00 NY → strategy abstains.
        inputs = HarnessInputs(
            strategy=EnsembleStrategy.from_params(
                base_sigma_f=2.0, k=1.0,
            ),
            config=_config_loose(),
            watchlist=(_TICKER,),
            start_ms=_ny_ms(2026, 4, 27, 14, 1),
            end_ms=_ny_ms(2026, 4, 27, 14, 3),
            events_db=events_db,
            forecasts_db=forecasts_db,
            settlements_db=settlements_db,
            series_fees_db=series_fees_db,
        )
        result = run(inputs)
        assert len(result.intents) == 0
        assert len(result.fills) == 0
