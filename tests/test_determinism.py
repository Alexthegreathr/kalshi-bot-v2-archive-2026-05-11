"""Byte-for-byte replay determinism test.

Per the brief: "running the same backtest twice on the same data
with the same config must produce byte-for-byte identical results
when serialized to JSON. This is non-negotiable."

The canonical-JSON normalization rules in ``backtest/result.py``
(``sort_keys=True``, 12-decimal float rounding, Decimal string-
ification, tuple-key flattening) take care of the platform/version
drift that would otherwise make raw byte equality fragile. This
suite verifies the harness produces the same BacktestResult object
twice in a row, then confirms the canonical JSON of those objects
is byte-identical.

If this test ever fails, the most likely culprit is one of:
  - unsorted iteration over a dict whose insertion order varies
    (Python 3.7+ preserves insertion order, but creation order may
    not be deterministic)
  - introduction of ``time.time()`` / ``random`` / OS-dependent
    state into the harness path
  - new fields added to a record dataclass without being included
    in ``to_json``'s recursion (would manifest as empty/missing
    structure rather than a byte mismatch — caught here by JSON
    inequality)
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from examples.mid_price_strategy import MidPriceStrategy
from examples.null_strategy import NullStrategy
from kalshi_bot.backtest.config import BacktestConfig, ThresholdSet
from kalshi_bot.backtest.harness import HarnessInputs, run
from kalshi_bot.backtest.result import to_json
from kalshi_bot.backtest.series_fees import SeriesFeeStore
from kalshi_bot.backtest.settlements import Settlement, SettlementsStore
from kalshi_bot.fees import SeriesFeeConfig


_TICKER = "KXHIGHNY-26APR27-T1"


# ===== fixture builders (identical setup invoked twice per test) =====


def _make_events_db(tmp_path: Path, *, suffix: str = "") -> Path:
    db = tmp_path / f"events{suffix}.db"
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


def _make_forecasts_db(tmp_path: Path, *, suffix: str = "") -> Path:
    db = tmp_path / f"forecasts{suffix}.db"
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


def _seed_caches(
    tmp_path: Path, *, suffix: str = "",
    settlement_result: str = "yes",
    settled_at_ms: int = 1_005_000,
) -> tuple[Path, Path]:
    settlements_db = tmp_path / f"settlements{suffix}.db"
    with SettlementsStore(settlements_db) as s:
        s.upsert(Settlement(
            ticker=_TICKER, series="KXHIGHNY",
            settled_at_ms=settled_at_ms,
            result=settlement_result,
            fetched_at_ms=settled_at_ms, source="test",
        ))
    series_fees_db = tmp_path / f"series_fees{suffix}.db"
    with SeriesFeeStore(series_fees_db) as s:
        s.upsert(SeriesFeeConfig(
            series_ticker="KXHIGHNY", fee_type="quadratic",
            fee_multiplier=1.0, base_rate=0.07,
            fetched_at_ms=0, source="test",
        ))
    return settlements_db, series_fees_db


def _config(
    *, max_pos_pct: float = 0.10, max_total_pct: float = 0.20
) -> BacktestConfig:
    return BacktestConfig(
        cadence_seconds=1,
        fill_model="pessimistic",
        bankroll_cents=10000,
        max_position_pct_bankroll=max_pos_pct,
        max_total_exposure_pct=max_total_pct,
        live_threshold=ThresholdSet(2.0, 5.0, 5, 95),
        shadow_threshold=ThresholdSet(0.5, 0.5, 3, 97),
        market_data_warmup_seconds=10,
    )


# ===== shared harness inputs builder =====


def _build_inputs(
    tmp_path: Path,
    *,
    suffix: str,
    strategy,  # type: ignore[no-untyped-def]
    plant_market_data: bool = False,
) -> HarnessInputs:
    events_db = _make_events_db(tmp_path, suffix=suffix)
    forecasts_db = _make_forecasts_db(tmp_path, suffix=suffix)
    settlements_db, series_fees_db = _seed_caches(tmp_path, suffix=suffix)
    if plant_market_data:
        # Bid/ask in warmup window.
        _insert_ticker_event(
            events_db, yes_bid="0.41", yes_ask="0.45",
            received_at=999_500,
        )
        # Trade in tick-2 window for the buy to fill.
        _insert_trade_event(
            events_db, yes_price="0.42", count="100.00",
            received_at=1_000_500,
        )
    return HarnessInputs(
        strategy=strategy,
        config=_config(),
        watchlist=(_TICKER,),
        start_ms=999_000,
        end_ms=1_005_000,
        events_db=events_db,
        forecasts_db=forecasts_db,
        settlements_db=settlements_db,
        series_fees_db=series_fees_db,
    )


# ===== determinism: NullStrategy =====


def test_null_strategy_run_twice_byte_identical(tmp_path: Path) -> None:
    """NullStrategy emits no intents; verify the empty-result JSON is
    byte-identical across runs."""
    a = run(_build_inputs(tmp_path, suffix="_a", strategy=NullStrategy()))
    b = run(_build_inputs(tmp_path, suffix="_b", strategy=NullStrategy()))
    assert to_json(a) == to_json(b)


# ===== determinism: MidPriceStrategy with fills + settlements =====


def test_mid_price_strategy_run_twice_byte_identical(
    tmp_path: Path,
) -> None:
    """The high-stakes test: MidPriceStrategy fills, holds a position,
    settles. Every code path of the harness participates. JSON must
    be byte-identical across runs."""
    a = run(_build_inputs(
        tmp_path, suffix="_a", strategy=MidPriceStrategy(),
        plant_market_data=True,
    ))
    b = run(_build_inputs(
        tmp_path, suffix="_b", strategy=MidPriceStrategy(),
        plant_market_data=True,
    ))
    json_a = to_json(a)
    json_b = to_json(b)
    assert json_a == json_b, (
        "MidPriceStrategy backtest JSON differs between runs — "
        "DETERMINISM VIOLATION. Diff:\n"
        f"length_a={len(json_a)} length_b={len(json_b)}"
    )


def test_mid_price_strategy_indented_json_also_byte_identical(
    tmp_path: Path,
) -> None:
    """The indent=2 form (used by report.py) must also be deterministic."""
    a = run(_build_inputs(
        tmp_path, suffix="_a", strategy=MidPriceStrategy(),
        plant_market_data=True,
    ))
    b = run(_build_inputs(
        tmp_path, suffix="_b", strategy=MidPriceStrategy(),
        plant_market_data=True,
    ))
    assert to_json(a, indent=2) == to_json(b, indent=2)


# ===== order preservation =====


def test_intent_order_preserved_across_runs(tmp_path: Path) -> None:
    """A strategy emits 2 intents per tick (BUY + SELL). The order
    in result.intents must match across runs — the harness must not
    re-sort intents."""
    a = run(_build_inputs(
        tmp_path, suffix="_a", strategy=MidPriceStrategy(),
        plant_market_data=True,
    ))
    b = run(_build_inputs(
        tmp_path, suffix="_b", strategy=MidPriceStrategy(),
        plant_market_data=True,
    ))
    a_directions = [r.intent.direction for r in a.intents]
    b_directions = [r.intent.direction for r in b.intents]
    assert a_directions == b_directions
    # Specifically: pairs of (buy, sell) per tick that emitted both.
    a_prices = [r.intent.limit_price_cents for r in a.intents]
    b_prices = [r.intent.limit_price_cents for r in b.intents]
    assert a_prices == b_prices


# ===== settlement chronology =====


def test_settlement_order_is_chronological_and_stable(
    tmp_path: Path,
) -> None:
    """A run with multiple settlements at distinct times must emit
    them in chronological order. Re-running produces the same order.

    We don't have a multi-ticker MidPriceStrategy fixture handy, so
    we construct a minimal scenario with two open positions on
    different tickers, both settling in-window.
    """

    class _TwoTickerOpener:
        """Open positions on two correlated tickers on tick 1."""

        def __init__(self) -> None:
            self._fired = False

        def name(self) -> str:
            return "two-ticker"

        def on_tick(self, ctx):  # type: ignore[no-untyped-def]
            from kalshi_bot.strategy import TradeIntent

            if self._fired:
                return []
            self._fired = True
            return [
                TradeIntent(
                    ticker="KXHIGHNY-26APR27-A", side="yes",
                    direction="buy", size_contracts=1,
                    limit_price_cents=42,
                    model_probability=0.99, reason="open A",
                ),
                TradeIntent(
                    ticker="KXHIGHNY-26APR27-B", side="yes",
                    direction="buy", size_contracts=1,
                    limit_price_cents=42,
                    model_probability=0.99, reason="open B",
                ),
            ]

    def _build(tmp_path: Path, suffix: str) -> HarnessInputs:
        events_db = _make_events_db(tmp_path, suffix=suffix)
        forecasts_db = _make_forecasts_db(tmp_path, suffix=suffix)

        # Both tickers have ticker events + a fill-crossing trade.
        for ticker in ("KXHIGHNY-26APR27-A", "KXHIGHNY-26APR27-B"):
            payload = {
                "type": "ticker",
                "msg": {
                    "market_ticker": ticker,
                    "yes_bid_dollars": "0.41",
                    "yes_ask_dollars": "0.43",
                },
            }
            with sqlite3.connect(events_db) as conn:
                conn.execute(
                    "INSERT INTO events(channel, ticker, payload_json, "
                    "received_at) VALUES (?, ?, ?, ?)",
                    ("ticker", ticker, json.dumps(payload), 999_500),
                )
            payload_t = {
                "type": "trade",
                "msg": {
                    "market_ticker": ticker,
                    "yes_price_dollars": "0.42",
                    "count_fp": "100.00", "taker_side": "yes",
                },
            }
            # Trade in tick-1 window (999_000, 1_000_000] so the
            # strategy's tick-1 buy intents fill.
            with sqlite3.connect(events_db) as conn:
                conn.execute(
                    "INSERT INTO events(channel, ticker, payload_json, "
                    "received_at) VALUES (?, ?, ?, ?)",
                    ("trade", ticker, json.dumps(payload_t), 999_700),
                )

        # Settlements at distinct times.
        settlements_db = tmp_path / f"settlements{suffix}.db"
        with SettlementsStore(settlements_db) as s:
            s.upsert(Settlement(
                ticker="KXHIGHNY-26APR27-B", series="KXHIGHNY",
                settled_at_ms=1_004_000, result="yes",  # earlier
                fetched_at_ms=0, source="test",
            ))
            s.upsert(Settlement(
                ticker="KXHIGHNY-26APR27-A", series="KXHIGHNY",
                settled_at_ms=1_004_500, result="no",  # later
                fetched_at_ms=0, source="test",
            ))
        series_fees_db = tmp_path / f"series_fees{suffix}.db"
        with SeriesFeeStore(series_fees_db) as s:
            s.upsert(SeriesFeeConfig(
                series_ticker="KXHIGHNY", fee_type="quadratic",
                fee_multiplier=1.0, base_rate=0.07,
                fetched_at_ms=0, source="test",
            ))
        return HarnessInputs(
            strategy=_TwoTickerOpener(),
            config=_config(max_pos_pct=0.50, max_total_pct=1.0),
            watchlist=(
                "KXHIGHNY-26APR27-A", "KXHIGHNY-26APR27-B",
            ),
            start_ms=999_000,
            end_ms=1_005_000,
            events_db=events_db,
            forecasts_db=forecasts_db,
            settlements_db=settlements_db,
            series_fees_db=series_fees_db,
        )

    a = run(_build(tmp_path, suffix="_a"))
    b = run(_build(tmp_path, suffix="_b"))
    # Two settlements expected, in chronological order
    # (settled_at_ms=1_004_000 < 1_004_500).
    assert len(a.settlements) == 2
    assert a.settlements[0].settled_at_ms < a.settlements[1].settled_at_ms
    # And the order matches across runs.
    assert (
        [s.settled_at_ms for s in a.settlements]
        == [s.settled_at_ms for s in b.settlements]
    )
    assert (
        [s.ticker for s in a.settlements]
        == [s.ticker for s in b.settlements]
    )
    # And the JSON is byte-identical.
    assert to_json(a) == to_json(b)


# ===== sentinel: replay_seed.txt is the no-randomness contract =====


def test_no_randomness_means_seed_file_is_advisory(
    tmp_path: Path,
) -> None:
    """The replay_seed.txt file is meant to record any random seeds
    used by the harness. Phase 3a uses NO randomness, so the file is
    a static advisory message. The determinism contract relies on
    this — if anyone ever adds random.choice() or similar, this test
    won't catch it directly, but the byte-for-byte tests above
    will fail."""
    from kalshi_bot.backtest.report import write_report

    a = run(_build_inputs(tmp_path, suffix="_a", strategy=NullStrategy()))
    out_dir = tmp_path / "report_a"
    write_report(a, out_dir)
    seed_file = (out_dir / "replay_seed.txt").read_text()
    assert "no random seeds" in seed_file
