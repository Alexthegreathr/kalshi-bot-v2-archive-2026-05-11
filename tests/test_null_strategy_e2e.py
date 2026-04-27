"""End-to-end test for examples.null_strategy.NullStrategy.

The harness must produce zero of everything when the strategy
returns no intents. Verifies wiring all the way from BacktestConfig
load through report.write_report.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from examples.null_strategy import NullStrategy
from kalshi_bot.backtest.config import BacktestConfig, ThresholdSet
from kalshi_bot.backtest.harness import HarnessInputs, run
from kalshi_bot.backtest.report import write_report
from kalshi_bot.backtest.series_fees import SeriesFeeStore
from kalshi_bot.backtest.settlements import Settlement, SettlementsStore
from kalshi_bot.fees import SeriesFeeConfig
from kalshi_bot.metrics import (
    compute_brier,
    compute_calibration,
    compute_fee_drag,
    compute_max_drawdown,
    compute_pnl,
)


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


def _seed_settlement(db: Path, ticker: str) -> None:
    with SettlementsStore(db) as s:
        s.upsert(Settlement(
            ticker=ticker, series=ticker.split("-", 1)[0],
            settled_at_ms=1_005_000, result="yes",
            fetched_at_ms=1_005_000, source="test",
        ))


def _seed_fees(db: Path) -> None:
    with SeriesFeeStore(db) as s:
        s.upsert(SeriesFeeConfig(
            series_ticker="KXHIGHNY", fee_type="quadratic",
            fee_multiplier=1.0, base_rate=0.07,
            fetched_at_ms=0, source="test",
        ))


def _config() -> BacktestConfig:
    return BacktestConfig(
        cadence_seconds=1, fill_model="pessimistic",
        bankroll_cents=10000,
        max_position_pct_bankroll=0.10,
        max_total_exposure_pct=0.20,
        live_threshold=ThresholdSet(2.0, 5.0, 5, 95),
        shadow_threshold=ThresholdSet(1.2, 2.0, 3, 97),
    )


@pytest.fixture
def inputs(tmp_path: Path) -> HarnessInputs:
    events_db = _make_events_db(tmp_path)
    forecasts_db = _make_forecasts_db(tmp_path)
    settlements_db = tmp_path / "settlements.db"
    series_fees_db = tmp_path / "series_fees.db"
    _seed_settlement(settlements_db, "KXHIGHNY-26APR27-T1")
    _seed_fees(series_fees_db)
    return HarnessInputs(
        strategy=NullStrategy(),
        config=_config(),
        watchlist=("KXHIGHNY-26APR27-T1",),
        start_ms=1_000_000,
        end_ms=1_010_000,
        events_db=events_db,
        forecasts_db=forecasts_db,
        settlements_db=settlements_db,
        series_fees_db=series_fees_db,
    )


# ===== zero-everything contract =====


def test_null_strategy_produces_zero_intents(inputs: HarnessInputs) -> None:
    result = run(inputs)
    assert result.intents == ()


def test_null_strategy_produces_zero_fills(inputs: HarnessInputs) -> None:
    result = run(inputs)
    assert result.fills == ()


def test_null_strategy_produces_zero_settlements(
    inputs: HarnessInputs,
) -> None:
    """Even though the watchlist ticker settled inside the window,
    NullStrategy never opened a position — so _drain_settlements_due
    has nothing to log. Settlements list is empty, by design."""
    result = run(inputs)
    assert result.settlements == ()


def test_null_strategy_portfolio_unchanged(inputs: HarnessInputs) -> None:
    result = run(inputs)
    assert result.final_portfolio.cash_cents == 10000
    assert result.final_portfolio.realized_pnl_cents == 0
    assert result.final_portfolio.bankroll_cents == 10000
    assert result.final_portfolio.positions == {}


def test_null_strategy_metrics_all_zero(inputs: HarnessInputs) -> None:
    result = run(inputs)
    pnl = compute_pnl(result)
    assert pnl.gross_pnl_cents == 0
    assert pnl.fees_paid_cents == 0
    assert pnl.net_pnl_cents == 0

    drag = compute_fee_drag(result)
    assert drag.total_fees_cents == 0
    assert drag.drag_pct == 0.0

    cal = compute_calibration(result)
    assert all(b.n_trades == 0 for b in cal.live)

    brier = compute_brier(result)
    assert brier.live_n == 0

    dd = compute_max_drawdown(result)
    assert dd.curve == []
    assert dd.max_drawdown_cents == 0


# ===== report writing =====


def test_null_strategy_report_writes_all_files(
    tmp_path: Path, inputs: HarnessInputs
) -> None:
    result = run(inputs)
    out_dir = tmp_path / "report"
    write_report(result, out_dir)
    assert (out_dir / "result.json").exists()
    assert (out_dir / "summary.md").exists()
    assert (out_dir / "config.yaml").exists()
    assert (out_dir / "replay_seed.txt").exists()


def test_null_strategy_result_json_is_valid(
    tmp_path: Path, inputs: HarnessInputs
) -> None:
    result = run(inputs)
    out_dir = tmp_path / "report"
    write_report(result, out_dir)
    parsed = json.loads((out_dir / "result.json").read_text())
    assert parsed["strategy_name"] == "NullStrategy"
    assert parsed["intents"] == []
    assert parsed["fills"] == []
    assert parsed["settlements"] == []


def test_null_strategy_summary_has_expected_sections(
    tmp_path: Path, inputs: HarnessInputs
) -> None:
    result = run(inputs)
    out_dir = tmp_path / "report"
    write_report(result, out_dir)
    summary = (out_dir / "summary.md").read_text()
    assert "# Backtest report — NullStrategy" in summary
    assert "## Headline P&L" in summary
    assert "## Fee drag" in summary
    assert "## Calibration" in summary
    assert "## Drawdown" in summary
    # Net P&L is zero on NullStrategy.
    assert "**net_pnl: 0¢**" in summary


def test_null_strategy_replay_seed_is_empty_message(
    tmp_path: Path, inputs: HarnessInputs
) -> None:
    result = run(inputs)
    out_dir = tmp_path / "report"
    write_report(result, out_dir)
    seed = (out_dir / "replay_seed.txt").read_text()
    assert "no random seeds" in seed
