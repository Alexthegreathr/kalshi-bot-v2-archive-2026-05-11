"""Tests for scripts/backtest.py CLI assembly.

Covers the CLI's entry-point logic without spawning subprocesses:
  - ISO-8601 timestamp parsing
  - Strategy dynamic import via 'module:Class' notation
  - Demo-DB guard refuses to run silently
  - End-to-end run via main() with synthetic fixture data and a
    NullStrategy import path.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from unittest import mock

import pytest


# Importing the CLI module sets up sys.path; do that explicitly here.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

# Import after sys.path setup
from scripts import backtest as cli_module  # noqa: E402

from kalshi_bot.backtest.series_fees import SeriesFeeStore
from kalshi_bot.backtest.settlements import Settlement, SettlementsStore
from kalshi_bot.fees import SeriesFeeConfig


# ===== _parse_iso_to_ms =====


def test_parse_iso_z_suffix() -> None:
    """'2026-04-26T14:00:00Z' → epoch ms."""
    ms = cli_module._parse_iso_to_ms("2026-04-26T14:00:00Z")
    assert ms == 1777212000000  # 2026-04-26T14:00:00Z, verified via calendar.timegm


def test_parse_iso_offset_suffix() -> None:
    """'2026-04-26T14:00:00+00:00' should match 'Z' form."""
    ms_z = cli_module._parse_iso_to_ms("2026-04-26T14:00:00Z")
    ms_off = cli_module._parse_iso_to_ms("2026-04-26T14:00:00+00:00")
    assert ms_z == ms_off


def test_parse_iso_naive_assumes_utc() -> None:
    """Naive datetime → assume UTC (consistent with rest of codebase)."""
    ms = cli_module._parse_iso_to_ms("2026-04-26T14:00:00")
    assert ms == 1777212000000  # 2026-04-26T14:00:00Z, verified via calendar.timegm


def test_parse_iso_invalid_raises() -> None:
    with pytest.raises(ValueError):
        cli_module._parse_iso_to_ms("not-a-date")


# ===== _import_strategy =====


def test_import_strategy_loads_null_strategy() -> None:
    s = cli_module._import_strategy("examples.null_strategy:NullStrategy")
    assert s.name() == "NullStrategy"


def test_import_strategy_rejects_no_colon() -> None:
    with pytest.raises(SystemExit, match="module.path:ClassName"):
        cli_module._import_strategy("examples.null_strategy")


def test_import_strategy_rejects_unknown_module() -> None:
    with pytest.raises(SystemExit, match="could not import"):
        cli_module._import_strategy("nonexistent.module:Foo")


def test_import_strategy_rejects_unknown_class() -> None:
    with pytest.raises(SystemExit, match="no attribute"):
        cli_module._import_strategy(
            "examples.null_strategy:NotARealClass"
        )


# ===== end-to-end main() =====


def _make_events_db(tmp_path: Path, *, name: str = "events_prod.db") -> Path:
    db = tmp_path / name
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
    db = tmp_path / "forecasts_prod.db"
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


def _seed_caches(tmp_path: Path, *, ticker: str = "KXHIGHNY-26APR27-T1") -> tuple[Path, Path]:
    settlements_db = tmp_path / "settlements_prod.db"
    with SettlementsStore(settlements_db) as s:
        s.upsert(Settlement(
            ticker=ticker, series="KXHIGHNY",
            settled_at_ms=1_005_000, result="yes",
            fetched_at_ms=1_005_000, source="test",
        ))
    series_fees_db = tmp_path / "series_fees_prod.db"
    with SeriesFeeStore(series_fees_db) as s:
        s.upsert(SeriesFeeConfig(
            series_ticker="KXHIGHNY", fee_type="quadratic",
            fee_multiplier=1.0, base_rate=0.07,
            fetched_at_ms=0, source="test",
        ))
    return settlements_db, series_fees_db


def _make_config(tmp_path: Path) -> Path:
    body = """
cadence_seconds: 1
fill_model: pessimistic
bankroll_cents: 10000
max_position_pct_bankroll: 0.10
max_total_exposure_pct: 0.20
market_data_warmup_seconds: 0
live_threshold:
  min_edge_multiple_of_fees: 2.0
  min_edge_pp: 5.0
  price_min_cents: 5
  price_max_cents: 95
shadow_threshold:
  min_edge_multiple_of_fees: 1.2
  min_edge_pp: 2.0
  price_min_cents: 3
  price_max_cents: 97
"""
    p = tmp_path / "backtest.yaml"
    p.write_text(body)
    return p


def test_main_writes_report_directory(tmp_path: Path, capsys) -> None:
    events_db = _make_events_db(tmp_path)
    forecasts_db = _make_forecasts_db(tmp_path)
    settlements_db, series_fees_db = _seed_caches(tmp_path)
    config_path = _make_config(tmp_path)
    out_dir = tmp_path / "report"

    argv = [
        "backtest.py",
        "--start-ts", "1970-01-01T00:16:40Z",  # 1_000_000 ms
        "--end-ts",   "1970-01-01T00:16:42Z",  # 1_002_000 ms
        "--strategy", "examples.null_strategy:NullStrategy",
        "--watchlist", "KXHIGHNY-26APR27-T1",
        "--config", str(config_path),
        "--events-db", str(events_db),
        "--forecasts-db", str(forecasts_db),
        "--settlements-db", str(settlements_db),
        "--series-fees-db", str(series_fees_db),
        "--report-out", str(out_dir),
    ]
    with mock.patch.object(sys, "argv", argv):
        rc = cli_module.main()
    assert rc == 0
    assert (out_dir / "result.json").exists()
    assert (out_dir / "summary.md").exists()
    assert (out_dir / "config.yaml").exists()
    assert (out_dir / "replay_seed.txt").exists()
    # NullStrategy → empty result
    parsed = json.loads((out_dir / "result.json").read_text())
    assert parsed["strategy_name"] == "NullStrategy"
    assert parsed["fills"] == []


def test_main_refuses_demo_db_without_flag(tmp_path: Path) -> None:
    """Production safety guard."""
    events_db = _make_events_db(tmp_path, name="events_demo.db")
    forecasts_db = _make_forecasts_db(tmp_path)
    settlements_db, series_fees_db = _seed_caches(tmp_path)
    config_path = _make_config(tmp_path)

    argv = [
        "backtest.py",
        "--start-ts", "1970-01-01T00:16:40Z",
        "--end-ts",   "1970-01-01T00:16:42Z",
        "--strategy", "examples.null_strategy:NullStrategy",
        "--watchlist", "KXHIGHNY-26APR27-T1",
        "--config", str(config_path),
        "--events-db", str(events_db),
        "--forecasts-db", str(forecasts_db),
        "--settlements-db", str(settlements_db),
        "--series-fees-db", str(series_fees_db),
    ]
    with mock.patch.object(sys, "argv", argv):
        rc = cli_module.main()
    assert rc == 2  # refused


def test_main_allows_demo_with_flag(tmp_path: Path) -> None:
    events_db = _make_events_db(tmp_path, name="events_demo.db")
    forecasts_db = _make_forecasts_db(tmp_path)
    settlements_db, series_fees_db = _seed_caches(tmp_path)
    config_path = _make_config(tmp_path)
    out_dir = tmp_path / "report"

    argv = [
        "backtest.py",
        "--start-ts", "1970-01-01T00:16:40Z",
        "--end-ts",   "1970-01-01T00:16:42Z",
        "--strategy", "examples.null_strategy:NullStrategy",
        "--watchlist", "KXHIGHNY-26APR27-T1",
        "--config", str(config_path),
        "--events-db", str(events_db),
        "--forecasts-db", str(forecasts_db),
        "--settlements-db", str(settlements_db),
        "--series-fees-db", str(series_fees_db),
        "--report-out", str(out_dir),
        "--allow-demo",
    ]
    with mock.patch.object(sys, "argv", argv):
        rc = cli_module.main()
    assert rc == 0


def test_main_rejects_inverted_window(tmp_path: Path) -> None:
    config_path = _make_config(tmp_path)
    settlements_db, series_fees_db = _seed_caches(tmp_path)
    argv = [
        "backtest.py",
        "--start-ts", "2026-04-27T00:00:00Z",
        "--end-ts",   "2026-04-26T00:00:00Z",
        "--strategy", "examples.null_strategy:NullStrategy",
        "--watchlist", "KXHIGHNY-26APR27-T1",
        "--config", str(config_path),
        "--events-db", str(_make_events_db(tmp_path)),
        "--forecasts-db", str(_make_forecasts_db(tmp_path)),
        "--settlements-db", str(settlements_db),
        "--series-fees-db", str(series_fees_db),
    ]
    with mock.patch.object(sys, "argv", argv):
        rc = cli_module.main()
    assert rc == 2


def test_main_requires_watchlist(tmp_path: Path) -> None:
    config_path = _make_config(tmp_path)
    settlements_db, series_fees_db = _seed_caches(tmp_path)
    argv = [
        "backtest.py",
        "--start-ts", "1970-01-01T00:16:40Z",
        "--end-ts",   "1970-01-01T00:16:42Z",
        "--strategy", "examples.null_strategy:NullStrategy",
        "--config", str(config_path),
        "--events-db", str(_make_events_db(tmp_path)),
        "--forecasts-db", str(_make_forecasts_db(tmp_path)),
        "--settlements-db", str(settlements_db),
        "--series-fees-db", str(series_fees_db),
    ]
    with mock.patch.object(sys, "argv", argv):
        rc = cli_module.main()
    assert rc == 2
