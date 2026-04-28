"""Tests for scripts/backfill_live_lead_times.py.

Pure-function tests on ``compute_lead_hours`` (no DB / no clock
mocking required) plus a small in-DB integration test.
"""

from __future__ import annotations

import logging
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from scripts import backfill_live_lead_times as b  # noqa: E402


# ===== compute_lead_hours =====


def _utc_ms(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    """Build a UTC unix-ms timestamp for a (Y, M, D, h, m) instant.
    Used to author known-target fetched_at values."""
    return int(
        datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
        .timestamp()
        * 1000
    )


def test_compute_lead_hours_simple_24h_ahead() -> None:
    """A forecast fetched at 12 UTC for hour 12 NY-local of the next
    day (= 16 UTC the next day in EDT) is 28 hours ahead.

    This case anchors the convention: target_hour is NY-local, but
    the math runs in UTC after conversion.
    """
    # 2026-04-26 12:00 UTC fetch
    fetched_at_ms = _utc_ms(2026, 4, 26, 12, 0)
    # Target: 2026-04-27 hour=12 NY-local → 16:00 UTC (EDT = UTC-4)
    lead = b.compute_lead_hours(
        fetched_at_ms=fetched_at_ms,
        target_date_iso="2026-04-27",
        target_hour=12,
    )
    assert lead == 28


def test_compute_lead_hours_handles_dst_summer() -> None:
    """EDT offset (-4) applied during summer."""
    # 2026-07-15 06:00 UTC = 02:00 EDT
    fetched_at_ms = _utc_ms(2026, 7, 15, 6, 0)
    # Target: same day hour=14 NY-local = 18:00 UTC → 12 hours ahead
    lead = b.compute_lead_hours(
        fetched_at_ms=fetched_at_ms,
        target_date_iso="2026-07-15",
        target_hour=14,
    )
    assert lead == 12


def test_compute_lead_hours_handles_dst_winter() -> None:
    """EST offset (-5) applied during winter, distinct from EDT."""
    # 2026-01-15 06:00 UTC = 01:00 EST
    fetched_at_ms = _utc_ms(2026, 1, 15, 6, 0)
    # Target: same day hour=14 NY-local = 19:00 UTC → 13 hours ahead
    lead = b.compute_lead_hours(
        fetched_at_ms=fetched_at_ms,
        target_date_iso="2026-01-15",
        target_hour=14,
    )
    assert lead == 13


def test_compute_lead_hours_negative_for_past_target() -> None:
    """If the target hour is already past at fetch time, lead is
    negative — the live collector still captures these rows, the
    backfill records reality."""
    # Fetched at 2026-04-26 18:00 UTC = 14:00 EDT
    fetched_at_ms = _utc_ms(2026, 4, 26, 18, 0)
    # Target: same day hour=08 NY-local = 12:00 UTC → 6 hours BEFORE fetch
    lead = b.compute_lead_hours(
        fetched_at_ms=fetched_at_ms,
        target_date_iso="2026-04-26",
        target_hour=8,
    )
    assert lead == -6


def test_compute_lead_hours_daily_aggregate_uses_noon() -> None:
    """target_hour is None → use 12:00 NY-local as the target instant.
    Documents the "fuzzy daily lead" convention."""
    # Fetched 2026-04-25 12:00 UTC = 08:00 EDT
    fetched_at_ms = _utc_ms(2026, 4, 25, 12, 0)
    # Daily aggregate for 2026-04-26: 12:00 NY-local = 16:00 UTC
    # Lead: 28 hours
    lead = b.compute_lead_hours(
        fetched_at_ms=fetched_at_ms,
        target_date_iso="2026-04-26",
        target_hour=None,
    )
    assert lead == 28


def test_compute_lead_hours_handles_dst_transition() -> None:
    """Cross the DST spring-forward boundary (2026-03-08 02:00 ET).

    A target at 04:00 NY-local on 2026-03-08 is in EDT (UTC-4), so
    08:00 UTC. A fetch at 03:00 UTC same day is 5 hours before that
    in UTC.
    """
    fetched_at_ms = _utc_ms(2026, 3, 8, 3, 0)
    lead = b.compute_lead_hours(
        fetched_at_ms=fetched_at_ms,
        target_date_iso="2026-03-08",
        target_hour=4,
    )
    assert lead == 5


def test_compute_lead_hours_rounds_to_nearest() -> None:
    """Sub-hour fetched_at offsets round to the nearest hour."""
    # Fetched at 2026-04-26 12:30 UTC (30 min into hour 12)
    fetched_at_ms = _utc_ms(2026, 4, 26, 12, 30)
    # Target: 2026-04-26 hour=14 NY-local = 18:00 UTC → 5h30m → rounds to 6
    lead = b.compute_lead_hours(
        fetched_at_ms=fetched_at_ms,
        target_date_iso="2026-04-26",
        target_hour=14,
    )
    assert lead == 6


# ===== integration: backfill against in-memory DB =====


def _make_db(tmp_path: Path) -> Path:
    db = tmp_path / "forecasts.db"
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE forecasts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fetched_at INTEGER NOT NULL,
            model TEXT NOT NULL,
            target_date TEXT NOT NULL,
            target_hour INTEGER,
            variable TEXT NOT NULL,
            value REAL NOT NULL,
            forecast_horizon_hours INTEGER NOT NULL,
            source TEXT NOT NULL DEFAULT 'live',
            effective_lead_time_hours INTEGER
        )
    """)
    conn.commit()
    conn.close()
    return db


def _insert(
    db: Path, *, fetched_at: int, target_date: str,
    target_hour: int | None, source: str, lead: int | None,
) -> None:
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO forecasts(fetched_at, model, target_date, "
            "target_hour, variable, value, forecast_horizon_hours, "
            "source, effective_lead_time_hours) "
            "VALUES (?, 'g', ?, ?, 'temperature_2m', 0.0, 0, ?, ?)",
            (fetched_at, target_date, target_hour, source, lead),
        )
        conn.commit()


def test_backfill_only_touches_live_null_rows(tmp_path: Path) -> None:
    """Backfill rows (already tagged 18) and live rows already
    populated must not be re-written."""
    db = _make_db(tmp_path)
    fetched = _utc_ms(2026, 4, 26, 12, 0)
    # Live, NULL → should be updated
    _insert(
        db, fetched_at=fetched, target_date="2026-04-27",
        target_hour=12, source="live", lead=None,
    )
    # Live, already populated → should NOT change
    _insert(
        db, fetched_at=fetched, target_date="2026-04-27",
        target_hour=12, source="live", lead=999,
    )
    # Backfill, lead=18 → should NOT change
    _insert(
        db, fetched_at=fetched, target_date="2026-04-27",
        target_hour=12, source="backfill", lead=18,
    )
    conn = sqlite3.connect(db, isolation_level=None)
    summary = b.backfill(conn, log=logging.getLogger("test"))
    assert summary["updated"] == 1
    leads = [
        r[0] for r in conn.execute(
            "SELECT effective_lead_time_hours FROM forecasts ORDER BY id"
        ).fetchall()
    ]
    # Row 1: was NULL, now 28
    # Row 2: still 999
    # Row 3: still 18
    assert leads == [28, 999, 18]
    conn.close()


def test_verify_no_nulls_after_backfill(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    fetched = _utc_ms(2026, 4, 26, 12, 0)
    _insert(db, fetched_at=fetched, target_date="2026-04-27",
            target_hour=12, source="live", lead=None)
    _insert(db, fetched_at=fetched, target_date="2026-04-27",
            target_hour=None, source="live", lead=None)
    _insert(db, fetched_at=fetched, target_date="2026-04-27",
            target_hour=12, source="backfill", lead=18)
    conn = sqlite3.connect(db, isolation_level=None)
    b.backfill(conn, log=logging.getLogger("test"))
    verification = b.verify_no_nulls(conn)
    assert verification["live_nulls"] == 0
    assert verification["backfill_nulls"] == 0
    conn.close()


def test_backfill_idempotent(tmp_path: Path) -> None:
    """Running the backfill twice yields the same results — second
    run finds zero NULL rows and does nothing."""
    db = _make_db(tmp_path)
    fetched = _utc_ms(2026, 4, 26, 12, 0)
    _insert(db, fetched_at=fetched, target_date="2026-04-27",
            target_hour=12, source="live", lead=None)
    conn = sqlite3.connect(db, isolation_level=None)
    summary1 = b.backfill(conn, log=logging.getLogger("test"))
    summary2 = b.backfill(conn, log=logging.getLogger("test"))
    assert summary1["updated"] == 1
    assert summary2["updated"] == 0
    conn.close()
