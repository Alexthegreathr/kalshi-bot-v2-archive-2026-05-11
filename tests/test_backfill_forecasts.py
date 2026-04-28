"""Tests for scripts/backfill_forecasts.py.

Mocked at HTTP and SQL boundaries — no live API calls. Verifies:
  - Schema migration is idempotent
  - Single-pair fetch + insert produces 24 hourly + ≤2 daily rows
  - Re-run of completed pair is skipped via backfill_progress
  - Re-run after partial state replaces backfill rows cleanly
  - HTTP 5xx triggers one retry; 4xx is permanent
  - Daily aggregates with null values are dropped
  - end_of_run_sanity computes coverage gaps and failure attribution
"""

from __future__ import annotations

import logging
import sqlite3
import sys
from datetime import date
from pathlib import Path
from unittest import mock

import httpx
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from scripts import backfill_forecasts as bf  # noqa: E402


# ===== schema migration =====


def _make_legacy_forecasts_db(tmp_path: Path) -> Path:
    """Create a forecasts DB matching the pre-Phase-3c-iii schema
    (no source / effective_lead_time_hours columns, no
    backfill_progress table). Used to verify the migration applies
    cleanly to an existing live-only DB."""
    db = tmp_path / "forecasts.db"
    conn = sqlite3.connect(db)
    conn.execute("""
        CREATE TABLE forecasts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fetched_at INTEGER NOT NULL,
            model TEXT NOT NULL,
            target_date TEXT NOT NULL,
            target_hour INTEGER,
            variable TEXT NOT NULL,
            value REAL NOT NULL,
            forecast_horizon_hours INTEGER NOT NULL
        )
    """)
    conn.commit()
    conn.close()
    return db


def test_ensure_backfill_schema_adds_columns(tmp_path: Path) -> None:
    db = _make_legacy_forecasts_db(tmp_path)
    conn = sqlite3.connect(db)
    bf.ensure_backfill_schema(conn)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(forecasts)")}
    assert "source" in cols
    assert "effective_lead_time_hours" in cols
    # backfill_progress table exists
    tables = {
        r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    assert "backfill_progress" in tables
    conn.close()


def test_ensure_backfill_schema_idempotent(tmp_path: Path) -> None:
    """Running the migration twice must not error."""
    db = _make_legacy_forecasts_db(tmp_path)
    conn = sqlite3.connect(db)
    bf.ensure_backfill_schema(conn)
    bf.ensure_backfill_schema(conn)  # second run, no-op
    conn.close()


def test_existing_live_rows_get_default_source(tmp_path: Path) -> None:
    """Pre-migration rows must end up with source='live' after the
    ALTER TABLE so downstream queries can filter cleanly."""
    db = _make_legacy_forecasts_db(tmp_path)
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO forecasts (fetched_at, model, target_date, "
        "target_hour, variable, value, forecast_horizon_hours) "
        "VALUES (1000, 'gfs_seamless', '2026-04-26', 12, "
        "'temperature_2m', 60.0, 24)"
    )
    conn.commit()
    bf.ensure_backfill_schema(conn)
    src = conn.execute(
        "SELECT source FROM forecasts WHERE id = 1"
    ).fetchone()
    assert src[0] == "live"
    conn.close()


# ===== _store_pair =====


def test_store_pair_inserts_hourly_and_daily(tmp_path: Path) -> None:
    db = _make_legacy_forecasts_db(tmp_path)
    conn = sqlite3.connect(db)
    bf.ensure_backfill_schema(conn)
    result = bf.FetchResult(
        hourly={h: 50.0 + h * 0.1 for h in range(24)},
        daily_max=58.4, daily_min=49.7,
    )
    inserted = bf._store_pair(
        conn, model="gfs_seamless", target_date=date(2026, 2, 15),
        result=result, fetched_at_ms=1000,
    )
    assert inserted == 26  # 24 hourly + 2 daily
    rows = conn.execute(
        "SELECT target_hour, variable, value, source, "
        "effective_lead_time_hours FROM forecasts ORDER BY id"
    ).fetchall()
    assert len(rows) == 26
    # All rows are source='backfill' with effective_lead_time_hours=18
    assert all(r[3] == "backfill" for r in rows)
    assert all(r[4] == 18 for r in rows)
    # Hourly rows have target_hour=0..23
    hourly = [r for r in rows if r[0] is not None]
    assert {r[0] for r in hourly} == set(range(24))
    assert all(r[1] == "temperature_2m" for r in hourly)
    # Daily rows have target_hour=NULL with the right variables
    daily = [r for r in rows if r[0] is None]
    assert {r[1] for r in daily} == {
        "temperature_2m_max", "temperature_2m_min"
    }
    # Progress row marks completed
    state = conn.execute(
        "SELECT state, rows_inserted FROM backfill_progress "
        "WHERE target_date='2026-02-15' AND model='gfs_seamless'"
    ).fetchone()
    assert state == ("completed", 26)
    conn.close()


def test_store_pair_drops_null_daily_aggregates(tmp_path: Path) -> None:
    db = _make_legacy_forecasts_db(tmp_path)
    conn = sqlite3.connect(db)
    bf.ensure_backfill_schema(conn)
    result = bf.FetchResult(
        hourly={0: 50.0, 12: 60.0},
        daily_max=None, daily_min=None,
    )
    inserted = bf._store_pair(
        conn, model="gfs_seamless", target_date=date(2026, 2, 15),
        result=result, fetched_at_ms=1000,
    )
    assert inserted == 2  # only the 2 hourly rows
    daily_count = conn.execute(
        "SELECT COUNT(*) FROM forecasts WHERE target_hour IS NULL"
    ).fetchone()[0]
    assert daily_count == 0
    conn.close()


def test_store_pair_replaces_prior_backfill_for_same_pair(
    tmp_path: Path,
) -> None:
    """Re-running for the same (model, date) must clear the old
    backfill rows. This is the idempotence contract: if the operator
    deletes a progress row to retry, no duplicate forecasts appear."""
    db = _make_legacy_forecasts_db(tmp_path)
    conn = sqlite3.connect(db)
    bf.ensure_backfill_schema(conn)
    # First insert
    bf._store_pair(
        conn, model="gfs_seamless", target_date=date(2026, 2, 15),
        result=bf.FetchResult(
            hourly={h: 50.0 for h in range(24)},
            daily_max=55.0, daily_min=45.0,
        ),
        fetched_at_ms=1000,
    )
    assert conn.execute(
        "SELECT COUNT(*) FROM forecasts WHERE source='backfill'"
    ).fetchone()[0] == 26
    # Second insert with different values — old rows wiped
    bf._store_pair(
        conn, model="gfs_seamless", target_date=date(2026, 2, 15),
        result=bf.FetchResult(
            hourly={h: 70.0 for h in range(24)},
            daily_max=72.0, daily_min=68.0,
        ),
        fetched_at_ms=2000,
    )
    rows = conn.execute(
        "SELECT value FROM forecasts WHERE source='backfill'"
    ).fetchall()
    assert len(rows) == 26  # not 52
    assert all(v in (70.0, 72.0, 68.0) for (v,) in rows)
    conn.close()


def test_store_pair_does_not_touch_live_rows(tmp_path: Path) -> None:
    """Live rows for the same (model, date) must survive the
    backfill DELETE — that's why the WHERE clause filters
    source='backfill'."""
    db = _make_legacy_forecasts_db(tmp_path)
    conn = sqlite3.connect(db)
    bf.ensure_backfill_schema(conn)
    conn.execute(
        "INSERT INTO forecasts (fetched_at, model, target_date, "
        "target_hour, variable, value, forecast_horizon_hours, source) "
        "VALUES (500, 'gfs_seamless', '2026-04-26', 12, "
        "'temperature_2m', 99.9, 6, 'live')"
    )
    conn.commit()
    bf._store_pair(
        conn, model="gfs_seamless", target_date=date(2026, 4, 26),
        result=bf.FetchResult(
            hourly={12: 60.0}, daily_max=None, daily_min=None,
        ),
        fetched_at_ms=2000,
    )
    live_count = conn.execute(
        "SELECT COUNT(*) FROM forecasts WHERE source='live' AND value=99.9"
    ).fetchone()[0]
    assert live_count == 1  # untouched
    conn.close()


# ===== _is_completed =====


def test_is_completed_true_when_progress_marked(tmp_path: Path) -> None:
    db = _make_legacy_forecasts_db(tmp_path)
    conn = sqlite3.connect(db)
    bf.ensure_backfill_schema(conn)
    conn.execute(
        "INSERT INTO backfill_progress VALUES "
        "('2026-02-15', 'gfs_seamless', 'completed', 26, NULL, 1000)"
    )
    conn.commit()
    assert bf._is_completed(
        conn, model="gfs_seamless", target_date=date(2026, 2, 15),
    )
    conn.close()


def test_is_completed_false_for_failed_state(tmp_path: Path) -> None:
    db = _make_legacy_forecasts_db(tmp_path)
    conn = sqlite3.connect(db)
    bf.ensure_backfill_schema(conn)
    conn.execute(
        "INSERT INTO backfill_progress VALUES "
        "('2026-02-15', 'gfs_seamless', 'failed', 0, 'boom', 1000)"
    )
    conn.commit()
    assert not bf._is_completed(
        conn, model="gfs_seamless", target_date=date(2026, 2, 15),
    )
    conn.close()


def test_is_completed_false_when_absent(tmp_path: Path) -> None:
    db = _make_legacy_forecasts_db(tmp_path)
    conn = sqlite3.connect(db)
    bf.ensure_backfill_schema(conn)
    assert not bf._is_completed(
        conn, model="gfs_seamless", target_date=date(2026, 2, 15),
    )
    conn.close()


# ===== BackfillClient retry semantics =====


def _mock_resp(status: int, body: dict | str) -> mock.MagicMock:
    resp = mock.MagicMock(spec=httpx.Response)
    resp.status_code = status
    if isinstance(body, dict):
        resp.json = mock.MagicMock(return_value=body)
        resp.text = ""
    else:
        resp.json = mock.MagicMock(side_effect=ValueError("not json"))
        resp.text = body
    return resp


def _ok_payload(temps: list[float]) -> dict:
    times = [f"2026-04-26T{h:02d}:00" for h in range(len(temps))]
    return {
        "hourly": {"time": times, "temperature_2m": temps},
        "daily": {
            "temperature_2m_max": [max(t for t in temps if t is not None)],
            "temperature_2m_min": [min(t for t in temps if t is not None)],
        },
    }


def test_client_returns_fetch_result_on_success() -> None:
    payload = _ok_payload([50.0 + i * 0.1 for i in range(24)])
    http = mock.MagicMock(spec=httpx.Client)
    http.get.return_value = _mock_resp(200, payload)
    client = bf.BackfillClient(
        client=http, rate_limit_sec=0.0, retry_backoff_sec=0.0,
    )
    res = client.fetch(model="gfs_seamless", target_date=date(2026, 4, 26))
    assert isinstance(res, bf.FetchResult)
    assert len(res.hourly) == 24
    assert res.daily_max is not None
    assert res.daily_min is not None


def test_client_retries_once_on_5xx() -> None:
    payload = _ok_payload([50.0] * 24)
    http = mock.MagicMock(spec=httpx.Client)
    http.get.side_effect = [
        _mock_resp(503, "service unavailable"),
        _mock_resp(200, payload),
    ]
    client = bf.BackfillClient(
        client=http, rate_limit_sec=0.0, retry_backoff_sec=0.0,
    )
    res = client.fetch(model="gfs_seamless", target_date=date(2026, 4, 26))
    assert isinstance(res, bf.FetchResult)
    assert http.get.call_count == 2


def test_client_does_not_retry_4xx() -> None:
    """Permanent failures shouldn't waste a retry slot."""
    http = mock.MagicMock(spec=httpx.Client)
    http.get.return_value = _mock_resp(400, "bad request")
    client = bf.BackfillClient(
        client=http, rate_limit_sec=0.0, retry_backoff_sec=0.0,
    )
    res = client.fetch(model="badmodel", target_date=date(2026, 4, 26))
    assert isinstance(res, bf.FetchError)
    assert res.http_status == 400
    assert res.attempt_count == 1
    assert http.get.call_count == 1


def test_client_returns_error_after_two_5xx_attempts() -> None:
    http = mock.MagicMock(spec=httpx.Client)
    http.get.return_value = _mock_resp(500, "boom")
    client = bf.BackfillClient(
        client=http, rate_limit_sec=0.0, retry_backoff_sec=0.0,
    )
    res = client.fetch(model="gfs_seamless", target_date=date(2026, 4, 26))
    assert isinstance(res, bf.FetchError)
    assert res.http_status == 500
    assert res.attempt_count == 2
    assert http.get.call_count == 2


def test_client_retries_on_transport_error() -> None:
    """Connection / timeout errors are retryable (no status code)."""
    payload = _ok_payload([50.0] * 24)
    http = mock.MagicMock(spec=httpx.Client)
    http.get.side_effect = [
        httpx.ConnectError("network down"),
        _mock_resp(200, payload),
    ]
    client = bf.BackfillClient(
        client=http, rate_limit_sec=0.0, retry_backoff_sec=0.0,
    )
    res = client.fetch(model="gfs_seamless", target_date=date(2026, 4, 26))
    assert isinstance(res, bf.FetchResult)


def test_client_uses_correct_request_params() -> None:
    payload = _ok_payload([50.0] * 24)
    http = mock.MagicMock(spec=httpx.Client)
    http.get.return_value = _mock_resp(200, payload)
    client = bf.BackfillClient(
        client=http, rate_limit_sec=0.0, retry_backoff_sec=0.0,
    )
    client.fetch(
        model="ecmwf_ifs025", target_date=date(2026, 1, 30),
    )
    args, kwargs = http.get.call_args
    params = kwargs["params"]
    assert params["start_date"] == "2026-01-30"
    assert params["end_date"] == "2026-01-30"
    assert params["models"] == "ecmwf_ifs025"
    assert params["temperature_unit"] == "fahrenheit"
    assert params["hourly"] == "temperature_2m"
    assert params["daily"] == "temperature_2m_max,temperature_2m_min"
    assert params["timezone"] == "America/New_York"


# ===== _parse_payload =====


def test_parse_payload_handles_missing_daily() -> None:
    """Some models don't return daily aggregates — parser must
    still produce a FetchResult with daily_max/min as None."""
    payload = {
        "hourly": {
            "time": [f"2026-04-26T{h:02d}:00" for h in range(24)],
            "temperature_2m": [50.0] * 24,
        }
    }
    res = bf._parse_payload(payload)
    assert isinstance(res, bf.FetchResult)
    assert res.daily_max is None
    assert res.daily_min is None
    assert len(res.hourly) == 24


def test_parse_payload_returns_error_on_empty_hourly() -> None:
    payload = {"hourly": {"time": [], "temperature_2m": []}}
    res = bf._parse_payload(payload)
    assert isinstance(res, bf.FetchError)


def test_parse_payload_returns_error_when_all_null() -> None:
    payload = {
        "hourly": {
            "time": [f"2026-04-26T{h:02d}:00" for h in range(24)],
            "temperature_2m": [None] * 24,
        }
    }
    res = bf._parse_payload(payload)
    assert isinstance(res, bf.FetchError)


# ===== run_backfill integration =====


def test_run_backfill_skips_completed_pairs(tmp_path: Path) -> None:
    """Resumability contract: a pair already marked completed must
    not generate any HTTP request on a re-run."""
    db = _make_legacy_forecasts_db(tmp_path)
    conn = sqlite3.connect(db)
    bf.ensure_backfill_schema(conn)
    conn.execute(
        "INSERT INTO backfill_progress VALUES "
        "('2026-02-15', 'gfs_seamless', 'completed', 26, NULL, 1000)"
    )
    conn.commit()
    client = mock.MagicMock(spec=bf.BackfillClient)
    summary = bf.run_backfill(
        conn=conn, client=client, models=["gfs_seamless"],
        start_date=date(2026, 2, 15), end_date=date(2026, 2, 15),
        log=logging.getLogger("test"),
    )
    assert summary.skipped == 1
    assert summary.completed == 0
    assert summary.failed == 0
    client.fetch.assert_not_called()
    conn.close()


def test_run_backfill_records_failures_and_continues(
    tmp_path: Path,
) -> None:
    """Per-pair failures must not abort the run."""
    db = _make_legacy_forecasts_db(tmp_path)
    conn = sqlite3.connect(db)
    bf.ensure_backfill_schema(conn)
    # First date fails, second succeeds.
    client = mock.MagicMock(spec=bf.BackfillClient)
    client.fetch.side_effect = [
        bf.FetchError(http_status=400, message="bad", attempt_count=1),
        bf.FetchResult(hourly={0: 50.0}, daily_max=None, daily_min=None),
    ]
    summary = bf.run_backfill(
        conn=conn, client=client, models=["gfs_seamless"],
        start_date=date(2026, 2, 14), end_date=date(2026, 2, 15),
        log=logging.getLogger("test"),
    )
    assert summary.completed == 1
    assert summary.failed == 1
    assert summary.skipped == 0
    # Failure recorded in progress
    failed = conn.execute(
        "SELECT state FROM backfill_progress "
        "WHERE target_date='2026-02-14' AND model='gfs_seamless'"
    ).fetchone()
    assert failed[0] == "failed"
    conn.close()


# ===== end_of_run_sanity =====


def test_end_of_run_sanity_distinguishes_failed_vs_never_tried(
    tmp_path: Path,
) -> None:
    db = _make_legacy_forecasts_db(tmp_path)
    conn = sqlite3.connect(db)
    bf.ensure_backfill_schema(conn)
    # Date 1: completed for one model
    bf._store_pair(
        conn, model="gfs_seamless", target_date=date(2026, 2, 14),
        result=bf.FetchResult(
            hourly={h: 50.0 for h in range(24)},
            daily_max=None, daily_min=None,
        ),
        fetched_at_ms=1000,
    )
    # Date 1: failed for another model
    conn.execute(
        "INSERT INTO backfill_progress VALUES "
        "('2026-02-14', 'ecmwf_ifs025', 'failed', 0, 'boom', 1000)"
    )
    # Date 2: never tried for either model
    conn.commit()

    sanity = bf.end_of_run_sanity(
        conn, models=["gfs_seamless", "ecmwf_ifs025"],
        start_date=date(2026, 2, 14), end_date=date(2026, 2, 15),
    )
    assert sanity["expected_dates"] == 2
    assert sanity["per_model"]["gfs_seamless"]["dates_with_data"] == 1
    assert sanity["per_model"]["gfs_seamless"]["coverage_gaps"] == [
        "2026-02-15"
    ]
    assert {(x["date"], x["model"]) for x in sanity["tried_failed"]} == {
        ("2026-02-14", "ecmwf_ifs025"),
    }
    # Never tried: 2026-02-15 for both models, plus 2026-02-14 for ecmwf
    # is in tried_failed not never_tried.
    never_tried_pairs = {
        (x["date"], x["model"]) for x in sanity["never_tried"]
    }
    assert ("2026-02-15", "gfs_seamless") in never_tried_pairs
    assert ("2026-02-15", "ecmwf_ifs025") in never_tried_pairs
    assert ("2026-02-14", "ecmwf_ifs025") not in never_tried_pairs
    conn.close()
