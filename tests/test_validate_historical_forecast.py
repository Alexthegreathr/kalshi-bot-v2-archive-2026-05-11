"""Tests for scripts/validate_historical_forecast.py.

Mocked at the HTTP and SQL boundaries — no live API calls. Verifies:
  - threshold classification (tight / loose / suspicious)
  - graceful handling of missing data on either side
  - JSON report shape (well-formed, contains expected keys)
  - rate-limited HTTP fetcher uses the right params
"""

from __future__ import annotations

import json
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

from scripts import validate_historical_forecast as v  # noqa: E402


# ===== compare_pair classification =====


def test_compare_pair_tight_match() -> None:
    """All hourly diffs ≤ 0.5 °F → tight."""
    live = {0: 50.0, 1: 51.0, 2: 52.0}
    hist = {0: 50.1, 1: 50.7, 2: 51.5}
    pair = v.compare_pair(
        model="gfs_seamless", target_date=date(2026, 4, 25),
        live_hourly=live, historical_hourly=hist,
    )
    assert pair.classification == "tight"
    assert pair.paired_hours == 3
    assert pair.max_abs_diff == pytest.approx(0.5)


def test_compare_pair_loose_match() -> None:
    """Some hours > 0.5 but max ≤ 2.0 → loose."""
    live = {0: 50.0, 1: 51.0}
    hist = {0: 51.5, 1: 52.0}
    pair = v.compare_pair(
        model="gfs_seamless", target_date=date(2026, 4, 25),
        live_hourly=live, historical_hourly=hist,
    )
    assert pair.classification == "loose"
    assert pair.max_abs_diff == pytest.approx(1.5)


def test_compare_pair_suspicious() -> None:
    """Any diff > 2.0 → suspicious."""
    live = {0: 50.0}
    hist = {0: 53.5}
    pair = v.compare_pair(
        model="ecmwf_ifs025", target_date=date(2026, 4, 25),
        live_hourly=live, historical_hourly=hist,
    )
    assert pair.classification == "suspicious"
    assert pair.max_abs_diff == pytest.approx(3.5)


def test_compare_pair_no_live_data() -> None:
    pair = v.compare_pair(
        model="gfs_seamless", target_date=date(2026, 4, 25),
        live_hourly={}, historical_hourly={0: 50.0, 1: 51.0},
    )
    assert pair.classification == "no_live_data"
    assert pair.paired_hours == 0


def test_compare_pair_no_historical_data() -> None:
    pair = v.compare_pair(
        model="gfs_seamless", target_date=date(2026, 4, 25),
        live_hourly={0: 50.0}, historical_hourly=None,
    )
    assert pair.classification == "no_historical_data"


def test_compare_pair_no_overlap_in_hours() -> None:
    """live has hour 0; historical has hour 12 — no comparable hours."""
    pair = v.compare_pair(
        model="gfs_seamless", target_date=date(2026, 4, 25),
        live_hourly={0: 50.0}, historical_hourly={12: 60.0},
    )
    assert pair.classification == "no_historical_data"


def test_compare_pair_records_per_hour_pairs() -> None:
    live = {0: 50.0, 1: 51.0}
    hist = {0: 50.5, 1: 51.5}
    pair = v.compare_pair(
        model="gfs_seamless", target_date=date(2026, 4, 25),
        live_hourly=live, historical_hourly=hist,
    )
    assert len(pair.hours) == 2
    assert pair.hours[0].target_hour == 0
    assert pair.hours[0].live_value == 50.0
    assert pair.hours[0].historical_value == 50.5
    assert pair.hours[0].abs_difference == pytest.approx(0.5)


# ===== HistoricalForecastClient =====


def test_client_parses_24hr_response() -> None:
    times = [f"2026-04-25T{h:02d}:00" for h in range(24)]
    temps = [50.0 + h * 0.1 for h in range(24)]
    payload = {
        "hourly": {"time": times, "temperature_2m": temps}
    }
    resp = mock.MagicMock(spec=httpx.Response)
    resp.raise_for_status = mock.MagicMock()
    resp.json.return_value = payload
    http_client = mock.MagicMock(spec=httpx.Client)
    http_client.get.return_value = resp
    client = v.HistoricalForecastClient(client=http_client, rate_limit_sec=0.0)
    result = client.fetch(model="gfs_seamless", target_date=date(2026, 4, 25))
    assert result is not None
    assert len(result) == 24
    assert result[0] == 50.0
    assert result[12] == pytest.approx(51.2)


def test_client_handles_all_null_temperatures() -> None:
    """The ecmwf_ifs04 quirk: HTTP 200 with all-null values."""
    times = [f"2026-04-25T{h:02d}:00" for h in range(24)]
    payload = {
        "hourly": {"time": times, "temperature_2m": [None] * 24}
    }
    resp = mock.MagicMock(spec=httpx.Response)
    resp.raise_for_status = mock.MagicMock()
    resp.json.return_value = payload
    http_client = mock.MagicMock(spec=httpx.Client)
    http_client.get.return_value = resp
    client = v.HistoricalForecastClient(client=http_client, rate_limit_sec=0.0)
    result = client.fetch(model="x", target_date=date(2026, 4, 25))
    assert result is None


def test_client_handles_http_error() -> None:
    http_client = mock.MagicMock(spec=httpx.Client)
    http_client.get.side_effect = httpx.HTTPError("boom")
    client = v.HistoricalForecastClient(client=http_client, rate_limit_sec=0.0)
    result = client.fetch(model="x", target_date=date(2026, 4, 25))
    assert result is None


def test_client_passes_correct_params() -> None:
    times = [f"2026-04-25T{h:02d}:00" for h in range(24)]
    payload = {"hourly": {"time": times, "temperature_2m": [50.0] * 24}}
    resp = mock.MagicMock(spec=httpx.Response)
    resp.raise_for_status = mock.MagicMock()
    resp.json.return_value = payload
    http_client = mock.MagicMock(spec=httpx.Client)
    http_client.get.return_value = resp
    client = v.HistoricalForecastClient(client=http_client, rate_limit_sec=0.0)
    client.fetch(model="gfs_seamless", target_date=date(2026, 4, 25))
    args, kwargs = http_client.get.call_args
    assert args[0] == v._HIST_BASE_URL
    params = kwargs.get("params", {})
    assert params["start_date"] == "2026-04-25"
    assert params["end_date"] == "2026-04-25"
    assert params["models"] == "gfs_seamless"
    assert params["temperature_unit"] == "fahrenheit"


def test_client_uses_live_collector_timezone() -> None:
    """REGRESSION: the historical-forecast query MUST use the same
    timezone as the live collector (America/New_York). Asking for
    timezone=UTC against live data fetched in NY time produces
    a 4-5 hour shift that masquerades as forecast skill error.

    This bug manifested in the very first live validation run on
    2026-04-28 — every pair was tagged 'suspicious' with 8-20°F
    diffs that turned out to be the EDT offset, not reanalysis."""
    from kalshi_bot.forecast import TIMEZONE as LIVE_TZ

    resp = mock.MagicMock(spec=httpx.Response)
    resp.raise_for_status = mock.MagicMock()
    resp.json.return_value = {
        "hourly": {
            "time": [f"2026-04-25T{h:02d}:00" for h in range(24)],
            "temperature_2m": [50.0] * 24,
        }
    }
    http_client = mock.MagicMock(spec=httpx.Client)
    http_client.get.return_value = resp
    client = v.HistoricalForecastClient(
        client=http_client, rate_limit_sec=0.0,
    )
    client.fetch(model="gfs_seamless", target_date=date(2026, 4, 25))
    params = http_client.get.call_args.kwargs.get("params", {})
    assert params["timezone"] == LIVE_TZ
    assert LIVE_TZ == "America/New_York"


# ===== _load_live_hourly =====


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
    db: Path, *, fetched_at: int, model: str, target_date: str,
    target_hour: int, value: float,
) -> None:
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO forecasts(fetched_at, model, target_date, "
            "target_hour, variable, value, forecast_horizon_hours) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (fetched_at, model, target_date, target_hour,
             "temperature_2m", value, 0),
        )


def test_load_live_hourly_picks_latest_per_hour(tmp_path: Path) -> None:
    db = _make_forecasts_db(tmp_path)
    # Hour 12 — two fetches; expect the later one (53.0)
    _insert_forecast(db, fetched_at=1000, model="gfs_seamless",
                     target_date="2026-04-25", target_hour=12, value=50.0)
    _insert_forecast(db, fetched_at=2000, model="gfs_seamless",
                     target_date="2026-04-25", target_hour=12, value=53.0)
    # Hour 13 — single fetch
    _insert_forecast(db, fetched_at=2000, model="gfs_seamless",
                     target_date="2026-04-25", target_hour=13, value=55.0)
    # Different model — should not contaminate
    _insert_forecast(db, fetched_at=2000, model="ecmwf_ifs025",
                     target_date="2026-04-25", target_hour=12, value=999.0)
    with sqlite3.connect(db) as conn:
        result = v._load_live_hourly(
            conn, "gfs_seamless", date(2026, 4, 25),
        )
    assert result == {12: 53.0, 13: 55.0}


def test_load_live_hourly_excludes_daily_aggregates(
    tmp_path: Path,
) -> None:
    """Rows with target_hour=NULL (daily aggregates) must NOT appear."""
    db = _make_forecasts_db(tmp_path)
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO forecasts(fetched_at, model, target_date, "
            "target_hour, variable, value, forecast_horizon_hours) "
            "VALUES (1000, 'gfs_seamless', '2026-04-25', NULL, "
            "'temperature_2m_max', 60.0, 0)"
        )
        conn.commit()
    with sqlite3.connect(db) as conn:
        result = v._load_live_hourly(
            conn, "gfs_seamless", date(2026, 4, 25),
        )
    assert result == {}


# ===== validate end-to-end (small synthetic) =====


def test_validate_end_to_end(tmp_path: Path) -> None:
    db = _make_forecasts_db(tmp_path)
    # Live data: gfs_seamless predictions for 2026-04-25 at hours 0, 12
    _insert_forecast(db, fetched_at=1000, model="gfs_seamless",
                     target_date="2026-04-25", target_hour=0, value=50.0)
    _insert_forecast(db, fetched_at=1000, model="gfs_seamless",
                     target_date="2026-04-25", target_hour=12, value=60.0)

    # Mock historical client that returns matching values
    hist_client = mock.MagicMock()
    hist_client.fetch.return_value = {0: 50.2, 12: 60.1}

    results = v.validate(
        forecasts_db=db,
        models=["gfs_seamless"],
        start_date=None,
        end_date=date(2026, 4, 26),
        log=logging.getLogger("test"),
        hist_client=hist_client,
    )
    assert len(results) == 1
    assert results[0].model == "gfs_seamless"
    assert results[0].classification == "tight"


def test_validate_skips_today_and_future(tmp_path: Path) -> None:
    """target_date >= today is excluded — historical-forecast may not
    yet have data for in-progress days."""
    db = _make_forecasts_db(tmp_path)
    today = date.today()
    _insert_forecast(db, fetched_at=1000, model="gfs_seamless",
                     target_date=today.isoformat(), target_hour=0,
                     value=50.0)
    hist_client = mock.MagicMock()
    results = v.validate(
        forecasts_db=db, models=["gfs_seamless"],
        start_date=None, end_date=None,
        log=logging.getLogger("test"),
        hist_client=hist_client,
    )
    assert results == []
    # Historical fetch never happened.
    hist_client.fetch.assert_not_called()


# ===== render_json / render_markdown =====


def test_render_json_well_formed() -> None:
    pairs = [
        v.PairResult(
            model="gfs_seamless", target_date="2026-04-25",
            classification="tight", paired_hours=24,
            max_abs_diff=0.3, mean_abs_diff=0.1,
        ),
        v.PairResult(
            model="ecmwf_ifs025", target_date="2026-04-25",
            classification="suspicious", paired_hours=24,
            max_abs_diff=4.5, mean_abs_diff=2.0,
        ),
    ]
    report = v.render_json(pairs)
    # Validate top-level shape
    assert "generated_at" in report
    assert "thresholds" in report
    assert "classification_counts" in report
    assert "per_model_summary" in report
    assert "pairs" in report
    # Round-trip through json
    s = json.dumps(report)
    parsed = json.loads(s)
    assert parsed["classification_counts"]["tight"] == 1
    assert parsed["classification_counts"]["suspicious"] == 1
    assert parsed["per_model_summary"]["gfs_seamless"]["tight"] == 1
    assert (
        parsed["per_model_summary"]["ecmwf_ifs025"]["suspicious"] == 1
    )


def test_render_markdown_includes_summary_table() -> None:
    pairs = [
        v.PairResult(
            model="gfs_seamless", target_date="2026-04-25",
            classification="tight", paired_hours=24,
            max_abs_diff=0.3, mean_abs_diff=0.1,
        ),
    ]
    report = v.render_json(pairs)
    md = v.render_markdown(report)
    assert "# Historical-forecast validation report" in md
    assert "## Per-model summary" in md
    assert "## Pair-level results" in md
    assert "gfs_seamless" in md
    assert "tight" in md
    assert "How to read this" in md
