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


# ===== signal #2: historical-vs-observed =====


def test_classify_vs_observed_thresholds() -> None:
    assert v._classify_vs_observed(0.0) == "suspiciously_accurate"
    assert v._classify_vs_observed(0.5) == "suspiciously_accurate"
    assert v._classify_vs_observed(0.51) == "realistic"
    assert v._classify_vs_observed(2.5) == "realistic"
    assert v._classify_vs_observed(3.0) == "realistic"
    assert v._classify_vs_observed(3.01) == "loose"
    assert v._classify_vs_observed(6.0) == "loose"
    assert v._classify_vs_observed(6.01) == "large_miss"
    assert v._classify_vs_observed(20.0) == "large_miss"


def test_compare_pair_populates_observed_signal() -> None:
    """When observed_high_f is supplied and the historical-forecast
    peak is within 0.5°F, vs_observed_class is suspiciously_accurate.
    """
    live = {0: 50.0, 12: 60.0, 16: 57.2}
    hist = {0: 50.1, 12: 60.0, 16: 57.0}
    pair = v.compare_pair(
        model="gfs_seamless", target_date=date(2026, 4, 26),
        live_hourly=live, historical_hourly=hist,
        observed_high_f=57,
    )
    assert pair.historical_peak_f == pytest.approx(60.0)
    assert pair.observed_high_f == 57
    assert pair.abs_diff_vs_observed == pytest.approx(3.0)
    assert pair.vs_observed_class == "realistic"


def test_compare_pair_realistic_forecast_skill() -> None:
    """A real day-ahead forecast with a 2°F miss → realistic."""
    hist = {12: 70.0}
    pair = v.compare_pair(
        model="gfs_seamless", target_date=date(2026, 4, 26),
        live_hourly={12: 70.0}, historical_hourly=hist,
        observed_high_f=68,
    )
    assert pair.vs_observed_class == "realistic"
    assert pair.abs_diff_vs_observed == pytest.approx(2.0)


def test_compare_pair_large_miss() -> None:
    """A 10°F bust → large_miss (strong positive evidence the archive
    is real forecasts, not reanalysis)."""
    hist = {12: 80.0}
    pair = v.compare_pair(
        model="gfs_seamless", target_date=date(2026, 4, 26),
        live_hourly={12: 80.0}, historical_hourly=hist,
        observed_high_f=70,
    )
    assert pair.vs_observed_class == "large_miss"
    assert pair.abs_diff_vs_observed == pytest.approx(10.0)


def test_compare_pair_suspiciously_accurate() -> None:
    """Historical peak within 0.5°F of observed → suspiciously_accurate."""
    hist = {12: 57.2}
    pair = v.compare_pair(
        model="gfs_seamless", target_date=date(2026, 4, 26),
        live_hourly={12: 57.0}, historical_hourly=hist,
        observed_high_f=57,
    )
    assert pair.vs_observed_class == "suspiciously_accurate"
    assert pair.abs_diff_vs_observed == pytest.approx(0.2)


def test_compare_pair_no_observation_default() -> None:
    """When no observation is provided, vs_observed_class is
    'no_observation' even though signal #1 still works."""
    pair = v.compare_pair(
        model="gfs_seamless", target_date=date(2026, 4, 25),
        live_hourly={0: 50.0}, historical_hourly={0: 50.1},
    )
    assert pair.vs_observed_class == "no_observation"
    assert pair.observed_high_f is None
    assert pair.abs_diff_vs_observed is None
    # Signal #1 still classified normally
    assert pair.classification == "tight"


def test_compare_pair_signal_2_works_without_live_data() -> None:
    """A probe-mode pair (no live data) still gets signal #2 from
    historical+observation."""
    pair = v.compare_pair(
        model="gfs_seamless", target_date=date(2026, 4, 26),
        live_hourly={}, historical_hourly={12: 58.5},
        observed_high_f=57,
    )
    assert pair.classification == "no_live_data"
    assert pair.historical_peak_f == pytest.approx(58.5)
    assert pair.vs_observed_class == "realistic"


# ===== _load_observed_high =====


def _make_observations_db(tmp_path: Path) -> Path:
    db = tmp_path / "observations.db"
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE observations (
            date           TEXT PRIMARY KEY,
            station_id     TEXT NOT NULL,
            observed_high_f INTEGER,
            observed_low_f  INTEGER,
            time_of_high   TEXT,
            time_of_low    TEXT,
            fetched_at_ms  INTEGER NOT NULL,
            source         TEXT NOT NULL,
            raw_cli_text   TEXT NOT NULL
        );
    """)
    conn.commit()
    conn.close()
    return db


def test_load_observed_high_returns_value(tmp_path: Path) -> None:
    db = _make_observations_db(tmp_path)
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO observations VALUES "
            "('2026-04-26','KNYC',57,42,'438 PM','649 AM',1,'src','x')"
        )
        conn.commit()
    with sqlite3.connect(db) as conn:
        assert v._load_observed_high(conn, date(2026, 4, 26)) == 57


def test_load_observed_high_missing_date(tmp_path: Path) -> None:
    db = _make_observations_db(tmp_path)
    with sqlite3.connect(db) as conn:
        assert v._load_observed_high(conn, date(2026, 4, 26)) is None


def test_load_observed_high_handles_null_db_conn() -> None:
    assert v._load_observed_high(None, date(2026, 4, 26)) is None


# ===== validate end-to-end with probe dates and observations =====


def test_validate_probe_dates_with_observations(tmp_path: Path) -> None:
    """Probe dates that have no live data should still produce signal
    #2 results when an observation exists."""
    db = _make_forecasts_db(tmp_path)
    obs_db = _make_observations_db(tmp_path)
    with sqlite3.connect(obs_db) as conn:
        conn.execute(
            "INSERT INTO observations VALUES "
            "('2026-04-26','KNYC',57,42,'438 PM','649 AM',1,'src','x')"
        )
        conn.commit()
    hist_client = mock.MagicMock()
    hist_client.fetch.return_value = {12: 58.0, 16: 56.5}

    results = v.validate(
        forecasts_db=db,
        models=["gfs_seamless"],
        start_date=None,
        end_date=date(2026, 4, 27),
        log=logging.getLogger("test"),
        hist_client=hist_client,
        observations_db=obs_db,
        probe_dates=[date(2026, 4, 26)],
    )
    assert len(results) == 1
    p = results[0]
    assert p.classification == "no_live_data"
    assert p.observed_high_f == 57
    assert p.historical_peak_f == pytest.approx(58.0)
    assert p.vs_observed_class == "realistic"


# ===== source filter =====


def _make_forecasts_db_with_source(tmp_path: Path) -> Path:
    """Match the post-Phase-3c-iii schema: source column added,
    backfill_progress table optional."""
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
            forecast_horizon_hours INTEGER NOT NULL,
            source TEXT NOT NULL DEFAULT 'live',
            effective_lead_time_hours INTEGER
        )
    """)
    conn.commit()
    conn.close()
    return db


def _insert_with_source(
    db: Path, *, fetched_at: int, model: str, target_date: str,
    target_hour: int | None, value: float, source: str,
    variable: str = "temperature_2m",
) -> None:
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO forecasts (fetched_at, model, target_date, "
            "target_hour, variable, value, forecast_horizon_hours, "
            "source) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (fetched_at, model, target_date, target_hour, variable,
             value, 0, source),
        )


def test_load_live_hourly_excludes_backfill_rows(tmp_path: Path) -> None:
    """REGRESSION: on overlap dates, the backfill rows have a more
    recent fetched_at than live rows. Without the source='live'
    filter, MAX(fetched_at) picks up the backfill values and signal
    #1 of the validator becomes trivial. The filter prevents this.
    """
    db = _make_forecasts_db_with_source(tmp_path)
    # Live row from 2026-04-26 (older fetched_at)
    _insert_with_source(
        db, fetched_at=1000, model="gfs_seamless",
        target_date="2026-04-26", target_hour=12, value=58.1,
        source="live",
    )
    # Backfill row for the same pair (newer fetched_at)
    _insert_with_source(
        db, fetched_at=9999, model="gfs_seamless",
        target_date="2026-04-26", target_hour=12, value=99.9,
        source="backfill",
    )
    with sqlite3.connect(db) as conn:
        result = v._load_live_hourly(
            conn, "gfs_seamless", date(2026, 4, 26),
        )
    assert result == {12: 58.1}  # live, not backfill


def test_load_backfill_hourly_isolates_backfill_rows(
    tmp_path: Path,
) -> None:
    db = _make_forecasts_db_with_source(tmp_path)
    _insert_with_source(
        db, fetched_at=1000, model="gfs_seamless",
        target_date="2026-04-26", target_hour=12, value=58.1,
        source="live",
    )
    _insert_with_source(
        db, fetched_at=9999, model="gfs_seamless",
        target_date="2026-04-26", target_hour=12, value=58.0,
        source="backfill",
    )
    with sqlite3.connect(db) as conn:
        bf_only = v._load_backfill_hourly(
            conn, "gfs_seamless", date(2026, 4, 26),
        )
    assert bf_only == {12: 58.0}


def test_load_live_hourly_falls_back_when_source_column_missing(
    tmp_path: Path,
) -> None:
    """A pre-Phase-3c-iii DB has no source column. The validator
    must still work against it (the live collector might be tested
    against an older fixture or a fresh dev DB)."""
    db = _make_forecasts_db(tmp_path)  # legacy fixture, no source col
    _insert_forecast(
        db, fetched_at=1000, model="gfs_seamless",
        target_date="2026-04-26", target_hour=12, value=58.1,
    )
    with sqlite3.connect(db) as conn:
        result = v._load_live_hourly(
            conn, "gfs_seamless", date(2026, 4, 26),
        )
    assert result == {12: 58.1}


# ===== compare_backfill_vs_live =====


def test_compare_backfill_vs_live_tight(tmp_path: Path) -> None:
    db = _make_forecasts_db_with_source(tmp_path)
    for h in range(24):
        _insert_with_source(
            db, fetched_at=1000 + h, model="gfs_seamless",
            target_date="2026-04-26", target_hour=h,
            value=50.0 + h * 0.1, source="live",
        )
        _insert_with_source(
            db, fetched_at=9000 + h, model="gfs_seamless",
            target_date="2026-04-26", target_hour=h,
            value=50.0 + h * 0.1, source="backfill",
        )
    with sqlite3.connect(db) as conn:
        result = v.compare_backfill_vs_live(
            conn, model="gfs_seamless", target_date=date(2026, 4, 26),
        )
    assert result.classification == "tight"
    assert result.paired_hours == 24
    assert result.max_abs_diff == pytest.approx(0.0)


def test_compare_backfill_vs_live_loose_flags_bug(
    tmp_path: Path,
) -> None:
    """A 1°F divergence on overlap pairs means the backfill and live
    captures disagree about the same archive — that's a bug."""
    db = _make_forecasts_db_with_source(tmp_path)
    _insert_with_source(
        db, fetched_at=1000, model="gfs_seamless",
        target_date="2026-04-26", target_hour=12, value=60.0,
        source="live",
    )
    _insert_with_source(
        db, fetched_at=9000, model="gfs_seamless",
        target_date="2026-04-26", target_hour=12, value=61.0,
        source="backfill",
    )
    with sqlite3.connect(db) as conn:
        result = v.compare_backfill_vs_live(
            conn, model="gfs_seamless", target_date=date(2026, 4, 26),
        )
    assert result.classification == "loose"
    assert result.max_abs_diff == pytest.approx(1.0)


def test_compare_backfill_vs_live_no_overlap_when_one_side_missing(
    tmp_path: Path,
) -> None:
    db = _make_forecasts_db_with_source(tmp_path)
    _insert_with_source(
        db, fetched_at=1000, model="gfs_seamless",
        target_date="2026-04-26", target_hour=12, value=60.0,
        source="live",
    )
    # No backfill row inserted
    with sqlite3.connect(db) as conn:
        result = v.compare_backfill_vs_live(
            conn, model="gfs_seamless", target_date=date(2026, 4, 26),
        )
    assert result.classification == "no_overlap"


def test_find_overlap_dates_returns_overlap_only(tmp_path: Path) -> None:
    db = _make_forecasts_db_with_source(tmp_path)
    # 2026-04-26: both
    _insert_with_source(
        db, fetched_at=1000, model="gfs_seamless",
        target_date="2026-04-26", target_hour=12, value=60.0,
        source="live",
    )
    _insert_with_source(
        db, fetched_at=9000, model="gfs_seamless",
        target_date="2026-04-26", target_hour=12, value=60.0,
        source="backfill",
    )
    # 2026-04-27: live only
    _insert_with_source(
        db, fetched_at=2000, model="gfs_seamless",
        target_date="2026-04-27", target_hour=12, value=70.0,
        source="live",
    )
    # 2026-02-15: backfill only
    _insert_with_source(
        db, fetched_at=8000, model="gfs_seamless",
        target_date="2026-02-15", target_hour=12, value=40.0,
        source="backfill",
    )
    with sqlite3.connect(db) as conn:
        overlaps = v.find_overlap_dates(conn, "gfs_seamless")
    assert overlaps == [date(2026, 4, 26)]


# ===== per_model_threshold_flags =====


def test_threshold_flags_canonical_models_at_40_percent() -> None:
    """The 4 canonical models warn at 40% suspiciously_accurate."""
    pairs = [
        v.PairResult(
            model="gfs_seamless", target_date=f"2026-04-{i+1:02d}",
            classification="no_live_data", paired_hours=0,
            max_abs_diff=None, mean_abs_diff=None,
            historical_peak_f=50.0, observed_high_f=50,
            abs_diff_vs_observed=0.1,
            vs_observed_class="suspiciously_accurate",
        )
        for i in range(5)
    ] + [
        v.PairResult(
            model="gfs_seamless", target_date=f"2026-04-{i+10:02d}",
            classification="no_live_data", paired_hours=0,
            max_abs_diff=None, mean_abs_diff=None,
            historical_peak_f=52.0, observed_high_f=50,
            abs_diff_vs_observed=2.0, vs_observed_class="realistic",
        )
        for i in range(5)
    ]
    flags = v.per_model_threshold_flags(pairs)
    assert len(flags) == 1
    assert flags[0]["model"] == "gfs_seamless"
    assert flags[0]["threshold"] == 0.40
    assert flags[0]["rate"] == 0.5  # 5 / 10
    assert flags[0]["warn"]


def test_threshold_flags_icon_at_55_percent() -> None:
    """ICON's resolution-advantage hypothesis allows up to 55 %
    suspiciously_accurate before warning."""
    pairs = [
        v.PairResult(
            model="icon_seamless", target_date=f"2026-04-{i+1:02d}",
            classification="no_live_data", paired_hours=0,
            max_abs_diff=None, mean_abs_diff=None,
            historical_peak_f=50.0, observed_high_f=50,
            abs_diff_vs_observed=0.1,
            vs_observed_class="suspiciously_accurate",
        )
        for i in range(5)
    ] + [
        v.PairResult(
            model="icon_seamless", target_date=f"2026-04-{i+10:02d}",
            classification="no_live_data", paired_hours=0,
            max_abs_diff=None, mean_abs_diff=None,
            historical_peak_f=52.0, observed_high_f=50,
            abs_diff_vs_observed=2.0, vs_observed_class="realistic",
        )
        for i in range(5)
    ]
    flags = v.per_model_threshold_flags(pairs)
    assert flags[0]["model"] == "icon_seamless"
    assert flags[0]["threshold"] == 0.55
    assert flags[0]["rate"] == 0.5
    assert not flags[0]["warn"]  # 50% < 55%


def test_threshold_flags_excludes_no_observation_pairs() -> None:
    """no_observation pairs aren't counted in either numerator or
    denominator — sparse observation backfill shouldn't dilute the
    rate."""
    pairs = [
        v.PairResult(
            model="gfs_seamless", target_date="2026-04-01",
            classification="no_live_data", paired_hours=0,
            max_abs_diff=None, mean_abs_diff=None,
            historical_peak_f=50.0, observed_high_f=50,
            abs_diff_vs_observed=0.1,
            vs_observed_class="suspiciously_accurate",
        ),
    ] + [
        v.PairResult(
            model="gfs_seamless", target_date=f"2026-04-{i+5:02d}",
            classification="no_live_data", paired_hours=0,
            max_abs_diff=None, mean_abs_diff=None,
            historical_peak_f=None, observed_high_f=None,
            abs_diff_vs_observed=None,
            vs_observed_class="no_observation",
        )
        for i in range(50)  # lots of no_observation pairs
    ]
    flags = v.per_model_threshold_flags(pairs)
    assert flags[0]["total_with_observation"] == 1
    assert flags[0]["rate"] == 1.0  # 1/1, not 1/51


def test_render_includes_vs_observed_columns() -> None:
    pairs = [
        v.PairResult(
            model="gfs_seamless", target_date="2026-04-26",
            classification="no_live_data", paired_hours=0,
            max_abs_diff=None, mean_abs_diff=None,
            historical_peak_f=58.0, observed_high_f=57,
            abs_diff_vs_observed=1.0, vs_observed_class="realistic",
        ),
        v.PairResult(
            model="ecmwf_ifs025", target_date="2026-04-26",
            classification="no_live_data", paired_hours=0,
            max_abs_diff=None, mean_abs_diff=None,
            historical_peak_f=57.1, observed_high_f=57,
            abs_diff_vs_observed=0.1,
            vs_observed_class="suspiciously_accurate",
        ),
    ]
    report = v.render_json(pairs, archive_cutoff_iso="2022-01-01")
    assert report["archive_cutoff"] == "2022-01-01"
    assert report["vs_observed_counts"]["realistic"] == 1
    assert report["vs_observed_counts"]["suspiciously_accurate"] == 1
    md = v.render_markdown(report)
    assert "vs_observed_class" in md
    assert "suspiciously_accurate" in md
    assert "Greenlight rule of thumb" in md
    assert "2022-01-01" in md
