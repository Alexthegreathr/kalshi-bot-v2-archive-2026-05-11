"""Tests for kalshi_bot.forecast.

Coverage:
  - schema creation (idempotent)
  - run lifecycle (start, finish, abandoned-sweep)
  - kalshi_env stamping on run rows  (regression: column must exist
    and must always be populated)
  - parse_response on realistic shapes (hourly, daily, missing fields,
    nulls in values)
  - insert_forecasts persists what parse_response produced
  - fetch_with_retry: succeeds after transient failures, gives up on
    sustained failures
  - compute_next_tick boundaries (between ticks, exactly on tick,
    end-of-day rollover)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from kalshi_bot.forecast import (
    ATTEMPT_LIMIT,
    DEFAULT_MODELS,
    ForecastRow,
    ForecastStore,
    OpenMeteoClient,
    compute_next_tick,
    fetch_cycle,
    fetch_with_retry,
    forecast_db_path,
    parse_response,
    run_collector,
)


# ===== schema / store =====


def test_schema_creates_idempotently(tmp_path: Path) -> None:
    db = tmp_path / "forecasts.db"
    ForecastStore(db).close()
    # Second open over same file must not raise.
    ForecastStore(db).close()


def test_wal_mode_is_enabled(tmp_path: Path) -> None:
    store = ForecastStore(tmp_path / "f.db")
    try:
        cur = store._conn.execute("PRAGMA journal_mode;")  # noqa: SLF001
        mode = cur.fetchone()[0]
    finally:
        store.close()
    assert str(mode).lower() == "wal"


def test_indexes_exist(tmp_path: Path) -> None:
    store = ForecastStore(tmp_path / "f.db")
    try:
        names = {
            r[0] for r in store._conn.execute(  # noqa: SLF001
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
    finally:
        store.close()
    assert "idx_forecasts_target_model" in names
    assert "idx_forecasts_fetched_at" in names


# ===== run lifecycle =====


def test_start_run_stamps_env_and_host(tmp_path: Path) -> None:
    store = ForecastStore(tmp_path / "f.db")
    try:
        run = store.start_run(kalshi_env="prod")
        latest = store.latest_run()
    finally:
        store.close()
    assert run.run_id >= 1
    assert latest is not None
    assert latest["kalshi_env"] == "prod"
    assert latest["stopped_at"] is None
    assert ":" in latest["host"]   # 'hostname:pid'


def test_run_kalshi_env_stamped_regression(tmp_path: Path) -> None:
    """Regression guard: kalshi_env column must exist on forecast_runs
    and every row inserted via start_run must populate it.

    Mirrors the same guard on the market collector — backtest must not
    silently mix demo and prod data even within a single forecast DB.
    """
    store = ForecastStore(tmp_path / "f.db")
    try:
        store.start_run(kalshi_env="prod")
        store.start_run(kalshi_env="demo")
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT kalshi_env FROM forecast_runs ORDER BY id"
        ).fetchall()
    finally:
        store.close()
    assert rows == [("prod",), ("demo",)]


def test_finish_run_records_stop_reason(tmp_path: Path) -> None:
    store = ForecastStore(tmp_path / "f.db")
    try:
        run = store.start_run(kalshi_env="prod")
        store.finish_run(run, stop_reason="sigterm")
        latest = store.latest_run()
    finally:
        store.close()
    assert latest is not None
    assert latest["stop_reason"] == "sigterm"
    assert latest["stopped_at"] is not None


def test_finish_run_is_idempotent(tmp_path: Path) -> None:
    store = ForecastStore(tmp_path / "f.db")
    try:
        run = store.start_run(kalshi_env="prod")
        store.finish_run(run, stop_reason="first")
        first_stop = store.latest_run()
        assert first_stop is not None
        first_at = first_stop["stopped_at"]
        store.finish_run(run, stop_reason="second")
        second = store.latest_run()
    finally:
        store.close()
    assert second is not None
    assert second["stop_reason"] == "first"
    assert second["stopped_at"] == first_at


def test_sweep_abandoned_runs(tmp_path: Path) -> None:
    store = ForecastStore(tmp_path / "f.db")
    try:
        good = store.start_run(kalshi_env="prod")
        store.finish_run(good, stop_reason="sigterm")
        bad = store.start_run(kalshi_env="prod")
        # do not finish `bad`
        n = store.sweep_abandoned_runs()
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT id, stop_reason, stopped_at FROM forecast_runs ORDER BY id"
        ).fetchall()
    finally:
        store.close()
    assert n == 1
    assert rows[0][1] == "sigterm"
    assert rows[1][0] == bad.run_id
    assert rows[1][1] == "abandoned"
    assert rows[1][2] is None  # we don't fabricate the unknown timestamp


# ===== forecast_db_path helper =====


def test_forecast_db_path_env_separation(tmp_path: Path) -> None:
    p_prod = forecast_db_path(data_dir=tmp_path, env="prod")
    p_demo = forecast_db_path(data_dir=tmp_path, env="demo")
    assert p_prod != p_demo
    assert p_prod.name == "forecasts_prod.db"
    assert p_demo.name == "forecasts_demo.db"


def test_forecast_db_path_rejects_invalid_env(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="invalid env"):
        forecast_db_path(data_dir=tmp_path, env="staging")


# ===== response parsing =====


def _real_shape_response() -> dict[str, Any]:
    """Mirror of an actual Open-Meteo response captured 2026-04-26."""
    return {
        "latitude": 40.78,
        "longitude": -73.97,
        "timezone": "America/New_York",
        "utc_offset_seconds": -14400,
        "hourly_units": {"time": "iso8601", "temperature_2m": "°F"},
        "hourly": {
            "time": [
                "2026-04-26T00:00", "2026-04-26T01:00",
                "2026-04-26T02:00", "2026-04-26T15:00",
            ],
            "temperature_2m": [41.5, 41.3, 42.0, 60.0],
        },
        "daily_units": {
            "time": "iso8601",
            "temperature_2m_max": "°F",
            "temperature_2m_min": "°F",
        },
        "daily": {
            "time": ["2026-04-26", "2026-04-27"],
            "temperature_2m_max": [53.5, 61.4],
            "temperature_2m_min": [41.3, 38.4],
        },
    }


def test_parse_response_real_shape() -> None:
    fetched_at = int(
        datetime(2026, 4, 26, 4, 0, 0, tzinfo=timezone.utc).timestamp() * 1000
    )
    rows = parse_response(
        response=_real_shape_response(),
        model="gfs_seamless",
        fetched_at_ms=fetched_at,
    )
    # 4 hourly + 2*2 daily = 8 rows
    assert len(rows) == 8

    hourly = [r for r in rows if r.target_hour is not None]
    daily = [r for r in rows if r.target_hour is None]
    assert len(hourly) == 4
    assert len(daily) == 4

    # All rows attributed to the requested model.
    assert {r.model for r in rows} == {"gfs_seamless"}

    # First hourly row spot-check.
    h0 = hourly[0]
    assert h0.variable == "temperature_2m"
    assert h0.target_date == "2026-04-26"
    assert h0.target_hour == 0
    assert h0.value == 41.5

    # Daily rows include both max and min variables.
    daily_vars = {r.variable for r in daily}
    assert daily_vars == {"temperature_2m_max", "temperature_2m_min"}

    # Horizons are signed integers; first hourly target is at 00:00 NY local
    # which is 04:00 UTC = exactly the fetched_at timestamp → 0h horizon.
    assert h0.forecast_horizon_hours == 0


def test_parse_response_handles_empty() -> None:
    assert parse_response(response={}, model="x", fetched_at_ms=1) == []


def test_parse_response_handles_garbage_sections() -> None:
    rows = parse_response(
        response={"hourly": "garbage", "daily": 42},
        model="x",
        fetched_at_ms=1,
    )
    assert rows == []


def test_parse_response_skips_null_values() -> None:
    response = {
        "hourly": {
            "time": ["2026-04-26T15:00", "2026-04-26T16:00"],
            "temperature_2m": [70.5, None],
        },
    }
    rows = parse_response(
        response=response, model="x", fetched_at_ms=1714003200000,
    )
    assert len(rows) == 1
    assert rows[0].value == 70.5


def test_parse_response_skips_malformed_timestamps() -> None:
    response = {
        "hourly": {
            "time": ["not-a-time", "2026-04-26T15:00"],
            "temperature_2m": [70.5, 72.0],
        },
    }
    rows = parse_response(
        response=response, model="x", fetched_at_ms=1714003200000,
    )
    assert len(rows) == 1
    assert rows[0].target_hour == 15


def test_insert_forecasts_persists_rows(tmp_path: Path) -> None:
    store = ForecastStore(tmp_path / "f.db")
    try:
        rows = [
            ForecastRow("best_match", "2026-04-26", 15,
                        "temperature_2m", 70.5, 1),
            ForecastRow("best_match", "2026-04-26", None,
                        "temperature_2m_max", 75.0, 9),
        ]
        n = store.insert_forecasts(1714003200000, rows)
        total = store.total_count()
        by_model = store.count_by_model()
    finally:
        store.close()
    assert n == 2
    assert total == 2
    assert by_model == {"best_match": 2}


# ===== retry logic =====


def _mock_client(handler: Any) -> OpenMeteoClient:
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    return OpenMeteoClient(http=http)


def test_fetch_with_retry_succeeds_after_failures() -> None:
    """First two attempts return 503, third returns 200 with payload."""
    call_count = {"n": 0}
    payload = _real_shape_response()

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        if call_count["n"] < 3:
            return httpx.Response(503, json={"error": "service unavailable"})
        return httpx.Response(200, json=payload)

    client = _mock_client(handler)
    try:
        result = fetch_with_retry(
            client, "best_match",
            attempt_limit=ATTEMPT_LIMIT, base_delay_s=0.001,
        )
    finally:
        client.close()
    assert result is not None
    assert call_count["n"] == 3
    assert result["timezone"] == "America/New_York"


def test_fetch_with_retry_gives_up_after_attempt_limit() -> None:
    """All attempts fail → returns None, doesn't raise."""
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        return httpx.Response(503)

    client = _mock_client(handler)
    try:
        result = fetch_with_retry(
            client, "best_match",
            attempt_limit=ATTEMPT_LIMIT, base_delay_s=0.001,
        )
    finally:
        client.close()
    assert result is None
    assert call_count["n"] == ATTEMPT_LIMIT


def test_fetch_with_retry_handles_invalid_json() -> None:
    """Non-dict response also counts as a retryable failure."""
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        if call_count["n"] == 1:
            return httpx.Response(200, json=[1, 2, 3])  # not a dict
        return httpx.Response(200, json=_real_shape_response())

    client = _mock_client(handler)
    try:
        result = fetch_with_retry(
            client, "best_match", base_delay_s=0.001,
        )
    finally:
        client.close()
    assert result is not None
    assert call_count["n"] == 2


def test_fetch_cycle_writes_one_row_set_per_model(tmp_path: Path) -> None:
    """Two-model cycle with mock OK responses → both attributed correctly."""
    payload = _real_shape_response()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    store = ForecastStore(tmp_path / "f.db")
    client = _mock_client(handler)
    try:
        counts = fetch_cycle(
            client=client, store=store,
            models=("best_match", "gfs_seamless"),
        )
        by_model = store.count_by_model()
    finally:
        client.close()
        store.close()
    assert set(counts.keys()) == {"best_match", "gfs_seamless"}
    # 8 rows per model on the synthetic payload (4 hourly + 4 daily).
    assert counts["best_match"] == 8
    assert counts["gfs_seamless"] == 8
    assert by_model == {"best_match": 8, "gfs_seamless": 8}


def test_fetch_cycle_failed_model_does_not_break_others(
    tmp_path: Path,
) -> None:
    """One bad model is skipped, others still complete."""
    payload = _real_shape_response()

    def handler(request: httpx.Request) -> httpx.Response:
        # The model name is in the URL query string.
        if "models=gfs_seamless" in str(request.url):
            return httpx.Response(503)
        return httpx.Response(200, json=payload)

    store = ForecastStore(tmp_path / "f.db")
    client = _mock_client(handler)
    try:
        counts = fetch_cycle(
            client=client, store=store,
            models=("best_match", "gfs_seamless"),
        )
    finally:
        client.close()
        store.close()
    assert counts["best_match"] == 8
    assert counts["gfs_seamless"] == 0


# ===== schedule helpers =====


def test_compute_next_tick_between_ticks() -> None:
    now = datetime(2026, 4, 26, 5, 30, 0, tzinfo=timezone.utc)
    expected = datetime(2026, 4, 26, 6, 0, 0, tzinfo=timezone.utc)
    assert compute_next_tick(now) == expected


def test_compute_next_tick_exactly_on_tick_returns_next() -> None:
    now = datetime(2026, 4, 26, 6, 0, 0, tzinfo=timezone.utc)
    expected = datetime(2026, 4, 26, 12, 0, 0, tzinfo=timezone.utc)
    assert compute_next_tick(now) == expected


def test_compute_next_tick_end_of_day_rolls_over() -> None:
    now = datetime(2026, 4, 26, 23, 0, 0, tzinfo=timezone.utc)
    expected = datetime(2026, 4, 27, 0, 0, 0, tzinfo=timezone.utc)
    assert compute_next_tick(now) == expected


def test_compute_next_tick_after_18_rolls_to_next_day() -> None:
    now = datetime(2026, 4, 26, 18, 1, 0, tzinfo=timezone.utc)
    expected = datetime(2026, 4, 27, 0, 0, 0, tzinfo=timezone.utc)
    assert compute_next_tick(now) == expected


def test_compute_next_tick_rejects_naive_datetime() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        compute_next_tick(datetime(2026, 4, 26, 5, 30, 0))


def test_default_models_are_unique_and_ordered() -> None:
    """Caller relies on stable order for subscribe ID determinism."""
    assert len(DEFAULT_MODELS) == len(set(DEFAULT_MODELS))
    assert DEFAULT_MODELS[0] == "best_match"


# ===== stop_reason naming consistency =====


def test_signal_stop_reason_maps_sigterm_and_sigint() -> None:
    """Both collectors record stop_reason via this helper, so the mapping
    must be 'sigterm' for SIGTERM and 'sigint' for SIGINT — operators
    expect identical naming when querying market and forecast run rows."""
    import signal as _signal
    from kalshi_bot.signals import signal_stop_reason

    assert signal_stop_reason(_signal.SIGTERM) == "sigterm"
    assert signal_stop_reason(_signal.SIGINT) == "sigint"


def test_run_collector_default_stop_reason_is_sigterm(tmp_path: Path) -> None:
    """When the stop event is set with no signal info available, the
    forecast collector must record 'sigterm' (matches the market
    collector's graceful-shutdown stop_reason)."""
    import threading

    db = tmp_path / "forecasts.db"
    stop = threading.Event()
    stop.set()  # ensure run_collector exits the loop immediately

    run_collector(
        db_path=db, kalshi_env="demo", stop=stop,
        initial_fetch=False,
    )

    store = ForecastStore(db)
    try:
        latest = store.latest_run()
    finally:
        store.close()
    assert latest is not None
    assert latest["stop_reason"] == "sigterm"


def test_run_collector_uses_holder_value_when_provided(tmp_path: Path) -> None:
    """If the script-level signal handler records the actual signal name
    in the holder, run_collector must honour it (so SIGINT produces
    'sigint', not the 'sigterm' default)."""
    import threading

    db = tmp_path / "forecasts.db"
    stop = threading.Event()
    stop.set()
    holder: list[str] = ["sigint"]

    run_collector(
        db_path=db, kalshi_env="demo", stop=stop,
        initial_fetch=False, stop_reason_holder=holder,
    )

    store = ForecastStore(db)
    try:
        latest = store.latest_run()
    finally:
        store.close()
    assert latest is not None
    assert latest["stop_reason"] == "sigint"
