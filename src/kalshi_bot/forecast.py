"""Forecast data collector — Open-Meteo poller for NYC weather forecasts.

Companion service to the market-data collector (`ws.py`). Runs as a
separate process with a separate SQLite database; the two collectors
share no state and can be started, stopped, or restarted independently.

Poller cadence: every 6 hours at 00/06/12/18 UTC with ±5 minute jitter
to avoid hammering the API at exact tick boundaries. On startup we run
one immediate fetch so operators see data right away, then settle into
the scheduled cadence.

Storage: `data/forecasts_<env>.db`. Schema mirrors the market collector
patterns (env-stamped run rows, abandoned-run sweep on startup, WAL).
The `_prod` / `_demo` filename suffix is the same separation pattern as
`events_<env>.db` so a backtester pointing at the wrong file sees an
empty result rather than mixed data.

Open-Meteo is unauthenticated; the free public tier permits 10,000
requests/day. Default config is 5 models × 4 cycles/day = 20 calls/day.

Sync by design — Open-Meteo's calls are infrequent and adding asyncio
buys nothing here.
"""

from __future__ import annotations

import logging
import os
import random
import socket
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Final
from zoneinfo import ZoneInfo

import httpx


_LOG = logging.getLogger("kalshi_bot.forecast")

# --- target location: Central Park NYC, official KXHIGHNY observation site
CENTRAL_PARK_LAT: Final[float] = 40.7794
CENTRAL_PARK_LON: Final[float] = -73.9692

# Open-Meteo public free-tier endpoint (no API key required).
OPEN_METEO_BASE: Final[str] = "https://api.open-meteo.com/v1/forecast"

# Open-Meteo accepts a timezone name and returns hourly/daily timestamps
# in that local time. We use NY local so daily extremes align with the
# KXHIGHNY-YYMMDD ticker date convention.
TIMEZONE: Final[str] = "America/New_York"
_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")

# Models to pull. Each is a separate API call so per-model attribution
# is preserved in storage. Keep this tuple ordered — it determines the
# call sequence in each cycle.
DEFAULT_MODELS: Final[tuple[str, ...]] = (
    "best_match",
    "gfs_seamless",
    "ecmwf_ifs025",
    "icon_seamless",
    "gem_seamless",
)

HOURLY_VARS: Final[tuple[str, ...]] = ("temperature_2m",)
DAILY_VARS: Final[tuple[str, ...]] = (
    "temperature_2m_max", "temperature_2m_min",
)
FORECAST_DAYS: Final[int] = 7

# Cadence: every 6h at these UTC hours, ±jitter.
SCHEDULE_HOURS_UTC: Final[tuple[int, ...]] = (0, 6, 12, 18)
JITTER_SECONDS: Final[int] = 5 * 60

# Retry budget for a single model's fetch.
ATTEMPT_LIMIT: Final[int] = 3
RETRY_BASE_DELAY_S: Final[float] = 2.0


_SCHEMA: Final[str] = """
CREATE TABLE IF NOT EXISTS forecasts (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    fetched_at              INTEGER NOT NULL,
    model                   TEXT NOT NULL,
    target_date             TEXT NOT NULL,
    target_hour             INTEGER,
    variable                TEXT NOT NULL,
    value                   REAL NOT NULL,
    forecast_horizon_hours  INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_forecasts_target_model
    ON forecasts(target_date, model);

CREATE INDEX IF NOT EXISTS idx_forecasts_fetched_at
    ON forecasts(fetched_at);

CREATE TABLE IF NOT EXISTS forecast_runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at   INTEGER NOT NULL,
    stopped_at   INTEGER,
    stop_reason  TEXT,
    kalshi_env   TEXT NOT NULL,
    host         TEXT NOT NULL
);
"""


# ===== module-level helpers =====


def now_ms() -> int:
    """Current unix timestamp in milliseconds."""
    return int(time.time() * 1000)


def host_id() -> str:
    """Stable identifier for this process: '<hostname>:<pid>'."""
    try:
        h = socket.gethostname()
    except OSError:
        h = "unknown"
    return f"{h}:{os.getpid()}"


def forecast_db_path(*, data_dir: Path, env: str) -> Path:
    """Return the SQLite path that owns forecasts for the given env.

    Mirrors `scripts/collect.py:db_path_for_env` for the market DB.
    Same env-suffix pattern so demo and prod can never share storage.
    """
    if env not in {"demo", "prod"}:
        raise ValueError(f"forecast_db_path: invalid env {env!r}")
    return data_dir / f"forecasts_{env}.db"


# ===== data classes =====


@dataclass(frozen=True)
class ForecastRow:
    """One forecast point. Maps 1:1 to a row in the `forecasts` table."""

    model: str
    target_date: str           # 'YYYY-MM-DD' in NY local time
    target_hour: int | None    # 0–23 for hourly rows, None for daily
    variable: str
    value: float
    forecast_horizon_hours: int


@dataclass(frozen=True)
class ForecastRunHandle:
    """Returned by `start_run` so the collector can close the row later."""

    run_id: int
    started_at_ms: int


# ===== storage =====


class ForecastStore:
    """SQLite persistence for forecast data.

    Single-writer model. WAL mode allows concurrent read-only consumers
    (verification scripts, backtests) without blocking the writer.
    """

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._conn = sqlite3.connect(
            str(path), isolation_level=None, check_same_thread=False
        )
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.executescript(_SCHEMA)

    # --- run lifecycle (mirrors EventStore semantics) ---

    def sweep_abandoned_runs(self) -> int:
        """Mark prior unfinished runs as abandoned. Returns rowcount."""
        cur = self._conn.execute(
            "UPDATE forecast_runs SET stop_reason='abandoned' "
            "WHERE stopped_at IS NULL AND stop_reason IS NULL"
        )
        return cur.rowcount

    def start_run(self, *, kalshi_env: str) -> ForecastRunHandle:
        ts = now_ms()
        cur = self._conn.execute(
            "INSERT INTO forecast_runs (started_at, kalshi_env, host) "
            "VALUES (?, ?, ?)",
            (ts, kalshi_env, host_id()),
        )
        rid = cur.lastrowid
        if rid is None:
            raise RuntimeError(
                "sqlite did not return lastrowid for forecast_runs insert"
            )
        return ForecastRunHandle(run_id=rid, started_at_ms=ts)

    def finish_run(self, handle: ForecastRunHandle, *, stop_reason: str) -> None:
        """Close out a run row. Idempotent: second call is a no-op."""
        self._conn.execute(
            "UPDATE forecast_runs SET stopped_at=?, stop_reason=? "
            "WHERE id=? AND stopped_at IS NULL",
            (now_ms(), stop_reason, handle.run_id),
        )

    # --- writes ---

    def insert_forecasts(
        self, fetched_at_ms: int, rows: list[ForecastRow],
    ) -> int:
        if not rows:
            return 0
        self._conn.executemany(
            "INSERT INTO forecasts "
            "(fetched_at, model, target_date, target_hour, variable, "
            " value, forecast_horizon_hours) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    fetched_at_ms, r.model, r.target_date, r.target_hour,
                    r.variable, r.value, r.forecast_horizon_hours,
                )
                for r in rows
            ],
        )
        return len(rows)

    # --- read helpers ---

    def latest_run(self) -> dict[str, Any] | None:
        with closing(self._conn.execute(
            "SELECT id, started_at, stopped_at, stop_reason, kalshi_env, host "
            "FROM forecast_runs ORDER BY id DESC LIMIT 1"
        )) as cur:
            row = cur.fetchone()
        if row is None:
            return None
        return {
            "id": row[0], "started_at": row[1], "stopped_at": row[2],
            "stop_reason": row[3], "kalshi_env": row[4], "host": row[5],
        }

    def count_by_model(self) -> dict[str, int]:
        with closing(self._conn.execute(
            "SELECT model, COUNT(*) FROM forecasts GROUP BY model ORDER BY model"
        )) as cur:
            return {str(m): int(n) for m, n in cur.fetchall()}

    def total_count(self) -> int:
        with closing(self._conn.execute(
            "SELECT COUNT(*) FROM forecasts"
        )) as cur:
            return int(cur.fetchone()[0])

    def close(self) -> None:
        self._conn.close()


# ===== response parsing =====


def parse_response(
    *,
    response: dict[str, Any],
    model: str,
    fetched_at_ms: int,
) -> list[ForecastRow]:
    """Convert one Open-Meteo JSON response into ForecastRow objects.

    Robust to missing fields — every section is checked before iteration
    so a malformed or partial response yields a (possibly empty) list
    rather than raising. The caller decides whether an empty list is
    worth a warning based on the count.

    Time interpretation: Open-Meteo with timezone=America/New_York
    returns timestamps as naïve ISO strings in NY local time. We
    attach _NY_TZ before computing the UTC horizon so DST is handled
    correctly by zoneinfo.
    """
    rows: list[ForecastRow] = []

    hourly = response.get("hourly")
    if isinstance(hourly, dict):
        times = hourly.get("time")
        if isinstance(times, list):
            for var in HOURLY_VARS:
                values = hourly.get(var)
                if not isinstance(values, list):
                    continue
                for ts_str, val in zip(times, values):
                    if val is None or not isinstance(ts_str, str):
                        continue
                    try:
                        local_dt = datetime.fromisoformat(ts_str).replace(
                            tzinfo=_NY_TZ
                        )
                    except ValueError:
                        continue
                    date_part, _, time_part = ts_str.partition("T")
                    try:
                        hr = int(time_part.split(":")[0]) if time_part else 0
                    except (ValueError, IndexError):
                        continue
                    horizon = _horizon_hours(local_dt, fetched_at_ms)
                    try:
                        rows.append(ForecastRow(
                            model=model,
                            target_date=date_part,
                            target_hour=hr,
                            variable=var,
                            value=float(val),
                            forecast_horizon_hours=horizon,
                        ))
                    except (TypeError, ValueError):
                        continue

    daily = response.get("daily")
    if isinstance(daily, dict):
        days = daily.get("time")
        if isinstance(days, list):
            for var in DAILY_VARS:
                values = daily.get(var)
                if not isinstance(values, list):
                    continue
                for date_str, val in zip(days, values):
                    if val is None or not isinstance(date_str, str):
                        continue
                    try:
                        local_dt = datetime.fromisoformat(date_str).replace(
                            tzinfo=_NY_TZ
                        )
                    except ValueError:
                        continue
                    horizon = _horizon_hours(local_dt, fetched_at_ms)
                    try:
                        rows.append(ForecastRow(
                            model=model,
                            target_date=date_str,
                            target_hour=None,
                            variable=var,
                            value=float(val),
                            forecast_horizon_hours=horizon,
                        ))
                    except (TypeError, ValueError):
                        continue

    return rows


def _horizon_hours(target_dt: datetime, fetched_at_ms: int) -> int:
    """Hours from fetched_at to target_dt (signed, rounded toward zero)."""
    target_ms = int(target_dt.timestamp() * 1000)
    return int((target_ms - fetched_at_ms) // 3_600_000)


# ===== HTTP client =====


class OpenMeteoClient:
    """Thin httpx wrapper for Open-Meteo's forecast endpoint.

    Owns its httpx.Client unless one is injected (for tests). Each
    `fetch_model` call hits the public endpoint with our standard
    parameters plus the requested model name.
    """

    def __init__(
        self,
        *,
        latitude: float = CENTRAL_PARK_LAT,
        longitude: float = CENTRAL_PARK_LON,
        http: httpx.Client | None = None,
    ) -> None:
        self._lat = latitude
        self._lon = longitude
        self._http = http if http is not None else httpx.Client(
            timeout=httpx.Timeout(connect=10.0, read=30.0,
                                  write=10.0, pool=5.0),
            headers={"Accept": "application/json"},
        )

    def fetch_model(self, model: str) -> dict[str, Any]:
        """Fetch one model. Raises httpx.HTTPError on transport / status failure."""
        params = {
            "latitude": str(self._lat),
            "longitude": str(self._lon),
            "hourly": ",".join(HOURLY_VARS),
            "daily": ",".join(DAILY_VARS),
            "temperature_unit": "fahrenheit",
            "forecast_days": str(FORECAST_DAYS),
            "timezone": TIMEZONE,
            "models": model,
        }
        r = self._http.get(OPEN_METEO_BASE, params=params)
        r.raise_for_status()
        data: Any = r.json()
        if not isinstance(data, dict):
            raise ValueError(
                f"Open-Meteo returned non-object response: "
                f"{type(data).__name__}"
            )
        return data

    def close(self) -> None:
        self._http.close()


def fetch_with_retry(
    client: OpenMeteoClient,
    model: str,
    *,
    attempt_limit: int = ATTEMPT_LIMIT,
    base_delay_s: float = RETRY_BASE_DELAY_S,
) -> dict[str, Any] | None:
    """Fetch one model with exponential backoff. Returns None on final failure.

    Exception strategy: any httpx.HTTPError or ValueError counts as a
    retryable failure. We sleep `base_delay_s * 2**attempt` between
    attempts. Caller treats `None` as "skip this model for this cycle"
    and logs at WARNING level — never crashes the service on a
    transient API blip.
    """
    last_exc: Exception | None = None
    for attempt in range(attempt_limit):
        try:
            return client.fetch_model(model)
        except (httpx.HTTPError, ValueError) as exc:
            last_exc = exc
            if attempt < attempt_limit - 1:
                delay = base_delay_s * (2 ** attempt)
                _LOG.warning(
                    "forecast: %s fetch attempt %d/%d failed: %s; "
                    "retrying in %.1fs",
                    model, attempt + 1, attempt_limit, exc, delay,
                )
                time.sleep(delay)
    _LOG.warning(
        "forecast: %s fetch failed permanently after %d attempts: %s",
        model, attempt_limit, last_exc,
    )
    return None


def fetch_cycle(
    *,
    client: OpenMeteoClient,
    store: ForecastStore,
    models: tuple[str, ...] = DEFAULT_MODELS,
) -> dict[str, int]:
    """Run one cycle across all models. Returns row-count per model.

    A failed model contributes 0 to its slot. Other models continue.
    """
    fetched_at = now_ms()
    counts: dict[str, int] = {}
    for model in models:
        data = fetch_with_retry(client, model)
        if data is None:
            counts[model] = 0
            continue
        rows = parse_response(
            response=data, model=model, fetched_at_ms=fetched_at,
        )
        n = store.insert_forecasts(fetched_at, rows)
        counts[model] = n
        _LOG.info("forecast: %s → %d rows inserted", model, n)
    return counts


# ===== scheduling =====


def compute_next_tick(
    now_utc: datetime,
    *,
    schedule_hours: tuple[int, ...] = SCHEDULE_HOURS_UTC,
) -> datetime:
    """Return the next scheduled UTC tick strictly after `now_utc`.

    Pure helper exported for unit testing. The collector adds jitter
    on top of the value this returns; this function itself is jitter-
    free and deterministic.
    """
    if now_utc.tzinfo is None:
        raise ValueError("now_utc must be timezone-aware")
    today = now_utc.date()
    candidates: list[datetime] = []
    for day_offset in (0, 1):
        d = today + timedelta(days=day_offset)
        for h in schedule_hours:
            candidates.append(
                datetime(d.year, d.month, d.day, h, 0, 0, tzinfo=timezone.utc)
            )
    for c in candidates:
        if c > now_utc:
            return c
    raise RuntimeError(
        "compute_next_tick: no future candidate (impossible with 2 days)"
    )


def jittered_wait_seconds(
    target: datetime,
    now: datetime,
    *,
    jitter_seconds: int = JITTER_SECONDS,
) -> float:
    """Return seconds to wait from `now` until `target` plus ±jitter."""
    base = (target - now).total_seconds()
    jitter = random.uniform(-jitter_seconds, jitter_seconds)
    return max(0.0, base + jitter)


# ===== top-level loop =====


def run_collector(
    *,
    db_path: Path,
    kalshi_env: str,
    stop: threading.Event,
    models: tuple[str, ...] = DEFAULT_MODELS,
    initial_fetch: bool = True,
    stop_reason_holder: list[str] | None = None,
) -> None:
    """Long-running collector loop. Returns when `stop` is set.

    Always exits via the finally block so the run row is finalised even
    on unexpected exception. Callers wire SIGINT/SIGTERM to set `stop`.

    `stop_reason_holder`: optional single-element list the caller fills
    from a signal handler with the lowercased signal name (e.g. 'sigterm').
    On clean exit the value is recorded in the run row; default 'sigterm'
    matches the market collector's naming when no signal info is available.
    """
    store = ForecastStore(db_path)
    client = OpenMeteoClient()

    abandoned = store.sweep_abandoned_runs()
    if abandoned > 0:
        _LOG.warning(
            "forecast: marked %d prior run(s) as abandoned "
            "(previous collector(s) did not shut down cleanly)",
            abandoned,
        )

    run = store.start_run(kalshi_env=kalshi_env)
    _LOG.info(
        "forecast: started run id=%d at %d (host=%s)",
        run.run_id, run.started_at_ms, host_id(),
    )

    stop_reason = "unknown"
    try:
        if initial_fetch:
            _LOG.info("forecast: running initial fetch on startup")
            counts = fetch_cycle(client=client, store=store, models=models)
            _LOG.info("forecast: initial fetch complete — %s", counts)

        while not stop.is_set():
            now = datetime.now(timezone.utc)
            target = compute_next_tick(now)
            wait_s = jittered_wait_seconds(target, now)
            _LOG.info(
                "forecast: next fetch at %s UTC (wait %.0fs with jitter)",
                target.strftime("%Y-%m-%d %H:%M"), wait_s,
            )
            deadline = time.monotonic() + wait_s
            while time.monotonic() < deadline and not stop.is_set():
                remaining = deadline - time.monotonic()
                stop.wait(min(30.0, max(0.1, remaining)))
            if stop.is_set():
                break

            counts = fetch_cycle(client=client, store=store, models=models)
            _LOG.info("forecast: cycle complete — %s", counts)

        if stop_reason_holder:
            stop_reason = stop_reason_holder[0]
        else:
            stop_reason = "sigterm"
    except Exception as exc:  # noqa: BLE001
        _LOG.exception("forecast: collector crashed: %s", exc)
        stop_reason = f"crash:{type(exc).__name__}"
    finally:
        store.finish_run(run, stop_reason=stop_reason)
        _LOG.info(
            "forecast: finished run id=%d stop_reason=%s total_rows=%d",
            run.run_id, stop_reason, store.total_count(),
        )
        client.close()
        store.close()
