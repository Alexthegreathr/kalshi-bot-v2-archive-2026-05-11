"""Phase 3c-iii entrypoint: backfill historical forecasts from Open-Meteo.

Pulls Open-Meteo's historical-forecast values for every (model,
target_date) in the configured window and writes them into
``data/forecasts_<env>.db`` alongside the live-collected stream.

## Constraints baked in (from Phase 3c-i validation)

These are not negotiable here. They were verified in the Phase 3c-i
probe and locked in via TECHDEBT.md / PHASE_3A_BRIEF.md:

  - The historical-forecast endpoint serves **short-lead forecasts**
    (~12-24 h). We tag every backfilled row with
    ``effective_lead_time_hours = 18``: the conservative upper-mid of
    the 12-24 h range. Backtest skill claims will be against an
    18 h-lead-time benchmark; live deployment at any lead ≤ 18 h
    will be at-least-as-skilled. This biases backtest toward
    pessimism, consistent with how the fee model and cost-basis
    decisions handle uncertainty.
  - Backfilled rows are tagged ``source='backfill'`` so downstream
    consumers can filter cleanly. Live rows existing before the
    migration get ``source='live'`` by default.
  - ``best_match`` and ``gfs_seamless`` are byte-equivalent in
    Open-Meteo as of 2026-04-28; we still backfill both so the
    equivalence stays observable in production data.

## Storage layout

Each (model, target_date) request returns 24 hourly
``temperature_2m`` values plus daily ``temperature_2m_max`` and
``temperature_2m_min`` aggregates in a single Open-Meteo call. We
insert:

  - 24 rows: target_hour = 0..23, variable = 'temperature_2m'
  - 1 row:   target_hour = NULL,  variable = 'temperature_2m_max'
  - 1 row:   target_hour = NULL,  variable = 'temperature_2m_min'

26 rows per (model, target_date) when daily aggregates are present;
fewer when Open-Meteo returns nulls for a model on a given date.

The daily-aggregate values matter because the validator's
peak-vs-observed signal previously derived peaks from
``max(hourly_values)`` — a 0-1 °F sampling-bias underestimate. With
the explicit daily max in the DB, downstream code (Phase 3a backtest,
Phase 3d strategy) can use the unbiased value.

## Resumability

A small ``backfill_progress`` table records per-(date, model)
completion state. The main loop skips pairs already marked
``completed`` and replaces pairs in any other state, so a SIGTERM in
the middle of a run is safe to resume from. Writes per pair happen
inside a single transaction (DELETE existing backfill rows for the
pair, INSERT new ones, mark ``completed``) so the table never
contains a half-written pair.

## Operational

  - 1 request / 2 seconds (matches validator). 445 pairs ≈ 15 minutes.
  - Single retry-with-backoff (5 s) on HTTP 5xx / timeout / JSON error.
  - HTTP 4xx is treated as permanent (no retry).
  - Per-pair failures are logged + recorded as ``failed`` and the run
    continues. Final summary lists failures and writes
    ``failed_pairs.csv`` for follow-up.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sqlite3
import sys
import time as _time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Final

import httpx


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from kalshi_bot.config import ConfigError, load_config  # noqa: E402
from kalshi_bot.forecast import (  # noqa: E402
    CENTRAL_PARK_LAT,
    CENTRAL_PARK_LON,
    DEFAULT_MODELS,
    TIMEZONE,
    forecast_db_path,
)


_DATA_DIR = _PROJECT_ROOT / "data"
_VALIDATION_DIR = _DATA_DIR / "validation"

_HIST_BASE_URL: Final[str] = (
    "https://historical-forecast-api.open-meteo.com/v1/forecast"
)
_USER_AGENT: Final[str] = (
    "kalshi-bot-historical-backfill alexanderyro@icloud.com"
)
_HTTP_TIMEOUT_SEC: Final[float] = 30.0
_RATE_LIMIT_SEC: Final[float] = 2.0
_RETRY_BACKOFF_SEC: Final[float] = 5.0

# Conservative upper-mid of the 12-24 h short-lead range Open-Meteo
# serves on the historical-forecast endpoint. See module docstring.
_BACKFILL_EFFECTIVE_LEAD_HOURS: Final[int] = 18

# Default window (overridable on CLI). 89 days ending yesterday.
_DEFAULT_BACKFILL_DAYS: Final[int] = 89

# Progress logging cadence
_PROGRESS_EVERY_N: Final[int] = 100
_PROGRESS_EVERY_SEC: Final[float] = 300.0


# ===== schema migration =====


def ensure_backfill_schema(conn: sqlite3.Connection) -> None:
    """Apply the backfill schema additions if not already present.

    Idempotent. Safe to run on every script invocation.

    Adds two columns to ``forecasts``:
      - ``source TEXT NOT NULL DEFAULT 'live'`` — 'live' or 'backfill'
      - ``effective_lead_time_hours INTEGER`` — short-lead approximation
        for backfilled rows; NULL for live rows (Phase 3a will compute
        live values from ``fetched_at``).

    Creates ``backfill_progress`` table for resumability.
    """
    cols = {row[1] for row in conn.execute("PRAGMA table_info(forecasts)")}
    if "source" not in cols:
        conn.execute(
            "ALTER TABLE forecasts ADD COLUMN source TEXT NOT NULL "
            "DEFAULT 'live'"
        )
    if "effective_lead_time_hours" not in cols:
        conn.execute(
            "ALTER TABLE forecasts ADD COLUMN effective_lead_time_hours "
            "INTEGER"
        )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_forecasts_source "
        "ON forecasts(source)"
    )
    conn.execute("""
        CREATE TABLE IF NOT EXISTS backfill_progress (
            target_date    TEXT NOT NULL,
            model          TEXT NOT NULL,
            state          TEXT NOT NULL CHECK (
                              state IN ('completed','failed')
                          ),
            rows_inserted  INTEGER NOT NULL,
            error_message  TEXT,
            fetched_at_ms  INTEGER NOT NULL,
            PRIMARY KEY (target_date, model)
        )
    """)
    conn.commit()


# ===== HTTP layer =====


@dataclass(frozen=True)
class FetchResult:
    """Parsed response for one (model, target_date) backfill call."""

    hourly: dict[int, float]
    daily_max: float | None
    daily_min: float | None


@dataclass(frozen=True)
class FetchError:
    """Permanent or post-retry failure for one (model, target_date)."""

    http_status: int | None  # None = transport / JSON failure
    message: str
    attempt_count: int


class BackfillClient:
    """Open-Meteo historical-forecast client with rate limiting and
    a single retry-with-backoff on transient errors. Returns either a
    ``FetchResult`` (success) or a ``FetchError`` (final failure).

    Why not extend ``HistoricalForecastClient`` from the validator:
    that client returns ``dict[int, float] | None`` and is used for
    drift validation. Different return type, different retry
    semantics — keep them separate to avoid coupling.
    """

    def __init__(
        self,
        *,
        client: httpx.Client | None = None,
        rate_limit_sec: float = _RATE_LIMIT_SEC,
        retry_backoff_sec: float = _RETRY_BACKOFF_SEC,
    ) -> None:
        self._own_client = client is None
        self._client: httpx.Client = client or httpx.Client(
            timeout=_HTTP_TIMEOUT_SEC,
            headers={"User-Agent": _USER_AGENT},
        )
        self._rate_limit_sec = rate_limit_sec
        self._retry_backoff_sec = retry_backoff_sec
        self._last_at: float = 0.0

    def close(self) -> None:
        if self._own_client:
            self._client.close()

    def __enter__(self) -> "BackfillClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def fetch(
        self, *, model: str, target_date: date,
    ) -> FetchResult | FetchError:
        """Fetch one (model, target_date) hourly + daily aggregate.

        Performs at most 2 attempts. Retries on:
          - httpx transport errors / timeouts
          - HTTP 5xx
          - JSON decode errors

        Does NOT retry on HTTP 4xx (treated as permanent).
        """
        # Attempt 1
        attempt = 1
        result = self._attempt(model=model, target_date=target_date)
        if isinstance(result, FetchResult):
            return result
        # Decide whether to retry
        if not self._is_retryable(result):
            return FetchError(
                http_status=result.http_status,
                message=result.message,
                attempt_count=attempt,
            )
        # Attempt 2
        _time.sleep(self._retry_backoff_sec)
        attempt = 2
        result2 = self._attempt(model=model, target_date=target_date)
        if isinstance(result2, FetchResult):
            return result2
        return FetchError(
            http_status=result2.http_status,
            message=result2.message,
            attempt_count=attempt,
        )

    @staticmethod
    def _is_retryable(err: FetchError) -> bool:
        if err.http_status is None:
            return True  # transport / JSON failure
        return err.http_status >= 500

    def _attempt(
        self, *, model: str, target_date: date,
    ) -> FetchResult | FetchError:
        wait = self._rate_limit_sec - (_time.monotonic() - self._last_at)
        if wait > 0:
            _time.sleep(wait)
        try:
            resp = self._client.get(
                _HIST_BASE_URL,
                params={
                    "latitude": str(CENTRAL_PARK_LAT),
                    "longitude": str(CENTRAL_PARK_LON),
                    "start_date": target_date.isoformat(),
                    "end_date": target_date.isoformat(),
                    "hourly": "temperature_2m",
                    "daily": "temperature_2m_max,temperature_2m_min",
                    "temperature_unit": "fahrenheit",
                    # CRITICAL: must match live collector's timezone
                    # (America/New_York) per Phase 3c-i validation.
                    "timezone": TIMEZONE,
                    "models": model,
                },
            )
            self._last_at = _time.monotonic()
        except httpx.HTTPError as exc:
            return FetchError(
                http_status=None, message=f"transport: {exc}",
                attempt_count=1,
            )
        if resp.status_code >= 400:
            return FetchError(
                http_status=resp.status_code,
                message=f"HTTP {resp.status_code}: {resp.text[:200]}",
                attempt_count=1,
            )
        try:
            payload = resp.json()
        except ValueError as exc:
            return FetchError(
                http_status=resp.status_code,
                message=f"json decode: {exc}",
                attempt_count=1,
            )
        return _parse_payload(payload)


def _parse_payload(payload: dict[str, Any]) -> FetchResult | FetchError:
    """Extract hourly + daily values from an Open-Meteo response.

    Returns ``FetchError`` only when the entire hourly block is empty
    or all-null. A partial hourly block (some hours present) is
    returned as a ``FetchResult`` with whatever was provided.
    """
    hourly_block = (payload or {}).get("hourly") or {}
    times = hourly_block.get("time") or []
    temps = hourly_block.get("temperature_2m") or []
    out_hourly: dict[int, float] = {}
    if times and temps and len(times) == len(temps):
        for ts_str, val in zip(times, temps):
            if val is None:
                continue
            try:
                hour = int(ts_str[11:13])
            except (TypeError, ValueError, IndexError):
                continue
            out_hourly[hour] = float(val)
    if not out_hourly:
        return FetchError(
            http_status=200,
            message="empty / all-null hourly block",
            attempt_count=1,
        )
    daily_block = (payload or {}).get("daily") or {}
    dmax_arr = daily_block.get("temperature_2m_max") or []
    dmin_arr = daily_block.get("temperature_2m_min") or []
    daily_max = (
        float(dmax_arr[0]) if dmax_arr and dmax_arr[0] is not None else None
    )
    daily_min = (
        float(dmin_arr[0]) if dmin_arr and dmin_arr[0] is not None else None
    )
    return FetchResult(
        hourly=out_hourly, daily_max=daily_max, daily_min=daily_min,
    )


# ===== persistence per (model, target_date) =====


def _store_pair(
    conn: sqlite3.Connection,
    *,
    model: str,
    target_date: date,
    result: FetchResult,
    fetched_at_ms: int,
) -> int:
    """Replace any existing backfill rows for this (model,
    target_date) and insert the fresh ones. Updates progress row.

    Returns number of rows inserted.
    """
    target_iso = target_date.isoformat()
    rows: list[tuple[Any, ...]] = []
    for hour in sorted(result.hourly):
        rows.append((
            fetched_at_ms, model, target_iso, hour,
            "temperature_2m", float(result.hourly[hour]),
            _BACKFILL_EFFECTIVE_LEAD_HOURS,
            "backfill", _BACKFILL_EFFECTIVE_LEAD_HOURS,
        ))
    if result.daily_max is not None:
        rows.append((
            fetched_at_ms, model, target_iso, None,
            "temperature_2m_max", float(result.daily_max),
            _BACKFILL_EFFECTIVE_LEAD_HOURS,
            "backfill", _BACKFILL_EFFECTIVE_LEAD_HOURS,
        ))
    if result.daily_min is not None:
        rows.append((
            fetched_at_ms, model, target_iso, None,
            "temperature_2m_min", float(result.daily_min),
            _BACKFILL_EFFECTIVE_LEAD_HOURS,
            "backfill", _BACKFILL_EFFECTIVE_LEAD_HOURS,
        ))
    # Single transaction: idempotent re-runs replace prior backfill.
    conn.execute("BEGIN")
    try:
        conn.execute(
            "DELETE FROM forecasts WHERE source='backfill' "
            "AND model=? AND target_date=?",
            (model, target_iso),
        )
        conn.executemany(
            "INSERT INTO forecasts "
            "(fetched_at, model, target_date, target_hour, variable, "
            " value, forecast_horizon_hours, source, "
            " effective_lead_time_hours) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.execute(
            "INSERT OR REPLACE INTO backfill_progress "
            "(target_date, model, state, rows_inserted, "
            " error_message, fetched_at_ms) "
            "VALUES (?, ?, 'completed', ?, NULL, ?)",
            (target_iso, model, len(rows), fetched_at_ms),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return len(rows)


def _record_failure(
    conn: sqlite3.Connection,
    *,
    model: str,
    target_date: date,
    err: FetchError,
    fetched_at_ms: int,
) -> None:
    msg = err.message[:500] if err.message else ""
    if err.http_status is not None:
        msg = f"[http {err.http_status}] {msg}"
    conn.execute(
        "INSERT OR REPLACE INTO backfill_progress "
        "(target_date, model, state, rows_inserted, "
        " error_message, fetched_at_ms) "
        "VALUES (?, ?, 'failed', 0, ?, ?)",
        (target_date.isoformat(), model, msg, fetched_at_ms),
    )
    conn.commit()


def _is_completed(
    conn: sqlite3.Connection, *, model: str, target_date: date,
) -> bool:
    row = conn.execute(
        "SELECT state FROM backfill_progress "
        "WHERE target_date=? AND model=?",
        (target_date.isoformat(), model),
    ).fetchone()
    return row is not None and row[0] == "completed"


# ===== top-level run =====


@dataclass
class RunSummary:
    completed: int = 0
    failed: int = 0
    skipped: int = 0
    pairs_attempted: int = 0
    failed_pairs: list[tuple[str, str, FetchError]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.failed_pairs is None:
            self.failed_pairs = []


def _date_range(start: date, end: date) -> Iterable[date]:
    d = start
    while d <= end:
        yield d
        d = d + timedelta(days=1)


def run_backfill(
    *,
    conn: sqlite3.Connection,
    client: BackfillClient,
    models: Iterable[str],
    start_date: date,
    end_date: date,
    log: logging.Logger,
) -> RunSummary:
    """Iterate (date, model) pairs in date-major order. Skip pairs
    already marked ``completed``; fetch and store the rest. Returns a
    summary suitable for the CLI report.
    """
    summary = RunSummary()
    last_progress_at = _time.monotonic()
    models = list(models)
    dates = list(_date_range(start_date, end_date))
    total_pairs = len(dates) * len(models)
    log.info(
        "backfill: %d dates × %d models = %d pairs (window %s..%s)",
        len(dates), len(models), total_pairs, start_date, end_date,
    )
    done = 0
    for d in dates:
        for model in models:
            done += 1
            if _is_completed(conn, model=model, target_date=d):
                summary.skipped += 1
                continue
            summary.pairs_attempted += 1
            fetched_at_ms = int(
                datetime.now(timezone.utc).timestamp() * 1000
            )
            result = client.fetch(model=model, target_date=d)
            if isinstance(result, FetchResult):
                inserted = _store_pair(
                    conn, model=model, target_date=d,
                    result=result, fetched_at_ms=fetched_at_ms,
                )
                summary.completed += 1
                log.info(
                    "backfill: %s/%s ok rows=%d (%d/%d)",
                    d, model, inserted, done, total_pairs,
                )
            else:
                _record_failure(
                    conn, model=model, target_date=d, err=result,
                    fetched_at_ms=fetched_at_ms,
                )
                summary.failed += 1
                summary.failed_pairs.append((d.isoformat(), model, result))
                log.warning(
                    "backfill: %s/%s FAILED status=%s msg=%s (%d/%d)",
                    d, model, result.http_status,
                    result.message[:120], done, total_pairs,
                )
            # Progress logging
            now = _time.monotonic()
            if (
                summary.pairs_attempted > 0
                and (
                    summary.pairs_attempted % _PROGRESS_EVERY_N == 0
                    or (now - last_progress_at) >= _PROGRESS_EVERY_SEC
                )
            ):
                log.info(
                    "backfill: progress completed=%d failed=%d "
                    "skipped=%d (%d/%d pairs)",
                    summary.completed, summary.failed,
                    summary.skipped, done, total_pairs,
                )
                last_progress_at = now
    return summary


# ===== end-of-run sanity check =====


def end_of_run_sanity(
    conn: sqlite3.Connection,
    *,
    models: Iterable[str],
    start_date: date,
    end_date: date,
) -> dict[str, Any]:
    """Compute the sanity-check report described in the Phase 3c-iii
    spec: per-model expected vs actual counts, missing pairs (split
    into ``tried_failed`` and ``never_tried``), per-model date
    coverage gaps.
    """
    models = list(models)
    expected_dates = [
        d.isoformat() for d in _date_range(start_date, end_date)
    ]
    out: dict[str, Any] = {
        "window": {"start": start_date.isoformat(), "end": end_date.isoformat()},
        "expected_dates": len(expected_dates),
        "per_model": {},
        "tried_failed": [],
        "never_tried": [],
    }
    progress_rows = conn.execute(
        "SELECT target_date, model, state FROM backfill_progress"
    ).fetchall()
    progress_by_pair: dict[tuple[str, str], str] = {
        (d, m): s for d, m, s in progress_rows
    }
    for model in models:
        # Hourly row count for this model in window (source=backfill).
        hourly_count = conn.execute(
            "SELECT COUNT(*) FROM forecasts "
            "WHERE source='backfill' AND model=? "
            "  AND target_date BETWEEN ? AND ? "
            "  AND target_hour IS NOT NULL "
            "  AND variable='temperature_2m'",
            (model, start_date.isoformat(), end_date.isoformat()),
        ).fetchone()[0]
        # Distinct dates with any backfill row
        dates_with_data = {
            r[0] for r in conn.execute(
                "SELECT DISTINCT target_date FROM forecasts "
                "WHERE source='backfill' AND model=? "
                "  AND target_date BETWEEN ? AND ?",
                (model, start_date.isoformat(), end_date.isoformat()),
            ).fetchall()
        }
        coverage_gaps = [
            d for d in expected_dates if d not in dates_with_data
        ]
        out["per_model"][model] = {
            "hourly_rows": hourly_count,
            "expected_hourly_rows": len(expected_dates) * 24,
            "dates_with_data": len(dates_with_data),
            "expected_dates": len(expected_dates),
            "coverage_gaps": coverage_gaps,
        }
        # Failure attribution
        for d in expected_dates:
            state = progress_by_pair.get((d, model))
            if state == "completed":
                continue
            if state == "failed":
                out["tried_failed"].append({"date": d, "model": model})
            else:
                out["never_tried"].append({"date": d, "model": model})
    return out


# ===== reporting =====


def write_summary(
    out_dir: Path,
    *,
    summary: RunSummary,
    sanity: dict[str, Any],
    start_date: date,
    end_date: date,
    log: logging.Logger,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # CSV of failures
    failed_csv = out_dir / "failed_pairs.csv"
    with failed_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["target_date", "model", "http_status",
             "error_message", "attempt_count"]
        )
        for tdate, model, err in summary.failed_pairs:
            w.writerow([
                tdate, model,
                err.http_status if err.http_status is not None else "",
                err.message, err.attempt_count,
            ])
    # JSON sanity
    (out_dir / "sanity.json").write_text(json.dumps(sanity, indent=2))
    # Markdown summary
    md = _render_summary_md(
        summary=summary, sanity=sanity,
        start_date=start_date, end_date=end_date,
    )
    (out_dir / "summary.md").write_text(md)
    log.info("backfill: wrote summary to %s", out_dir)


def _render_summary_md(
    *,
    summary: RunSummary,
    sanity: dict[str, Any],
    start_date: date,
    end_date: date,
) -> str:
    lines: list[str] = []
    lines.append("# Phase 3c-iii backfill summary")
    lines.append("")
    lines.append(
        f"Generated: {datetime.now(timezone.utc).isoformat()}"
    )
    lines.append(f"Window: {start_date} → {end_date}")
    lines.append("")
    lines.append("## Run summary")
    lines.append("")
    lines.append(f"- completed:        {summary.completed}")
    lines.append(f"- failed:           {summary.failed}")
    lines.append(
        f"- skipped (already): {summary.skipped}"
    )
    lines.append(f"- attempted:        {summary.pairs_attempted}")
    lines.append("")
    lines.append("## Per-model coverage")
    lines.append("")
    lines.append(
        "| model | hourly rows / expected | dates / expected | "
        "gaps |"
    )
    lines.append(
        "|-------|------------------------|------------------|------|"
    )
    for model in sorted(sanity["per_model"]):
        s = sanity["per_model"][model]
        gaps = (
            ",".join(s["coverage_gaps"][:5])
            + (" …" if len(s["coverage_gaps"]) > 5 else "")
            if s["coverage_gaps"] else "-"
        )
        lines.append(
            f"| {model} | "
            f"{s['hourly_rows']} / {s['expected_hourly_rows']} | "
            f"{s['dates_with_data']} / {s['expected_dates']} | "
            f"{gaps} |"
        )
    lines.append("")
    if sanity["tried_failed"]:
        lines.append(
            f"## Tried but failed ({len(sanity['tried_failed'])})"
        )
        lines.append("")
        for item in sanity["tried_failed"]:
            lines.append(f"- {item['date']} {item['model']}")
        lines.append("")
    if sanity["never_tried"]:
        lines.append(
            f"## Never tried ({len(sanity['never_tried'])})"
        )
        lines.append("")
        for item in sanity["never_tried"][:50]:
            lines.append(f"- {item['date']} {item['model']}")
        if len(sanity["never_tried"]) > 50:
            lines.append(f"- … {len(sanity['never_tried']) - 50} more")
        lines.append("")
    return "\n".join(lines) + "\n"


# ===== CLI =====


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--start-date",
        help="ISO start (inclusive). Default: end_date − 88 days.",
    )
    parser.add_argument(
        "--end-date",
        help="ISO end (inclusive). Default: yesterday (UTC).",
    )
    parser.add_argument(
        "--report-out", help=(
            "Override the report directory. Default: "
            "data/validation/forecast_backfill_<timestamp>/."
        ),
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print plan and exit without HTTP calls.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    log = logging.getLogger("backfill_forecasts")

    today = date.today()
    if args.end_date:
        try:
            end = date.fromisoformat(args.end_date)
        except ValueError as exc:
            log.error("invalid --end-date: %s", exc)
            return 2
    else:
        end = today - timedelta(days=1)

    if args.start_date:
        try:
            start = date.fromisoformat(args.start_date)
        except ValueError as exc:
            log.error("invalid --start-date: %s", exc)
            return 2
    else:
        start = end - timedelta(days=_DEFAULT_BACKFILL_DAYS - 1)

    if end < start:
        log.error("--end-date < --start-date: %s < %s", end, start)
        return 2
    if end >= today:
        log.warning(
            "--end-date %s is today or later — historical-forecast "
            "may not yet have data for in-progress days",
            end,
        )

    try:
        cfg = load_config()
    except ConfigError as exc:
        log.error("config error: %s", exc)
        return 2

    db_path = forecast_db_path(data_dir=_DATA_DIR, env=cfg.env)
    if not db_path.exists():
        log.error("forecasts DB not found: %s", db_path)
        return 2

    n_dates = (end - start).days + 1
    n_pairs = n_dates * len(DEFAULT_MODELS)
    log.info(
        "backfill: env=%s db=%s window=%s..%s pairs=%d "
        "rate=%ss/req est_runtime=%dm",
        cfg.env, db_path, start, end, n_pairs,
        _RATE_LIMIT_SEC, int(n_pairs * _RATE_LIMIT_SEC / 60) + 1,
    )

    if args.dry_run:
        print()
        print("=" * 64)
        print("  DRY RUN — no HTTP calls will be made")
        print("=" * 64)
        print(f"  pairs:           {n_pairs}")
        print(f"  rate limit:      {_RATE_LIMIT_SEC}s / req")
        print(
            f"  est. runtime:    {int(n_pairs * _RATE_LIMIT_SEC / 60) + 1}m"
        )
        print(f"  effective lead:  {_BACKFILL_EFFECTIVE_LEAD_HOURS}h")
        print("=" * 64)
        return 0

    if args.report_out:
        out_dir = Path(args.report_out)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
        out_dir = _VALIDATION_DIR / f"forecast_backfill_{stamp}"

    conn = sqlite3.connect(str(db_path), isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        ensure_backfill_schema(conn)
        with BackfillClient() as client:
            summary = run_backfill(
                conn=conn,
                client=client,
                models=DEFAULT_MODELS,
                start_date=start,
                end_date=end,
                log=log,
            )
        sanity = end_of_run_sanity(
            conn, models=DEFAULT_MODELS,
            start_date=start, end_date=end,
        )
        write_summary(
            out_dir, summary=summary, sanity=sanity,
            start_date=start, end_date=end, log=log,
        )
    finally:
        conn.close()

    print()
    print("=" * 64)
    print("  Phase 3c-iii backfill")
    print("=" * 64)
    print(f"  completed:    {summary.completed}")
    print(f"  failed:       {summary.failed}")
    print(f"  skipped:      {summary.skipped}")
    print(f"  attempted:    {summary.pairs_attempted}")
    for model in sorted(sanity["per_model"]):
        s = sanity["per_model"][model]
        print(
            f"  {model:<16} {s['hourly_rows']}/"
            f"{s['expected_hourly_rows']} hourly rows, "
            f"{s['dates_with_data']}/{s['expected_dates']} dates"
        )
    print(f"  Full report: {out_dir}/summary.md")
    print("=" * 64)
    return 0 if summary.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
