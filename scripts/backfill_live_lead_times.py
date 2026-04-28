"""One-time backfill of ``effective_lead_time_hours`` for live rows.

Phase 3c-iii's migration added the column to ``forecasts``, but only
backfilled rows received a value (a fixed 18 h tag — the conservative
upper-mid of Open-Meteo's 12-24 h short-lead-time band). Live rows
were left ``NULL`` because lead time on a live capture is a function
of when the row was fetched relative to its target hour — needing
per-row computation, not a constant.

This script computes that value once and writes it in. After running,
every row in ``forecasts_<env>.db`` has a non-null
``effective_lead_time_hours``.

## Computation

For an hourly row (``target_hour`` not null):

    target_dt_ny = NY-local datetime of (target_date, target_hour)
    fetched_dt_utc = datetime from fetched_at (ms epoch UTC)
    lead_hours = round(
        (target_dt_ny.astimezone(UTC) - fetched_dt_utc) / 1 hour
    )

For a daily-aggregate row (``target_hour`` null) we use 12:00 NY
local as the target instant. The semantics of "lead time on a daily
high prediction" are inherently fuzzy because the high can occur
anywhere in the afternoon; noon is the simplest defensible midpoint.
This is documented inline so a future reader doesn't think it's
load-bearing.

Negative leads (forecast aimed at an hour already in the past at
fetch time) are stored as-is — they reflect what the live collector
captured, which is sometimes "the next 7 days starting from a
recent issuance that already covers some past hours". Phase 3d's
strategy filters these as needed; the backfill doesn't pretend they
don't exist.

## Idempotence + scope

- Targets ``WHERE source = 'live' AND effective_lead_time_hours IS
  NULL``. Re-running after partial completion picks up only the rows
  that still need a value.
- Backfill rows are never touched (their 18 h tag is the policy
  decision, not derivable per-row).
- Wraps the whole UPDATE in a single transaction so a SIGTERM in
  the middle either commits everything or leaves the table
  unchanged.
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Final
from zoneinfo import ZoneInfo


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from kalshi_bot.config import ConfigError, load_config  # noqa: E402
from kalshi_bot.forecast import (  # noqa: E402
    TIMEZONE,
    forecast_db_path,
)


_DATA_DIR = _PROJECT_ROOT / "data"
_NY_TZ: Final[ZoneInfo] = ZoneInfo(TIMEZONE)
_DAILY_AGGREGATE_HOUR: Final[int] = 12


def compute_lead_hours(
    *,
    fetched_at_ms: int,
    target_date_iso: str,
    target_hour: int | None,
) -> int:
    """Return the integer lead time in hours for one row.

    See module docstring for the daily-aggregate convention.
    """
    target_d = date.fromisoformat(target_date_iso)
    hour = target_hour if target_hour is not None else _DAILY_AGGREGATE_HOUR
    target_dt_ny = datetime.combine(
        target_d, time(hour=hour, minute=0), tzinfo=_NY_TZ,
    )
    target_dt_utc = target_dt_ny.astimezone(timezone.utc)
    fetched_dt_utc = datetime.fromtimestamp(
        fetched_at_ms / 1000.0, tz=timezone.utc,
    )
    delta_seconds = (target_dt_utc - fetched_dt_utc).total_seconds()
    # round to nearest hour
    return int(round(delta_seconds / 3600.0))


def backfill(
    conn: sqlite3.Connection, *, log: logging.Logger,
) -> dict[str, int]:
    """Update every NULL effective_lead_time_hours on source='live'
    rows. Returns a small summary dict for the CLI report.
    """
    rows = conn.execute(
        "SELECT id, fetched_at, target_date, target_hour "
        "FROM forecasts "
        "WHERE source = 'live' "
        "  AND effective_lead_time_hours IS NULL"
    ).fetchall()
    log.info("backfill_live_lead_times: %d rows to update", len(rows))
    if not rows:
        return {"updated": 0, "min": 0, "max": 0, "mean": 0}
    leads: list[int] = []
    updates: list[tuple[int, int]] = []  # (lead, id)
    for rid, fetched_at, target_date, target_hour in rows:
        try:
            lead = compute_lead_hours(
                fetched_at_ms=int(fetched_at),
                target_date_iso=str(target_date),
                target_hour=None if target_hour is None else int(target_hour),
            )
        except (TypeError, ValueError) as exc:
            log.warning(
                "backfill_live_lead_times: row %d skipped: %s",
                rid, exc,
            )
            continue
        leads.append(lead)
        updates.append((lead, int(rid)))
    conn.execute("BEGIN")
    try:
        conn.executemany(
            "UPDATE forecasts SET effective_lead_time_hours = ? "
            "WHERE id = ?",
            updates,
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    if leads:
        return {
            "updated": len(updates),
            "min": min(leads),
            "max": max(leads),
            "mean": int(round(sum(leads) / len(leads))),
        }
    return {"updated": 0, "min": 0, "max": 0, "mean": 0}


def verify_no_nulls(
    conn: sqlite3.Connection,
) -> dict[str, int]:
    """Post-condition: every row in ``forecasts`` has non-null
    ``effective_lead_time_hours``. Returns counts per source for the
    report."""
    rows = conn.execute(
        "SELECT source, "
        "  SUM(CASE WHEN effective_lead_time_hours IS NULL "
        "           THEN 1 ELSE 0 END) AS nulls, "
        "  COUNT(*) AS total "
        "FROM forecasts GROUP BY source"
    ).fetchall()
    out: dict[str, int] = {}
    for src, nulls, total in rows:
        out[f"{src}_total"] = int(total)
        out[f"{src}_nulls"] = int(nulls)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Compute and log distribution; don't write.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    log = logging.getLogger("backfill_live_lead_times")

    try:
        cfg = load_config()
    except ConfigError as exc:
        log.error("config error: %s", exc)
        return 2

    db_path = forecast_db_path(data_dir=_DATA_DIR, env=cfg.env)
    if not db_path.exists():
        log.error("forecasts DB not found: %s", db_path)
        return 2

    conn = sqlite3.connect(str(db_path), isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")

    try:
        if args.dry_run:
            rows = conn.execute(
                "SELECT id, fetched_at, target_date, target_hour "
                "FROM forecasts "
                "WHERE source = 'live' "
                "  AND effective_lead_time_hours IS NULL"
            ).fetchall()
            leads = [
                compute_lead_hours(
                    fetched_at_ms=int(r[1]),
                    target_date_iso=str(r[2]),
                    target_hour=None if r[3] is None else int(r[3]),
                )
                for r in rows
            ]
            log.info(
                "DRY RUN: %d rows would be updated; "
                "lead range [%s, %s], mean %s",
                len(leads),
                min(leads) if leads else "-",
                max(leads) if leads else "-",
                (
                    int(round(sum(leads) / len(leads)))
                    if leads else "-"
                ),
            )
            return 0

        summary = backfill(conn, log=log)
        verification = verify_no_nulls(conn)
    finally:
        conn.close()

    log.info(
        "backfill_live_lead_times: updated=%d  lead range [%d, %d] "
        "mean=%d",
        summary["updated"], summary["min"], summary["max"],
        summary["mean"],
    )
    log.info("verification: %s", verification)

    print()
    print("=" * 64)
    print("  Live lead-time backfill")
    print("=" * 64)
    print(f"  rows updated: {summary['updated']}")
    print(
        f"  lead range:   [{summary['min']}, {summary['max']}] hours, "
        f"mean {summary['mean']}"
    )
    for k, v in sorted(verification.items()):
        print(f"  {k}: {v}")
    print("=" * 64)

    null_keys = [
        k for k in verification if k.endswith("_nulls") and verification[k] > 0
    ]
    return 0 if not null_keys else 1


if __name__ == "__main__":
    raise SystemExit(main())
