"""Phase 3c-ii entrypoint: backfill NYC daily-high observations.

Pulls NWS CLINYC reports from Iowa State Mesonet's archive and stores
them in ``data/observations_<env>.db``. The harness's Phase-3d
ensemble-vs-market strategy will use these as ground truth to compute
forecast skill (ensemble-prediction vs actual-observed-high).

Usage:

    # Default: 90 days back from yesterday
    python scripts/backfill_observations.py

    # Specific date range
    python scripts/backfill_observations.py \\
        --start-date 2026-01-26 --end-date 2026-04-26

    # Re-pull a single date (idempotent)
    python scripts/backfill_observations.py \\
        --start-date 2026-04-26 --end-date 2026-04-26

The script:
  - Loads ``.env`` for ``KALSHI_ENV`` (env-suffixed DB filename only;
    no Kalshi credentials are used here).
  - Walks the date range one day at a time, fetching CLINYC for each
    date (rate-limited at 1 request per 2 seconds out of respect for
    Iowa State's free service).
  - Logs a status line per date so progress is visible.
  - Idempotent: re-running overwrites existing rows with fresh data.
  - Exits non-zero if any requested date had no usable CLINYC.

Operator workflow:
  - Spot-check a few dates against weather.com / wunderground after the
    backfill completes. The 2026-04-26 row should show high=57°F to
    match our manual settlement-day verification.
  - See RUNBOOK.md "Observation backfill operations" for spot-check
    procedure and parse-failure recovery.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from kalshi_bot.config import ConfigError, load_config  # noqa: E402
from kalshi_bot.observations import (  # noqa: E402
    ObservationFetcher,
    ObservationsStore,
    backfill_dates,
    observations_db_path,
)


_DATA_DIR = _PROJECT_ROOT / "data"
_DEFAULT_BACKFILL_DAYS: int = 90


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--start-date",
        help="ISO start date (inclusive). Default: end_date - 90 days.",
    )
    parser.add_argument(
        "--end-date",
        help="ISO end date (inclusive). Default: yesterday (UTC).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    log = logging.getLogger("backfill_observations")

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
        log.error(
            "--end-date (%s) must be >= --start-date (%s)", end, start,
        )
        return 2

    if end >= today:
        log.warning(
            "--end-date %s is today or later — today's CLINYC may not "
            "be issued yet (morning summary lands ~02:19 EDT next day)",
            end,
        )

    try:
        cfg = load_config()
    except ConfigError as exc:
        log.error("config error: %s", exc)
        return 2

    db_path = observations_db_path(data_dir=_DATA_DIR, env=cfg.env)
    log.info(
        "backfill_observations: env=%s db=%s range=[%s, %s] (%d days)",
        cfg.env, db_path, start, end, (end - start).days + 1,
    )

    with ObservationFetcher() as fetcher, ObservationsStore(db_path) as store:
        summary = backfill_dates(
            fetcher=fetcher, store=store,
            start=start, end=end, log=log,
        )

    log.info(
        "backfill_observations: done — written=%d skipped_unparseable=%d "
        "failed_no_data=%d",
        summary["written"],
        summary["skipped_unparseable"],
        summary["failed_no_data"],
    )
    return 0 if summary["failed_no_data"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
