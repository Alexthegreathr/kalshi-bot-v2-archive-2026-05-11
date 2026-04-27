"""Phase 3a entrypoint: pull series-level fee configs from Kalshi.

Populates ``data/series_fees_<env>.db`` with one row per requested
series. The backtest harness refuses to run on any series whose fee
config is not cached (``SeriesFeeMissingError``). Run this once per
series (and re-run on the TECHDEBT review cadence to catch silent
multiplier changes).

Usage:

    python scripts/fetch_series_fees.py --series KXHIGHNY

    python scripts/fetch_series_fees.py --series KXHIGHNY --series KXBTC

The script:
  - Loads .env for env+keys
  - For each series: GET /series/{ticker}, build SeriesFeeConfig with
    the historic 7% base_rate (override later when we have empirical
    verification), upsert to data/series_fees_<env>.db.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Make src/ importable without `pip install -e .`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from kalshi_bot.backtest.series_fees import (  # noqa: E402
    SeriesFeeStore,
    from_kalshi_series_payload,
    series_fees_db_path,
)
from kalshi_bot.client import KalshiAPIError, KalshiClient  # noqa: E402
from kalshi_bot.config import ConfigError, load_config  # noqa: E402


_DATA_DIR = _PROJECT_ROOT / "data"


def _now_ms() -> int:
    import time

    return int(time.time() * 1000)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--series",
        action="append",
        default=[],
        required=True,
        help="Series ticker to fetch (repeatable).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    log = logging.getLogger("fetch_series_fees")

    if not args.series:
        log.error("at least one --series must be provided")
        return 2

    try:
        cfg = load_config()
    except ConfigError as exc:
        log.error("config error: %s", exc)
        return 2

    db_path = series_fees_db_path(data_dir=_DATA_DIR, env=cfg.env)
    log.info(
        "fetch_series_fees: env=%s db=%s series_count=%d",
        cfg.env,
        db_path,
        len(args.series),
    )

    written = 0
    failed = 0
    with KalshiClient(cfg) as client, SeriesFeeStore(db_path) as store:
        for series_ticker in args.series:
            try:
                blob = client._signed_get(  # noqa: SLF001
                    f"/series/{series_ticker}"
                )
            except KalshiAPIError as exc:
                log.warning(
                    "fetch_series_fees: %s -> API error: %s",
                    series_ticker,
                    exc,
                )
                failed += 1
                continue
            payload = blob.get("series") or blob
            try:
                cfg_obj = from_kalshi_series_payload(
                    payload, fetched_at_ms=_now_ms()
                )
            except (KeyError, ValueError, TypeError) as exc:
                log.warning(
                    "fetch_series_fees: %s -> payload parse error: %s",
                    series_ticker,
                    exc,
                )
                failed += 1
                continue
            store.upsert(cfg_obj)
            log.info(
                "fetch_series_fees: wrote %s fee_type=%s fee_multiplier=%s "
                "base_rate=%s",
                cfg_obj.series_ticker,
                cfg_obj.fee_type,
                cfg_obj.fee_multiplier,
                cfg_obj.base_rate,
            )
            written += 1

    log.info(
        "fetch_series_fees: done — written=%d, skipped=%d", written, failed,
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
