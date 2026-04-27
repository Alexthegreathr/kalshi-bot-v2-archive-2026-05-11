"""Phase 3a entrypoint: pull authoritative settlement results from Kalshi.

Populates ``data/settlements_<env>.db`` with one row per settled
ticker. The backtest harness refuses to run on uncached settled
tickers (``SettlementMissingError``), so this script is a required
pre-flight before any backtest that includes settled markets.

Usage:

    # One ticker:
    python scripts/fetch_settlements.py --ticker KXHIGHNY-26APR26-B57.5

    # Many tickers:
    python scripts/fetch_settlements.py \\
        --ticker KXHIGHNY-26APR26-T58 \\
        --ticker KXHIGHNY-26APR26-B57.5 \\
        --ticker KXHIGHNY-26APR26-B53.5

    # All KXHIGHNY tickers in a date range (inclusive YYYY-MM-DD bounds):
    python scripts/fetch_settlements.py \\
        --series KXHIGHNY --start-date 2026-04-26 --end-date 2026-04-26

The script:
  - Opens a ``KalshiClient`` (uses your existing ``.env`` for env+keys)
  - For each ticker: pulls /markets/{ticker}, checks status=finalized,
    extracts result + computes settled_at_ms, upserts into the cache.
  - Skips unsettled tickers loudly (prints a WARNING line and
    continues; exits non-zero if any requested ticker was not settled).
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

# Make src/ importable without `pip install -e .`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from kalshi_bot.backtest.settlements import (  # noqa: E402
    Settlement,
    SettlementsStore,
    result_from_market,
    settled_at_from_market,
    settlements_db_path,
)
from kalshi_bot.client import KalshiAPIError, KalshiClient  # noqa: E402
from kalshi_bot.config import ConfigError, load_config  # noqa: E402


_DATA_DIR = _PROJECT_ROOT / "data"
_SOURCE: str = "kalshi_rest_v2_close+timer"


def _now_ms() -> int:
    import time

    return int(time.time() * 1000)


def _fetch_one(
    client: KalshiClient, ticker: str, *, log: logging.Logger
) -> Settlement | None:
    try:
        blob = client._signed_get(f"/markets/{ticker}")  # noqa: SLF001
    except KalshiAPIError as exc:
        log.warning("fetch_settlements: %s -> API error: %s", ticker, exc)
        return None
    market = blob.get("market") or blob
    series = ticker.split("-", 1)[0] if "-" in ticker else ticker
    result = result_from_market(market)
    if result is None:
        log.warning(
            "fetch_settlements: %s -> not settled (status=%s, result=%r)",
            ticker,
            market.get("status"),
            market.get("result"),
        )
        return None
    settled_at = settled_at_from_market(market)
    if settled_at is None:
        log.warning(
            "fetch_settlements: %s -> could not compute settled_at",
            ticker,
        )
        return None
    return Settlement(
        ticker=ticker,
        series=series,
        settled_at_ms=settled_at,
        result=result,
        fetched_at_ms=_now_ms(),
        source=_SOURCE,
    )


def _expand_series_range(
    *, series: str, start: date, end: date
) -> list[str]:
    """Generate KXHIGHNY-style tickers for [start, end].

    KXHIGHNY tickers look like ``KXHIGHNY-YYAPRDD-<bucket>``. We don't
    know the buckets upfront, so we'd need to query Kalshi's series
    listing — that's deferred. For now this function returns nothing
    when called and the caller falls back to explicit --ticker flags.
    """
    # Stub: the strike grid for KXHIGHNY varies day by day, so the
    # caller should pass explicit tickers. This function exists so the
    # CLI surface stays stable — when we add series-prefix discovery
    # we wire it in here.
    _ = series, start, end
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--ticker",
        action="append",
        default=[],
        help="Ticker to fetch (repeatable).",
    )
    parser.add_argument("--series", help="Series prefix for range mode.")
    parser.add_argument(
        "--start-date", help="ISO date for series-range start (inclusive)."
    )
    parser.add_argument(
        "--end-date", help="ISO date for series-range end (inclusive)."
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    log = logging.getLogger("fetch_settlements")

    tickers: list[str] = list(args.ticker)
    if args.series:
        if not (args.start_date and args.end_date):
            log.error("--series requires --start-date and --end-date")
            return 2
        try:
            start = date.fromisoformat(args.start_date)
            end = date.fromisoformat(args.end_date)
        except ValueError as exc:
            log.error("invalid date: %s", exc)
            return 2
        if end < start:
            log.error("--end-date must be >= --start-date")
            return 2
        tickers.extend(
            _expand_series_range(series=args.series, start=start, end=end)
        )

    if not tickers:
        log.error("no tickers specified — pass --ticker or --series")
        return 2

    try:
        cfg = load_config()
    except ConfigError as exc:
        log.error("config error: %s", exc)
        return 2

    db_path = settlements_db_path(data_dir=_DATA_DIR, env=cfg.env)
    log.info("fetch_settlements: env=%s db=%s tickers=%d",
             cfg.env, db_path, len(tickers))

    written = 0
    failed = 0
    with KalshiClient(cfg) as client, SettlementsStore(db_path) as store:
        for t in tickers:
            s = _fetch_one(client, t, log=log)
            if s is None:
                failed += 1
                continue
            store.upsert(s)
            log.info(
                "fetch_settlements: wrote %s result=%s settled_at_ms=%d",
                s.ticker, s.result, s.settled_at_ms,
            )
            written += 1

    log.info(
        "fetch_settlements: done — written=%d, skipped=%d", written, failed,
    )
    # Exit non-zero if any requested ticker failed, so a wrapper script
    # can detect partial failure.
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
