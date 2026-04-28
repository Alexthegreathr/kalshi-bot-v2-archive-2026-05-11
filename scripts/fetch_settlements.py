"""Phase 3a/3c entrypoint: pull authoritative settlement results from Kalshi.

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

    # All settled tickers in a series within a date range (Phase 3c):
    python scripts/fetch_settlements.py \\
        --series KXHIGHNY --start-date 2026-02-01 --end-date 2026-04-26

The script:
  - Opens a ``KalshiClient`` (uses your existing ``.env`` for env+keys)
  - In --series mode: paginates GET /markets?series_ticker=...&status=settled,
    filters client-side by close_time within [start_date, end_date],
    then fetches each ticker individually via /markets/{ticker} for
    the full settlement record.
  - For each ticker: pulls /markets/{ticker}, checks status=finalized,
    extracts result + computes settled_at_ms, upserts into the cache.
  - Skips unsettled tickers loudly (prints a WARNING line and
    continues; exits non-zero if any requested ticker was not settled).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import date, datetime, timedelta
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


_LISTING_PAGE_LIMIT: int = 200
_LISTING_MAX_PAGES: int = 200
_LISTING_PAGE_SLEEP_SEC: float = 0.5


def _expand_series_range(
    client: KalshiClient,
    *,
    series: str,
    start: date,
    end: date,
    log: logging.Logger,
) -> list[str]:
    """Discover settled tickers in a series within [start, end].

    Paginates ``GET /markets?series_ticker=<series>&status=settled`` and
    filters client-side by ``close_time`` falling within the inclusive
    ISO-date range. Returns the matching tickers in sorted order so
    downstream processing is deterministic.

    Bounded at ``_LISTING_MAX_PAGES`` pages of ``_LISTING_PAGE_LIMIT``
    markets each (40k markets in total) — enough for many years of a
    daily series. Sleeps briefly between pages out of respect for
    Kalshi's rate limits.
    """
    tickers: list[str] = []
    cursor: str | None = None
    pages = 0
    seen_total = 0
    seen_in_range = 0
    while pages < _LISTING_MAX_PAGES:
        params: dict[str, str] = {
            "series_ticker": series,
            "status": "settled",
            "limit": str(_LISTING_PAGE_LIMIT),
        }
        if cursor:
            params["cursor"] = cursor
        try:
            data = client._signed_get("/markets", params=params)  # noqa: SLF001
        except KalshiAPIError as exc:
            log.warning(
                "series listing API error on page %d: %s", pages, exc,
            )
            break
        page = data.get("markets") or []
        for m in page:
            seen_total += 1
            close_time = m.get("close_time")
            if not close_time:
                continue
            try:
                dt = datetime.fromisoformat(
                    str(close_time).replace("Z", "+00:00")
                )
            except (TypeError, ValueError):
                continue
            d = dt.date()
            if not (start <= d <= end):
                continue
            ticker = m.get("ticker")
            if ticker:
                tickers.append(str(ticker))
                seen_in_range += 1
        cursor = data.get("cursor") or None
        pages += 1
        if not cursor:
            break
        # Respect rate limits between pagination calls.
        time.sleep(_LISTING_PAGE_SLEEP_SEC)
    log.info(
        "series listing: scanned %d markets across %d pages, "
        "%d in range [%s, %s]",
        seen_total, pages, seen_in_range, start, end,
    )
    return sorted(tickers)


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

    explicit_tickers: list[str] = list(args.ticker)
    series_range: tuple[str, date, date] | None = None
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
        series_range = (args.series, start, end)

    if not explicit_tickers and series_range is None:
        log.error("no tickers specified — pass --ticker or --series")
        return 2

    try:
        cfg = load_config()
    except ConfigError as exc:
        log.error("config error: %s", exc)
        return 2

    db_path = settlements_db_path(data_dir=_DATA_DIR, env=cfg.env)

    written = 0
    failed = 0
    with KalshiClient(cfg) as client, SettlementsStore(db_path) as store:
        # Expand --series first (uses the live client) so the discovery
        # is logged before per-ticker fetches start.
        all_tickers: list[str] = list(explicit_tickers)
        if series_range is not None:
            series, start, end = series_range
            log.info(
                "fetch_settlements: discovering series=%s tickers in "
                "[%s, %s]", series, start, end,
            )
            discovered = _expand_series_range(
                client, series=series, start=start, end=end, log=log,
            )
            log.info(
                "fetch_settlements: discovered %d ticker(s) in series=%s",
                len(discovered), series,
            )
            # De-duplicate: a user may pass both --ticker and --series.
            seen = set(all_tickers)
            for t in discovered:
                if t not in seen:
                    all_tickers.append(t)
                    seen.add(t)

        if not all_tickers:
            log.warning(
                "fetch_settlements: no tickers to fetch — series range "
                "may be empty or all listings exhausted"
            )
            return 0

        log.info(
            "fetch_settlements: env=%s db=%s tickers=%d",
            cfg.env, db_path, len(all_tickers),
        )

        for t in all_tickers:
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
