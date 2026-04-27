"""Phase 1 smoke test.

Exercises every supported KalshiClient method against the live demo
environment. Prints a banner showing exactly which environment is
active BEFORE any HTTP request fires.

Usage:
    python scripts/smoke_test.py

Expected outcomes:
    - exchange_status:  HTTP 200, both flags printed
    - get_markets:      list with at least one entry from KXHIGHNY series
    - get_market:       full market detail for first watchlist ticker
    - get_orderbook:    yes + no level counts
    - get_balance:      integer cents (will be 0 on a fresh demo account)
    - get_positions:    empty list on a fresh demo account
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src/ is on sys.path even without `pip install -e .`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from kalshi_bot.client import KalshiAPIError, KalshiClient  # noqa: E402
from kalshi_bot.config import (  # noqa: E402
    ConfigError,
    load_config,
    load_watchlist,
)


def _banner(env: str, base_url: str, key_id: str, live_flag: bool) -> None:
    """Loud, unmissable confirmation of which credentials are active."""
    line = "=" * 72
    print(line)
    print(f"  KALSHI SMOKE TEST")
    print(line)
    print(f"  KALSHI_ENV              : {env.upper()}")
    print(f"  Base URL                : {base_url}")
    print(f"  API key ID (last 4)     : ...{key_id[-4:] if len(key_id) >= 4 else '????'}")
    print(f"  LIVE_TRADING_ALLOWED    : {live_flag}")
    if env == "prod":
        print()
        print("  WARNING: LIVE PRODUCTION MODE")
        print("  Real money is at risk if any state-changing call runs.")
    print(line)
    print()


def main() -> int:
    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2

    _banner(cfg.env, cfg.base_url, cfg.api_key_id, cfg.live_trading_allowed)

    watchlist_path = _PROJECT_ROOT / "config" / "watchlist.yaml"
    try:
        watchlist = load_watchlist(watchlist_path)
    except ConfigError as exc:
        print(f"WATCHLIST ERROR: {exc}", file=sys.stderr)
        return 2

    failures: list[str] = []
    with KalshiClient(cfg) as client:
        # 1. exchange status
        try:
            status = client.get_exchange_status()
            print(
                f"[OK] exchange_status: "
                f"exchange_active={status.exchange_active} "
                f"trading_active={status.trading_active}"
            )
        except KalshiAPIError as exc:
            print(f"[FAIL] exchange_status: {exc}")
            failures.append("exchange_status")

        # 2. markets list
        try:
            markets, _cursor = client.get_markets(
                series_ticker="KXHIGHNY", status="open", limit=5
            )
            print(f"[OK] get_markets(KXHIGHNY, open, limit=5): {len(markets)} markets")
            for m in markets[:3]:
                print(f"     - {m.ticker}  yes={m.yes_bid_cents}/{m.yes_ask_cents}c")
        except KalshiAPIError as exc:
            print(f"[FAIL] get_markets: {exc}")
            failures.append("get_markets")

        # 3. single market
        first_ticker = watchlist[0]
        try:
            market = client.get_market(first_ticker)
            print(
                f"[OK] get_market({first_ticker}): "
                f"status={market.status} "
                f"yes_bid={market.yes_bid_cents}c yes_ask={market.yes_ask_cents}c"
            )
        except KalshiAPIError as exc:
            # Demo may not carry the same tickers as prod — note but don't fail hard.
            print(f"[WARN] get_market({first_ticker}): {exc}")
            print("       (demo environment may not carry KXHIGHNY tickers)")

        # 4. orderbook
        try:
            book = client.get_orderbook(first_ticker, depth=5)
            print(
                f"[OK] get_orderbook({first_ticker}): "
                f"yes_levels={len(book.yes)} no_levels={len(book.no)}"
            )
        except KalshiAPIError as exc:
            print(f"[WARN] get_orderbook({first_ticker}): {exc}")

        # 5. balance — auth required, this is the real signing test
        try:
            balance = client.get_balance()
            print(f"[OK] get_balance: {balance.balance_cents} cents")
        except KalshiAPIError as exc:
            print(f"[FAIL] get_balance: {exc}")
            failures.append("get_balance")

        # 6. positions
        try:
            positions = client.get_positions()
            print(f"[OK] get_positions: {len(positions)} open positions")
            for p in positions[:5]:
                print(f"     - {p.ticker} qty={p.position}")
        except KalshiAPIError as exc:
            print(f"[FAIL] get_positions: {exc}")
            failures.append("get_positions")

    print()
    if failures:
        print(f"SMOKE TEST FAILED: {', '.join(failures)}")
        return 1
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
