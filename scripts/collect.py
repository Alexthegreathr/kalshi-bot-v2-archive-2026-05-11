"""Phase 2 entrypoint: WebSocket market-data collector.

Usage:
    python scripts/collect.py

Behaviour:
    - Loads .env, prints loud env banner, refuses to start if creds invalid
    - Opens (or creates) data/events.db with WAL mode
    - Sweeps any abandoned prior runs (stop_reason='abandoned')
    - Inserts a new runs row, captures the watchlist snapshot
    - Connects to WSS, subscribes to orderbook_delta/ticker/trade for
      every watchlist ticker
    - Persists every inbound frame as one events row
    - Reconnects on any error with exponential backoff
    - Forces a reconnect (logged at WARNING with gap duration) if no
      message arrives for IDLE_TIMEOUT_S
    - Ctrl-C: graceful — closes WS, finishes runs row with
      stop_reason='sigint', exits 0
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from pathlib import Path

# Make src/ importable without `pip install -e .`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from kalshi_bot.config import (  # noqa: E402
    ConfigError,
    load_config,
    load_watchlist,
)
from kalshi_bot.signals import signal_stop_reason  # noqa: E402
from kalshi_bot.storage import EventStore  # noqa: E402
from kalshi_bot.ws import WsCollector  # noqa: E402


_LOGS_DIR = _PROJECT_ROOT / "logs"
_DATA_DIR = _PROJECT_ROOT / "data"
_WATCHLIST_PATH = _PROJECT_ROOT / "config" / "watchlist.yaml"


def db_path_for_env(env: str) -> Path:
    """Return the SQLite database path that owns events for `env`.

    Files are split per environment so demo and prod data never share
    a database file — a stricter guarantee than the kalshi_env column
    on each runs row. Backtest scripts that point at the wrong file
    will see an empty result rather than mixed data.
    """
    if env not in {"demo", "prod"}:
        raise ValueError(f"db_path_for_env: invalid env {env!r}")
    return _DATA_DIR / f"events_{env}.db"


def _configure_logging() -> None:
    """Plain text logging to both stdout and logs/collect.log.

    Phase 6 will swap this for structured JSON. For Phase 2 we want
    fast eyeball-grepping during the 24h validation run.
    """
    _LOGS_DIR.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s %(levelname)-7s %(name)s %(message)s"
    formatter = logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S")

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    # Clear any handlers a re-import might have left behind.
    for h in list(root.handlers):
        root.removeHandler(h)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    root.addHandler(sh)

    fh = logging.FileHandler(_LOGS_DIR / "collect.log", encoding="utf-8")
    fh.setFormatter(formatter)
    root.addHandler(fh)

    # websockets is chatty at DEBUG. Keep it at WARNING.
    logging.getLogger("websockets").setLevel(logging.WARNING)


def _banner(env: str, base_url: str, key_id: str, live_flag: bool,
            watchlist: list[str], db_path: Path) -> None:
    line = "=" * 72
    print(line)
    print("  KALSHI COLLECTOR — PHASE 2")
    print(line)
    print(f"  KALSHI_ENV              : {env.upper()}")
    print(f"  Base URL (REST)         : {base_url}")
    print(f"  API key ID (last 4)     : ...{key_id[-4:] if len(key_id) >= 4 else '????'}")
    print(f"  LIVE_TRADING_ALLOWED    : {live_flag}")
    print(f"  Database                : {db_path}")
    print(f"  Watchlist ({len(watchlist)} tickers):")
    for t in watchlist:
        print(f"    - {t}")
    if env == "prod":
        print()
        print("  WARNING: PRODUCTION market data feed.")
        print("  This run is read-only, but you're hitting the live host.")
    print(line)
    print()


async def _amain() -> int:
    log = logging.getLogger("kalshi_bot.collect")

    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        watchlist = load_watchlist(_WATCHLIST_PATH)
    except ConfigError as exc:
        print(f"WATCHLIST ERROR: {exc}", file=sys.stderr)
        return 2

    db_path = db_path_for_env(cfg.env)
    _banner(cfg.env, cfg.base_url, cfg.api_key_id, cfg.live_trading_allowed,
            watchlist, db_path)

    store = EventStore(db_path)
    abandoned = store.sweep_abandoned_runs()
    if abandoned > 0:
        log.warning("storage: marked %d prior run(s) as abandoned "
                    "(previous collector(s) did not shut down cleanly)",
                    abandoned)

    run = store.start_run(kalshi_env=cfg.env, watchlist=watchlist)
    latest = store.latest_run()
    log.info("storage: started run id=%d at %d (host=%s)",
             run.run_id, run.started_at_ms,
             latest["host"] if latest is not None else "?")

    collector = WsCollector(config=cfg, store=store, watchlist=watchlist)

    # Wire SIGINT/SIGTERM to cancel the run task — gives us a clean
    # shutdown path that finishes the runs row.
    loop = asyncio.get_running_loop()
    task = asyncio.create_task(collector.run(), name="ws-collector")
    stop_reason = "unknown"

    def _request_stop(signum: int) -> None:
        nonlocal stop_reason
        if task.done():
            return
        signame = signal.Signals(signum).name
        log.info("collect: %s received; requesting graceful shutdown", signame)
        stop_reason = signal_stop_reason(signum)
        task.cancel()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop, sig.value)
        except NotImplementedError:
            # Windows or restricted env — fall back to default handler.
            pass

    try:
        await task
        # Reaching here means run() returned, which only happens on a
        # path we haven't built — treat as unexpected.
        log.error("collect: WsCollector.run() returned unexpectedly")
        stop_reason = "run_returned"
        rc = 1
    except asyncio.CancelledError:
        log.info("collect: collector cancelled; finishing run row")
        rc = 0
    except Exception as exc:  # noqa: BLE001 — top-level guard
        log.exception("collect: collector crashed: %s", exc)
        stop_reason = f"crash:{type(exc).__name__}"
        rc = 1
    finally:
        store.finish_run(run, stop_reason=stop_reason)
        log.info("storage: finished run id=%d stop_reason=%s events=%d",
                 run.run_id, stop_reason, store.event_count())
        store.close()

    return rc


def main() -> int:
    _configure_logging()
    try:
        return asyncio.run(_amain())
    except KeyboardInterrupt:
        # Belt-and-braces: signal handler should have caught this, but
        # if asyncio.run is interrupted before the handler installs we
        # still exit cleanly.
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
