"""One-shot diagnostic probe — does Kalshi's WS exchange ping/pong frames?

Connects exactly the way the collector does (demo only), subscribes to the
same channels for the watchlist, then enables `websockets` library DEBUG
logging so every frame — including PING/PONG control frames — is printed.

Runs for `--seconds` (default 180s) and exits. Does not write to the events
DB. Does not modify the production collector.

Output goes to stdout; pipe to a file for later inspection. Tag each line so
we can grep `PING`, `PONG`, `subscribe`, etc. afterwards.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

import websockets

from kalshi_bot import auth
from kalshi_bot.config import load_config, load_watchlist


async def main_async(seconds: float) -> int:
    cfg = load_config()
    watchlist = load_watchlist(_PROJECT_ROOT / "config" / "watchlist.yaml")
    print(f"[probe] env={cfg.env} watchlist={watchlist} duration={seconds}s",
          flush=True)

    pk = auth.load_private_key(cfg.private_key_path)
    headers = auth.build_auth_headers(
        api_key_id=cfg.api_key_id,
        private_key=pk,
        method="GET",
        path="/trade-api/ws/v2",
    )
    host = cfg.base_url.split("://", 1)[1].split("/", 1)[0]
    wss_url = f"wss://{host}/trade-api/ws/v2"
    print(f"[probe] connecting to {wss_url}", flush=True)

    counters = {"data": 0, "control": 0}
    started = time.monotonic()

    async with websockets.connect(
        wss_url, additional_headers=headers,
        open_timeout=10, close_timeout=5,
        ping_interval=20, ping_timeout=20,
    ) as ws:
        print(f"[probe] connected; library defaults ping_interval=20 ping_timeout=20",
              flush=True)
        # subscribe
        for i, channel in enumerate(("orderbook_delta", "ticker", "trade"), start=1):
            sub = {
                "id": i, "cmd": "subscribe",
                "params": {"channels": [channel], "market_tickers": list(watchlist)},
            }
            await ws.send(json.dumps(sub))
            print(f"[probe] sent subscribe id={i} channel={channel}", flush=True)

        # consume until time budget exhausted
        deadline = started + seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            except asyncio.TimeoutError:
                break
            raw_str: str = (
                raw if isinstance(raw, str) else raw.decode("utf-8", errors="replace")
            )
            try:
                payload = json.loads(raw_str)
                t = payload.get("type", "?")
            except Exception:
                t = "(unparseable)"
            if t in ("subscribed", "error"):
                counters["control"] += 1
                tag = "CONTROL"
            else:
                counters["data"] += 1
                tag = "DATA"
            ts = time.monotonic() - started
            preview = raw_str[:120].replace("\n", " ")
            print(f"[probe] +{ts:6.2f}s  {tag:7}  {t:24}  {preview}",
                  flush=True)

    elapsed = time.monotonic() - started
    print(f"[probe] done after {elapsed:.1f}s. counters={counters}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=180.0,
                        help="How long to run the probe (default: 180s)")
    args = parser.parse_args()

    # ---- this is the diagnostic-only piece ----
    # Turn on DEBUG for the `websockets` library so every frame, including
    # PING/PONG control frames, is logged.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("websockets").setLevel(logging.DEBUG)
    # The collector quiets it; we re-enable for this run only.

    return asyncio.run(main_async(args.seconds))


if __name__ == "__main__":
    raise SystemExit(main())
