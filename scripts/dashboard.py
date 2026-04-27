"""Read-only collector dashboard.

Single-process HTTP server that reads `data/events.db` in read-only
mode and renders a self-refreshing HTML page. Designed to run
alongside `scripts/collect.py` — WAL mode in the collector means our
queries never block its writes.

Usage:
    # localhost-only (default, no auth required)
    python scripts/dashboard.py

    # public bind with basic auth (REQUIRED for non-loopback)
    KALSHI_DASHBOARD_AUTH=user:password \\
        python scripts/dashboard.py --host 0.0.0.0 --port 8765

Stdlib-only by design — no Flask, no chart libraries, no JS framework.
Sparklines are inline SVG. Auto-refresh is a meta tag.

Phase 2 visible data:
    * total events + per-channel breakdown
    * per-ticker freshness (green<30s · amber<90s · red≥90s idle)
    * latest yes-bid / yes-ask / last-price / volume per watchlist ticker
      (parsed from the most recent ticker-channel event in the DB)
    * event-rate sparkline, last 60 minutes
    * recent trade events feed
    * recent ticker-update feed
    * control event feed (subscribe acks, idle reconnects, disconnects)
    * run history with stop reasons

Phase 4-5 placeholder cards exist (positions / P&L / risk) so the
layout is familiar when those subsystems land.
"""

from __future__ import annotations

import argparse
import base64
import hmac
import html
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _default_db_path() -> Path:
    """Pick the DB to read by default.

    Precedence: events_prod.db > events_demo.db > events.db (legacy).
    Caller can always override with --db.
    """
    data = _PROJECT_ROOT / "data"
    for candidate in ("events_prod.db", "events_demo.db", "events.db"):
        p = data / candidate
        if p.is_file():
            return p
    return data / "events_demo.db"  # fallback even if nothing exists yet


_DB_PATH = _default_db_path()
_REFRESH_SECONDS = 5
_RECENT_CONTROL_LIMIT = 20
_RECENT_TRADES_LIMIT = 15
_RECENT_TICKER_LIMIT = 15
_RUN_HISTORY_LIMIT = 10
_IDLE_THRESHOLD_S = 90.0
_RATE_BUCKETS = 60   # 60 minutes shown as 60 one-minute buckets


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def _open_readonly(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{db_path}?mode=ro"
    return sqlite3.connect(uri, uri=True, isolation_level=None)


def _fmt_ts(ms: int | None) -> str:
    if ms is None:
        return "—"
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )


def _fmt_time_only(ms: int | None) -> str:
    if ms is None:
        return "—"
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%H:%M:%S")


def _fmt_duration(seconds: float) -> str:
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60:02d}s"
    if s < 86400:
        h, rem = divmod(s, 3600)
        return f"{h}h {rem // 60:02d}m"
    d, rem = divmod(s, 86400)
    h = rem // 3600
    return f"{d}d {h}h"


def _fmt_rate(count: int, window_s: float) -> str:
    if window_s <= 0:
        return "—"
    rate = count / window_s
    if rate >= 1.0:
        return f"{rate:.1f}/s"
    if rate >= 1.0 / 60:
        return f"{rate * 60:.1f}/min"
    return f"{rate * 3600:.1f}/h"


def _freshness_class(seconds_since: float | None) -> str:
    if seconds_since is None:
        return "stale"
    if seconds_since < 30:
        return "fresh"
    if seconds_since < _IDLE_THRESHOLD_S:
        return "warm"
    return "stale"


def _fmt_dollars_string(s: str | None) -> str:
    """Format a Kalshi decimal-string price as a cent value."""
    if not s:
        return "—"
    try:
        cents = int(round(float(s) * 100))
        return f"{cents}¢"
    except (TypeError, ValueError):
        return "—"


# ---------------------------------------------------------------------------
# State assembly
# ---------------------------------------------------------------------------

def _build_state(conn: sqlite3.Connection) -> dict[str, Any]:
    now_ms = int(time.time() * 1000)

    run_row = conn.execute(
        "SELECT id, started_at, stopped_at, stop_reason, kalshi_env, host, "
        "watchlist_snapshot FROM runs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    if run_row is None:
        return {"now_ms": now_ms, "run": None}

    run = {
        "id": run_row[0],
        "started_at": run_row[1],
        "stopped_at": run_row[2],
        "stop_reason": run_row[3],
        "kalshi_env": run_row[4],
        "host": run_row[5],
        "watchlist": json.loads(run_row[6]),
    }
    start_ms = int(run["started_at"])
    end_ms = int(run["stopped_at"]) if run["stopped_at"] else now_ms

    total_events = int(conn.execute(
        "SELECT COUNT(*) FROM events WHERE received_at BETWEEN ? AND ?",
        (start_ms, end_ms),
    ).fetchone()[0])

    channels = [(str(c), int(n)) for c, n in conn.execute(
        "SELECT channel, COUNT(*) FROM events "
        "WHERE received_at BETWEEN ? AND ? GROUP BY channel ORDER BY 2 DESC",
        (start_ms, end_ms),
    ).fetchall()]
    channel_map = dict(channels)

    # Per-ticker stats with latest price snapshot.
    last_60s_start = now_ms - 60_000
    tickers: list[dict[str, Any]] = []
    for ticker in run["watchlist"]:
        total = conn.execute(
            "SELECT COUNT(*) FROM events WHERE ticker = ? "
            "AND received_at BETWEEN ? AND ?",
            (ticker, start_ms, end_ms),
        ).fetchone()[0]
        last_seen_row = conn.execute(
            "SELECT MAX(received_at) FROM events WHERE ticker = ? "
            "AND received_at BETWEEN ? AND ?",
            (ticker, start_ms, end_ms),
        ).fetchone()
        last_seen = int(last_seen_row[0]) if last_seen_row[0] is not None else None
        last_60s = conn.execute(
            "SELECT COUNT(*) FROM events WHERE ticker = ? "
            "AND received_at BETWEEN ? AND ?",
            (ticker, last_60s_start, end_ms),
        ).fetchone()[0]
        # Most recent ticker-channel event for live price strip.
        latest_ticker = conn.execute(
            "SELECT payload_json, received_at FROM events "
            "WHERE channel = 'ticker' AND ticker = ? "
            "AND received_at BETWEEN ? AND ? ORDER BY id DESC LIMIT 1",
            (ticker, start_ms, end_ms),
        ).fetchone()
        bid = ask = last = volume = None
        if latest_ticker is not None:
            try:
                msg = json.loads(latest_ticker[0]).get("msg") or {}
                bid = msg.get("yes_bid_dollars")
                ask = msg.get("yes_ask_dollars")
                last = msg.get("price_dollars")
                volume = msg.get("volume_fp")
            except Exception:
                pass
        tickers.append({
            "ticker": ticker,
            "total": int(total),
            "last_seen": last_seen,
            "seconds_since": (now_ms - last_seen) / 1000.0 if last_seen else None,
            "rate_60s": int(last_60s),
            "yes_bid": bid,
            "yes_ask": ask,
            "last_price": last,
            "volume": volume,
        })

    # Recent control events
    control_rows = conn.execute(
        "SELECT received_at, payload_json FROM events "
        "WHERE channel = '_control' AND received_at BETWEEN ? AND ? "
        "ORDER BY id DESC LIMIT ?",
        (start_ms, end_ms, _RECENT_CONTROL_LIMIT),
    ).fetchall()
    recent_control: list[dict[str, Any]] = []
    for ts, payload in control_rows:
        try:
            parsed = json.loads(payload)
            ctype = str(parsed.get("type", "?"))
            extras = {k: v for k, v in parsed.items() if k != "type"}
            summary = " ".join(f"{k}={v}" for k, v in extras.items())
        except Exception:
            ctype = "?"
            summary = payload[:80]
        recent_control.append({
            "ts": int(ts),
            "type": ctype,
            "summary": summary,
        })

    # Aggregate _control type counts
    control_type_counts: dict[str, int] = {}
    for row in conn.execute(
        "SELECT payload_json FROM events WHERE channel = '_control' "
        "AND received_at BETWEEN ? AND ?",
        (start_ms, end_ms),
    ):
        try:
            t = str(json.loads(row[0]).get("type", "?"))
        except Exception:
            t = "?"
        control_type_counts[t] = control_type_counts.get(t, 0) + 1

    # Recent trades
    recent_trades: list[dict[str, Any]] = []
    for ts, payload in conn.execute(
        "SELECT received_at, payload_json FROM events "
        "WHERE channel = 'trade' AND received_at BETWEEN ? AND ? "
        "ORDER BY id DESC LIMIT ?",
        (start_ms, end_ms, _RECENT_TRADES_LIMIT),
    ):
        try:
            msg = json.loads(payload).get("msg") or {}
        except Exception:
            continue
        recent_trades.append({
            "ts": int(ts),
            "ticker": msg.get("market_ticker", "?"),
            "yes_price": msg.get("yes_price_dollars"),
            "no_price": msg.get("no_price_dollars"),
            "count": msg.get("count_fp", "?"),
            "taker_side": msg.get("taker_side", "?"),
        })

    # Recent ticker updates
    recent_tickers: list[dict[str, Any]] = []
    for ts, payload in conn.execute(
        "SELECT received_at, payload_json FROM events "
        "WHERE channel = 'ticker' AND received_at BETWEEN ? AND ? "
        "ORDER BY id DESC LIMIT ?",
        (start_ms, end_ms, _RECENT_TICKER_LIMIT),
    ):
        try:
            msg = json.loads(payload).get("msg") or {}
        except Exception:
            continue
        recent_tickers.append({
            "ts": int(ts),
            "ticker": msg.get("market_ticker", "?"),
            "last": msg.get("price_dollars"),
            "bid": msg.get("yes_bid_dollars"),
            "ask": msg.get("yes_ask_dollars"),
            "volume": msg.get("volume_fp"),
        })

    # Event rate sparkline — 60 one-minute buckets covering last 60min
    rate_buckets: list[int] = [0] * _RATE_BUCKETS
    bucket_start = now_ms - _RATE_BUCKETS * 60_000
    for ts in conn.execute(
        "SELECT received_at FROM events "
        "WHERE channel != '_control' AND received_at >= ? AND received_at <= ?",
        (bucket_start, now_ms),
    ):
        idx = int((ts[0] - bucket_start) // 60_000)
        if 0 <= idx < _RATE_BUCKETS:
            rate_buckets[idx] += 1

    # Run history
    run_history: list[dict[str, Any]] = []
    for r in conn.execute(
        "SELECT id, started_at, stopped_at, stop_reason, kalshi_env, host "
        "FROM runs ORDER BY id DESC LIMIT ?",
        (_RUN_HISTORY_LIMIT,),
    ):
        rid, sa, ea, reason, env, host_v = r
        ev_count = int(conn.execute(
            "SELECT COUNT(*) FROM events WHERE received_at BETWEEN ? AND ?",
            (sa, ea if ea is not None else now_ms),
        ).fetchone()[0])
        dur = ((ea if ea is not None else now_ms) - sa) / 1000.0
        run_history.append({
            "id": int(rid),
            "started_at": int(sa),
            "stopped_at": int(ea) if ea is not None else None,
            "duration_s": dur,
            "stop_reason": reason,
            "kalshi_env": env,
            "host": host_v,
            "event_count": ev_count,
        })

    return {
        "now_ms": now_ms,
        "run": run,
        "duration_s": (end_ms - start_ms) / 1000.0,
        "is_live": run["stopped_at"] is None,
        "total_events": total_events,
        "channels": channels,
        "channel_map": channel_map,
        "tickers": tickers,
        "recent_control": recent_control,
        "control_type_counts": control_type_counts,
        "recent_trades": recent_trades,
        "recent_tickers": recent_tickers,
        "rate_buckets": rate_buckets,
        "run_history": run_history,
    }


# ---------------------------------------------------------------------------
# Inline SVG sparkline
# ---------------------------------------------------------------------------

def _sparkline_svg(values: list[int], width: int = 600, height: int = 60) -> str:
    """Render a sparkline as inline SVG. Empty list → flat zero baseline."""
    if not values:
        return ""
    n = len(values)
    peak = max(values) or 1
    pad_x, pad_y = 2, 4
    inner_w = width - 2 * pad_x
    inner_h = height - 2 * pad_y
    step = inner_w / max(1, n - 1)

    pts: list[str] = []
    bars: list[str] = []
    for i, v in enumerate(values):
        x = pad_x + i * step
        h_ratio = v / peak
        bar_h = inner_h * h_ratio
        bars.append(
            f'<rect x="{x - step*0.4:.1f}" y="{height - pad_y - bar_h:.1f}" '
            f'width="{step*0.8:.1f}" height="{bar_h:.1f}" '
            f'fill="url(#sparkGrad)" rx="1"/>'
        )
        pts.append(f"{x:.1f},{height - pad_y - bar_h:.1f}")

    polyline = (
        f'<polyline fill="none" stroke="#64d4ff" stroke-width="1.5" '
        f'opacity="0.85" points="{ " ".join(pts) }"/>'
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'preserveAspectRatio="none" style="display:block">'
        '<defs><linearGradient id="sparkGrad" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#64d4ff" stop-opacity="0.8"/>'
        '<stop offset="100%" stop-color="#22d177" stop-opacity="0.15"/>'
        '</linearGradient></defs>'
        f'{"".join(bars)}'
        f'{polyline}'
        '</svg>'
    )


# ---------------------------------------------------------------------------
# CSS — dark-luxury palette mirroring the previous bot's aesthetic
# ---------------------------------------------------------------------------

_CSS = """
:root {
  --bg: #07090e;
  --bg-elev: #0b0e15;
  --surface: #0f131b;
  --surface-2: #141924;
  --surface-3: #1a2130;
  --border: #1f2533;
  --border-bright: #2b3347;
  --text: #e7ecf3;
  --text-dim: #8a93a5;
  --text-muted: #525c70;
  --accent: #64d4ff;
  --accent-dim: rgba(100,212,255,0.12);
  --green: #22d177;
  --green-soft: rgba(34,209,119,0.14);
  --red: #f86b6b;
  --red-soft: rgba(248,107,107,0.14);
  --amber: #f5b544;
  --amber-soft: rgba(245,181,68,0.14);
  --purple: #a78bfa;
  --font-sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", system-ui, sans-serif;
  --font-mono: ui-monospace, "JetBrains Mono", "SF Mono", Menlo, monospace;
  --radius: 14px;
  --radius-sm: 10px;
  --shadow: 0 1px 0 rgba(255,255,255,0.03) inset, 0 8px 24px -12px rgba(0,0,0,0.6);
}
* { margin: 0; padding: 0; box-sizing: border-box; }
html, body { background: var(--bg); }
body {
  background:
    radial-gradient(ellipse 90% 60% at 50% -10%, rgba(100,212,255,0.06), transparent 60%),
    radial-gradient(ellipse 80% 50% at 50% 110%, rgba(167,139,250,0.04), transparent 60%),
    var(--bg);
  color: var(--text);
  font-family: var(--font-sans);
  font-size: 14px; line-height: 1.5; min-height: 100vh;
  -webkit-font-smoothing: antialiased;
}
.wrap { max-width: 1480px; margin: 0 auto; padding: 24px 28px 64px; }
.mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }

/* header */
.top {
  display: flex; align-items: center; justify-content: space-between;
  padding-bottom: 20px; border-bottom: 1px solid var(--border); margin-bottom: 28px;
  flex-wrap: wrap; gap: 12px;
}
.brand { display: flex; align-items: center; gap: 14px; }
.brand-mark {
  width: 40px; height: 40px; border-radius: 11px;
  background: linear-gradient(135deg, var(--accent) 0%, var(--green) 100%);
  display: grid; place-items: center; font-weight: 700; color: #001018;
  box-shadow: 0 8px 22px -10px rgba(100,212,255,0.6),
              inset 0 1px 0 rgba(255,255,255,0.3);
  font-family: var(--font-mono); font-size: 14px;
}
.brand h1 { font-size: 17px; font-weight: 600; letter-spacing: -0.3px; }
.brand .sub { font-size: 12px; color: var(--text-dim); margin-top: 1px; }
.top-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.pill {
  padding: 5px 12px; border-radius: 999px; font-size: 11px;
  font-weight: 600; letter-spacing: 0.3px;
  display: inline-flex; align-items: center; gap: 6px;
  border: 1px solid transparent; font-family: var(--font-mono);
}
.pill-live { background: var(--green-soft); color: var(--green); border-color: rgba(34,209,119,0.3); }
.pill-stopped { background: var(--red-soft); color: var(--red); border-color: rgba(248,107,107,0.3); }
.pill-demo { background: var(--amber-soft); color: var(--amber); border-color: rgba(245,181,68,0.3); }
.pill-prod { background: var(--red-soft); color: var(--red); border-color: rgba(248,107,107,0.3); }
.pill-muted { background: var(--surface-2); color: var(--text-dim); border-color: var(--border); }
.dot { width: 6px; height: 6px; border-radius: 50%; display: inline-block; }
.dot-green { background: var(--green); box-shadow: 0 0 8px var(--green); }
.dot-red   { background: var(--red);   box-shadow: 0 0 8px var(--red); }
.dot-amber { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
.dot-dim   { background: var(--text-muted); }

/* hero KPIs */
.hero { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 22px; }
@media (max-width: 760px) { .hero { grid-template-columns: repeat(2, 1fr); } }
.hero-card {
  background: linear-gradient(180deg, var(--bg-elev), var(--surface));
  border: 1px solid var(--border); border-radius: var(--radius);
  padding: 16px 18px; position: relative; overflow: hidden;
  box-shadow: var(--shadow);
}
.hero-card::before {
  content: ''; position: absolute; inset: 0;
  background: radial-gradient(circle at top left, rgba(100,212,255,0.06), transparent 60%);
  pointer-events: none;
}
.hero-label {
  font-size: 10.5px; text-transform: uppercase;
  letter-spacing: 1.6px; color: var(--text-dim); margin-bottom: 8px; font-weight: 600;
}
.hero-value {
  font-family: var(--font-mono); font-variant-numeric: tabular-nums;
  font-size: 30px; font-weight: 700; letter-spacing: -1.2px; line-height: 1.05;
}
.hero-sub { font-size: 11px; color: var(--text-dim); margin-top: 6px; font-family: var(--font-mono); }

/* watchlist strip */
.strip {
  background: linear-gradient(180deg, var(--bg-elev), var(--surface));
  border: 1px solid var(--border); border-radius: var(--radius);
  margin-bottom: 22px; box-shadow: var(--shadow); overflow: hidden;
}
.strip-head {
  padding: 12px 20px; border-bottom: 1px solid var(--border);
  display: flex; justify-content: space-between; align-items: center;
}
.strip-head h2 {
  font-size: 11px; text-transform: uppercase; letter-spacing: 1.6px;
  color: var(--text-dim); font-weight: 600;
}
.strip-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); }
.tcard {
  padding: 16px 20px; border-right: 1px solid var(--border);
  position: relative;
}
.tcard:last-child { border-right: none; }
.tcard-head {
  display: flex; align-items: center; justify-content: space-between;
  margin-bottom: 10px;
}
.tcard-name {
  font-family: var(--font-mono); font-size: 12px; font-weight: 500;
  color: var(--text); letter-spacing: -0.2px;
}
.tcard-prices {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;
  margin-bottom: 8px;
}
.tcell {
  background: var(--surface-2); border: 1px solid var(--border);
  border-radius: var(--radius-sm); padding: 8px 10px;
}
.tcell-lbl {
  font-size: 9.5px; text-transform: uppercase; letter-spacing: 1.2px;
  color: var(--text-muted); margin-bottom: 3px;
}
.tcell-val { font-family: var(--font-mono); font-size: 16px; font-weight: 600; }
.tcell-val.bid { color: var(--green); }
.tcell-val.ask { color: var(--red); }
.tcell-val.last { color: var(--accent); }
.tcell-val.dim { color: var(--text-muted); }
.tcard-meta {
  display: flex; justify-content: space-between; align-items: center;
  font-size: 11px; color: var(--text-dim); font-family: var(--font-mono);
}

/* sections */
.section {
  background: linear-gradient(180deg, var(--bg-elev), var(--surface));
  border: 1px solid var(--border); border-radius: var(--radius);
  margin-bottom: 18px; box-shadow: var(--shadow); overflow: hidden;
}
.section-head {
  padding: 12px 20px; border-bottom: 1px solid var(--border);
  display: flex; justify-content: space-between; align-items: center;
}
.section-head h2 {
  font-size: 11px; text-transform: uppercase; letter-spacing: 1.6px;
  color: var(--text-dim); font-weight: 600;
}
.section-head .meta { font-size: 11px; color: var(--text-muted); font-family: var(--font-mono); }
.section-body { padding: 14px 20px; }

/* tables */
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 8px 12px 8px 0; }
th {
  font-weight: 500; color: var(--text-muted); font-size: 10.5px;
  text-transform: uppercase; letter-spacing: 0.06em;
  border-bottom: 1px solid var(--border); padding-bottom: 8px;
}
td { border-bottom: 1px solid var(--surface-2); font-size: 13px; }
tr:last-child td { border-bottom: none; }
td.num, th.num { text-align: right; font-family: var(--font-mono); }
td.mono { font-family: var(--font-mono); }
.empty { color: var(--text-muted); font-style: italic; padding: 14px 0; font-size: 13px; }

/* freshness colors */
.fresh { color: var(--green); }
.warm  { color: var(--amber); }
.stale { color: var(--red); }

/* control feed coloring */
.ctrl-row.idle td.ctype { color: var(--amber); }
.ctrl-row.disc td.ctype { color: var(--red); }
.ctrl-row td.ctype { color: var(--text); font-weight: 500; }
.ctrl-row td { color: var(--text-dim); font-family: var(--font-mono); font-size: 12px; }

/* trade taker pill */
.taker-yes { color: var(--green); font-weight: 600; }
.taker-no  { color: var(--red); font-weight: 600; }

/* sparkline section */
.spark-frame {
  height: 80px; background: var(--surface-2); border: 1px solid var(--border);
  border-radius: var(--radius-sm); padding: 6px 8px; position: relative;
}
.spark-axis {
  display: flex; justify-content: space-between; font-size: 10px;
  color: var(--text-muted); font-family: var(--font-mono); margin-top: 6px;
}

/* placeholder cards for future phases */
.future-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
@media (max-width: 760px) { .future-grid { grid-template-columns: 1fr; } }
.future-card {
  background: var(--surface); border: 1px dashed var(--border-bright);
  border-radius: var(--radius); padding: 24px; text-align: center;
  color: var(--text-muted);
}
.future-card .ph-label {
  font-size: 11px; text-transform: uppercase; letter-spacing: 1.4px;
  color: var(--text-dim); margin-bottom: 8px; font-weight: 600;
}
.future-card .ph-value {
  font-family: var(--font-mono); font-size: 22px; color: var(--text-muted);
  font-weight: 700; margin-bottom: 8px;
}
.future-card .ph-phase {
  display: inline-block; padding: 3px 10px; border-radius: 999px;
  font-size: 10px; background: var(--accent-dim); color: var(--accent);
  letter-spacing: 0.3px; font-weight: 600;
}

/* footer */
.footer {
  margin-top: 36px; font-size: 11px; color: var(--text-muted);
  text-align: center; font-family: var(--font-mono);
}
"""


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _render_no_run() -> str:
    return f"""<!doctype html>
<html><head>
<meta charset="utf-8">
<meta http-equiv="refresh" content="{_REFRESH_SECONDS}">
<title>Kalshi Collector — waiting</title>
<style>{_CSS}</style>
</head><body>
<div class="wrap">
<div class="top">
  <div class="brand">
    <div class="brand-mark">K</div>
    <div><h1>Kalshi Collector</h1>
    <div class="sub">no runs yet — waiting for collector</div></div>
  </div>
  <div class="top-right">
    <span class="pill pill-muted"><span class="dot dot-dim"></span>idle</span>
  </div>
</div>
<div class="empty">No data in <code>data/events.db</code>. Start the collector with
<code>python scripts/collect.py</code>.</div>
<div class="footer">auto-refresh every {_REFRESH_SECONDS}s</div>
</div>
</body></html>"""


def _render_page(state: dict[str, Any]) -> str:
    run = state["run"]
    if run is None:
        return _render_no_run()

    duration_s = state["duration_s"]
    is_live = state["is_live"]
    env = run["kalshi_env"]
    env_pill_class = "pill-demo" if env == "demo" else "pill-prod"

    status_pill = (
        f'<span class="pill pill-live"><span class="dot dot-green"></span>LIVE</span>'
        if is_live
        else f'<span class="pill pill-stopped"><span class="dot dot-red"></span>'
             f'STOPPED · {html.escape(str(run["stop_reason"] or "?"))}</span>'
    )

    # Hero KPIs
    avg_rate = _fmt_rate(state["total_events"], duration_s)
    idle_count = state["control_type_counts"].get("_idle_reconnect", 0)
    disc_count = state["control_type_counts"].get("_disconnect", 0)

    hero_cards = f"""
    <div class="hero-card">
      <div class="hero-label">Total events</div>
      <div class="hero-value">{state["total_events"]:,}</div>
      <div class="hero-sub">{avg_rate} avg over uptime</div>
    </div>
    <div class="hero-card">
      <div class="hero-label">Last 60s</div>
      <div class="hero-value">{sum(state["rate_buckets"][-1:]) if state["rate_buckets"] else 0:,}</div>
      <div class="hero-sub">{_fmt_rate(sum(state["rate_buckets"][-5:]), 5*60)} last 5min</div>
    </div>
    <div class="hero-card">
      <div class="hero-label">Idle reconnects</div>
      <div class="hero-value" style="color:{('var(--amber)' if idle_count else 'var(--text)')}">{idle_count}</div>
      <div class="hero-sub">force-reconnects on &gt;{int(_IDLE_THRESHOLD_S)}s silence</div>
    </div>
    <div class="hero-card">
      <div class="hero-label">Disconnects</div>
      <div class="hero-value" style="color:{('var(--red)' if disc_count else 'var(--text)')}">{disc_count}</div>
      <div class="hero-sub">socket / protocol errors caught</div>
    </div>
    """

    # Watchlist strip
    if state["tickers"]:
        tcards = ""
        for t in state["tickers"]:
            cls = _freshness_class(t["seconds_since"])
            since = (
                f'{int(t["seconds_since"])}s ago' if t["seconds_since"] is not None
                else "never"
            )
            dot_class = {"fresh": "dot-green", "warm": "dot-amber", "stale": "dot-red"}[cls]
            bid_html = _fmt_dollars_string(t["yes_bid"])
            ask_html = _fmt_dollars_string(t["yes_ask"])
            last_html = _fmt_dollars_string(t["last_price"])
            vol_html = (
                f'{float(t["volume"]):,.0f}'
                if t["volume"] not in (None, "?")
                else "—"
            )
            tcards += f"""
            <div class="tcard">
              <div class="tcard-head">
                <span class="tcard-name">{html.escape(t["ticker"])}</span>
                <span class="dot {dot_class}"></span>
              </div>
              <div class="tcard-prices">
                <div class="tcell">
                  <div class="tcell-lbl">Yes Bid</div>
                  <div class="tcell-val bid">{bid_html}</div>
                </div>
                <div class="tcell">
                  <div class="tcell-lbl">Yes Ask</div>
                  <div class="tcell-val ask">{ask_html}</div>
                </div>
                <div class="tcell">
                  <div class="tcell-lbl">Last</div>
                  <div class="tcell-val last">{last_html}</div>
                </div>
              </div>
              <div class="tcard-meta">
                <span>{t["total"]:,} events · {t["rate_60s"]}/min</span>
                <span class="{cls}">{since}</span>
              </div>
              <div class="tcard-meta" style="margin-top:4px">
                <span>vol {vol_html}</span><span></span>
              </div>
            </div>
            """
        watchlist_strip = f"""
        <div class="strip">
          <div class="strip-head">
            <h2>Watchlist · live prices</h2>
            <span class="meta">latest ticker event per market</span>
          </div>
          <div class="strip-grid">{tcards}</div>
        </div>
        """
    else:
        watchlist_strip = ""

    # Sparkline
    spark_svg = _sparkline_svg(state["rate_buckets"])
    rate_total = sum(state["rate_buckets"])
    sparkline_section = f"""
    <div class="section">
      <div class="section-head">
        <h2>Event rate · last 60 minutes</h2>
        <span class="meta">{rate_total:,} events · 1 bar = 1 minute</span>
      </div>
      <div class="section-body">
        <div class="spark-frame">{spark_svg}</div>
        <div class="spark-axis"><span>−60m</span><span>now</span></div>
      </div>
    </div>
    """

    # Channel mix
    total_for_pct = state["total_events"] or 1
    chan_rows = ""
    for ch, n in state["channels"]:
        pct = 100.0 * n / total_for_pct
        chan_rows += (
            f'<tr><td class="mono">{html.escape(ch)}</td>'
            f'<td class="num">{n:,}</td>'
            f'<td class="num">{pct:.1f}%</td>'
            f'<td class="num">{_fmt_rate(n, duration_s)}</td></tr>'
        )
    channel_section = f"""
    <div class="section">
      <div class="section-head">
        <h2>Channel mix</h2>
        <span class="meta">{len(state["channels"])} channels active</span>
      </div>
      <div class="section-body">
        <table>
          <thead><tr>
            <th>Channel</th><th class="num">Count</th>
            <th class="num">% of total</th><th class="num">Avg rate</th>
          </tr></thead>
          <tbody>{chan_rows or '<tr><td class="empty" colspan="4">no events yet</td></tr>'}</tbody>
        </table>
      </div>
    </div>
    """

    # Recent trades
    if state["recent_trades"]:
        trade_rows = ""
        for tr in state["recent_trades"]:
            taker_class = "taker-yes" if tr["taker_side"] == "yes" else "taker-no"
            trade_rows += (
                f'<tr><td class="mono" style="color:var(--text-dim)">'
                f'{html.escape(_fmt_time_only(tr["ts"]))}</td>'
                f'<td class="mono">{html.escape(str(tr["ticker"]))}</td>'
                f'<td class="num"><span class="{taker_class}">'
                f'{html.escape(str(tr["taker_side"]).upper())}</span></td>'
                f'<td class="num">{_fmt_dollars_string(tr["yes_price"])}</td>'
                f'<td class="num">{_fmt_dollars_string(tr["no_price"])}</td>'
                f'<td class="num">{html.escape(str(tr["count"]))}</td></tr>'
            )
        trades_body = (
            '<table><thead><tr><th>Time</th><th>Ticker</th>'
            '<th class="num">Taker</th><th class="num">YES</th>'
            '<th class="num">NO</th><th class="num">Count</th></tr></thead>'
            f'<tbody>{trade_rows}</tbody></table>'
        )
    else:
        trades_body = '<div class="empty">no trade events yet — KXHIGHNY trades sparingly</div>'
    trades_section = f"""
    <div class="section">
      <div class="section-head">
        <h2>Recent trades</h2>
        <span class="meta">last {_RECENT_TRADES_LIMIT}</span>
      </div>
      <div class="section-body">{trades_body}</div>
    </div>
    """

    # Recent ticker updates
    if state["recent_tickers"]:
        ticker_rows = ""
        for t in state["recent_tickers"]:
            ticker_rows += (
                f'<tr><td class="mono" style="color:var(--text-dim)">'
                f'{html.escape(_fmt_time_only(t["ts"]))}</td>'
                f'<td class="mono">{html.escape(str(t["ticker"]))}</td>'
                f'<td class="num">{_fmt_dollars_string(t["last"])}</td>'
                f'<td class="num"><span class="fresh">{_fmt_dollars_string(t["bid"])}</span></td>'
                f'<td class="num"><span class="stale">{_fmt_dollars_string(t["ask"])}</span></td>'
                f'<td class="num">'
                f'{(f"{float(t['volume']):,.0f}" if t["volume"] not in (None, "?") else "—")}'
                f'</td></tr>'
            )
        ticker_body = (
            '<table><thead><tr><th>Time</th><th>Ticker</th>'
            '<th class="num">Last</th><th class="num">Bid</th>'
            '<th class="num">Ask</th><th class="num">Vol</th></tr></thead>'
            f'<tbody>{ticker_rows}</tbody></table>'
        )
    else:
        ticker_body = '<div class="empty">no ticker events yet</div>'
    ticker_feed_section = f"""
    <div class="section">
      <div class="section-head">
        <h2>Recent ticker updates</h2>
        <span class="meta">last {_RECENT_TICKER_LIMIT}</span>
      </div>
      <div class="section-body">{ticker_body}</div>
    </div>
    """

    # Control feed
    if state["recent_control"]:
        ctrl_rows = ""
        for c in state["recent_control"]:
            row_class = ""
            if "idle" in c["type"]:
                row_class = "idle"
            elif "disconnect" in c["type"] or "error" in c["type"]:
                row_class = "disc"
            ctrl_rows += (
                f'<tr class="ctrl-row {row_class}">'
                f'<td>{html.escape(_fmt_time_only(c["ts"]))}</td>'
                f'<td class="ctype">{html.escape(c["type"])}</td>'
                f'<td>{html.escape(c["summary"][:140])}</td></tr>'
            )
        ctrl_body = (
            '<table><thead><tr><th>Time</th><th>Type</th><th>Detail</th></tr></thead>'
            f'<tbody>{ctrl_rows}</tbody></table>'
        )
    else:
        ctrl_body = '<div class="empty">no control events yet</div>'
    control_section = f"""
    <div class="section">
      <div class="section-head">
        <h2>Control event feed</h2>
        <span class="meta">subscribe acks · disconnects · idle reconnects</span>
      </div>
      <div class="section-body">{ctrl_body}</div>
    </div>
    """

    # Run history
    if state["run_history"]:
        hist_rows = ""
        for h in state["run_history"]:
            stop = h["stop_reason"] or ("(running)" if h["stopped_at"] is None else "?")
            stop_class = ""
            if stop == "abandoned":
                stop_class = " style='color:var(--red)'"
            elif stop == "(running)":
                stop_class = " style='color:var(--green)'"
            hist_rows += (
                f'<tr><td class="num">{h["id"]}</td>'
                f'<td class="mono" style="color:var(--text-dim)">'
                f'{html.escape(_fmt_ts(h["started_at"]))}</td>'
                f'<td class="num">{_fmt_duration(h["duration_s"])}</td>'
                f'<td class="num">{h["event_count"]:,}</td>'
                f'<td class="mono"{stop_class}>{html.escape(stop)}</td>'
                f'<td class="mono" style="color:var(--text-dim)">'
                f'{html.escape(h["kalshi_env"])}</td></tr>'
            )
        hist_body = (
            '<table><thead><tr><th class="num">#</th><th>Started</th>'
            '<th class="num">Duration</th><th class="num">Events</th>'
            '<th>Stop reason</th><th>Env</th></tr></thead>'
            f'<tbody>{hist_rows}</tbody></table>'
        )
    else:
        hist_body = '<div class="empty">no runs in history</div>'
    history_section = f"""
    <div class="section">
      <div class="section-head">
        <h2>Run history</h2>
        <span class="meta">last {_RUN_HISTORY_LIMIT}</span>
      </div>
      <div class="section-body">{hist_body}</div>
    </div>
    """

    # Future-phase placeholders
    future_section = """
    <div class="section">
      <div class="section-head">
        <h2>Trading subsystems</h2>
        <span class="meta">populated as later phases land</span>
      </div>
      <div class="section-body">
        <div class="future-grid">
          <div class="future-card">
            <div class="ph-label">Positions</div>
            <div class="ph-value">—</div>
            <div class="ph-phase">PHASE 5</div>
          </div>
          <div class="future-card">
            <div class="ph-label">Daily P&amp;L</div>
            <div class="ph-value">—</div>
            <div class="ph-phase">PHASE 5</div>
          </div>
          <div class="future-card">
            <div class="ph-label">Risk engine</div>
            <div class="ph-value">—</div>
            <div class="ph-phase">PHASE 4</div>
          </div>
        </div>
      </div>
    </div>
    """

    return f"""<!doctype html>
<html><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta http-equiv="refresh" content="{_REFRESH_SECONDS}">
<title>Kalshi Collector — Run #{run["id"]}</title>
<style>{_CSS}</style>
</head><body>
<div class="wrap">

<div class="top">
  <div class="brand">
    <div class="brand-mark">K</div>
    <div>
      <h1>Kalshi Collector</h1>
      <div class="sub">Run #{run["id"]} · started {html.escape(_fmt_ts(run["started_at"]))} · uptime {_fmt_duration(duration_s)}</div>
    </div>
  </div>
  <div class="top-right">
    {status_pill}
    <span class="pill {env_pill_class}">{html.escape(env.upper())}</span>
    <span class="pill pill-muted mono">{html.escape(run["host"])}</span>
  </div>
</div>

<div class="hero">{hero_cards}</div>

{watchlist_strip}

{sparkline_section}

{channel_section}

{trades_section}

{ticker_feed_section}

{control_section}

{history_section}

{future_section}

<div class="footer">
  read-only WAL access · auto-refresh every {_REFRESH_SECONDS}s
  · idle threshold {int(_IDLE_THRESHOLD_S)}s
</div>
</div>
</body></html>"""


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------

class _Handler(BaseHTTPRequestHandler):
    db_path: Path = _DB_PATH
    expected_creds: str = ""

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _auth_ok(self) -> bool:
        if not self.expected_creds:
            return True
        header = self.headers.get("Authorization", "")
        if not header.startswith("Basic "):
            return False
        try:
            decoded = base64.b64decode(header[6:].strip()).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            return False
        return hmac.compare_digest(decoded, self.expected_creds)

    def _send_unauthorized(self) -> None:
        body = b"<h1>401 Unauthorized</h1>"
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="kalshi-dashboard"')
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 — http.server contract
        if not self._auth_ok():
            self._send_unauthorized()
            return
        if self.path not in ("/", "/index.html"):
            self.send_error(404, "Not Found")
            return
        try:
            if not self.db_path.is_file():
                body = _render_no_run().encode("utf-8")
            else:
                conn = _open_readonly(self.db_path)
                try:
                    state = _build_state(conn)
                finally:
                    conn.close()
                body = _render_page(state).encode("utf-8")
        except Exception as exc:  # noqa: BLE001
            body = (
                f"<!doctype html><body style='font-family:monospace;padding:20px;"
                f"background:#07090e;color:#f86b6b'>"
                f"dashboard error: {html.escape(type(exc).__name__)}: "
                f"{html.escape(str(exc))}</body>"
            ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", default=str(_DB_PATH))
    parser.add_argument(
        "--allow-public-unauth",
        action="store_true",
        help="Bind to a non-loopback address WITHOUT requiring "
             "KALSHI_DASHBOARD_AUTH. Use only on demo / non-sensitive runs — "
             "anyone who reaches the IP can read the dashboard.",
    )
    args = parser.parse_args()

    _Handler.db_path = Path(args.db)
    creds = os.environ.get("KALSHI_DASHBOARD_AUTH", "").strip()
    if creds and ":" not in creds:
        print("ERROR: KALSHI_DASHBOARD_AUTH must be 'user:password' format",
              file=sys.stderr)
        return 2
    _Handler.expected_creds = creds
    if creds:
        user = creds.split(":", 1)[0]
        auth_state = f"basic-auth ENABLED (user={user!r})"
    else:
        auth_state = "auth DISABLED — only safe on 127.0.0.1"
    if args.host != "127.0.0.1" and not creds and not args.allow_public_unauth:
        print("REFUSING TO START: binding to non-loopback without "
              "KALSHI_DASHBOARD_AUTH set. Set the env var, pass "
              "--allow-public-unauth, or bind to 127.0.0.1.",
              file=sys.stderr)
        return 2
    if args.host != "127.0.0.1" and not creds and args.allow_public_unauth:
        auth_state = "auth DISABLED · publicly reachable · use only on demo"
    httpd = HTTPServer((args.host, args.port), _Handler)
    print(f"dashboard: serving on http://{args.host}:{args.port}  "
          f"db={args.db}  {auth_state}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("dashboard: shutting down", flush=True)
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
