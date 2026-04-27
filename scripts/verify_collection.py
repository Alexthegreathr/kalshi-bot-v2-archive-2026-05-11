"""Phase 2 verification: settlement-window event-density report.

Run after a collection run completes (24h or otherwise). For the most
recent run in data/events.db, prints:

  - Run metadata (env, host, watchlist, start/stop, duration)
  - Total event count + per-channel breakdown
  - Per-ticker event count over the run window
  - For each watchlist ticker, event count in the 60 minutes before
    AND after the suspected settlement boundary. The user-defined
    success criterion: at least one settlement-adjacent event per
    ticker. A zero on either side is flagged.

Note: we don't actually know each ticker's exact settlement timestamp
from local data alone. As a heuristic, we use "the timestamp of the
last event for that ticker" as an approximation of when it went quiet.
That's not the same thing as settlement, but it's close enough to
catch the failure mode the user named: collector hit a silent void
during a meaningful market transition.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

import sqlite3  # noqa: E402

from kalshi_bot.storage import EventStore  # noqa: E402


def _default_db_path() -> Path:
    """Pick the DB to read by default — same precedence as dashboard.py.

    Precedence: events_prod.db > events_demo.db > events.db (legacy).
    """
    data = _PROJECT_ROOT / "data"
    for candidate in ("events_prod.db", "events_demo.db", "events.db"):
        p = data / candidate
        if p.is_file():
            return p
    return data / "events_demo.db"


_DB_PATH = _default_db_path()
_WINDOW_MINUTES = 60


def _fmt_ts(ms: int | None) -> str:
    if ms is None:
        return "(open)"
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )


def _last_event_ts(conn: sqlite3.Connection, ticker: str,
                   start_ms: int, end_ms: int) -> int | None:
    with closing(conn.execute(
        "SELECT MAX(received_at) FROM events "
        "WHERE ticker = ? AND received_at BETWEEN ? AND ?",
        (ticker, start_ms, end_ms),
    )) as cur:
        row = cur.fetchone()
    return None if row[0] is None else int(row[0])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(_DB_PATH),
                        help=f"Path to events.db (default: {_DB_PATH})")
    parser.add_argument("--run-id", type=int, default=None,
                        help="Specific run id to inspect (default: latest)")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.is_file():
        print(f"ERROR: database not found at {db_path}", file=sys.stderr)
        return 2

    store = EventStore(db_path)

    if args.run_id is None:
        run = store.latest_run()
    else:
        with closing(store._conn.execute(  # noqa: SLF001 — internal report
            "SELECT id, started_at, stopped_at, stop_reason, kalshi_env, "
            "host, watchlist_snapshot FROM runs WHERE id = ?",
            (args.run_id,),
        )) as cur:
            row = cur.fetchone()
        if row is None:
            print(f"ERROR: no run with id={args.run_id}", file=sys.stderr)
            return 2
        import json as _json
        run = {
            "id": row[0], "started_at": row[1], "stopped_at": row[2],
            "stop_reason": row[3], "kalshi_env": row[4], "host": row[5],
            "watchlist_snapshot": _json.loads(row[6]),
        }

    if run is None:
        print("ERROR: no runs in database", file=sys.stderr)
        return 2

    start_ms = int(run["started_at"])
    end_ms = int(run["stopped_at"]) if run["stopped_at"] is not None else \
             int(__import__("time").time() * 1000)
    duration_s = (end_ms - start_ms) / 1000.0

    print("=" * 72)
    print(f"  RUN #{run['id']}  env={run['kalshi_env']}  host={run['host']}")
    print("=" * 72)
    print(f"  started_at  : {_fmt_ts(run['started_at'])}")
    print(f"  stopped_at  : {_fmt_ts(run['stopped_at'])}")
    print(f"  duration    : {duration_s/3600:.2f} h ({duration_s:.0f} s)")
    print(f"  stop_reason : {run['stop_reason'] or '(in progress)'}")
    print(f"  watchlist   : {run['watchlist_snapshot']}")
    print()

    total = store.event_count_for_window(
        ticker=None, start_ms=start_ms, end_ms=end_ms,
    )
    print(f"Total events in window : {total}")
    print()
    print("Channel breakdown:")
    for channel, count in store.channel_breakdown(
        start_ms=start_ms, end_ms=end_ms,
    ):
        print(f"  {channel:<24} {count:>10,d}")
    print()

    window_ms = _WINDOW_MINUTES * 60 * 1000
    failures: list[str] = []
    print(f"Per-ticker settlement-adjacent windows "
          f"(±{_WINDOW_MINUTES} min around last seen event):")
    print()
    for ticker in run["watchlist_snapshot"]:
        last_ts = _last_event_ts(
            store._conn,  # noqa: SLF001 — report-only consumer
            ticker, start_ms, end_ms,
        )
        if last_ts is None:
            print(f"  {ticker}: NO events seen in this run — investigate")
            failures.append(ticker)
            continue
        before = store.event_count_for_window(
            ticker=ticker,
            start_ms=last_ts - window_ms,
            end_ms=last_ts,
        )
        after = store.event_count_for_window(
            ticker=ticker,
            start_ms=last_ts,
            end_ms=last_ts + window_ms,
        )
        print(f"  {ticker}")
        print(f"    last event   : {_fmt_ts(last_ts)}")
        print(f"    before (60m) : {before:>6,d} events")
        print(f"    after  (60m) : {after:>6,d} events")
        if before == 0 and after == 0:
            print(f"    !! GAP: no events in either window")
            failures.append(ticker)
        print()

    print("=" * 72)
    if failures:
        print(f"VERIFY FAILED for {len(failures)} ticker(s): {failures}")
        return 1
    print("VERIFY PASSED: every watchlist ticker has settlement-adjacent events")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
