"""SQLite persistence layer for the Kalshi collector.

Two tables:

  events(id, channel, ticker, payload_json, received_at)
    One row per WebSocket message. payload_json is the verbatim JSON
    string from the wire — no parsing on the write path so a malformed
    or unexpected message can never crash collection. received_at is
    unix epoch milliseconds.

  runs(id, started_at, stopped_at, stop_reason, kalshi_env, host,
       watchlist_snapshot)
    One row per collector process lifetime. kalshi_env is hard-stamped
    so a future backtest cannot silently mix demo and prod data.
    host is "<hostname>:<pid>" to catch accidental dual collectors.
    watchlist_snapshot is a JSON array of ticker strings as configured
    at the moment the run started.

Concurrency model: single writer (the collector). WAL mode lets a
read-only consumer (e.g., a backtest tool, or `verify_collection.py`)
query the same file without blocking writes.
"""

from __future__ import annotations

import json
import socket
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final


_SCHEMA: Final[str] = """
CREATE TABLE IF NOT EXISTS events (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    channel       TEXT NOT NULL,
    ticker        TEXT,
    payload_json  TEXT NOT NULL,
    received_at   INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_received_at ON events(received_at);
CREATE INDEX IF NOT EXISTS idx_events_ticker_received_at
    ON events(ticker, received_at);

CREATE TABLE IF NOT EXISTS runs (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at          INTEGER NOT NULL,
    stopped_at          INTEGER,
    stop_reason         TEXT,
    kalshi_env          TEXT NOT NULL,
    host                TEXT NOT NULL,
    watchlist_snapshot  TEXT NOT NULL
);
"""


def now_ms() -> int:
    """Current unix timestamp in milliseconds, integer."""
    return int(time.time() * 1000)


def host_id() -> str:
    """Stable identifier for this process: '<hostname>:<pid>'."""
    import os
    try:
        hostname = socket.gethostname()
    except OSError:
        hostname = "unknown"
    return f"{hostname}:{os.getpid()}"


@dataclass(frozen=True)
class RunHandle:
    """Returned by `start_run` so the collector can close out the row later."""

    run_id: int
    started_at_ms: int


class EventStore:
    """Synchronous SQLite wrapper.

    The collector calls `record_event` from inside an async loop, but
    SQLite is fast enough at low message rates that we don't need an
    async DB driver. WAL mode keeps writes from blocking concurrent
    readers (verification scripts, future backtest harness).

    Not thread-safe. The collector is single-threaded — it must stay
    that way unless this class grows a lock.
    """

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        # `check_same_thread=False` is OK because we never hand the
        # connection across threads — but the WS lib's executor pool
        # may marshal callbacks. Defensive default.
        self._conn = sqlite3.connect(
            str(path), isolation_level=None, check_same_thread=False
        )
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.executescript(_SCHEMA)

    # ----- run lifecycle -----

    def sweep_abandoned_runs(self) -> int:
        """Mark prior unfinished runs as abandoned.

        Called once at collector startup. Any run row with a NULL
        stopped_at represents a previous process that died without
        graceful shutdown — flag it so gap-analysis can distinguish
        intentional stops from crashes. Returns the number of rows
        updated.

        We do NOT try to infer when the abandoned run actually died —
        we have no record of that. stopped_at stays NULL. The new
        stop_reason 'abandoned' is the signal.
        """
        cur = self._conn.execute(
            "UPDATE runs SET stop_reason = 'abandoned' "
            "WHERE stopped_at IS NULL AND stop_reason IS NULL"
        )
        return cur.rowcount

    def start_run(
        self,
        *,
        kalshi_env: str,
        watchlist: list[str],
    ) -> RunHandle:
        """Insert a new runs row and return its handle.

        watchlist is captured by-value as JSON so future runs that
        change the config don't retroactively rewrite history.
        """
        ts = now_ms()
        cur = self._conn.execute(
            "INSERT INTO runs (started_at, kalshi_env, host, watchlist_snapshot) "
            "VALUES (?, ?, ?, ?)",
            (ts, kalshi_env, host_id(), json.dumps(watchlist)),
        )
        run_id = cur.lastrowid
        if run_id is None:
            raise RuntimeError("sqlite did not return a lastrowid for runs insert")
        return RunHandle(run_id=run_id, started_at_ms=ts)

    def finish_run(self, handle: RunHandle, *, stop_reason: str) -> None:
        """Close out a run row with stop_reason and current timestamp.

        Idempotent: calling twice on the same handle is a no-op on the
        second call (we only update rows where stopped_at IS NULL).
        """
        self._conn.execute(
            "UPDATE runs SET stopped_at = ?, stop_reason = ? "
            "WHERE id = ? AND stopped_at IS NULL",
            (now_ms(), stop_reason, handle.run_id),
        )

    # ----- event writes -----

    def record_event(
        self,
        *,
        channel: str,
        ticker: str | None,
        payload_json: str,
        received_at_ms: int | None = None,
    ) -> None:
        """Insert one event row.

        `payload_json` must already be a JSON string — we never re-
        serialise on the hot path. Pass `received_at_ms` only in tests;
        production calls let it default to wall-clock time.
        """
        ts = now_ms() if received_at_ms is None else received_at_ms
        self._conn.execute(
            "INSERT INTO events (channel, ticker, payload_json, received_at) "
            "VALUES (?, ?, ?, ?)",
            (channel, ticker, payload_json, ts),
        )

    # ----- read helpers (used by verify_collection.py and tests) -----

    def latest_run(self) -> dict[str, Any] | None:
        with closing(self._conn.execute(
            "SELECT id, started_at, stopped_at, stop_reason, kalshi_env, "
            "host, watchlist_snapshot FROM runs ORDER BY id DESC LIMIT 1"
        )) as cur:
            row = cur.fetchone()
        if row is None:
            return None
        return {
            "id": row[0],
            "started_at": row[1],
            "stopped_at": row[2],
            "stop_reason": row[3],
            "kalshi_env": row[4],
            "host": row[5],
            "watchlist_snapshot": json.loads(row[6]),
        }

    def event_count(self) -> int:
        with closing(self._conn.execute("SELECT COUNT(*) FROM events")) as cur:
            return int(cur.fetchone()[0])

    def event_count_for_window(
        self,
        *,
        ticker: str | None,
        start_ms: int,
        end_ms: int,
    ) -> int:
        """Count events for a ticker (or all if None) within [start_ms, end_ms]."""
        if ticker is None:
            with closing(self._conn.execute(
                "SELECT COUNT(*) FROM events WHERE received_at BETWEEN ? AND ?",
                (start_ms, end_ms),
            )) as cur:
                return int(cur.fetchone()[0])
        with closing(self._conn.execute(
            "SELECT COUNT(*) FROM events "
            "WHERE ticker = ? AND received_at BETWEEN ? AND ?",
            (ticker, start_ms, end_ms),
        )) as cur:
            return int(cur.fetchone()[0])

    def channel_breakdown(
        self,
        *,
        start_ms: int,
        end_ms: int,
    ) -> list[tuple[str, int]]:
        with closing(self._conn.execute(
            "SELECT channel, COUNT(*) FROM events "
            "WHERE received_at BETWEEN ? AND ? GROUP BY channel ORDER BY 2 DESC",
            (start_ms, end_ms),
        )) as cur:
            return [(str(r[0]), int(r[1])) for r in cur.fetchall()]

    # ----- lifecycle -----

    def close(self) -> None:
        self._conn.close()
