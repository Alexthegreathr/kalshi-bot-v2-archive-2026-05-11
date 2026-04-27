"""Tests for kalshi_bot.storage.

Critical invariants:
  - Run row is created with kalshi_env stamped — backtest must never
    silently mix demo and prod.
  - finish_run is idempotent.
  - sweep_abandoned_runs only marks rows that never received a stop.
  - record_event accepts NULL ticker for control messages.
  - WAL mode is on (concurrent readers don't block writes).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kalshi_bot.storage import EventStore, RunHandle


def test_schema_creates_idempotently(tmp_path: Path) -> None:
    db = tmp_path / "events.db"
    EventStore(db).close()
    # Second open over the same file must not fail.
    EventStore(db).close()


def test_wal_mode_is_enabled(tmp_path: Path) -> None:
    store = EventStore(tmp_path / "events.db")
    try:
        cur = store._conn.execute("PRAGMA journal_mode;")  # noqa: SLF001
        mode = cur.fetchone()[0]
    finally:
        store.close()
    assert mode.lower() == "wal"


def test_start_run_stamps_env_and_watchlist(tmp_path: Path) -> None:
    store = EventStore(tmp_path / "events.db")
    try:
        run = store.start_run(
            kalshi_env="demo",
            watchlist=["A", "B"],
        )
        latest = store.latest_run()
    finally:
        store.close()
    assert isinstance(run, RunHandle)
    assert run.run_id >= 1
    assert latest is not None
    assert latest["kalshi_env"] == "demo"
    assert latest["watchlist_snapshot"] == ["A", "B"]
    assert latest["stopped_at"] is None
    assert latest["stop_reason"] is None
    assert ":" in latest["host"]  # 'hostname:pid'


def test_finish_run_records_stop_reason(tmp_path: Path) -> None:
    store = EventStore(tmp_path / "events.db")
    try:
        run = store.start_run(kalshi_env="demo", watchlist=["X"])
        store.finish_run(run, stop_reason="sigint")
        latest = store.latest_run()
    finally:
        store.close()
    assert latest is not None
    assert latest["stop_reason"] == "sigint"
    assert latest["stopped_at"] is not None
    assert latest["stopped_at"] >= latest["started_at"]


def test_finish_run_is_idempotent(tmp_path: Path) -> None:
    """Calling finish_run twice must not overwrite the first reason."""
    store = EventStore(tmp_path / "events.db")
    try:
        run = store.start_run(kalshi_env="demo", watchlist=["X"])
        store.finish_run(run, stop_reason="first")
        first = store.latest_run()
        assert first is not None
        first_stopped_at = first["stopped_at"]

        store.finish_run(run, stop_reason="second")
        second = store.latest_run()
    finally:
        store.close()

    assert second is not None
    assert second["stop_reason"] == "first"
    assert second["stopped_at"] == first_stopped_at


def test_sweep_abandoned_only_marks_unfinished(tmp_path: Path) -> None:
    store = EventStore(tmp_path / "events.db")
    try:
        # Two runs: one finished, one abandoned.
        good = store.start_run(kalshi_env="demo", watchlist=["X"])
        store.finish_run(good, stop_reason="sigint")
        bad = store.start_run(kalshi_env="demo", watchlist=["X"])
        # Don't finish `bad` — simulate a crash.
        n = store.sweep_abandoned_runs()
        # Run a SELECT to confirm.
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT id, stop_reason, stopped_at FROM runs ORDER BY id"
        ).fetchall()
    finally:
        store.close()
    assert n == 1
    assert rows[0][1] == "sigint"
    assert rows[1][0] == bad.run_id
    assert rows[1][1] == "abandoned"
    assert rows[1][2] is None  # stopped_at remains NULL — we don't fake it


def test_sweep_abandoned_is_safe_when_already_finished(tmp_path: Path) -> None:
    """sweep_abandoned_runs must not touch rows that already have a stop_reason."""
    store = EventStore(tmp_path / "events.db")
    try:
        run = store.start_run(kalshi_env="demo", watchlist=["X"])
        store.finish_run(run, stop_reason="sigint")
        n = store.sweep_abandoned_runs()
    finally:
        store.close()
    assert n == 0


def test_record_event_with_ticker(tmp_path: Path) -> None:
    store = EventStore(tmp_path / "events.db")
    try:
        store.record_event(
            channel="ticker",
            ticker="KXHIGHNY-26APR25-T51",
            payload_json='{"type":"ticker","msg":{}}',
            received_at_ms=1714000000000,
        )
        cur = store._conn.execute(  # noqa: SLF001
            "SELECT channel, ticker, payload_json, received_at FROM events"
        )
        rows = cur.fetchall()
    finally:
        store.close()
    assert len(rows) == 1
    assert rows[0] == (
        "ticker", "KXHIGHNY-26APR25-T51",
        '{"type":"ticker","msg":{}}', 1714000000000,
    )


def test_record_event_allows_null_ticker(tmp_path: Path) -> None:
    """Control messages (subscribe acks, errors) have no market_ticker."""
    store = EventStore(tmp_path / "events.db")
    try:
        store.record_event(
            channel="_control",
            ticker=None,
            payload_json='{"type":"subscribed"}',
        )
        cur = store._conn.execute(  # noqa: SLF001
            "SELECT ticker FROM events"
        )
        row = cur.fetchone()
    finally:
        store.close()
    assert row[0] is None


def test_event_count_for_window(tmp_path: Path) -> None:
    store = EventStore(tmp_path / "events.db")
    try:
        for i, ts in enumerate([100, 200, 300, 400, 500]):
            store.record_event(
                channel="ticker",
                ticker="A" if i % 2 == 0 else "B",
                payload_json="{}",
                received_at_ms=ts,
            )
        all_count = store.event_count_for_window(
            ticker=None, start_ms=150, end_ms=450,
        )
        a_count = store.event_count_for_window(
            ticker="A", start_ms=150, end_ms=450,
        )
    finally:
        store.close()
    # ts in [150, 450]: 200, 300, 400 → 3 total; A at 300 → 1.
    assert all_count == 3
    assert a_count == 1


def test_channel_breakdown(tmp_path: Path) -> None:
    store = EventStore(tmp_path / "events.db")
    try:
        for ch in ["ticker", "ticker", "trade", "orderbook_delta"]:
            store.record_event(
                channel=ch, ticker="X",
                payload_json="{}", received_at_ms=1000,
            )
        result = store.channel_breakdown(start_ms=0, end_ms=2000)
    finally:
        store.close()
    breakdown = dict(result)
    assert breakdown == {"ticker": 2, "trade": 1, "orderbook_delta": 1}
