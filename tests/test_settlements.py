"""Settlement tracking tests — Phase 5b standalone module.

The 13 pinned cases (12 from the design proposal + 1 stale-watermark):

   1. parse_settlement_record: yes-resolves wire format → Settlement
   2. parse_settlement_record: no-resolves wire format → Settlement
   3. parse_settlement_record: void / scalar markets handled
   4. compute_realized_pnl_cents identity (revenue − cost − fees)
   5. settlement during downtime: catch-up via watermark on next poll
   6. idempotency on rerun: composite key prevents duplicate rows
   7. pagination: cursor follow-through across multiple pages
   8. stale-watermark settlement still ingested via composite key
   9. partial-fill-then-settles: settlement reflects actual filled qty
  10. cost-basis discrepancy: lifecycle row written, Kalshi value stored
  11. cost-basis match: NO discrepancy lifecycle row written
  12. yes-resolves end-to-end: realized_pnl identity holds
  13. no-resolves end-to-end: same identity holds for NO position
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from kalshi_bot.client import KalshiClient
from kalshi_bot.config import DEMO_REST_BASE_URL, KalshiConfig
from kalshi_bot.execution.settlements import (
    DEFAULT_SETTLEMENTS_PAGE_LIMIT,
    compute_realized_pnl_cents,
    detect_and_record_settlements,
    settlement_composite_key,
    watermark_min_ts_seconds,
)
from kalshi_bot.execution.store import ExecutionStore
from kalshi_bot.models import parse_settlement_record


# ----- harness -----


def _kalshi_settlement_payload(
    *,
    ticker: str = "KXHIGHNY-26MAY01-B57.5",
    event_ticker: str = "KXHIGHNY-26MAY01",
    market_result: str = "yes",
    yes_count_fp: str = "5.00",
    no_count_fp: str = "0.00",
    yes_cost_dollars: str = "3.0000",
    no_cost_dollars: str = "0.0000",
    revenue: int = 500,
    fee_cost: str = "0.0200",
    settled_time: str = "2026-05-01T20:00:00Z",
    value: int | None = 100,
) -> dict[str, Any]:
    return {
        "ticker": ticker,
        "event_ticker": event_ticker,
        "market_result": market_result,
        "yes_count_fp": yes_count_fp,
        "yes_total_cost_dollars": yes_cost_dollars,
        "no_count_fp": no_count_fp,
        "no_total_cost_dollars": no_cost_dollars,
        "revenue": revenue,
        "settled_time": settled_time,
        "fee_cost": fee_cost,
        "value": value,
    }


class _StubSettlementsKalshi:
    """In-memory mock of GET /portfolio/settlements with paging support.

    Two distinct constructors exist on this stub:

      ``single_poll`` (default): one polling sequence. ``pages`` is a list
      of ``(settlements, next_cursor)`` tuples; the first call has no
      cursor → page 0; subsequent calls follow the cursor as a 0-indexed
      page number. Used by single-poll tests including idempotency
      (where the SAME state is re-polled).

      ``multi_poll``: each top-level fresh request (no cursor in params)
      advances to the next poll's first page. Used by tests that need
      to model "Kalshi state changes between polls" (stale-watermark
      backfill, min_ts plumbing).

    Tracks every call so tests can assert on min_ts plumbing.
    """

    def __init__(
        self,
        pages: list[tuple[list[dict[str, Any]], str | None]] | None = None,
        *,
        polls: list[list[tuple[list[dict[str, Any]], str | None]]] | None = None,
    ) -> None:
        if (pages is None) == (polls is None):
            raise ValueError("specify exactly one of pages= or polls=")
        # Internal representation: list of polls, each poll is a list of pages.
        if pages is not None:
            self._polls = [pages]
        else:
            assert polls is not None
            self._polls = polls
        self._poll_idx = 0
        self.calls: list[dict[str, str]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if not path.endswith("/portfolio/settlements"):
            return httpx.Response(404, json={"error": path})
        params = dict(request.url.params)
        self.calls.append(params)
        cursor = params.get("cursor", "")

        if not cursor:
            # New poll boundary. Use the next poll's pages, but never
            # past the end — once we've consumed the script, every
            # subsequent fresh poll returns an empty page (Kalshi has
            # no new settlements).
            if self._poll_idx >= len(self._polls):
                return httpx.Response(
                    200, json={"settlements": [], "cursor": None},
                )
            current_pages = self._polls[self._poll_idx]
            self._poll_idx += 1
            page, next_cursor = current_pages[0] if current_pages else ([], None)
            return httpx.Response(
                200, json={"settlements": page, "cursor": next_cursor},
            )

        # Cursor follow-through within the current poll.
        idx = int(cursor)
        # The most recent poll's pages.
        current_pages = self._polls[self._poll_idx - 1]
        if idx >= len(current_pages):
            return httpx.Response(
                200, json={"settlements": [], "cursor": None},
            )
        page, next_cursor = current_pages[idx]
        return httpx.Response(
            200, json={"settlements": page, "cursor": next_cursor},
        )


def _make_client(
    pem_path: Path, mock: _StubSettlementsKalshi,
) -> KalshiClient:
    cfg = KalshiConfig(
        env="demo", base_url=DEMO_REST_BASE_URL,
        api_key_id="x", private_key_path=pem_path,
        live_trading_allowed=False,
    )
    transport = httpx.MockTransport(mock.handler)
    http = httpx.Client(base_url=cfg.base_url, transport=transport)
    return KalshiClient(cfg, http=http)


# ----- pure functions -----


def test_compute_realized_pnl_cents_identity() -> None:
    """Test 4: revenue − cost − fees, exact arithmetic."""
    assert compute_realized_pnl_cents(
        revenue_cents=500, cost_basis_cents=300, fees_cents=2,
    ) == 198
    # No fees, full loss (no win → revenue=0)
    assert compute_realized_pnl_cents(
        revenue_cents=0, cost_basis_cents=300, fees_cents=2,
    ) == -302
    # Edge: zero across the board
    assert compute_realized_pnl_cents(
        revenue_cents=0, cost_basis_cents=0, fees_cents=0,
    ) == 0


def test_watermark_min_ts_seconds_cold_start() -> None:
    """Cold start: None watermark → None min_ts so Kalshi returns full history."""
    assert watermark_min_ts_seconds(None) is None


def test_watermark_min_ts_seconds_subtracts_one_for_inclusivity() -> None:
    """A settlement at exactly the watermark second must NOT be skipped on
    the next poll. The composite UNIQUE handles the resulting duplicate."""
    # 1761955200000 ms = 2025-11-01T00:00:00Z = 1761955200 sec
    assert watermark_min_ts_seconds(1761955200000) == 1761955199


def test_watermark_min_ts_seconds_clamps_at_zero() -> None:
    """A pathological tiny watermark must not produce a negative min_ts."""
    assert watermark_min_ts_seconds(500) == 0


def test_settlement_composite_key_shape() -> None:
    """Composite key matches the schema's UNIQUE constraint."""
    s = parse_settlement_record(_kalshi_settlement_payload())
    assert settlement_composite_key(s) == (
        "KXHIGHNY-26MAY01-B57.5",
        "KXHIGHNY-26MAY01",
        s.settled_at_ms,
    )


# ----- parse_settlement_record: tests 1, 2, 3 -----


def test_parse_settlement_yes_resolves() -> None:
    """Test 1: yes-resolves wire format → Settlement model."""
    raw = _kalshi_settlement_payload(
        market_result="yes",
        yes_count_fp="5.00",
        yes_cost_dollars="3.0000",
        revenue=500,
        fee_cost="0.0200",
    )
    s = parse_settlement_record(raw)
    assert s.market_result == "yes"
    assert s.yes_count == 5
    assert s.no_count == 0
    assert s.yes_cost_basis_cents == 300
    assert s.no_cost_basis_cents == 0
    assert s.revenue_cents == 500
    assert s.fee_cost_cents == 2
    assert s.value_cents == 100
    # 2026-05-01T20:00:00Z = 1777665600 sec = 1777665600000 ms
    assert s.settled_at_ms == 1777665600000


def test_parse_settlement_no_resolves() -> None:
    """Test 2: no-resolves wire format. Held NO contracts, NO won."""
    raw = _kalshi_settlement_payload(
        market_result="no",
        yes_count_fp="0.00",
        no_count_fp="3.00",
        yes_cost_dollars="0.0000",
        no_cost_dollars="1.5000",
        revenue=300,
        fee_cost="0.0100",
    )
    s = parse_settlement_record(raw)
    assert s.market_result == "no"
    assert s.no_count == 3
    assert s.no_cost_basis_cents == 150
    assert s.revenue_cents == 300
    assert s.fee_cost_cents == 1


def test_parse_settlement_void_and_scalar_markets() -> None:
    """Test 3: void and scalar markets parse without error.

    Void: revenue refunds cost, realized_pnl ≈ −fees.
    Scalar: value may be null, payout from revenue field directly.
    """
    void_raw = _kalshi_settlement_payload(
        market_result="void",
        yes_count_fp="5.00",
        yes_cost_dollars="3.0000",
        revenue=300,  # full refund
        fee_cost="0.0200",
        value=None,
    )
    void_settlement = parse_settlement_record(void_raw)
    assert void_settlement.market_result == "void"
    assert void_settlement.value_cents is None

    scalar_raw = _kalshi_settlement_payload(
        market_result="scalar",
        yes_count_fp="2.00",
        yes_cost_dollars="1.0000",
        revenue=120,
        fee_cost="0.0100",
        value=None,
    )
    scalar_settlement = parse_settlement_record(scalar_raw)
    assert scalar_settlement.market_result == "scalar"
    assert scalar_settlement.revenue_cents == 120


# ----- yes/no end-to-end: tests 12, 13 -----


def test_detect_yes_resolves_end_to_end_realized_pnl_identity(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Test 12: yes-resolves end-to-end. realized_pnl identity holds:
    realized_pnl = revenue − cost − fees, stored verbatim."""
    _, pem = rsa_keypair
    mock = _StubSettlementsKalshi(pages=[(
        [_kalshi_settlement_payload(
            market_result="yes", yes_count_fp="5.00",
            yes_cost_dollars="3.0000", revenue=500, fee_cost="0.0200",
        )],
        None,
    )])
    client = _make_client(pem, mock)
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        result = detect_and_record_settlements(
            client=client, store=store,
        )
        assert result.new_count == 1
        assert result.duplicates_skipped == 0
        assert result.pages_fetched == 1

        rows = store._conn.execute(  # noqa: SLF001
            "SELECT cost_basis_cents, revenue_cents, fee_cost_cents, "
            "realized_pnl_cents FROM settlements"
        ).fetchall()
        assert len(rows) == 1
        cost, revenue, fees, realized = rows[0]
        assert cost == 300
        assert revenue == 500
        assert fees == 2
        # Identity: 500 - 300 - 2 = 198
        assert realized == 198
        assert realized == revenue - cost - fees

        # And the running aggregate matches.
        assert store.sum_realized_pnl_cents() == 198
    finally:
        store.close()
        client.close()


def test_detect_no_resolves_end_to_end_realized_pnl_identity(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Test 13: NO-side win. Held 3 NO contracts at 50¢, settled NO."""
    _, pem = rsa_keypair
    mock = _StubSettlementsKalshi(pages=[(
        [_kalshi_settlement_payload(
            market_result="no", yes_count_fp="0.00", no_count_fp="3.00",
            yes_cost_dollars="0.0000", no_cost_dollars="1.5000",
            revenue=300, fee_cost="0.0100",
        )],
        None,
    )])
    client = _make_client(pem, mock)
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        detect_and_record_settlements(client=client, store=store)
        realized = store.sum_realized_pnl_cents()
        # 300 - 150 - 1 = 149
        assert realized == 149
    finally:
        store.close()
        client.close()


# ----- catch-up after downtime: test 5 -----


def test_settlement_during_downtime_caught_up_on_next_poll(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Test 5: bot offline at T=settle, restart at T+1h. Startup polls
    /portfolio/settlements?min_ts=<last_known> and ingests the missed
    settlement. The next halt-check evaluation has correct realized_pnl."""
    _, pem = rsa_keypair
    mock = _StubSettlementsKalshi(pages=[(
        [
            _kalshi_settlement_payload(
                ticker="KXHIGHNY-26APR29-B57.5",
                settled_time="2026-04-29T20:00:00Z",
                revenue=500, yes_cost_dollars="3.0000",
            ),
            _kalshi_settlement_payload(
                ticker="KXHIGHNY-26APR30-B57.5",
                settled_time="2026-04-30T20:00:00Z",
                revenue=400, yes_cost_dollars="2.5000",
            ),
            _kalshi_settlement_payload(
                ticker="KXHIGHNY-26MAY01-B57.5",
                settled_time="2026-05-01T20:00:00Z",
                revenue=600, yes_cost_dollars="3.0000",
            ),
        ],
        None,
    )])
    client = _make_client(pem, mock)
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        # Startup pass after a 3-day downtime: empty local table,
        # Kalshi has 3 settlements. All should be ingested in one
        # poll because there's only one page.
        result = detect_and_record_settlements(client=client, store=store)
        assert result.new_count == 3

        count = store._conn.execute(  # noqa: SLF001
            "SELECT COUNT(*) FROM settlements"
        ).fetchone()[0]
        assert count == 3
    finally:
        store.close()
        client.close()


# ----- idempotency: test 6 -----


def test_idempotency_on_rerun_no_duplicate_rows(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Test 6: running detect twice in succession produces same table.
    Composite UNIQUE enforces at the DB layer. The second run reports
    duplicates_skipped > 0 and new_count == 0.

    Both polls return THE SAME Kalshi state (same record). The stub's
    multi-poll mode returns the same record on both polls so we can
    assert composite-key dedup in isolation."""
    _, pem = rsa_keypair
    same_record = [_kalshi_settlement_payload(revenue=500)]
    mock = _StubSettlementsKalshi(polls=[
        [(same_record, None)],
        [(same_record, None)],
    ])
    client = _make_client(pem, mock)
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        first = detect_and_record_settlements(client=client, store=store)
        # Reset mock so the second poll sees the same page again.
        mock.calls.clear()
        second = detect_and_record_settlements(client=client, store=store)

        assert first.new_count == 1
        assert second.new_count == 0
        assert second.duplicates_skipped == 1

        count = store._conn.execute(  # noqa: SLF001
            "SELECT COUNT(*) FROM settlements"
        ).fetchone()[0]
        assert count == 1
    finally:
        store.close()
        client.close()


# ----- pagination: test 7 -----


def test_pagination_cursor_follow_through(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Test 7: three pages of settlements. The orchestrator follows
    the cursor through all pages and ingests every record."""
    _, pem = rsa_keypair
    mock = _StubSettlementsKalshi(pages=[
        (
            [_kalshi_settlement_payload(
                ticker="A", settled_time="2026-04-29T20:00:00Z", revenue=500,
            )],
            "1",
        ),
        (
            [_kalshi_settlement_payload(
                ticker="B", settled_time="2026-04-30T20:00:00Z", revenue=400,
            )],
            "2",
        ),
        (
            [_kalshi_settlement_payload(
                ticker="C", settled_time="2026-05-01T20:00:00Z", revenue=600,
            )],
            None,
        ),
    ])
    client = _make_client(pem, mock)
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        result = detect_and_record_settlements(
            client=client, store=store, page_limit=1,
        )
        assert result.new_count == 3
        assert result.pages_fetched == 3

        tickers = {
            row[0] for row in store._conn.execute(  # noqa: SLF001
                "SELECT ticker FROM settlements ORDER BY ticker"
            ).fetchall()
        }
        assert tickers == {"A", "B", "C"}
    finally:
        store.close()
        client.close()


# ----- stale watermark: test 8 (the additional one) -----


def test_stale_watermark_settlement_still_ingested_via_composite_key(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Test 8: a settlement record arrives with settled_at_ms older than
    the local watermark — for example, Kalshi backfilled an older
    settlement record after our last poll. Composite-key idempotency is
    the dedup mechanism, NOT the watermark. The orchestrator must NOT
    add a local 'WHERE settled_at_ms > watermark' filter that would
    silently skip such records.

    This pins the design intent so a future "optimization" cannot
    silently break catch-up correctness.
    """
    _, pem = rsa_keypair
    older_payload = _kalshi_settlement_payload(
        ticker="OLDER",
        settled_time="2026-04-25T20:00:00Z",  # before the existing one
        revenue=500,
    )
    mock = _StubSettlementsKalshi(polls=[
        # First poll picks up the May 1 settlement.
        [([_kalshi_settlement_payload(
            ticker="MAY01", settled_time="2026-05-01T20:00:00Z", revenue=500,
        )], None)],
        # Second poll: Kalshi reveals an older backfilled record.
        [([older_payload], None)],
    ])
    client = _make_client(pem, mock)
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        # First poll: ingest May 1, watermark advances.
        detect_and_record_settlements(client=client, store=store)
        assert store.latest_settled_at_ms() == 1777665600000  # 2026-05-01T20Z

        # Second poll: even though the older record's settled_at_ms is
        # < watermark, it must still be ingested because composite key
        # is the dedup mechanism.
        result = detect_and_record_settlements(client=client, store=store)
        assert result.new_count == 1

        rows = store._conn.execute(  # noqa: SLF001
            "SELECT ticker FROM settlements ORDER BY settled_at_ms"
        ).fetchall()
        # Older record IS in the table, ordered before May01.
        assert [r[0] for r in rows] == ["OLDER", "MAY01"]
    finally:
        store.close()
        client.close()


# ----- partial-fill-then-settles: test 9 -----


def test_partial_fill_then_settles_uses_kalshi_authoritative_count(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Test 9: order placed for 5 contracts, only 3 filled (Kalshi's view),
    then settles. Settlement record's yes_count_fp reflects 3, cost_basis
    from Kalshi reflects 3 × fill_price. Our local fills table has 3
    rows summing to the same cost — no discrepancy."""
    _, pem = rsa_keypair
    # Kalshi's settlement: 3 yes contracts at 60¢ each cost basis.
    mock = _StubSettlementsKalshi(pages=[(
        [_kalshi_settlement_payload(
            ticker="PARTIAL",
            yes_count_fp="3.00",
            yes_cost_dollars="1.8000",  # 180c = 3 × 60c
            revenue=300,                # 3 × 100c (yes won)
            fee_cost="0.0150",
        )],
        None,
    )])
    client = _make_client(pem, mock)
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        # Pre-seed local fills matching Kalshi's view.
        for trade_id in ("t1", "t2", "t3"):
            store.record_fill(
                trade_id=trade_id, order_id="ord-1", client_order_id="cli-1",
                ticker="PARTIAL", side="yes", action="buy", count=1,
                yes_price_cents=60, no_price_cents=None,
                is_taker=False, fee_cost_cents=5,
                ts_ms=1700000000000, post_position=1,
                raw_payload_json="{}",
            )

        result = detect_and_record_settlements(client=client, store=store)
        # No discrepancy because Kalshi's 180c == local 3*60c.
        assert result.cost_basis_discrepancies == 0

        s = store.list_settlements_for_ticker("PARTIAL")[0]
        assert s["yes_count"] == 3
        assert s["cost_basis_cents"] == 180
        # fee_cost "0.0150" = 1.5c rounds to 2c via banker's rounding,
        # matching dollars_string_to_cents conventions across the codebase.
        assert s["fee_cost_cents"] == 2
        assert s["realized_pnl_cents"] == 300 - 180 - 2  # 118
    finally:
        store.close()
        client.close()


# ----- cost-basis discrepancy: tests 10 + 11 -----


def test_cost_basis_discrepancy_logs_lifecycle_row(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Test 10: Kalshi's reported cost basis differs from our local
    fills sum. Lifecycle row written with delta. Kalshi's number is
    used for realized_pnl computation (authoritative)."""
    _, pem = rsa_keypair
    mock = _StubSettlementsKalshi(pages=[(
        [_kalshi_settlement_payload(
            ticker="DRIFT",
            yes_count_fp="5.00",
            yes_cost_dollars="3.0000",  # Kalshi: 300c
            revenue=500,
            fee_cost="0.0200",
        )],
        None,
    )])
    client = _make_client(pem, mock)
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        # Local fills: 5 × 58c = 290c (differs from Kalshi's 300c by 10c)
        store.record_fill(
            trade_id="local-t1", order_id="ord-1", client_order_id="cli-1",
            ticker="DRIFT", side="yes", action="buy", count=5,
            yes_price_cents=58, no_price_cents=None,
            is_taker=False, fee_cost_cents=2,
            ts_ms=1700000000000, post_position=5,
            raw_payload_json="{}",
        )

        result = detect_and_record_settlements(client=client, store=store)
        assert result.cost_basis_discrepancies == 1

        # Stored cost_basis is Kalshi's number (authoritative).
        s = store.list_settlements_for_ticker("DRIFT")[0]
        assert s["cost_basis_cents"] == 300

        # And a lifecycle row records the discrepancy.
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT payload_json FROM lifecycle WHERE kind='reconciliation'"
        ).fetchall()
        discrepancies = [
            json.loads(r[0]) for r in rows
            if json.loads(r[0]).get("type") == "settlement_cost_basis_discrepancy"
        ]
        assert len(discrepancies) == 1
        d = discrepancies[0]
        assert d["ticker"] == "DRIFT"
        assert d["kalshi_cost_basis_cents"] == 300
        assert d["local_fills_cost_basis_cents"] == 290
        assert d["delta_cents"] == 10
    finally:
        store.close()
        client.close()


def test_cost_basis_match_writes_no_discrepancy_lifecycle(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Test 11: Kalshi's cost basis matches local fills exactly.
    NO discrepancy lifecycle row — over-logging is acceptable but
    matched cases are NOT logged."""
    _, pem = rsa_keypair
    mock = _StubSettlementsKalshi(pages=[(
        [_kalshi_settlement_payload(
            ticker="MATCH",
            yes_count_fp="5.00",
            yes_cost_dollars="3.0000",  # 300c
            revenue=500,
            fee_cost="0.0200",
        )],
        None,
    )])
    client = _make_client(pem, mock)
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        # Local: 5 × 60c = 300c (matches)
        store.record_fill(
            trade_id="match-t1", order_id="ord-1", client_order_id="cli-1",
            ticker="MATCH", side="yes", action="buy", count=5,
            yes_price_cents=60, no_price_cents=None,
            is_taker=False, fee_cost_cents=2,
            ts_ms=1700000000000, post_position=5,
            raw_payload_json="{}",
        )
        result = detect_and_record_settlements(client=client, store=store)
        assert result.cost_basis_discrepancies == 0

        rows = store._conn.execute(  # noqa: SLF001
            "SELECT payload_json FROM lifecycle WHERE kind='reconciliation'"
        ).fetchall()
        discrepancies = [
            json.loads(r[0]) for r in rows
            if json.loads(r[0]).get("type") == "settlement_cost_basis_discrepancy"
        ]
        assert discrepancies == []
    finally:
        store.close()
        client.close()


# ----- min_ts plumbing: confirms watermark hits the wire -----


def test_min_ts_query_param_uses_local_watermark(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Plumbing: after one settlement is recorded, the next poll sends
    min_ts = floor((latest_settled_at_ms / 1000)) − 1 to Kalshi."""
    _, pem = rsa_keypair
    mock = _StubSettlementsKalshi(polls=[
        # Poll 1: one record at 2026-05-01T20Z.
        [([_kalshi_settlement_payload(
            settled_time="2026-05-01T20:00:00Z", revenue=500,
        )], None)],
        # Poll 2: empty (Kalshi has nothing new).
        [([], None)],
    ])
    client = _make_client(pem, mock)
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        detect_and_record_settlements(client=client, store=store)
        first_call = mock.calls[-1]
        assert "min_ts" not in first_call  # cold start

        mock.calls.clear()
        detect_and_record_settlements(client=client, store=store)
        second_call = mock.calls[-1]
        # 2026-05-01T20:00:00Z = 1777665600 sec → minus 1 = 1777665599
        assert second_call.get("min_ts") == "1777665599"
    finally:
        store.close()
        client.close()
