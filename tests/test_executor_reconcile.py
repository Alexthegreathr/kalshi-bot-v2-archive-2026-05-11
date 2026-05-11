"""Unified startup reconciliation tests (per Q-S2-4 + cold-start asserts).

The five reconciliation rows from the Q-S2-6 design table:

  | Local DB    | Kalshi positions | Verdict                          |
  |-------------|------------------|----------------------------------|
  | empty       | empty            | cold start — init deployment     |
  | empty       | non-empty        | halt loudly                      |
  | non-empty   | empty            | halt loudly                      |
  | match       | match            | resume                           |
  | mismatch    | mismatch         | PositionMismatchError with diff  |

Plus the cold-start asserts the operator pinned:
  - deployment_state row gets created with deployment_started_at_ms and
    deployment_starting_balance_cents populated
  - commitment_doc_sha256 captured at first run
  - The same call on a subsequent restart finds the existing row and
    proceeds (not "creates a second row")

And pending-order recovery (also part of the unified pass):
  - Kalshi has order with our client_order_id → row promotes
  - Kalshi doesn't have it → row marked pending_lost
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from kalshi_bot.client import KalshiClient
from kalshi_bot.config import DEMO_REST_BASE_URL, KalshiConfig
from kalshi_bot.execution.executor import (
    AlwaysOkHaltChecker,
    Executor,
    PositionMismatchError,
    write_deployment_token,
)
from kalshi_bot.execution.store import (
    ORDER_STATUS_PENDING_LOST,
    ORDER_STATUS_RESTING,
    ExecutionStore,
)


# ----- local-state seeding helper -----


def _seed_local_position(
    store: ExecutionStore,
    *,
    ticker: str,
    count: int,
    side: str = "yes",
    price_cents: int = 50,
    client_order_id: str | None = None,
) -> None:
    """Seed the executor's local view of "I hold N contracts of ticker T".

    Post-5c, position state is fills-derived. The reconciliation
    comparison reads ``compute_position_states(store)`` which sums
    fills minus settlements per (ticker, side). So a test that wants
    to express "local DB shows T-A = 5 yes contracts held" records a
    matching fill row (not just an order row).

    The order row is also seeded so the orders table has a parent
    record matching the fill — keeps the data model consistent and
    makes the join-back-to-intent path valid.
    """
    cli = client_order_id or f"cli-{ticker}-{side}"
    order_row_id = store.prepersist_order(
        client_order_id=cli, intent_id=None, ticker=ticker,
        side=side, count=count, limit_price_cents=price_cents,
        expiration_ts=1, request_body_json="{}",
    )
    store.mark_order_placed(
        order_row_id=order_row_id,
        order_id=f"ORD-{ticker}-{side}",
        status=ORDER_STATUS_RESTING,
        response_body_json="{}",
    )
    store.record_fill(
        trade_id=f"trade-{ticker}-{side}",
        order_id=f"ORD-{ticker}-{side}",
        client_order_id=cli,
        ticker=ticker,
        side=side,
        action="buy",
        count=count,
        yes_price_cents=price_cents if side == "yes" else None,
        no_price_cents=price_cents if side == "no" else None,
        is_taker=False,
        fee_cost_cents=0,
        ts_ms=1700000000000,
        post_position=count,
        raw_payload_json="{}",
    )


# ----- mock-Kalshi harness -----


class _MockKalshi:
    """Tiny in-memory simulator of Kalshi's portfolio endpoints.

    The executor's reconciliation only needs three calls:
      - GET /portfolio/balance
      - GET /portfolio/positions
      - GET /portfolio/orders

    `httpx.MockTransport` dispatches by URL; this helper aggregates the
    state per-test so individual cases stay readable.
    """

    def __init__(
        self,
        *,
        balance_cents: int = 15000,
        positions: list[dict[str, Any]] | None = None,
        orders: list[dict[str, Any]] | None = None,
    ) -> None:
        self._balance_cents = balance_cents
        self._positions = positions or []
        self._orders = orders or []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/portfolio/balance"):
            return httpx.Response(
                200, json={"balance": self._balance_cents}
            )
        if path.endswith("/portfolio/positions"):
            return httpx.Response(
                200, json={"market_positions": self._positions}
            )
        if path.endswith("/portfolio/orders"):
            # Filter by ?status=... so the executor's per-status pagination
            # produces sensible test fixtures. Orders without a status set
            # default to 'resting' for the legacy tests.
            requested_status = request.url.params.get("status")
            if requested_status is None:
                matching = self._orders
            else:
                matching = [
                    o for o in self._orders
                    if o.get("status", "resting") == requested_status
                ]
            return httpx.Response(
                200, json={"orders": matching, "cursor": None}
            )
        return httpx.Response(404, json={"error": f"unmocked path {path}"})


def _make_executor(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
    *,
    mock: _MockKalshi,
) -> tuple[Executor, ExecutionStore]:
    _, pem = rsa_keypair
    cfg = KalshiConfig(
        env="demo",
        base_url=DEMO_REST_BASE_URL,
        api_key_id="x",
        private_key_path=pem,
        live_trading_allowed=False,
    )
    commitment = tmp_path / "DEPLOYMENT_COMMITMENT.md"
    commitment.write_text("commitment v1\n", encoding="utf-8")
    token_path = tmp_path / "token"
    write_deployment_token(path=token_path, commitment_path=commitment)
    transport = httpx.MockTransport(mock.handler)
    http = httpx.Client(base_url=cfg.base_url, transport=transport)
    client = KalshiClient(cfg, http=http)
    store = ExecutionStore(tmp_path / "execution.db")
    executor = Executor(
        config=cfg,
        store=store,
        client=client,
        halt_checkers=[AlwaysOkHaltChecker()],
        commitment_doc_path=commitment,
        token_path=token_path,
        env_overrides={"KALSHI_ENV": "demo", "LIVE_TRADING_ALLOWED": "true"},
        consume_token=False,
    )
    return executor, store


# ----- Row 1: cold start (both empty) -----


def test_cold_start_both_empty_initialises_deployment_state(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Both local DB and Kalshi positions empty: legitimate first run.
    Init deployment_state with starting balance + commitment hash."""
    mock = _MockKalshi(balance_cents=15000, positions=[], orders=[])
    executor, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        before_ms = int(time.time() * 1000)
        state = executor.start()
        after_ms = int(time.time() * 1000)

        # Pinned cold-start asserts (operator's three):
        assert state.deployment_starting_balance_cents == 15000
        assert before_ms <= state.deployment_started_at_ms <= after_ms
        # commitment_doc_sha256 captured (full hex, not empty)
        assert len(state.commitment_doc_sha256) == 64
        assert all(c in "0123456789abcdef" for c in state.commitment_doc_sha256)

        # Single-row guarantee: exactly one deployment_state row.
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT id FROM deployment_state"
        ).fetchall()
        assert rows == [(1,)]
    finally:
        store.close()


def test_cold_start_then_restart_finds_existing_row(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Subsequent restart with the same DB and matching commitment hash:
    proceed, do NOT create a second row."""
    mock = _MockKalshi(balance_cents=15000, positions=[], orders=[])
    executor1, store1 = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        first = executor1.start()
    finally:
        store1.close()

    # Second instantiation — fresh token (preflight is per-run) but same DB.
    executor2, store2 = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        # Simulate Kalshi balance changing between runs — this should NOT
        # overwrite the deployment_starting_balance_cents.
        mock._balance_cents = 99999  # noqa: SLF001
        second = executor2.start()
        assert second == first  # same row, same values
        rows = store2._conn.execute(  # noqa: SLF001
            "SELECT COUNT(*) FROM deployment_state"
        ).fetchall()
        assert rows[0][0] == 1
    finally:
        store2.close()


# ----- Row 2: local empty, Kalshi non-empty (halt loudly) -----


def test_local_empty_kalshi_nonempty_raises_position_mismatch(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Local DB has nothing but Kalshi shows positions. This means
    either we lost local state or we're pointed at the wrong account.
    Refuse to proceed."""
    mock = _MockKalshi(
        positions=[{"ticker": "T-A", "position": 5}],
    )
    executor, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        with pytest.raises(PositionMismatchError) as exc_info:
            executor.start()
        msg = str(exc_info.value)
        assert "Local DB shows: (none)" in msg
        assert "Kalshi shows:   T-A=5" in msg
        assert "T-A: local=0, kalshi=5" in msg
        assert "scripts/reconcile_positions.py" in msg
    finally:
        store.close()


# ----- Row 3: local non-empty, Kalshi empty (halt loudly) -----


def test_local_nonempty_kalshi_empty_raises_position_mismatch(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Existing local positions but Kalshi shows none. Either Kalshi
    wiped or we're pointed at the wrong account."""
    mock = _MockKalshi(positions=[], orders=[])
    executor, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        # Local has fills for T-A, but Kalshi reports zero positions.
        _seed_local_position(store, ticker="T-A", count=5, price_cents=54)
        with pytest.raises(PositionMismatchError) as exc_info:
            executor.start()
        msg = str(exc_info.value)
        assert "Local DB shows: T-A=5" in msg
        assert "Kalshi shows:   (none)" in msg
        assert "T-A: local=5, kalshi=0" in msg
    finally:
        store.close()


# ----- Row 4: exact match (resume) -----


def test_exact_match_resumes(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Local DB and Kalshi agree exactly: proceed."""
    mock = _MockKalshi(
        positions=[{"ticker": "T-A", "position": 5}],
        orders=[],
    )
    executor, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        # Local fill records 5 yes contracts on T-A (matching Kalshi).
        _seed_local_position(store, ticker="T-A", count=5, price_cents=54)
        state = executor.start()  # should not raise
        assert state.deployment_starting_balance_cents == 15000
    finally:
        store.close()


# ----- Row 5: mismatch (different sizes) -----


def test_size_mismatch_raises_with_full_diff(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Per Q-S2-6: the error message must give the operator everything
    needed to triage at 11pm without extra scripts."""
    mock = _MockKalshi(
        positions=[
            {"ticker": "T-A", "position": 5},
            {"ticker": "T-B", "position": 3},  # Kalshi has T-B at 3
        ],
        orders=[],
    )
    executor, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        # Local has T-A correctly, but T-B at 7 (Kalshi has T-B at 3).
        _seed_local_position(
            store, ticker="T-A", count=5, client_order_id="cli-A",
        )
        _seed_local_position(
            store, ticker="T-B", count=7, client_order_id="cli-B",
        )
        with pytest.raises(PositionMismatchError) as exc_info:
            executor.start()
        msg = str(exc_info.value)
        assert "T-A=5" in msg  # appears in both, no diff
        assert "T-B: local=7, kalshi=3" in msg  # diff line
        # T-A must NOT show up as a mismatch
        assert "T-A: local=" not in msg
        assert "scripts/reconcile_positions.py --interactive" in msg
    finally:
        store.close()


# ----- Pending-order recovery (the other half of the unified pass) -----


def test_pending_order_promoted_when_kalshi_has_it(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Bot crashed between pre-persist and place_order receipt. On
    restart, Kalshi DOES have the order — promote our local row.

    Note: a resting order has not yet filled, so Kalshi positions are
    empty in this fixture — pending-order recovery and position
    reconciliation are independent concerns."""
    mock = _MockKalshi(
        positions=[],
        orders=[
            {
                "order_id": "ORD-RECOVERED",
                "client_order_id": "cli-pending-1",
                "ticker": "T-A",
                "side": "yes",
                "action": "buy",
                "type": "limit",
                "status": "resting",
                "yes_price_dollars": "0.5400",
                "fill_count_fp": "0.00",
                "remaining_count_fp": "5.00",
                "initial_count_fp": "5.00",
            },
        ],
    )
    executor, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        store.prepersist_order(
            client_order_id="cli-pending-1", intent_id=None, ticker="T-A",
            side="yes", count=5, limit_price_cents=54,
            expiration_ts=1, request_body_json="{}",
        )
        executor.start()
        order = store.get_order_by_client_id("cli-pending-1")
        assert order is not None
        assert order.status == ORDER_STATUS_RESTING
        assert order.order_id == "ORD-RECOVERED"
    finally:
        store.close()


def test_pending_order_promoted_to_executed_when_kalshi_already_executed(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Bot crashed between pre-persist and place ack; by the time we
    restart, Kalshi already executed the order. Reconciliation must
    promote our row to 'executed' (not 'pending_lost') so the audit
    trail reflects the real outcome.

    Pinned by Architectural Change 2 in the step-3 plan: extending the
    pending-order recon to also query the executed and canceled
    statuses on Kalshi's side gives the right precision here."""
    mock = _MockKalshi(
        positions=[],
        orders=[
            {
                "order_id": "ORD-FAST-FILL",
                "client_order_id": "cli-fast",
                "ticker": "T-A",
                "side": "yes",
                "action": "buy",
                "type": "limit",
                "status": "executed",  # already terminal on Kalshi side
                "yes_price_dollars": "0.5400",
                "fill_count_fp": "5.00",
                "remaining_count_fp": "0.00",
                "initial_count_fp": "5.00",
            },
        ],
    )
    executor, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        store.prepersist_order(
            client_order_id="cli-fast", intent_id=None, ticker="T-A",
            side="yes", count=5, limit_price_cents=54,
            expiration_ts=1, request_body_json="{}",
        )
        executor.start()
        order = store.get_order_by_client_id("cli-fast")
        assert order is not None
        # Promoted past 'pending' to the real final state.
        from kalshi_bot.execution.store import ORDER_STATUS_EXECUTED
        assert order.status == ORDER_STATUS_EXECUTED
        assert order.order_id == "ORD-FAST-FILL"
    finally:
        store.close()


def test_pending_order_marked_lost_when_kalshi_has_no_record(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Bot crashed before Kalshi received the request. Kalshi has no
    matching client_order_id — mark our row as 'pending_lost' (audit
    trail intentional, do not retry)."""
    mock = _MockKalshi(positions=[], orders=[])
    executor, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        store.prepersist_order(
            client_order_id="cli-orphan", intent_id=None, ticker="T-A",
            side="yes", count=5, limit_price_cents=54,
            expiration_ts=1, request_body_json="{}",
        )
        # Both sides empty after we mark the orphan as lost — qualifies
        # for cold start, so executor.start() should succeed.
        executor.start()
        order = store.get_order_by_client_id("cli-orphan")
        assert order is not None
        assert order.status == ORDER_STATUS_PENDING_LOST
        assert order.rejection_reason == "restart_reconciliation_no_kalshi_record"
    finally:
        store.close()


# ----- start() is idempotent -----


def test_start_is_idempotent(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    mock = _MockKalshi(positions=[], orders=[])
    executor, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        first = executor.start()
        second = executor.start()
        assert first == second
    finally:
        store.close()


# ----- reconciliation lifecycle row -----


def test_reconciliation_records_lifecycle_snapshot(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Every successful start() lands a 'reconciliation' lifecycle row
    so post-trial review can replay the verdict at start time."""
    mock = _MockKalshi(positions=[], orders=[])
    executor, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        executor.start()
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT payload_json FROM lifecycle WHERE kind='reconciliation'"
        ).fetchall()
        assert len(rows) == 1
        payload = json.loads(rows[0][0])
        assert payload["verdict"] == "match"
        assert payload["local_positions"] == {}
        assert payload["kalshi_positions"] == {}
    finally:
        store.close()
