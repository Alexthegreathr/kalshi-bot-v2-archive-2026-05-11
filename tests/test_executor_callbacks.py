"""UserStreamCollector callback wiring → ExecutionStore writes.

Pinned behaviours (per Q-S2-7):
  - on_fill records a fills row with client_order_id alongside Kalshi's
    order_id (for joining fills to intent-level identity)
  - duplicate fills (same trade_id) are idempotent — no second row
  - on_order_update advances the matching orders row's status (joined
    by Kalshi's order_id)
  - terminal-status orders are not back-tracked by stale order updates
  - on_control persists the payload as a lifecycle row of kind='control'
  - executor is the single writer — UserStreamCollector hands events
    via callbacks; never opens its own DB connection.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from cryptography.hazmat.primitives.asymmetric import rsa

from kalshi_bot.client import KalshiClient
from kalshi_bot.config import DEMO_REST_BASE_URL, KalshiConfig
from kalshi_bot.execution.executor import (
    AlwaysOkHaltChecker,
    Executor,
    write_deployment_token,
)
from kalshi_bot.execution.store import (
    ORDER_STATUS_CANCELED,
    ORDER_STATUS_EXECUTED,
    ORDER_STATUS_RESTING,
    ExecutionStore,
)
from kalshi_bot.models import Fill, Order


def _make_started_executor(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> tuple[Executor, ExecutionStore]:
    _, pem = rsa_keypair
    cfg = KalshiConfig(
        env="demo", base_url=DEMO_REST_BASE_URL,
        api_key_id="x", private_key_path=pem, live_trading_allowed=False,
    )
    commitment = tmp_path / "DEPLOYMENT_COMMITMENT.md"
    commitment.write_text("c\n", encoding="utf-8")
    token_path = tmp_path / "token"
    write_deployment_token(path=token_path, commitment_path=commitment)

    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("/portfolio/balance"):
            return httpx.Response(200, json={"balance": 15000})
        if path.endswith("/portfolio/positions"):
            return httpx.Response(200, json={"market_positions": []})
        if path.endswith("/portfolio/orders"):
            return httpx.Response(200, json={"orders": [], "cursor": None})
        if path.endswith("/portfolio/settlements"):
            return httpx.Response(200, json={"settlements": [], "cursor": None})
        return httpx.Response(404, json={"error": path})

    transport = httpx.MockTransport(handler)
    http = httpx.Client(base_url=cfg.base_url, transport=transport)
    client = KalshiClient(cfg, http=http)
    store = ExecutionStore(tmp_path / "execution.db")
    ex = Executor(
        config=cfg, store=store, client=client,
        halt_checkers=[AlwaysOkHaltChecker()],
        commitment_doc_path=commitment, token_path=token_path,
        env_overrides={"KALSHI_ENV": "demo", "LIVE_TRADING_ALLOWED": "true"},
        consume_token=False,
    )
    ex.start()
    return ex, store


def _seed_resting_order(store: ExecutionStore, *, client_order_id: str = "cli-1",
                        order_id: str = "ORD-1", ticker: str = "T") -> int:
    rid = store.prepersist_order(
        client_order_id=client_order_id, intent_id=None, ticker=ticker,
        side="yes", count=5, limit_price_cents=54,
        expiration_ts=1, request_body_json="{}",
    )
    store.mark_order_placed(
        order_row_id=rid, order_id=order_id,
        status=ORDER_STATUS_RESTING, response_body_json="{}",
    )
    return rid


# ----- on_fill -----


def test_on_fill_records_fill_row(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    ex, store = _make_started_executor(tmp_path, rsa_keypair)
    try:
        _seed_resting_order(store)
        fill = Fill(
            trade_id="TR-1",
            order_id="ORD-1",
            client_order_id="cli-1",
            ticker="T",
            side="yes",
            action="buy",
            count=5,
            yes_price_cents=54,
            is_taker=False,
            fee_cost_cents=2,
            ts_ms=1700000000000,
            post_position=5,
        )
        ex.on_fill(fill)
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT trade_id, order_id, client_order_id, ticker, count, "
            "yes_price_cents, is_taker, fee_cost_cents "
            "FROM fills"
        ).fetchall()
        assert rows == [("TR-1", "ORD-1", "cli-1", "T", 5, 54, 0, 2)]
    finally:
        store.close()


def test_on_fill_duplicate_trade_id_is_idempotent(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Kalshi may replay a fill on reconnect. Same trade_id arriving
    twice MUST NOT produce a second fills row."""
    ex, store = _make_started_executor(tmp_path, rsa_keypair)
    try:
        _seed_resting_order(store)
        fill = Fill(
            trade_id="TR-DUP", order_id="ORD-1", client_order_id="cli-1",
            ticker="T", side="yes", action="buy", count=5,
            yes_price_cents=54, is_taker=True, fee_cost_cents=2,
            ts_ms=1700000000000, post_position=5,
        )
        ex.on_fill(fill)
        ex.on_fill(fill)
        count = store._conn.execute(  # noqa: SLF001
            "SELECT COUNT(*) FROM fills"
        ).fetchone()[0]
        assert count == 1
    finally:
        store.close()


def test_on_fill_records_client_order_id_for_join(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Per Q-S2-3: fills carry client_order_id alongside Kalshi's
    order_id, so post-trial analysis can join fills to intent identity
    (orders.intent_id → intents.id) without going through Kalshi's
    transient order_id assignment."""
    ex, store = _make_started_executor(tmp_path, rsa_keypair)
    try:
        intent_id = store.record_intent(
            tick_at_ms=0, ticker="T", side="yes", direction="buy",
            size_contracts=5, limit_price_cents=54,
            model_probability=0.6, reason="r", status="accepted",
        )
        rid = store.prepersist_order(
            client_order_id="cli-join", intent_id=intent_id, ticker="T",
            side="yes", count=5, limit_price_cents=54,
            expiration_ts=1, request_body_json="{}",
        )
        store.mark_order_placed(
            order_row_id=rid, order_id="ORD-J",
            status=ORDER_STATUS_RESTING, response_body_json="{}",
        )
        ex.on_fill(Fill(
            trade_id="TR-J", order_id="ORD-J", client_order_id="cli-join",
            ticker="T", side="yes", action="buy", count=5,
            yes_price_cents=54, is_taker=False, fee_cost_cents=2,
            ts_ms=1700000000000, post_position=5,
        ))
        # Verify the join works: fills → orders → intents.
        row = store._conn.execute(  # noqa: SLF001
            "SELECT i.size_contracts FROM fills f "
            "JOIN orders o ON o.client_order_id = f.client_order_id "
            "JOIN intents i ON i.id = o.intent_id "
            "WHERE f.trade_id = ?",
            ("TR-J",),
        ).fetchone()
        assert row == (5,)
    finally:
        store.close()


# ----- on_order_update -----


def test_on_order_update_advances_status(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    ex, store = _make_started_executor(tmp_path, rsa_keypair)
    try:
        _seed_resting_order(store, order_id="ORD-1")
        ex.on_order_update(Order(
            order_id="ORD-1", ticker="T", side="yes", action="buy",
            status="canceled",
        ))
        order = store.get_order_by_client_id("cli-1")
        assert order is not None
        assert order.status == ORDER_STATUS_CANCELED
    finally:
        store.close()


def test_on_order_update_does_not_back_track_terminal(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    ex, store = _make_started_executor(tmp_path, rsa_keypair)
    try:
        rid = store.prepersist_order(
            client_order_id="cli-1", intent_id=None, ticker="T",
            side="yes", count=5, limit_price_cents=54,
            expiration_ts=1, request_body_json="{}",
        )
        store.mark_order_placed(
            order_row_id=rid, order_id="ORD-1",
            status=ORDER_STATUS_EXECUTED, response_body_json="{}",
        )
        # Stale 'resting' WS message arrives.
        ex.on_order_update(Order(
            order_id="ORD-1", ticker="T", side="yes", action="buy",
            status="resting",
        ))
        order = store.get_order_by_client_id("cli-1")
        assert order is not None
        assert order.status == ORDER_STATUS_EXECUTED  # unchanged
    finally:
        store.close()


def test_on_order_update_for_unknown_order_writes_lifecycle_row(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """A user_orders message for an order_id we don't know about
    (e.g., manual web-UI activity, account-shared session, or another
    process under the same key) is audit-critical: silently dropping
    it would mask unauthorised activity. Record the full payload as a
    lifecycle/control event so the operator can investigate later.

    Distinct from the terminal-back-track case (which exists in our
    orders table but won't be moved): that one is silently no-op'd
    because we already have the audit record.
    """
    ex, store = _make_started_executor(tmp_path, rsa_keypair)
    try:
        ex.on_order_update(Order(
            order_id="ORD-NEVER-SEEN", ticker="T", side="yes",
            action="buy", status="resting",
        ))
        # No orders row created.
        order_count = store._conn.execute(  # noqa: SLF001
            "SELECT COUNT(*) FROM orders"
        ).fetchone()[0]
        assert order_count == 0
        # But a control lifecycle row exists with the full payload.
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT payload_json FROM lifecycle WHERE kind='control'"
        ).fetchall()
        assert len(rows) == 1
        payload = json.loads(rows[0][0])
        assert payload["type"] == "unknown_order_update"
        assert payload["order_id"] == "ORD-NEVER-SEEN"
        assert payload["ticker"] == "T"
        assert payload["status"] == "resting"
        assert "raw_order" in payload
    finally:
        store.close()


# ----- on_control -----


def test_on_control_records_lifecycle_row(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    ex, store = _make_started_executor(tmp_path, rsa_keypair)
    try:
        ex.on_control({"type": "subscribed", "channel": "fill"})
        ex.on_control({"type": "_disconnect", "error": "ConnectionClosedError"})
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT kind, payload_json FROM lifecycle WHERE kind='control'"
            " ORDER BY id"
        ).fetchall()
        assert len(rows) == 2
        first = json.loads(rows[0][1])
        assert first["type"] == "subscribed"
    finally:
        store.close()


# ----- shutdown lifecycle row -----


def test_shutdown_records_lifecycle_row(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    ex, store = _make_started_executor(tmp_path, rsa_keypair)
    try:
        ex.shutdown(reason="SIGTERM")
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT payload_json FROM lifecycle WHERE kind='shutdown'"
        ).fetchall()
        assert len(rows) == 1
        payload = json.loads(rows[0][0])
        assert payload["reason"] == "SIGTERM"
        assert "stopped_at_ms" in payload
    finally:
        store.close()
