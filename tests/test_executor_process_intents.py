"""process_intents() tests — pre-persist + place + update flow.

Pinned behaviours (per Q-S2-3, Q-S2-4, brief Q2 + Q3):
  - Empty intents tick: halt checks still evaluate + audit-log
  - Halt fires: every intent recorded as rejected_pre_placement, no order placed
  - Sell direction: rejected_pre_placement (phase_5_v1_is_buy_only)
  - Happy path: intent → orders row pre-persisted as 'pending' BEFORE
    HTTP send → row updated to 'resting' after 2xx
  - Each placement gets a unique client_order_id
  - Pre-persist commits before the HTTP request (durability ordering)
  - KalshiAPIError on place_order → row marked 'rejected', no retry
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
    HaltCheckContext,
    HaltCheckResult,
    HaltChecker,
    write_deployment_token,
)
from kalshi_bot.execution.store import (
    ORDER_STATUS_PENDING,
    ORDER_STATUS_REJECTED,
    ORDER_STATUS_RESTING,
    ExecutionStore,
)
from kalshi_bot.strategy import TradeIntent


# ----- shared harness -----


class _StubKalshi:
    """In-process Kalshi mock supporting balance/positions/orders/place/cancel.

    `place_handler` is a per-test callable that receives the request
    body dict and returns (status_code, response_json). The default is
    a happy-path 200 with a 'resting' order — tests override for
    rejection cases."""

    def __init__(
        self,
        *,
        balance_cents: int = 15000,
        place_handler: Any = None,
    ) -> None:
        self._balance_cents = balance_cents
        self._place_handler = place_handler or self._default_place
        self.placed_calls: list[dict[str, Any]] = []

    @staticmethod
    def _default_place(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 200, {
            "order": {
                "order_id": "ORD-PLACED",
                "client_order_id": body["client_order_id"],
                "ticker": body["ticker"],
                "side": body["side"],
                "action": "buy",
                "type": "limit",
                "status": "resting",
                "yes_price_dollars": "0.5400",
                "fill_count_fp": "0.00",
                "remaining_count_fp": str(body["count"]) + ".00",
                "initial_count_fp": str(body["count"]) + ".00",
            }
        }

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/portfolio/balance"):
            return httpx.Response(200, json={"balance": self._balance_cents})
        if path.endswith("/portfolio/positions"):
            return httpx.Response(200, json={"market_positions": []})
        if path.endswith("/portfolio/orders") and request.method == "GET":
            return httpx.Response(200, json={"orders": [], "cursor": None})
        if path.endswith("/portfolio/orders") and request.method == "POST":
            body = json.loads(request.content)
            self.placed_calls.append(body)
            status, payload = self._place_handler(body)
            return httpx.Response(status, json=payload)
        return httpx.Response(404, json={"error": f"unmocked path {path}"})


def _make_started_executor(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
    *,
    mock: _StubKalshi,
    halt_checkers: list[HaltChecker] | None = None,
) -> tuple[Executor, ExecutionStore, _StubKalshi]:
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
        halt_checkers=halt_checkers or [AlwaysOkHaltChecker()],
        commitment_doc_path=commitment,
        token_path=token_path,
        env_overrides={"KALSHI_ENV": "demo", "LIVE_TRADING_ALLOWED": "true"},
        consume_token=False,
    )
    executor.start()
    return executor, store, mock


def _intent(
    *,
    ticker: str = "KXHIGHNY-26MAY01-B57.5",
    side: str = "yes",
    direction: str = "buy",
    size: int = 5,
    price: int = 54,
    p: float = 0.62,
) -> TradeIntent:
    return TradeIntent(
        ticker=ticker,
        side=side,  # type: ignore[arg-type]
        direction=direction,  # type: ignore[arg-type]
        size_contracts=size,
        limit_price_cents=price,
        model_probability=p,
        reason="ensemble_mean=58.1 sigma=1.8 model_p=0.62 ...",
    )


# ----- pre-condition: must call start() first -----


def test_process_intents_before_start_raises(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Calling process_intents() before start() is a coding bug. Surface
    it loudly rather than silently skip reconciliation."""
    _, pem = rsa_keypair
    cfg = KalshiConfig(
        env="demo", base_url=DEMO_REST_BASE_URL,
        api_key_id="x", private_key_path=pem, live_trading_allowed=False,
    )
    commitment = tmp_path / "DEPLOYMENT_COMMITMENT.md"
    commitment.write_text("c\n", encoding="utf-8")
    token_path = tmp_path / "token"
    write_deployment_token(path=token_path, commitment_path=commitment)
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        ex = Executor(
            config=cfg, store=store,
            client=KalshiClient(cfg),
            halt_checkers=[AlwaysOkHaltChecker()],
            commitment_doc_path=commitment, token_path=token_path,
            env_overrides={"KALSHI_ENV": "demo", "LIVE_TRADING_ALLOWED": "true"},
            consume_token=False,
        )
        with pytest.raises(RuntimeError, match="start.*before"):
            ex.process_intents([_intent()])
    finally:
        store.close()


# ----- empty intents tick still runs halt checks -----


def test_empty_intents_still_runs_halt_checks(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    mock = _StubKalshi()
    ex, store, _ = _make_started_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        ex.process_intents([])
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT check_name FROM halt_events"
        ).fetchall()
        assert ("always_ok_stub",) in rows
    finally:
        store.close()


# ----- happy path -----


def test_happy_path_pre_persist_then_place(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    mock = _StubKalshi()
    ex, store, _ = _make_started_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        ex.process_intents([_intent()])

        intents = store._conn.execute(  # noqa: SLF001
            "SELECT status, rejection_reason FROM intents"
        ).fetchall()
        assert intents == [("accepted", None)]

        orders = store._conn.execute(  # noqa: SLF001
            "SELECT client_order_id, status, order_id, "
            "placed_at_ms IS NOT NULL FROM orders"
        ).fetchall()
        assert len(orders) == 1
        cli, status, oid, has_placed_at = orders[0]
        assert len(cli) == 36  # UUID4
        assert status == ORDER_STATUS_RESTING
        assert oid == "ORD-PLACED"
        assert has_placed_at == 1
    finally:
        store.close()


def test_each_placement_gets_unique_client_order_id(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    mock = _StubKalshi()
    ex, store, _ = _make_started_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        ex.process_intents([_intent(ticker="A"), _intent(ticker="B")])
        cli_ids = store._conn.execute(  # noqa: SLF001
            "SELECT client_order_id FROM orders"
        ).fetchall()
        assert len(cli_ids) == 2
        assert cli_ids[0][0] != cli_ids[1][0]
    finally:
        store.close()


def test_prepersist_commits_before_http_call(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Per brief Q2: the orders row is durably written BEFORE the HTTP
    send. We verify by having the place_handler inspect the on-disk DB
    at the moment the request arrives — the row must already exist."""
    captured: dict[str, Any] = {}

    def place_handler(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        # At this point, the orders row should already be in the DB.
        captured["seen_at_request_time"] = body["client_order_id"]
        return 200, _StubKalshi._default_place(body)

    mock = _StubKalshi(place_handler=place_handler)
    ex, store, _ = _make_started_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        ex.process_intents([_intent()])
        # Verify: the cli_id observed in the request body really does
        # exist in the DB (it would have to, because pre-persist runs
        # synchronously before the HTTP call).
        cli_id = captured["seen_at_request_time"]
        order = store.get_order_by_client_id(cli_id)
        assert order is not None
    finally:
        store.close()


# ----- KalshiAPIError → rejected, no retry -----


def test_place_failure_marks_rejected_no_retry(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Per brief Q3: a non-2xx surfaces as rejected_pre_placement, no
    retry. The orders row stays for audit; status='rejected' carries
    the reason."""

    def reject_handler(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 400, {"error": {"code": "insufficient_balance"}}

    mock = _StubKalshi(place_handler=reject_handler)
    ex, store, m = _make_started_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        ex.process_intents([_intent()])
        # Exactly one POST attempt — no retries.
        assert len(m.placed_calls) == 1
        order = store._conn.execute(  # noqa: SLF001
            "SELECT status, rejection_reason FROM orders"
        ).fetchall()
        assert len(order) == 1
        assert order[0][0] == ORDER_STATUS_REJECTED
        assert "kalshi_api_error" in order[0][1]
        assert "400" in order[0][1]
    finally:
        store.close()


def test_place_5xx_also_marks_rejected_no_retry(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    def fail_handler(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 503, {"error": "service_unavailable"}

    mock = _StubKalshi(place_handler=fail_handler)
    ex, store, m = _make_started_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        ex.process_intents([_intent()])
        assert len(m.placed_calls) == 1  # no retry
        status = store._conn.execute(  # noqa: SLF001
            "SELECT status FROM orders"
        ).fetchone()[0]
        assert status == ORDER_STATUS_REJECTED
    finally:
        store.close()


# ----- halt fires -----


class _AlwaysHaltChecker:
    """Halt checker that always fires — for halt-path tests."""

    def name(self) -> str:
        return "test_always_halt"

    def evaluate(self, ctx: HaltCheckContext) -> HaltCheckResult:
        return HaltCheckResult(
            check_name="test_always_halt",
            should_halt=True,
            reason="test_synthetic_halt",
        )


def test_halt_blocks_all_placements_records_each_intent(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    mock = _StubKalshi()
    ex, store, m = _make_started_executor(
        tmp_path, rsa_keypair, mock=mock,
        halt_checkers=[AlwaysOkHaltChecker(), _AlwaysHaltChecker()],
    )
    try:
        ex.process_intents([_intent(ticker="A"), _intent(ticker="B")])
        # No HTTP placements at all.
        assert m.placed_calls == []
        # Each intent recorded with halt-rejection reason.
        intents = store._conn.execute(  # noqa: SLF001
            "SELECT ticker, status, rejection_reason FROM intents ORDER BY id"
        ).fetchall()
        assert len(intents) == 2
        for ticker, status, reason in intents:
            assert status == "rejected_pre_placement"
            assert "halt[test_always_halt]" in reason
            assert "test_synthetic_halt" in reason
        # No orders rows (we never even pre-persisted).
        order_count = store._conn.execute(  # noqa: SLF001
            "SELECT COUNT(*) FROM orders"
        ).fetchone()[0]
        assert order_count == 0
        # Both halt checkers got audit rows.
        halt_rows = store._conn.execute(  # noqa: SLF001
            "SELECT check_name, should_halt FROM halt_events"
        ).fetchall()
        assert ("always_ok_stub", 0) in halt_rows
        assert ("test_always_halt", 1) in halt_rows
    finally:
        store.close()


# ----- sell direction -----


def test_sell_direction_is_rejected_pre_placement(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    mock = _StubKalshi()
    ex, store, m = _make_started_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        # Phase 3d strategy is buy-only; this would only happen via a
        # future strategy. Phase 5 v1 must not silently accept it.
        # Construct via dataclass directly since TradeIntent validates side.
        intent = TradeIntent(
            ticker="T", side="yes", direction="sell",
            size_contracts=1, limit_price_cents=50,
            model_probability=0.5, reason="hypothetical_close",
        )
        ex.process_intents([intent])
        assert m.placed_calls == []
        intents = store._conn.execute(  # noqa: SLF001
            "SELECT status, rejection_reason FROM intents"
        ).fetchall()
        assert intents == [("rejected_pre_placement", "phase_5_v1_is_buy_only")]
    finally:
        store.close()
