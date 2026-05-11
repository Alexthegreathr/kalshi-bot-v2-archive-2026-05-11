"""Integration tests for ``Executor._compute_local_positions`` against
the fills-derived computation introduced in 5c.

The four pinned cases from the proposal:
  - Test 12: matches old proxy when no fills exist (cold start)
  - Test 13: diverges from old proxy when fills exist (proxy was wrong)
  - Test 14: matches Kalshi positions in the exact-match scenario
  - Test 15: catches partial-fill-then-settles divergence the proxy missed

Test 15 is the heart of why 5c exists. The before/after note in the
step-5c summary references this scenario.
"""

from __future__ import annotations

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
    ORDER_STATUS_RESTING,
    ExecutionStore,
)


# ----- harness (same shape as test_executor_reconcile) -----


class _MockKalshi:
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
            return httpx.Response(200, json={"balance": self._balance_cents})
        if path.endswith("/portfolio/positions"):
            return httpx.Response(
                200, json={"market_positions": self._positions}
            )
        if path.endswith("/portfolio/orders"):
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
        if path.endswith("/portfolio/settlements"):
            return httpx.Response(
                200, json={"settlements": [], "cursor": None}
            )
        return httpx.Response(404, json={"error": path})


def _make_executor(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
    *,
    mock: _MockKalshi,
) -> tuple[Executor, ExecutionStore]:
    _, pem = rsa_keypair
    cfg = KalshiConfig(
        env="demo", base_url=DEMO_REST_BASE_URL,
        api_key_id="x", private_key_path=pem, live_trading_allowed=False,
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
        config=cfg, store=store, client=client,
        halt_checkers=[AlwaysOkHaltChecker()],
        commitment_doc_path=commitment, token_path=token_path,
        env_overrides={"KALSHI_ENV": "demo", "LIVE_TRADING_ALLOWED": "true"},
        consume_token=False,
    )
    return executor, store


def _seed_fill(
    store: ExecutionStore,
    *,
    trade_id: str,
    ticker: str,
    count: int,
    yes_price_cents: int,
    side: str = "yes",
) -> None:
    store.record_fill(
        trade_id=trade_id, order_id=f"ord-{trade_id}",
        client_order_id=f"cli-{trade_id}",
        ticker=ticker, side=side, action="buy", count=count,
        yes_price_cents=yes_price_cents if side == "yes" else None,
        no_price_cents=None,
        is_taker=False, fee_cost_cents=0,
        ts_ms=1700000000000, post_position=count,
        raw_payload_json="{}",
    )


def _seed_settlement(
    store: ExecutionStore,
    *,
    ticker: str,
    yes_count: int = 0,
    no_count: int = 0,
    settled_at_ms: int = 1777665600000,
    market_result: str = "yes",
) -> None:
    store.record_settlement(
        ticker=ticker,
        event_ticker=ticker.rsplit("-", 1)[0],
        market_result=market_result,
        settled_at_ms=settled_at_ms,
        yes_count=yes_count,
        no_count=no_count,
        cost_basis_cents=0,
        revenue_cents=0,
        fee_cost_cents=0,
        realized_pnl_cents=0,
        raw_payload_json="{}",
    )


# ----- Test 12: matches old proxy when no fills exist -----


def test_no_fills_yields_empty_positions_dict(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Cold start: no fills, no settlements. Local positions = {}.
    Same answer the old orders-aggregate proxy would have given."""
    mock = _MockKalshi(positions=[], orders=[])
    executor, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        # Use private API to invoke the computation directly (matches
        # how startup reconciliation calls it).
        positions = executor._compute_local_positions()  # noqa: SLF001
        assert positions == {}
    finally:
        store.close()


# ----- Test 13: diverges from old proxy when fills exist -----


def test_orders_without_fills_no_longer_count_as_position(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """The OLD orders-aggregate proxy would count a resting (unfilled)
    order as a position. The NEW computation does not — fills are the
    source. Pre-5c this test would have shown {ticker: 5}; post-5c,
    it shows {} because no fills exist yet."""
    mock = _MockKalshi(positions=[], orders=[])
    executor, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        # Seed a resting order with no fills (e.g., limit order placed
        # but not yet matched at the exchange).
        order_row_id = store.prepersist_order(
            client_order_id="cli-1", intent_id=None, ticker="T-A",
            side="yes", count=5, limit_price_cents=50,
            expiration_ts=1, request_body_json="{}",
        )
        store.mark_order_placed(
            order_row_id=order_row_id, order_id="ORD-1",
            status=ORDER_STATUS_RESTING, response_body_json="{}",
        )

        positions = executor._compute_local_positions()  # noqa: SLF001
        # Fills-derived correctly says "no position yet".
        assert positions == {}
    finally:
        store.close()


# ----- Test 14: matches Kalshi positions in exact-match scenario -----


def test_fills_match_kalshi_positions_for_exact_match(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """A fill of 5 contracts is the local source of truth for ``T-A=5``.
    The reconciliation comparison sees ``{T-A: 5}`` from both sides
    and proceeds without raising."""
    mock = _MockKalshi(
        positions=[{"ticker": "T-A", "position": 5}], orders=[],
    )
    executor, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        _seed_fill(
            store, trade_id="t1", ticker="T-A", count=5, yes_price_cents=54,
        )
        # No raise — exact match.
        executor.start()
        positions = executor._compute_local_positions()  # noqa: SLF001
        assert positions == {"T-A": 5}
    finally:
        store.close()


# ----- Test 15: partial-fill-then-settles divergence (the heart of 5c) -----


def test_partial_fill_then_settles_proxy_vs_fills_divergence(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """The scenario that the orders-aggregate proxy fundamentally
    cannot get right.

    Setup: order placed for 5 contracts, only 3 filled, then those 3
    contracts settled (yes won). Bot restarts.

    OLD proxy answer: ``{T-A: 5}`` because it counts ``orders.count``
    on non-terminal rows (or ``{T-A: 0}`` if the order is now
    terminal — in either case wrong, since the actual position is 0
    held with 3 settled, fully resolved).

    NEW fills-derived answer: ``{}`` because filled=3, settled=3,
    held=0, and the fold drops zero-counts.

    Kalshi reports positions=[] (the position settled and is gone).
    Reconciliation passes — no raise — because both sides say "no
    open position on T-A."

    With the OLD proxy, the executor would raise PositionMismatchError
    here ("local says T-A=5, kalshi says (none)") even though the
    real account is in a healthy state. That's the false-positive
    halt the TECHDEBT entry warned about.
    """
    mock = _MockKalshi(positions=[], orders=[])
    executor, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        # Order for 5 contracts...
        order_row_id = store.prepersist_order(
            client_order_id="cli-partial", intent_id=None, ticker="T-A",
            side="yes", count=5, limit_price_cents=50,
            expiration_ts=1, request_body_json="{}",
        )
        # ...filled only 3 (partial fill before expiry)...
        _seed_fill(
            store, trade_id="t-partial-1", ticker="T-A",
            count=3, yes_price_cents=50,
        )
        # ...with the order eventually canceled (the 2 unfilled portion).
        store.apply_order_status_update(
            order_id="ORD-partial", new_status="canceled",
        )
        # ...and the 3 settled positions resolved (yes won).
        _seed_settlement(store, ticker="T-A", yes_count=3)

        # This is the scenario the proxy would have blown up on.
        positions = executor._compute_local_positions()  # noqa: SLF001
        # Fills-derived: filled=3 − settled=3 = held=0 → empty fold.
        assert positions == {}

        # And the full startup reconciliation passes against an
        # empty-positions Kalshi response.
        executor.start()  # no raise
    finally:
        store.close()


# ----- Bonus: verify the diagnostic on PositionState round-trips -----


def test_compute_local_positions_handles_settled_to_zero(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """A position that filled then fully settled drops out of the
    reconciliation dict (count=0 is dropped by the fold)."""
    mock = _MockKalshi(positions=[], orders=[])
    executor, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        _seed_fill(
            store, trade_id="t1", ticker="T-DONE",
            count=5, yes_price_cents=60,
        )
        _seed_settlement(store, ticker="T-DONE", yes_count=5)
        positions = executor._compute_local_positions()  # noqa: SLF001
        assert positions == {}
    finally:
        store.close()
