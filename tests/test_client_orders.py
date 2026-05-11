"""Tests for the Phase 5 order REST surface on KalshiClient.

Uses httpx.MockTransport to assert the on-the-wire shape Kalshi will see.
Goals:
  1. Path, method, and signed-path are correct (query string never signed).
  2. Auth headers ride on every request, including POST and DELETE.
  3. POST body shape matches Kalshi's createOrder contract:
     ticker, side, action, count, yes_price/no_price, client_order_id,
     expiration_ts. No `type` field (limit is implicit). No `action`
     parameter exposed (buy-only).
  4. client_order_id auto-generates a UUID4 if caller omits it.
  5. expiration_ts is wall-clock seconds + 65s (Q4 lock).
  6. Non-2xx responses raise KalshiAPIError without retrying.
  7. Transport errors raise KalshiAPIError with status_code=0 — no retry.
  8. Response parsing handles both decimal-string and integer formats.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from kalshi_bot.client import KalshiAPIError, KalshiClient
from kalshi_bot.config import KalshiConfig


def _make_config(pem_path: Path) -> KalshiConfig:
    return KalshiConfig(
        env="demo",
        base_url="https://demo-api.kalshi.co/trade-api/v2",
        api_key_id="test-key-id",
        private_key_path=pem_path,
        live_trading_allowed=False,
    )


def _assert_auth_headers(
    request: httpx.Request,
    public_key: rsa.RSAPublicKey,
    *,
    expected_method: str,
    expected_signed_path: str,
) -> None:
    """Verify the three Kalshi headers exist and the signature is valid."""
    assert request.headers.get("KALSHI-ACCESS-KEY") == "test-key-id"
    ts = request.headers.get("KALSHI-ACCESS-TIMESTAMP")
    sig = request.headers.get("KALSHI-ACCESS-SIGNATURE")
    assert ts is not None and ts.isdigit() and len(ts) == 13
    assert sig is not None
    payload = f"{ts}{expected_method}{expected_signed_path}".encode("utf-8")
    public_key.verify(
        base64.b64decode(sig),
        payload,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=hashes.SHA256.digest_size,
        ),
        hashes.SHA256(),
    )


def _client_with_handler(
    pem_path: Path,
    handler: Any,
) -> KalshiClient:
    transport = httpx.MockTransport(handler)
    http = httpx.Client(
        base_url="https://demo-api.kalshi.co/trade-api/v2",
        transport=transport,
    )
    return KalshiClient(_make_config(pem_path), http=http)


def _order_response_body(
    *,
    order_id: str = "ord-abc",
    client_order_id: str | None = None,
    ticker: str = "KXHIGHNY-26APR30-B57.5",
    side: str = "yes",
    action: str = "buy",
    status: str = "resting",
    yes_price_dollars: str | None = "0.5400",
) -> dict[str, Any]:
    order: dict[str, Any] = {
        "order_id": order_id,
        "ticker": ticker,
        "side": side,
        "action": action,
        "type": "limit",
        "status": status,
        "fill_count_fp": "0.00",
        "remaining_count_fp": "5.00",
        "initial_count_fp": "5.00",
    }
    if client_order_id is not None:
        order["client_order_id"] = client_order_id
    if yes_price_dollars is not None:
        order["yes_price_dollars"] = yes_price_dollars
    return {"order": order}


# ----- place_order -----


def test_place_order_request_shape_and_signed_path(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    private_key, pem_path = rsa_keypair
    captured: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["req"] = request
        return httpx.Response(200, json=_order_response_body(client_order_id="caller-uuid"))

    client = _client_with_handler(pem_path, handler)
    fixed_now_s = 1761860000
    try:
        before = time.time()
        order = client.place_order(
            ticker="KXHIGHNY-26APR30-B57.5",
            side="yes",
            count=5,
            limit_price_cents=54,
            client_order_id="caller-uuid",
        )
        after = time.time()
    finally:
        client.close()

    assert order.order_id == "ord-abc"
    assert order.client_order_id == "caller-uuid"
    assert order.yes_price_cents == 54
    assert order.status == "resting"

    req = captured["req"]
    assert req.method == "POST"
    assert req.url.path == "/trade-api/v2/portfolio/orders"
    assert req.headers["Content-Type"].startswith("application/json")
    body = json.loads(req.content)
    assert body["ticker"] == "KXHIGHNY-26APR30-B57.5"
    assert body["side"] == "yes"
    assert body["action"] == "buy"
    assert body["count"] == 5
    assert body["yes_price"] == 54
    assert "no_price" not in body
    assert "type" not in body  # type is implicit (limit when price is set)
    assert body["client_order_id"] == "caller-uuid"
    # expiration_ts is wall-clock seconds + 65s, fenced by the test wall clock
    assert int(before) + 65 <= body["expiration_ts"] <= int(after) + 65

    _assert_auth_headers(
        req,
        private_key.public_key(),
        expected_method="POST",
        expected_signed_path="/trade-api/v2/portfolio/orders",
    )


def test_place_order_expiration_ts_is_unix_seconds(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Pin our seconds-vs-milliseconds interpretation of expiration_ts.

    Kalshi's OpenAPI spec lists expiration_ts as `integer (int64)` with
    no unit annotation. We send Unix SECONDS, inferred from convention
    (Kalshi's ms-resolution timestamps elsewhere carry an explicit
    `_ts_ms` suffix). See TECHDEBT 2026-05-01 for verification plan.

    This test serves as a tripwire: if we ever discover the unit is
    actually milliseconds and update `_ORDER_EXPIRY_SECONDS`, this
    assertion fails loudly and forces the constant, the tests, and the
    TECHDEBT entry to be updated together rather than drifting apart.
    """
    _, pem_path = rsa_keypair
    captured: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["req"] = request
        return httpx.Response(200, json=_order_response_body(client_order_id="x"))

    client = _client_with_handler(pem_path, handler)
    try:
        before_s = int(time.time())
        client.place_order(
            ticker="T", side="yes", count=1, limit_price_cents=50,
            client_order_id="x",
        )
        after_s = int(time.time())
    finally:
        client.close()

    body = json.loads(captured["req"].content)
    expiry = body["expiration_ts"]

    # Must equal int(time.time()) + 65 — pinned to seconds, not ms.
    assert before_s + 65 <= expiry <= after_s + 65, (
        f"expiration_ts={expiry} does not match Unix-seconds + 65 "
        f"(expected within [{before_s + 65}, {after_s + 65}]). "
        "If this fails because Kalshi actually expects ms, update "
        "_ORDER_EXPIRY_SECONDS, this test, and the TECHDEBT entry "
        "together — do not silently fix one in isolation."
    )

    # Negative pin: must NOT match the ms interpretation. If a future
    # refactor changes the constant from "seconds" to "ms" without
    # updating this test, the seconds-bound assertion above also fails;
    # this redundant check makes the diagnostic explicit.
    ms_now = int(time.time() * 1000)
    assert expiry < ms_now, (
        "expiration_ts looks like Unix milliseconds, not seconds. "
        "Either Kalshi changed its expected unit or our constant has "
        "drifted. See TECHDEBT 2026-05-01."
    )


def test_place_order_no_side_routes_to_no_price(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Ticking the no-side path even though Phase 3d strategy is yes-only —
    the surface accepts both sides because Kalshi tickers can resolve in
    either direction."""
    _, pem_path = rsa_keypair
    captured: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["req"] = request
        return httpx.Response(
            200,
            json=_order_response_body(side="no", yes_price_dollars=None),
        )

    client = _client_with_handler(pem_path, handler)
    try:
        client.place_order(
            ticker="T",
            side="no",
            count=1,
            limit_price_cents=37,
            client_order_id="x",
        )
    finally:
        client.close()

    body = json.loads(captured["req"].content)
    assert body["side"] == "no"
    assert body["no_price"] == 37
    assert "yes_price" not in body


def test_place_order_auto_generates_client_order_id(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem_path = rsa_keypair
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        body = json.loads(request.content)
        return httpx.Response(
            200, json=_order_response_body(client_order_id=body["client_order_id"])
        )

    client = _client_with_handler(pem_path, handler)
    try:
        client.place_order(
            ticker="T", side="yes", count=1, limit_price_cents=50,
        )
        client.place_order(
            ticker="T", side="yes", count=1, limit_price_cents=50,
        )
    finally:
        client.close()

    body1 = json.loads(captured[0].content)
    body2 = json.loads(captured[1].content)
    # Both requests have a client_order_id...
    assert "client_order_id" in body1
    assert "client_order_id" in body2
    # ...and they are different UUID4 strings.
    assert body1["client_order_id"] != body2["client_order_id"]
    assert len(body1["client_order_id"]) == 36  # UUID4 string length


def test_place_order_rejects_invalid_count(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem_path = rsa_keypair

    def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("HTTP must not be called when count is invalid")

    client = _client_with_handler(pem_path, handler)
    try:
        with pytest.raises(ValueError, match="count must be > 0"):
            client.place_order(
                ticker="T", side="yes", count=0, limit_price_cents=50,
            )
    finally:
        client.close()


def test_place_order_rejects_invalid_price(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem_path = rsa_keypair

    def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("HTTP must not be called when price is invalid")

    client = _client_with_handler(pem_path, handler)
    try:
        with pytest.raises(ValueError, match="limit_price_cents"):
            client.place_order(
                ticker="T", side="yes", count=1, limit_price_cents=0,
            )
        with pytest.raises(ValueError, match="limit_price_cents"):
            client.place_order(
                ticker="T", side="yes", count=1, limit_price_cents=100,
            )
    finally:
        client.close()


def test_place_order_4xx_raises_no_retry(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Brief Q3: client never retries. A 400 surfaces as KalshiAPIError on the
    first attempt and the handler must only see one request."""
    _, pem_path = rsa_keypair
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        return httpx.Response(400, json={"error": {"code": "insufficient_balance"}})

    client = _client_with_handler(pem_path, handler)
    try:
        with pytest.raises(KalshiAPIError) as exc_info:
            client.place_order(
                ticker="T", side="yes", count=1, limit_price_cents=50,
                client_order_id="x",
            )
    finally:
        client.close()

    assert call_count["n"] == 1
    assert exc_info.value.status_code == 400


def test_place_order_5xx_raises_no_retry(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Brief Q3: 5xx is also non-retried — executor decides what to do."""
    _, pem_path = rsa_keypair
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        return httpx.Response(503, text="service unavailable")

    client = _client_with_handler(pem_path, handler)
    try:
        with pytest.raises(KalshiAPIError) as exc_info:
            client.place_order(
                ticker="T", side="yes", count=1, limit_price_cents=50,
                client_order_id="x",
            )
    finally:
        client.close()

    assert call_count["n"] == 1
    assert exc_info.value.status_code == 503


def test_place_order_429_raises_no_retry(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Brief Q3 explicit: 429 rate-limit is also surfaced, not retried."""
    _, pem_path = rsa_keypair
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        return httpx.Response(429, json={"error": "rate_limited"})

    client = _client_with_handler(pem_path, handler)
    try:
        with pytest.raises(KalshiAPIError) as exc_info:
            client.place_order(
                ticker="T", side="yes", count=1, limit_price_cents=50,
                client_order_id="x",
            )
    finally:
        client.close()

    assert call_count["n"] == 1
    assert exc_info.value.status_code == 429


def test_place_order_transport_error_no_retry(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Network-level failure: surfaced as KalshiAPIError(status_code=0), no retry."""
    _, pem_path = rsa_keypair
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        raise httpx.ConnectError("connection refused")

    client = _client_with_handler(pem_path, handler)
    try:
        with pytest.raises(KalshiAPIError) as exc_info:
            client.place_order(
                ticker="T", side="yes", count=1, limit_price_cents=50,
                client_order_id="x",
            )
    finally:
        client.close()

    assert call_count["n"] == 1
    assert exc_info.value.status_code == 0
    assert "transport error" in str(exc_info.value)


def test_place_order_unexpected_response_shape_raises(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """If Kalshi returns 200 but the body has no `order` key, surface it as a
    rejection rather than crash."""
    _, pem_path = rsa_keypair

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected_key": "weird"})

    client = _client_with_handler(pem_path, handler)
    try:
        with pytest.raises(KalshiAPIError, match="expected 'order' object"):
            client.place_order(
                ticker="T", side="yes", count=1, limit_price_cents=50,
                client_order_id="x",
            )
    finally:
        client.close()


# ----- cancel_order -----


def test_cancel_order_path_and_method(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    private_key, pem_path = rsa_keypair
    captured: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["req"] = request
        return httpx.Response(
            200,
            json={
                "order": {
                    "order_id": "ord-abc",
                    "ticker": "T",
                    "side": "yes",
                    "action": "buy",
                    "status": "canceled",
                },
                "reduced_by_fp": "5.00",
            },
        )

    client = _client_with_handler(pem_path, handler)
    try:
        order = client.cancel_order("ord-abc")
    finally:
        client.close()

    assert order.order_id == "ord-abc"
    assert order.status == "canceled"
    req = captured["req"]
    assert req.method == "DELETE"
    assert req.url.path == "/trade-api/v2/portfolio/orders/ord-abc"
    _assert_auth_headers(
        req,
        private_key.public_key(),
        expected_method="DELETE",
        expected_signed_path="/trade-api/v2/portfolio/orders/ord-abc",
    )


def test_cancel_order_404_raises_no_retry(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem_path = rsa_keypair
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        return httpx.Response(404, json={"error": "not_found"})

    client = _client_with_handler(pem_path, handler)
    try:
        with pytest.raises(KalshiAPIError) as exc_info:
            client.cancel_order("missing-order")
    finally:
        client.close()

    assert call_count["n"] == 1
    assert exc_info.value.status_code == 404


def test_cancel_order_rejects_empty_id(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem_path = rsa_keypair

    def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("HTTP must not be called when order_id is empty")

    client = _client_with_handler(pem_path, handler)
    try:
        with pytest.raises(ValueError, match="order_id must be non-empty"):
            client.cancel_order("")
    finally:
        client.close()


# ----- get_orders -----


def test_get_orders_query_params_not_signed(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    private_key, pem_path = rsa_keypair
    captured: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["req"] = request
        return httpx.Response(
            200,
            json={
                "orders": [
                    {
                        "order_id": "o1",
                        "ticker": "T",
                        "side": "yes",
                        "action": "buy",
                        "status": "resting",
                        "yes_price_dollars": "0.5400",
                        "remaining_count_fp": "5.00",
                    },
                    {
                        "order_id": "o2",
                        "ticker": "T2",
                        "side": "no",
                        "action": "buy",
                        "status": "executed",
                    },
                ],
                "cursor": "next-page-cursor",
            },
        )

    client = _client_with_handler(pem_path, handler)
    try:
        orders, cursor = client.get_orders(
            status="resting", ticker="T", limit=50,
        )
    finally:
        client.close()

    assert len(orders) == 2
    assert orders[0].order_id == "o1"
    assert orders[0].yes_price_cents == 54
    assert orders[1].status == "executed"
    assert cursor == "next-page-cursor"
    req = captured["req"]
    # Query params land in the URL...
    url_str = str(req.url)
    assert "status=resting" in url_str
    assert "ticker=T" in url_str
    assert "limit=50" in url_str
    # ...but the signed path is bare.
    _assert_auth_headers(
        req,
        private_key.public_key(),
        expected_method="GET",
        expected_signed_path="/trade-api/v2/portfolio/orders",
    )


def test_get_orders_empty_response(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem_path = rsa_keypair

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"orders": [], "cursor": None})

    client = _client_with_handler(pem_path, handler)
    try:
        orders, cursor = client.get_orders()
    finally:
        client.close()

    assert orders == []
    assert cursor is None
