"""Tests for kalshi_bot.client.KalshiClient.

Uses httpx.MockTransport to assert:
  1. Each method hits the correct path with the correct method.
  2. Auth headers are present on every request.
  3. The signed path includes /trade-api/v2 prefix and excludes query string.
  4. Decimal-string prices are parsed into integer cents.
  5. Non-2xx responses raise KalshiAPIError, never silently return None.
"""

from __future__ import annotations

import base64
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


def test_get_exchange_status_signs_and_parses(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    private_key, pem_path = rsa_keypair
    captured: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["req"] = request
        return httpx.Response(
            200, json={"exchange_active": True, "trading_active": False}
        )

    transport = httpx.MockTransport(handler)
    http = httpx.Client(
        base_url="https://demo-api.kalshi.co/trade-api/v2",
        transport=transport,
    )
    client = KalshiClient(_make_config(pem_path), http=http)
    try:
        status = client.get_exchange_status()
    finally:
        client.close()

    assert status.exchange_active is True
    assert status.trading_active is False
    _assert_auth_headers(
        captured["req"],
        private_key.public_key(),
        expected_method="GET",
        expected_signed_path="/trade-api/v2/exchange/status",
    )


def test_get_markets_query_string_not_signed(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Most subtle Kalshi rule — query params must NOT be in signed path."""
    private_key, pem_path = rsa_keypair
    captured: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["req"] = request
        return httpx.Response(200, json={"markets": [], "cursor": None})

    transport = httpx.MockTransport(handler)
    http = httpx.Client(
        base_url="https://demo-api.kalshi.co/trade-api/v2",
        transport=transport,
    )
    client = KalshiClient(_make_config(pem_path), http=http)
    try:
        markets, cursor = client.get_markets(
            series_ticker="KXHIGHNY", status="open", limit=5
        )
    finally:
        client.close()

    assert markets == []
    assert cursor is None
    req = captured["req"]
    # The actual URL should contain query params...
    assert "series_ticker=KXHIGHNY" in str(req.url)
    # ...but the signed path must NOT include them.
    _assert_auth_headers(
        req,
        private_key.public_key(),
        expected_method="GET",
        expected_signed_path="/trade-api/v2/markets",
    )


def test_get_market_parses_decimal_prices(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem_path = rsa_keypair

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "market": {
                    "ticker": "KXHIGHNY-26APR25-T51",
                    "yes_bid_dollars": "0.5400",
                    "yes_ask_dollars": "0.5500",
                    "last_price_dollars": "0.5450",
                    "volume_fp": "8277.85",
                }
            },
        )

    transport = httpx.MockTransport(handler)
    http = httpx.Client(
        base_url="https://demo-api.kalshi.co/trade-api/v2",
        transport=transport,
    )
    client = KalshiClient(_make_config(pem_path), http=http)
    try:
        market = client.get_market("KXHIGHNY-26APR25-T51")
    finally:
        client.close()

    assert market.ticker == "KXHIGHNY-26APR25-T51"
    assert market.yes_bid_cents == 54
    assert market.yes_ask_cents == 55
    assert market.last_price_cents == 54  # 0.5450 → quantize to 54


def test_get_orderbook_parses_levels(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem_path = rsa_keypair

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "orderbook": {
                    "yes": [["0.5400", "100.00"], ["0.5300", "50.00"]],
                    "no": [["0.4500", "75.00"]],
                }
            },
        )

    transport = httpx.MockTransport(handler)
    http = httpx.Client(
        base_url="https://demo-api.kalshi.co/trade-api/v2",
        transport=transport,
    )
    client = KalshiClient(_make_config(pem_path), http=http)
    try:
        book = client.get_orderbook("KXHIGHNY-26APR25-T51")
    finally:
        client.close()

    assert book.ticker == "KXHIGHNY-26APR25-T51"
    assert len(book.yes) == 2
    assert book.yes[0].price_cents == 54
    assert book.yes[0].count == "100.00"
    assert book.yes[1].price_cents == 53
    assert len(book.no) == 1
    assert book.no[0].price_cents == 45


def test_get_balance_accepts_int_cents(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem_path = rsa_keypair

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"balance": 12500, "payout": 0})

    transport = httpx.MockTransport(handler)
    http = httpx.Client(
        base_url="https://demo-api.kalshi.co/trade-api/v2",
        transport=transport,
    )
    client = KalshiClient(_make_config(pem_path), http=http)
    try:
        bal = client.get_balance()
    finally:
        client.close()

    assert bal.balance_cents == 12500


def test_get_balance_accepts_dollar_string(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem_path = rsa_keypair

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"balance_dollars": "125.0000"})

    transport = httpx.MockTransport(handler)
    http = httpx.Client(
        base_url="https://demo-api.kalshi.co/trade-api/v2",
        transport=transport,
    )
    client = KalshiClient(_make_config(pem_path), http=http)
    try:
        bal = client.get_balance()
    finally:
        client.close()

    assert bal.balance_cents == 12500


def test_get_positions_handles_market_positions_key(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem_path = rsa_keypair

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "market_positions": [
                    {"ticker": "KXHIGHNY-26APR25-T51", "position": 5}
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    http = httpx.Client(
        base_url="https://demo-api.kalshi.co/trade-api/v2",
        transport=transport,
    )
    client = KalshiClient(_make_config(pem_path), http=http)
    try:
        positions = client.get_positions()
    finally:
        client.close()

    assert len(positions) == 1
    assert positions[0].ticker == "KXHIGHNY-26APR25-T51"
    assert positions[0].position == 5


def test_non_2xx_raises_api_error(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem_path = rsa_keypair

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429, json={"error": "too many requests"}
        )

    transport = httpx.MockTransport(handler)
    http = httpx.Client(
        base_url="https://demo-api.kalshi.co/trade-api/v2",
        transport=transport,
    )
    client = KalshiClient(_make_config(pem_path), http=http)
    try:
        with pytest.raises(KalshiAPIError) as exc_info:
            client.get_balance()
    finally:
        client.close()

    assert exc_info.value.status_code == 429
    assert "/portfolio/balance" in str(exc_info.value)


def test_signed_path_must_start_with_slash(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem_path = rsa_keypair

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={})

    transport = httpx.MockTransport(handler)
    http = httpx.Client(
        base_url="https://demo-api.kalshi.co/trade-api/v2",
        transport=transport,
    )
    client = KalshiClient(_make_config(pem_path), http=http)
    try:
        with pytest.raises(ValueError, match="must start with"):
            client._signed_get("missing-leading-slash")  # noqa: SLF001
    finally:
        client.close()
