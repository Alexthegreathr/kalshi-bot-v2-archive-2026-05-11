"""Tests for kalshi_bot.user_stream.

Targets the testable parts of the collector:
  - parse_user_message routes fills/orders/control correctly
  - _handle_raw dispatches to the right callback and survives malformed input
  - run() loop records _disconnect control events and applies backoff

The websockets library is fully mocked away via _one_session injection,
mirroring the test_ws.py strategy. Real WS validation belongs in step 9
(24-hour demo run).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from kalshi_bot.config import KalshiConfig
from kalshi_bot.models import Fill, Order
from kalshi_bot.user_stream import (
    UserStreamCollector,
    parse_user_message,
)


def _make_config(pem_path: Path) -> KalshiConfig:
    return KalshiConfig(
        env="demo",
        base_url="https://demo-api.kalshi.co/trade-api/v2",
        api_key_id="x",
        private_key_path=pem_path,
        live_trading_allowed=False,
    )


def _fill_payload() -> dict[str, Any]:
    return {
        "type": "fill",
        "sid": 1,
        "msg": {
            "trade_id": "t1",
            "order_id": "o1",
            "client_order_id": "cli-1",
            "market_ticker": "KXHIGHNY-26APR30-B57.5",
            "side": "yes",
            "action": "buy",
            "count_fp": "5.00",
            "yes_price_dollars": "0.5400",
            "is_taker": False,
            "fee_cost": "0.0200",
            "ts_ms": 1761860000000,
            "post_position_fp": "5.00",
            "purchased_side": "yes",
        },
    }


def _user_order_payload(status: str = "resting") -> dict[str, Any]:
    return {
        "type": "user_order",
        "sid": 2,
        "msg": {
            "order_id": "o1",
            "client_order_id": "cli-1",
            "ticker": "KXHIGHNY-26APR30-B57.5",
            "side": "yes",
            "action": "buy",
            "status": status,
            "yes_price_dollars": "0.5400",
            "fill_count_fp": "0.00",
            "remaining_count_fp": "5.00",
            "initial_count_fp": "5.00",
        },
    }


# ----- parse_user_message -----


def test_parse_user_message_fill() -> None:
    kind, value = parse_user_message(_fill_payload())
    assert kind == "fill"
    assert isinstance(value, Fill)
    assert value.trade_id == "t1"
    assert value.ticker == "KXHIGHNY-26APR30-B57.5"
    assert value.count == 5
    assert value.yes_price_cents == 54


def test_parse_user_message_user_order() -> None:
    kind, value = parse_user_message(_user_order_payload(status="executed"))
    assert kind == "order"
    assert isinstance(value, Order)
    assert value.order_id == "o1"
    assert value.status == "executed"


def test_parse_user_message_subscribed_ack_is_control() -> None:
    payload = {"id": 1, "type": "subscribed", "msg": {"channel": "fill"}}
    kind, value = parse_user_message(payload)
    assert kind == "control"
    assert value == payload


def test_parse_user_message_unknown_type_is_control() -> None:
    payload = {"type": "something_new", "msg": {"x": 1}}
    kind, value = parse_user_message(payload)
    assert kind == "control"


def test_parse_user_message_malformed_fill_degrades_to_control() -> None:
    """A fill payload that fails parsing must NOT raise — emit control instead."""
    bad = {
        "type": "fill",
        "msg": {
            "trade_id": "t1",
            # missing required fields
        },
    }
    kind, value = parse_user_message(bad)
    assert kind == "control"
    assert isinstance(value, dict)
    assert value["type"] == "_parse_error"
    assert value["kind"] == "fill"


# ----- _handle_raw dispatch -----


def _make_collector(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
    *,
    fills: list[Fill] | None = None,
    orders: list[Order] | None = None,
    controls: list[dict[str, Any]] | None = None,
) -> UserStreamCollector:
    _, pem_path = rsa_keypair
    return UserStreamCollector(
        config=_make_config(pem_path),
        on_fill=(fills.append if fills is not None else None),
        on_order_update=(orders.append if orders is not None else None),
        on_control=(controls.append if controls is not None else None),
    )


def test_handle_raw_dispatches_fill(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    fills: list[Fill] = []
    controls: list[dict[str, Any]] = []
    col = _make_collector(rsa_keypair, fills=fills, controls=controls)
    col._handle_raw(json.dumps(_fill_payload()))  # noqa: SLF001
    assert len(fills) == 1
    assert fills[0].trade_id == "t1"
    assert controls == []


def test_handle_raw_dispatches_user_order(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    orders: list[Order] = []
    controls: list[dict[str, Any]] = []
    col = _make_collector(rsa_keypair, orders=orders, controls=controls)
    col._handle_raw(json.dumps(_user_order_payload()))  # noqa: SLF001
    assert len(orders) == 1
    assert orders[0].order_id == "o1"
    assert controls == []


def test_handle_raw_dispatches_subscribed_ack_to_control(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    controls: list[dict[str, Any]] = []
    col = _make_collector(rsa_keypair, controls=controls)
    col._handle_raw('{"id":1,"type":"subscribed","msg":{"channel":"fill"}}')  # noqa: SLF001
    assert len(controls) == 1
    assert controls[0]["type"] == "subscribed"


def test_handle_raw_survives_malformed_json(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    controls: list[dict[str, Any]] = []
    col = _make_collector(rsa_keypair, controls=controls)
    col._handle_raw("not json {")  # noqa: SLF001
    assert len(controls) == 1
    assert controls[0]["type"] == "_json_error"


def test_handle_raw_survives_non_dict_payload(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    controls: list[dict[str, Any]] = []
    col = _make_collector(rsa_keypair, controls=controls)
    col._handle_raw("[1, 2, 3]")  # noqa: SLF001
    assert len(controls) == 1
    assert controls[0]["type"] == "_unexpected_shape"


def test_handle_raw_survives_non_utf8_bytes(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    controls: list[dict[str, Any]] = []
    col = _make_collector(rsa_keypair, controls=controls)
    col._handle_raw(b"\xff\xfe\xfd not utf8")  # noqa: SLF001
    assert len(controls) == 1
    assert controls[0]["type"] == "_decode_error"


def test_handle_raw_no_callbacks_is_silent(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """A collector with no callbacks installed still parses without error."""
    _, pem_path = rsa_keypair
    col = UserStreamCollector(config=_make_config(pem_path))
    col._handle_raw(json.dumps(_fill_payload()))  # noqa: SLF001
    col._handle_raw('{"id":1,"type":"subscribed"}')  # noqa: SLF001


# ----- run() loop reconnect path -----


async def test_run_records_disconnect_and_retries(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same shape as test_ws.py's test_run_records_disconnect: simulate a
    keepalive failure inside _one_session and confirm run() emits a
    _disconnect control event and re-attempts."""
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    controls: list[dict[str, Any]] = []
    col = _make_collector(rsa_keypair, controls=controls)

    # Zero out backoff so the test exits in ms.
    monkeypatch.setattr("kalshi_bot.user_stream.backoff_delay", lambda n: 0.0)

    call_count = {"n": 0}

    async def fake_session() -> None:
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise ConnectionClosedError(Close(1011, "ping timeout"), None)
        raise asyncio.CancelledError()

    col._one_session = fake_session  # type: ignore[method-assign]

    with pytest.raises(asyncio.CancelledError):
        await col.run()

    assert call_count["n"] == 2
    disc = [c for c in controls if c.get("type") == "_disconnect"]
    assert len(disc) == 1
    assert "ConnectionClosedError" in disc[0]["error"]
