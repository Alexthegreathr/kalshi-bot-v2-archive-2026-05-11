"""Parser tests for Order and Fill models.

Covers the dual-format handling Kalshi uses on order/fill payloads:
integer-cent prices vs decimal-string `*_dollars`, and integer counts vs
fixed-point `*_fp` strings. Mirrors the dual-format treatment already in
place for Market / Balance.
"""

from __future__ import annotations

import pytest

from kalshi_bot.models import Fill, Order, parse_fill, parse_order


# ----- Order parsing -----


def test_parse_order_dollars_format() -> None:
    raw = {
        "order_id": "ord-abc",
        "client_order_id": "client-uuid-1",
        "ticker": "KXHIGHNY-26APR30-B57.5",
        "side": "yes",
        "action": "buy",
        "type": "limit",
        "status": "resting",
        "yes_price_dollars": "0.5400",
        "no_price_dollars": "0.4600",
        "fill_count_fp": "0.00",
        "remaining_count_fp": "5.00",
        "initial_count_fp": "5.00",
        "created_time": "2026-04-30T15:00:00Z",
    }
    order = parse_order(raw)
    assert order.order_id == "ord-abc"
    assert order.client_order_id == "client-uuid-1"
    assert order.yes_price_cents == 54
    assert order.no_price_cents == 46
    assert order.fill_count == 0
    assert order.remaining_count == 5
    assert order.initial_count == 5
    assert order.status == "resting"


def test_parse_order_legacy_integer_format() -> None:
    raw = {
        "order_id": "ord-xyz",
        "ticker": "KXHIGHNY-26APR30-B57.5",
        "side": "yes",
        "action": "buy",
        "status": "executed",
        "yes_price": 60,
        "fill_count": 3,
        "remaining_count": 0,
        "initial_count": 3,
    }
    order = parse_order(raw)
    assert order.yes_price_cents == 60
    assert order.no_price_cents is None
    assert order.fill_count == 3


def test_parse_order_unknown_fields_ignored() -> None:
    raw = {
        "order_id": "ord-1",
        "ticker": "T",
        "side": "yes",
        "action": "buy",
        "status": "resting",
        "some_new_field_kalshi_just_added": "value",
        "another_one": 42,
    }
    order = parse_order(raw)
    assert order.order_id == "ord-1"


def test_parse_order_fractional_count_rejected() -> None:
    raw = {
        "order_id": "ord-1",
        "ticker": "T",
        "side": "yes",
        "action": "buy",
        "status": "resting",
        "remaining_count_fp": "2.50",
    }
    with pytest.raises(ValueError, match="fractional contract count"):
        parse_order(raw)


def test_parse_order_invalid_status_rejected() -> None:
    raw = {
        "order_id": "ord-1",
        "ticker": "T",
        "side": "yes",
        "action": "buy",
        "status": "weird_state",
    }
    with pytest.raises(Exception):  # pydantic ValidationError
        parse_order(raw)


def test_parse_order_invalid_side_rejected() -> None:
    raw = {
        "order_id": "ord-1",
        "ticker": "T",
        "side": "maybe",
        "action": "buy",
        "status": "resting",
    }
    with pytest.raises(Exception):
        parse_order(raw)


# ----- Fill parsing -----


def test_parse_fill_websocket_payload() -> None:
    raw = {
        "trade_id": "trade-uuid",
        "order_id": "ord-abc",
        "client_order_id": "client-uuid-1",
        "market_ticker": "KXHIGHNY-26APR30-B57.5",
        "side": "yes",
        "action": "buy",
        "count_fp": "5.00",
        "yes_price_dollars": "0.5400",
        "is_taker": False,
        "fee_cost": "0.0200",  # 2 cents — Kalshi reports fees as decimal-string dollars
        "ts_ms": 1761860000000,
        "post_position_fp": "5.00",
        "purchased_side": "yes",
    }
    fill = parse_fill(raw)
    assert fill.trade_id == "trade-uuid"
    assert fill.ticker == "KXHIGHNY-26APR30-B57.5"
    assert fill.count == 5
    assert fill.yes_price_cents == 54
    assert fill.no_price_cents is None
    assert fill.is_taker is False
    assert fill.fee_cost_cents == 2
    assert fill.ts_ms == 1761860000000
    assert fill.post_position == 5


def test_parse_fill_taker_with_no_side() -> None:
    raw = {
        "trade_id": "trade-uuid",
        "order_id": "ord-abc",
        "market_ticker": "T",
        "side": "no",
        "action": "buy",
        "count_fp": "1.00",
        "no_price_dollars": "0.4500",
        "is_taker": True,
        "fee_cost": "0.0300",
        "ts_ms": 1761860000000,
    }
    fill = parse_fill(raw)
    assert fill.side == "no"
    assert fill.no_price_cents == 45
    assert fill.yes_price_cents is None
    assert fill.is_taker is True
    assert fill.fee_cost_cents == 3


def test_parse_fill_legacy_seconds_timestamp() -> None:
    """Older fills may have `ts` (seconds) instead of `ts_ms`."""
    raw = {
        "trade_id": "trade-uuid",
        "order_id": "ord-abc",
        "market_ticker": "T",
        "side": "yes",
        "action": "buy",
        "count_fp": "1.00",
        "yes_price_dollars": "0.5000",
        "is_taker": False,
        "fee_cost": "0.0100",
        "ts": 1761860000,
    }
    fill = parse_fill(raw)
    assert fill.ts_ms == 1761860000 * 1000


def test_fill_direct_construction() -> None:
    """Order/Fill can be constructed directly from fully-internal field names."""
    fill = Fill(
        trade_id="t",
        order_id="o",
        ticker="T",
        side="yes",
        action="buy",
        count=1,
        yes_price_cents=50,
        is_taker=False,
        fee_cost_cents=1,
        ts_ms=1761860000000,
    )
    assert fill.count == 1
    assert fill.yes_price_cents == 50


def test_order_frozen() -> None:
    order = Order(
        order_id="o",
        ticker="T",
        side="yes",
        action="buy",
        status="resting",
    )
    with pytest.raises(Exception):
        order.status = "executed"  # type: ignore[misc]
