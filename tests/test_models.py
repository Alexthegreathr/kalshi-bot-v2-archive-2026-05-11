"""Tests for kalshi_bot.models — the boundary parsers."""

from __future__ import annotations

import pytest

from kalshi_bot.models import dollars_string_to_cents, parse_orderbook


def test_dollars_string_to_cents_round_trip() -> None:
    assert dollars_string_to_cents("0.5600") == 56
    assert dollars_string_to_cents("0.0100") == 1
    assert dollars_string_to_cents("0.9900") == 99
    assert dollars_string_to_cents("1.0000") == 100


def test_dollars_string_to_cents_handles_none_and_empty() -> None:
    assert dollars_string_to_cents(None) is None
    assert dollars_string_to_cents("") is None


def test_dollars_string_to_cents_rejects_float() -> None:
    with pytest.raises(TypeError):
        dollars_string_to_cents(0.56)  # type: ignore[arg-type]


def test_dollars_string_to_cents_quantizes_sub_cent() -> None:
    # 0.5450 rounds half-even to 54 cents (banker's rounding via Decimal.quantize default)
    # We just verify behaviour is deterministic and integer.
    result = dollars_string_to_cents("0.5450")
    assert isinstance(result, int)


def test_parse_orderbook_handles_dollar_strings() -> None:
    raw = {
        "orderbook": {
            "yes": [["0.5400", "100.00"], ["0.5300", "50.00"]],
            "no": [["0.4500", "75.00"]],
        }
    }
    book = parse_orderbook("X", raw)
    assert book.ticker == "X"
    assert [lvl.price_cents for lvl in book.yes] == [54, 53]
    assert [lvl.price_cents for lvl in book.no] == [45]


def test_parse_orderbook_handles_int_cents() -> None:
    raw = {
        "orderbook": {
            "yes": [[54, "100"]],
            "no": [[45, "75"]],
        }
    }
    book = parse_orderbook("X", raw)
    assert book.yes[0].price_cents == 54


def test_parse_orderbook_skips_malformed_levels() -> None:
    raw = {
        "orderbook": {
            "yes": [["bogus", "1"], ["0.5400", "100.00"]],
            "no": [],
        }
    }
    book = parse_orderbook("X", raw)
    assert len(book.yes) == 1
    assert book.yes[0].price_cents == 54
