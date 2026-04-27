"""Tests for kalshi_bot.backtest.result.

Coverage focuses on determinism — the to_json output must be stable
across invocations of the same data, with sorted keys, rounded floats,
and stringified Decimals. The full byte-for-byte determinism test
on a real run is in step 16; here we check the building blocks.
"""

from __future__ import annotations

import json
from decimal import Decimal

import pytest

from kalshi_bot.backtest.config import BacktestConfig, ThresholdSet
from kalshi_bot.backtest.fills import FillResult
from kalshi_bot.backtest.result import (
    BacktestResult,
    FillRecord,
    IntentRecord,
    SettlementRecord,
    _to_canonical,
    to_json,
)
from kalshi_bot.backtest.thresholds import ClassificationResult
from kalshi_bot.strategy import (
    PortfolioState,
    Position,
    TradeIntent,
)


# ===== _to_canonical primitive handling =====


def test_canonical_passes_through_int_str_bool_none() -> None:
    assert _to_canonical(0) == 0
    assert _to_canonical("hello") == "hello"
    assert _to_canonical(True) is True
    assert _to_canonical(None) is None


def test_canonical_rounds_floats_to_12_decimals() -> None:
    # 1/3 in float is 0.3333333333333333... — round to 12 places.
    assert _to_canonical(1 / 3) == round(1 / 3, 12)


def test_canonical_handles_nan_inf() -> None:
    assert _to_canonical(float("nan")) == "NaN"
    assert _to_canonical(float("inf")) == "Infinity"
    assert _to_canonical(float("-inf")) == "-Infinity"


def test_canonical_stringifies_decimal() -> None:
    assert _to_canonical(Decimal("0.07")) == "0.07"
    assert _to_canonical(Decimal("100.500")) == "100.5"


def test_canonical_recurses_into_lists_and_tuples() -> None:
    assert _to_canonical([1, "a", 1.5]) == [1, "a", 1.5]
    assert _to_canonical((1, 2, 3)) == [1, 2, 3]


def test_canonical_sorts_mapping_keys() -> None:
    out = _to_canonical({"b": 2, "a": 1})
    assert list(out.keys()) == ["a", "b"]


def test_canonical_handles_tuple_keyed_mapping() -> None:
    """positions are keyed by (ticker, side) — tuple keys must
    flatten to deterministic strings."""
    out = _to_canonical({("KXHIGHNY-T1", "yes"): "X"})
    assert list(out.keys()) == ["KXHIGHNY-T1|yes"]


# ===== fixtures =====


def _intent(direction: str = "buy") -> TradeIntent:
    return TradeIntent(
        ticker="KXHIGHNY-26APR27-B66.5",
        side="yes",
        direction=direction,  # type: ignore[arg-type]
        size_contracts=10,
        limit_price_cents=42,
        model_probability=0.55,
        reason="test",
    )


def _classification() -> ClassificationResult:
    return ClassificationResult(
        category="live",
        edge_pp=13.0,
        edge_multiple_of_fees=6.5,
        fee_cents=20,
        live_passed=True,
        shadow_passed=True,
        rejection_reasons=(),
    )


def _fill_result() -> FillResult:
    return FillResult(
        intent=_intent("buy"),
        filled_contracts=5,
        fill_price_cents=42,
        fill_at_ms=1_777_300_000_000,
        fill_event_id=42,
        is_maker=True,
    )


def _config() -> BacktestConfig:
    return BacktestConfig(
        cadence_seconds=60,
        fill_model="pessimistic",
        bankroll_cents=12500,
        max_position_pct_bankroll=0.10,
        max_total_exposure_pct=0.30,
        live_threshold=ThresholdSet(2.0, 5.0, 5, 95),
        shadow_threshold=ThresholdSet(1.2, 2.0, 3, 97),
    )


def _portfolio() -> PortfolioState:
    return PortfolioState(
        cash_cents=12000,
        realized_pnl_cents=300,
        bankroll_cents=12500,
        positions={
            ("KXHIGHNY-26APR27-B66.5", "yes"): Position(
                ticker="KXHIGHNY-26APR27-B66.5",
                side="yes",
                contracts=5,
                cost_basis_cents=210,  # 5 contracts @ 42¢
            ),
        },
    )


def _result() -> BacktestResult:
    return BacktestResult(
        strategy_name="midprice-v0",
        start_ms=1_777_290_000_000,
        end_ms=1_777_310_000_000,
        config=_config(),
        watchlist=("A", "B", "C"),
        intents=(
            IntentRecord(
                tick_now_ms=1_777_300_000_000,
                intent=_intent("buy"),
                classification=_classification(),
                rejection_reason=None,
            ),
        ),
        fills=(
            FillRecord(
                tick_now_ms=1_777_300_000_000,
                intent=_intent("buy"),
                classification=_classification(),
                fill=_fill_result(),
                fee_cents=10,
                is_live=True,
            ),
        ),
        settlements=(
            SettlementRecord(
                settled_at_ms=1_777_309_000_000,
                ticker="KXHIGHNY-26APR27-B66.5",
                side="yes",
                contracts=5,
                cost_basis_cents=210,  # 5 contracts @ 42¢
                settlement_result="yes",
                settlement_value_cents=100,
                realized_pnl_cents=290,  # 500 payout - 210 cost basis
                is_live=True,
            ),
        ),
        final_portfolio=_portfolio(),
    )


# ===== to_json determinism =====


def test_to_json_is_stable_across_calls() -> None:
    """Repeated calls on the same object produce identical strings."""
    r = _result()
    a = to_json(r)
    b = to_json(r)
    assert a == b


def test_to_json_roundtrips_to_valid_json() -> None:
    s = to_json(_result())
    loaded = json.loads(s)
    assert loaded["strategy_name"] == "midprice-v0"
    assert loaded["watchlist"] == ["A", "B", "C"]


def test_to_json_sort_keys_so_ordering_is_canonical() -> None:
    """Construct two PortfolioStates with positions added in different
    orders. JSON output must be identical."""
    s1 = PortfolioState(
        cash_cents=10000,
        realized_pnl_cents=0,
        bankroll_cents=10000,
        positions={
            ("A", "yes"): Position(ticker="A", side="yes", contracts=1,
                                    cost_basis_cents=50),
            ("B", "no"): Position(ticker="B", side="no", contracts=2,
                                   cost_basis_cents=80),
        },
    )
    s2 = PortfolioState(
        cash_cents=10000,
        realized_pnl_cents=0,
        bankroll_cents=10000,
        positions={
            ("B", "no"): Position(ticker="B", side="no", contracts=2,
                                   cost_basis_cents=80),
            ("A", "yes"): Position(ticker="A", side="yes", contracts=1,
                                    cost_basis_cents=50),
        },
    )
    canonical_1 = json.dumps(_to_canonical(s1), sort_keys=True)
    canonical_2 = json.dumps(_to_canonical(s2), sort_keys=True)
    assert canonical_1 == canonical_2


def test_to_json_emits_indented_form_when_requested() -> None:
    s = to_json(_result(), indent=2)
    assert "\n" in s
    assert "  " in s
    # Still valid JSON.
    json.loads(s)


def test_to_json_floats_normalized_for_byte_equality() -> None:
    """Two BacktestResults whose floats differ only in 13th decimal
    place must serialize identically."""
    base = _result()
    # Build a new IntentRecord whose classification has a tiny float diff.
    cls_a = ClassificationResult(
        category="live", edge_pp=12.9999999999998,
        edge_multiple_of_fees=6.5, fee_cents=20,
        live_passed=True, shadow_passed=True,
        rejection_reasons=(),
    )
    cls_b = ClassificationResult(
        category="live", edge_pp=12.9999999999999,
        edge_multiple_of_fees=6.5, fee_cents=20,
        live_passed=True, shadow_passed=True,
        rejection_reasons=(),
    )
    # Both round to 12 decimals → 13.0
    a = base.intents[0]
    intent_a = IntentRecord(tick_now_ms=a.tick_now_ms, intent=a.intent,
                             classification=cls_a, rejection_reason=None)
    intent_b = IntentRecord(tick_now_ms=a.tick_now_ms, intent=a.intent,
                             classification=cls_b, rejection_reason=None)
    j_a = to_json(BacktestResult(
        strategy_name=base.strategy_name, start_ms=base.start_ms,
        end_ms=base.end_ms, config=base.config, watchlist=base.watchlist,
        intents=(intent_a,), fills=base.fills, settlements=base.settlements,
        final_portfolio=base.final_portfolio,
    ))
    j_b = to_json(BacktestResult(
        strategy_name=base.strategy_name, start_ms=base.start_ms,
        end_ms=base.end_ms, config=base.config, watchlist=base.watchlist,
        intents=(intent_b,), fills=base.fills, settlements=base.settlements,
        final_portfolio=base.final_portfolio,
    ))
    assert j_a == j_b


# ===== records are frozen =====


def test_intent_record_is_frozen() -> None:
    import dataclasses

    rec = IntentRecord(
        tick_now_ms=0, intent=_intent("buy"),
        classification=_classification(), rejection_reason=None,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        rec.tick_now_ms = 1  # type: ignore[misc]


def test_backtest_result_is_frozen() -> None:
    import dataclasses

    r = _result()
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.strategy_name = "x"  # type: ignore[misc]
