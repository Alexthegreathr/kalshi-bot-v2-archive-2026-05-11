"""Tests for kalshi_bot.backtest.thresholds.classify_intent.

Coverage:
  - Edge math is side-aware (YES vs NO produce correct sign on edge)
  - Edge-multiple-of-fees handles fee=0 edge cases (0/0, edge>0/0)
  - Each threshold dimension catches its own rejection
  - Live/shadow coherence — same intent classified consistently
  - Rejection reasons are populated for the right category
"""

from __future__ import annotations

import math

import pytest

from kalshi_bot.backtest.config import ThresholdSet
from kalshi_bot.backtest.thresholds import (
    ClassificationResult,
    classify_intent,
)
from kalshi_bot.fees import SeriesFeeConfig
from kalshi_bot.strategy import TradeIntent


# ===== fixtures =====


def _kxhighny_cfg() -> SeriesFeeConfig:
    return SeriesFeeConfig(
        series_ticker="KXHIGHNY",
        fee_type="quadratic",
        fee_multiplier=1.0,
        base_rate=0.07,
        fetched_at_ms=1_000_000,
        source="test",
    )


def _live() -> ThresholdSet:
    return ThresholdSet(
        min_edge_multiple_of_fees=2.0,
        min_edge_pp=5.0,
        price_min_cents=5,
        price_max_cents=95,
    )


def _shadow() -> ThresholdSet:
    return ThresholdSet(
        min_edge_multiple_of_fees=1.2,
        min_edge_pp=2.0,
        price_min_cents=3,
        price_max_cents=97,
    )


def _intent(
    side: str = "yes",
    *,
    direction: str = "buy",
    price: int = 40,
    size: int = 10,
    prob: float = 0.55,
    ticker: str = "KXHIGHNY-26APR27-B66.5",
) -> TradeIntent:
    return TradeIntent(
        ticker=ticker,
        side=side,  # type: ignore[arg-type]
        direction=direction,  # type: ignore[arg-type]
        size_contracts=size,
        limit_price_cents=price,
        model_probability=prob,
        reason="test",
    )


def _classify(intent: TradeIntent) -> ClassificationResult:
    return classify_intent(
        intent,
        fee_cfg=_kxhighny_cfg(),
        live_threshold=_live(),
        shadow_threshold=_shadow(),
    )


# ===== edge math: YES vs NO =====


def test_yes_intent_edge_is_prob_minus_price() -> None:
    """YES at 40¢ with model_prob=0.55 → edge = 55 − 40 = 15 pp."""
    r = _classify(_intent("yes", price=40, prob=0.55))
    assert r.edge_pp == pytest.approx(15.0)


def test_no_intent_edge_is_one_minus_prob_minus_price() -> None:
    """NO at 40¢ with model_prob=0.30 → NO prob = 70%, edge = 70 − 40 = 30 pp."""
    r = _classify(_intent("no", price=40, prob=0.30))
    assert r.edge_pp == pytest.approx(30.0)


def test_yes_intent_negative_edge() -> None:
    """YES at 60¢ with model_prob=0.40 → edge = 40 − 60 = −20 pp."""
    r = _classify(_intent("yes", price=60, prob=0.40))
    assert r.edge_pp == pytest.approx(-20.0)
    assert r.category == "rejected"


# ===== full classification: live, shadow, rejected =====


def test_live_classification_strong_edge() -> None:
    """YES at 40¢ with prob=0.55 → 15 pp edge, well over live's 5 pp.
    Fee at 40¢/10 contracts: per-contract raw = 0.07*40*60/100 = 1.68 →
    rounds to 2¢/contract → 20¢ total. Expected gain = 15*10 = 150¢.
    Multiple = 150/20 = 7.5, well over live's 2.0."""
    r = _classify(_intent("yes", price=40, size=10, prob=0.55))
    assert r.category == "live"
    assert r.live_passed is True
    assert r.shadow_passed is True
    assert r.rejection_reasons == ()
    assert r.fee_cents == 20
    assert r.edge_multiple_of_fees == pytest.approx(7.5)


def test_shadow_only_marginal_edge() -> None:
    """3 pp edge at 50¢/10 contracts. Fee = 20¢. Expected gain = 30¢.
    Multiple = 1.5. Passes shadow (2 pp + 1.2 mult), fails live (5 pp)."""
    r = _classify(_intent("yes", price=50, size=10, prob=0.53))
    assert r.category == "shadow_only"
    assert r.live_passed is False
    assert r.shadow_passed is True
    # Rejection reasons captured against live threshold
    assert any("min_edge_pp" in s for s in r.rejection_reasons)


def test_rejected_below_shadow_threshold() -> None:
    """1 pp edge — fails even shadow's 2 pp threshold."""
    r = _classify(_intent("yes", price=50, size=10, prob=0.51))
    assert r.category == "rejected"
    assert r.live_passed is False
    assert r.shadow_passed is False
    assert any("min_edge_pp" in s for s in r.rejection_reasons)


def test_rejected_below_price_min_cents() -> None:
    """Price 1¢ — below shadow's price_min=3, also below live's price_min=5."""
    r = _classify(_intent("yes", price=1, size=10, prob=0.99))
    assert r.category == "rejected"
    assert any("price_min_cents" in s for s in r.rejection_reasons)


def test_rejected_above_price_max_cents() -> None:
    """Price 98¢ — above shadow's price_max=97."""
    r = _classify(_intent("yes", price=98, size=10, prob=1.0))
    assert r.category == "rejected"
    assert any("price_max_cents" in s for s in r.rejection_reasons)


def test_shadow_only_when_price_outside_live_window_but_inside_shadow() -> None:
    """Price 4¢ — inside shadow [3, 97] but outside live [5, 95].
    Need enough edge to pass shadow's other dimensions."""
    r = _classify(_intent("yes", price=4, size=20, prob=0.60))
    # edge = 60-4 = 56 pp, very strong; price disqualifies live only.
    assert r.category == "shadow_only"
    assert any("price_min_cents" in s for s in r.rejection_reasons)


# ===== edge-multiple-of-fees mechanic =====


def test_edge_multiple_with_zero_fee_and_positive_edge_is_inf() -> None:
    """A near-tail price (1¢ or 99¢) generates 0 fee under round-half-up
    at default multiplier. With positive edge the ratio becomes inf —
    must not crash and must classify as passing the multiple check."""
    # YES at 4¢ with prob=0.10 → edge = 10-4 = 6 pp; fee at 4¢ rounds to 0.
    # We use 4¢ to stay in shadow's price window [3, 97].
    r = _classify(_intent("yes", price=4, size=1, prob=0.10))
    assert r.fee_cents == 0
    assert math.isinf(r.edge_multiple_of_fees)
    assert r.edge_multiple_of_fees > 0


def test_edge_multiple_with_zero_fee_and_zero_edge_is_zero() -> None:
    """Both numerator and denominator zero → 0.0 by convention."""
    # YES at 5¢ with prob=0.05 → edge = 5-5 = 0 pp; fee at 5¢ rounds to 0.
    r = _classify(_intent("yes", price=5, size=1, prob=0.05))
    assert r.fee_cents == 0
    assert r.edge_pp == pytest.approx(0.0)
    assert r.edge_multiple_of_fees == 0.0
    assert r.category == "rejected"


# ===== rejection reasons aggregate =====


def test_multiple_rejection_reasons_recorded() -> None:
    """An intent that fails multiple dimensions of the shadow threshold
    accumulates one reason per failed dimension, in deterministic order."""
    # 1¢ price (below shadow's 3¢ min) + 0.5 pp edge (below shadow's 2 pp).
    r = _classify(_intent("yes", price=1, size=1, prob=0.015))
    assert r.category == "rejected"
    # At least the price + edge reasons; multiple may or may not appear
    # depending on whether fee_cents is 0 (it is at 1¢).
    reason_kinds = {
        "min_edge_pp": any("min_edge_pp" in s for s in r.rejection_reasons),
        "price_min_cents": any(
            "price_min_cents" in s for s in r.rejection_reasons
        ),
    }
    assert reason_kinds["min_edge_pp"]
    assert reason_kinds["price_min_cents"]


# ===== fee comes from SeriesFeeConfig dispatch =====


def test_uses_quadratic_fee_dispatch_for_kxhighny() -> None:
    """KXHIGHNY's fee_type='quadratic' → no maker discount even though
    classify_intent passes is_maker=True. The dispatch in fees.py
    handles this; we verify the resulting fee matches taker rate."""
    intent = _intent("yes", price=50, size=10, prob=0.55)
    r = _classify(intent)
    # 0.07 * 1 * 50 * 50 / 100 = 1.75 cents/contract → rounds to 2.
    # 10 contracts → 20 cents.
    assert r.fee_cents == 20


def test_classification_result_is_frozen() -> None:
    import dataclasses

    r = _classify(_intent("yes", price=40, size=10, prob=0.55))
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.category = "rejected"  # type: ignore[misc]


def test_classify_rejects_sell_intent() -> None:
    """Sells bypass threshold classification — caller must route them
    to the position-close path. This guard catches accidental misuse."""
    sell = _intent("yes", direction="sell", price=40, size=10, prob=0.55)
    with pytest.raises(ValueError, match="direction='buy'"):
        _classify(sell)
