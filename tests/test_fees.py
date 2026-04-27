"""Tests for kalshi_bot.fees.

The fee math is the trust layer for every backtest P&L number, so this
suite is intentionally pedantic.

## What we test

- Input validation (price range, contract sign, type checks).
- Brief's worked example (50¢ → 2 cents/contract under default multiplier).
- Symmetry properties (P and 100-P produce identical fees).
- Monotonicity toward the 50¢ peak (fees grow as price approaches mid).
- Maker = 25% × taker at every price point that doesn't hit a rounding
  edge case (the brief's caveat is honest: at default multiplier=1.0 the
  per-contract maker is always under 0.5 cents and rounds to 0, which is
  itself a documented degeneracy of the round-half-up rule).
- ``fee_for_fill`` dispatch correctness across all three ``fee_type``
  values, including the KXHIGHNY-specific case where ``is_maker`` is
  irrelevant.
- ``SeriesFeeConfig`` invariants enforced at construction.

## What we do NOT test (and why)

- Agreement with Kalshi's actual sub-penny accumulator mechanic. The
  module's docstring and TECHDEBT.md call out that this is a deliberate
  conservative approximation. Once we have a verification trade in
  hand we'll add an empirical test against a captured live fee receipt.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from kalshi_bot.fees import (
    DEFAULT_BASE_RATE,
    MAKER_DISCOUNT,
    SeriesFeeConfig,
    fee_for_fill,
    maker_fee_cents,
    taker_fee_cents,
)


# ===== input validation =====


def test_taker_rejects_price_below_range() -> None:
    with pytest.raises(ValueError, match="price_cents"):
        taker_fee_cents(0, 1)


def test_taker_rejects_price_above_range() -> None:
    with pytest.raises(ValueError, match="price_cents"):
        taker_fee_cents(100, 1)


def test_taker_rejects_zero_contracts() -> None:
    with pytest.raises(ValueError, match="contracts"):
        taker_fee_cents(50, 0)


def test_taker_rejects_negative_contracts() -> None:
    with pytest.raises(ValueError, match="contracts"):
        taker_fee_cents(50, -5)


def test_taker_rejects_non_int_price() -> None:
    with pytest.raises(TypeError, match="price_cents"):
        taker_fee_cents(50.0, 1)  # type: ignore[arg-type]


def test_taker_rejects_bool_price() -> None:
    """bool is a subclass of int in Python — must be explicitly rejected
    so a stray True doesn't silently price as 1¢."""
    with pytest.raises(TypeError, match="price_cents"):
        taker_fee_cents(True, 1)  # type: ignore[arg-type]


def test_taker_rejects_non_int_contracts() -> None:
    with pytest.raises(TypeError, match="contracts"):
        taker_fee_cents(50, 1.0)  # type: ignore[arg-type]


# ===== brief's worked example =====


def test_taker_at_50_cents_per_contract_is_2_cents() -> None:
    """0.07 * 1 * 50 * 50 / 100 = 1.75 cents/contract, round half up → 2."""
    assert taker_fee_cents(50, 1) == 2


def test_taker_scales_linearly_with_contracts() -> None:
    assert taker_fee_cents(50, 100) == 200
    assert taker_fee_cents(50, 1000) == 2000


def test_taker_returns_integer_type() -> None:
    """Money path is integer-only — no Decimal/float leaks."""
    fee = taker_fee_cents(50, 1)
    assert isinstance(fee, int)
    assert not isinstance(fee, bool)


# ===== brief's symmetry assertions =====


def test_taker_fee_at_5_and_95_are_equal() -> None:
    assert taker_fee_cents(5, 1) == taker_fee_cents(95, 1)


def test_taker_fee_at_1_and_99_are_equal_and_round_to_zero() -> None:
    """Per the brief — symmetry near zero. With default multiplier=1.0
    and base_rate=0.07, p=1 gives raw 0.0693 cents/contract → rounds to 0."""
    assert taker_fee_cents(1, 1) == taker_fee_cents(99, 1)
    assert taker_fee_cents(1, 1) == 0


@pytest.mark.parametrize("p", list(range(1, 50)))
def test_taker_fee_symmetric_around_50(p: int) -> None:
    assert taker_fee_cents(p, 1) == taker_fee_cents(100 - p, 1)


@pytest.mark.parametrize("p", list(range(1, 50)))
def test_maker_fee_symmetric_around_50(p: int) -> None:
    assert maker_fee_cents(p, 1) == maker_fee_cents(100 - p, 1)


# ===== monotonicity =====


@pytest.mark.parametrize("p", list(range(1, 50)))
def test_taker_fee_monotonic_increasing_toward_50(p: int) -> None:
    """Per-contract fee at price p (with p < 50) must be ≤ fee at p+1
    (closer to the 50¢ peak of the quadratic)."""
    assert taker_fee_cents(p, 1) <= taker_fee_cents(p + 1, 1)


@pytest.mark.parametrize("p", list(range(50, 99)))
def test_taker_fee_monotonic_decreasing_after_50(p: int) -> None:
    assert taker_fee_cents(p, 1) >= taker_fee_cents(p + 1, 1)


# ===== maker = 25% of taker =====


def test_maker_is_zero_at_default_multiplier_for_all_prices() -> None:
    """At fee_multiplier=1.0 with base_rate=0.07, the per-contract maker
    fee peaks at 0.4375 cents (P=50) and rounds to 0 at every price.
    This is a documented round-half-up rule degeneracy at default rates,
    not a bug. Re-run if the empirical multiplier verification ever
    increases the rate."""
    for p in range(1, 100):
        assert maker_fee_cents(p, 1) == 0


@pytest.mark.parametrize("p", list(range(20, 81)))
def test_maker_within_one_cent_of_quarter_taker_at_high_multiplier(p: int) -> None:
    """At fee_multiplier=20 the per-contract values are large enough that
    rounding doesn't dominate. Maker per-contract should be within 2¢ of
    taker/4 — the round-half-up bound on |4m - t|."""
    t = taker_fee_cents(p, 1, fee_multiplier=20.0)
    m = maker_fee_cents(p, 1, fee_multiplier=20.0)
    assert abs(m * 4 - t) <= 2, (
        f"maker/taker ratio off at p={p}: t={t}, m={m}, 4m={m * 4}"
    )


def test_maker_exactly_quarter_of_taker_at_clean_price() -> None:
    """Pick a (price, multiplier) where both rounded values are exact
    multiples of 4 — the relationship holds bit-for-bit there."""
    # multiplier=8, p=50: per-contract taker raw = 0.07*8*50*50/100 = 14.0 cents,
    # rounds to 14. Maker raw = 14*0.25 = 3.5 cents → rounds half up to 4.
    # 4*4 = 16, taker = 14, so 4m - t = 2 (off by rounding). Pick a cleaner case.
    #
    # multiplier=80, p=50: taker raw = 0.07*80*50*50/100 = 140.0 → 140 cents.
    # maker raw = 140*0.25 = 35.0 → 35 cents. 4*35 = 140 = taker. Exact!
    t = taker_fee_cents(50, 1, fee_multiplier=80.0)
    m = maker_fee_cents(50, 1, fee_multiplier=80.0)
    assert t == 140
    assert m == 35
    assert m * 4 == t


# ===== fee_for_fill dispatch =====


def _cfg(
    fee_type: str,
    *,
    multiplier: float = 1.0,
    base_rate: float = float(DEFAULT_BASE_RATE),
) -> SeriesFeeConfig:
    return SeriesFeeConfig(
        series_ticker="TEST",
        fee_type=fee_type,  # type: ignore[arg-type]
        fee_multiplier=multiplier,
        base_rate=base_rate,
        fetched_at_ms=1_000_000,
        source="test",
    )


def test_fee_for_fill_quadratic_ignores_is_maker() -> None:
    """KXHIGHNY-shaped: fee_type='quadratic' charges the same to both
    makers and takers, so is_maker must not affect the result."""
    cfg = _cfg("quadratic")
    fee_t = fee_for_fill(cfg, price_cents=50, contracts=10, is_maker=False)
    fee_m = fee_for_fill(cfg, price_cents=50, contracts=10, is_maker=True)
    assert fee_t == fee_m
    assert fee_t == taker_fee_cents(50, 10)


def test_fee_for_fill_quadratic_with_maker_fees_applies_discount() -> None:
    """High multiplier so rounding doesn't collapse the maker fee to 0."""
    cfg = _cfg("quadratic_with_maker_fees", multiplier=20.0)
    taker = fee_for_fill(cfg, price_cents=50, contracts=1, is_maker=False)
    maker = fee_for_fill(cfg, price_cents=50, contracts=1, is_maker=True)
    assert maker < taker
    assert taker == taker_fee_cents(50, 1, fee_multiplier=20.0)
    assert maker == maker_fee_cents(50, 1, fee_multiplier=20.0)


def test_fee_for_fill_flat_raises_not_implemented() -> None:
    cfg = _cfg("flat")
    with pytest.raises(NotImplementedError, match="flat"):
        fee_for_fill(cfg, price_cents=50, contracts=1, is_maker=True)


def test_fee_for_fill_validates_price_range() -> None:
    cfg = _cfg("quadratic")
    with pytest.raises(ValueError, match="price_cents"):
        fee_for_fill(cfg, price_cents=0, contracts=1, is_maker=False)


def test_fee_for_fill_validates_contracts() -> None:
    cfg = _cfg("quadratic")
    with pytest.raises(ValueError, match="contracts"):
        fee_for_fill(cfg, price_cents=50, contracts=0, is_maker=False)


# ===== KXHIGHNY-specific scenario =====


def test_kxhighny_b66_5_realistic_fee() -> None:
    """KXHIGHNY uses fee_type='quadratic' with fee_multiplier=1.0
    (confirmed via live API on 2026-04-27). A 10-contract fill at 43¢
    (B66.5's recent ask) charges the same fee whether the fill was
    maker or taker.

    Per-contract: 0.07 * 1 * 43 * 57 / 100 = 1.7157 cents → rounds to 2¢.
    Total for 10 contracts: 20¢.
    """
    cfg = SeriesFeeConfig(
        series_ticker="KXHIGHNY",
        fee_type="quadratic",
        fee_multiplier=1.0,
        base_rate=float(DEFAULT_BASE_RATE),
        fetched_at_ms=1_000_000,
        source="kalshi_rest_v2",
    )
    fee_m = fee_for_fill(cfg, price_cents=43, contracts=10, is_maker=True)
    fee_t = fee_for_fill(cfg, price_cents=43, contracts=10, is_maker=False)
    assert fee_m == fee_t == 20


# ===== SeriesFeeConfig validation =====


def test_series_fee_config_rejects_unknown_fee_type() -> None:
    with pytest.raises(ValueError, match="invalid fee_type"):
        SeriesFeeConfig(
            series_ticker="X",
            fee_type="hyperbolic",  # type: ignore[arg-type]
            fee_multiplier=1.0,
            base_rate=0.07,
            fetched_at_ms=0,
            source="test",
        )


def test_series_fee_config_rejects_negative_multiplier() -> None:
    with pytest.raises(ValueError, match="multiplier"):
        SeriesFeeConfig(
            series_ticker="X",
            fee_type="quadratic",
            fee_multiplier=-0.5,
            base_rate=0.07,
            fetched_at_ms=0,
            source="test",
        )


def test_series_fee_config_rejects_negative_base_rate() -> None:
    with pytest.raises(ValueError, match="base_rate"):
        SeriesFeeConfig(
            series_ticker="X",
            fee_type="quadratic",
            fee_multiplier=1.0,
            base_rate=-0.01,
            fetched_at_ms=0,
            source="test",
        )


def test_series_fee_config_rejects_empty_series_ticker() -> None:
    with pytest.raises(ValueError, match="series_ticker"):
        SeriesFeeConfig(
            series_ticker="",
            fee_type="quadratic",
            fee_multiplier=1.0,
            base_rate=0.07,
            fetched_at_ms=0,
            source="test",
        )


def test_series_fee_config_is_frozen() -> None:
    """Backtest determinism requires immutable config — accidentally
    mutating fee_multiplier mid-run would silently shift fee numbers."""
    import dataclasses

    cfg = _cfg("quadratic")
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.fee_multiplier = 2.0  # type: ignore[misc]


# ===== sanity: module constants =====


def test_default_base_rate_is_seven_percent() -> None:
    """Long-standing public Kalshi rate. Update only after empirical
    verification with a captured live fee receipt."""
    assert DEFAULT_BASE_RATE == Decimal("0.07")


def test_maker_discount_is_quarter() -> None:
    assert MAKER_DISCOUNT == Decimal("0.25")
