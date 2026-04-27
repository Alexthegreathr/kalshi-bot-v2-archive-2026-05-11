"""Kalshi fee math for the backtest harness.

This module is the trust-layer foundation for any P&L number a backtest
produces. Money flows through it; it must be deterministic and integer-cent.

## Approximation note (also recorded in TECHDEBT.md)

This module implements the BRIEF'S CONSERVATIVE APPROXIMATION:

  per_contract_fee = round_half_up(
      base_rate * fee_multiplier * P * (100 - P) / 100
  )  cents
  total_fee        = per_contract_fee * contracts

Kalshi's actual mechanic (per docs.kalshi.com/getting_started/fee_rounding)
uses sub-penny rounding ($0.0001) plus an accumulator that issues whole-cent
rebates when overpayment exceeds $0.01. The approximation rounds higher per
fill, especially for small fills, so backtest fees are systematically a bit
high relative to real Kalshi. This biases predicted P&L slightly low —
the safer direction for an unproven strategy. Revisit when calibration
shows persistent fee-side error after ~50+ live trades.

## Series-type dispatch

Kalshi defines fee_type at the series level:

  - "quadratic"                  — single fee schedule, no maker/taker
                                    distinction. KXHIGHNY uses this.
  - "quadratic_with_maker_fees"  — taker pays full, maker pays 25%.
  - "flat"                       — not implemented in Phase 3a.

The harness is fee-type-agnostic: it calls ``fee_for_fill(cfg, ...)`` and
this module dispatches. The harness orchestration layer never decides
"this is a maker fee" vs "this is a taker fee" — only the fill simulator
knows whether a specific fill rested before being crossed (maker) or
crossed on arrival (taker), and it stamps that on the Fill before
``fee_for_fill`` sees it. For ``fee_type="quadratic"`` series, the
``is_maker`` argument is ignored.

## Float boundary

``base_rate`` and ``fee_multiplier`` are inherently fractional and arrive
as floats (from configuration / cached series data). They cross into
``Decimal`` at the entry of ``_quadratic_fee_cents`` and never leak back
into the integer-cent money path. This is a one-way valve: fees produce
integers; integers compose into other integers (P&L, bankroll). Ratios
and scores in metrics.py go float, but they never round back into money.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Final, Literal


# Default base rate corresponding to fee_multiplier=1 in Kalshi's quadratic
# schedule. The long-standing public 7% rate. Verify empirically with a
# 1-contract live fill before trusting backtest fee numbers in real money.
# This constant is the *default* used when a SeriesFeeConfig does not
# override; it is NOT hardcoded inside the formula itself.
DEFAULT_BASE_RATE: Final[Decimal] = Decimal("0.07")

# Maker discount factor for series with fee_type='quadratic_with_maker_fees'.
# DOES NOT APPLY to plain 'quadratic' series like KXHIGHNY.
MAKER_DISCOUNT: Final[Decimal] = Decimal("0.25")

FeeType = Literal["quadratic", "quadratic_with_maker_fees", "flat"]
_VALID_FEE_TYPES: Final[frozenset[str]] = frozenset(
    {"quadratic", "quadratic_with_maker_fees", "flat"}
)


@dataclass(frozen=True)
class SeriesFeeConfig:
    """Series-level fee config, cached from Kalshi's /series/{ticker} endpoint.

    Cached in ``data/series_fees_<env>.db`` (populated by
    ``scripts/fetch_series_fees.py`` — built in step 8). The harness
    refuses to backtest a series without a cached config, mirroring the
    settlements-cache discipline.

    Fields:
      - ``series_ticker``: e.g. "KXHIGHNY"
      - ``fee_type``: one of FeeType
      - ``fee_multiplier``: from Kalshi's API (KXHIGHNY uses 1.0)
      - ``base_rate``: default DEFAULT_BASE_RATE; allows empirical override
        if a published-fee verification trade ever shows the assumed 7%
        is wrong
      - ``fetched_at_ms``: when this config was pulled from Kalshi
      - ``source``: how it was obtained (e.g. "kalshi_rest_v2")
    """

    series_ticker: str
    fee_type: FeeType
    fee_multiplier: float
    base_rate: float
    fetched_at_ms: int
    source: str

    def __post_init__(self) -> None:
        if self.fee_type not in _VALID_FEE_TYPES:
            raise ValueError(f"invalid fee_type: {self.fee_type!r}")
        if not self.series_ticker:
            raise ValueError("series_ticker must be non-empty")
        if self.fee_multiplier < 0:
            raise ValueError(
                f"fee_multiplier must be >= 0, got {self.fee_multiplier}"
            )
        if self.base_rate < 0:
            raise ValueError(f"base_rate must be >= 0, got {self.base_rate}")
        if self.fetched_at_ms < 0:
            raise ValueError(
                f"fetched_at_ms must be >= 0, got {self.fetched_at_ms}"
            )


def fee_for_fill(
    cfg: SeriesFeeConfig,
    *,
    price_cents: int,
    contracts: int,
    is_maker: bool,
) -> int:
    """Primary harness-facing fee function.

    Dispatches on ``cfg.fee_type`` so the harness never decides maker/taker
    for series where Kalshi itself doesn't distinguish.

    For ``fee_type="quadratic"``, ``is_maker`` is IGNORED (the schedule is
    flat across maker/taker — a real fact for KXHIGHNY today).

    For ``fee_type="quadratic_with_maker_fees"``, ``is_maker`` selects
    between taker (full) and maker (MAKER_DISCOUNT × taker per contract,
    rounded half-up).

    For ``fee_type="flat"``, raises ``NotImplementedError`` (deferred to
    post-3a).

    Returns integer cents. The ``is_maker`` keyword is required because
    callers must consciously stamp it on each fill rather than accept a
    silent default.
    """
    _validate_fill_inputs(price_cents=price_cents, contracts=contracts)

    multiplier = Decimal(str(cfg.fee_multiplier))
    base_rate = Decimal(str(cfg.base_rate))

    if cfg.fee_type == "quadratic":
        return _quadratic_fee_cents(
            price_cents=price_cents,
            contracts=contracts,
            multiplier=multiplier,
            base_rate=base_rate,
            maker_discount=None,
        )
    if cfg.fee_type == "quadratic_with_maker_fees":
        return _quadratic_fee_cents(
            price_cents=price_cents,
            contracts=contracts,
            multiplier=multiplier,
            base_rate=base_rate,
            maker_discount=MAKER_DISCOUNT if is_maker else None,
        )
    if cfg.fee_type == "flat":
        raise NotImplementedError(
            "fee_type='flat' is not implemented in Phase 3a"
        )
    # Unreachable due to __post_init__ validation, but defensive.
    raise ValueError(f"unhandled fee_type: {cfg.fee_type!r}")


def taker_fee_cents(
    price_cents: int,
    contracts: int,
    *,
    fee_multiplier: float = 1.0,
    base_rate: float = float(DEFAULT_BASE_RATE),
) -> int:
    """Internal helper: full-rate quadratic fee.

    NOT the harness's fee entrypoint — use ``fee_for_fill`` so series
    dispatch happens correctly. This helper exists for direct unit
    testability and as a building block for series that do have a
    maker/taker distinction.
    """
    _validate_fill_inputs(price_cents=price_cents, contracts=contracts)
    return _quadratic_fee_cents(
        price_cents=price_cents,
        contracts=contracts,
        multiplier=Decimal(str(fee_multiplier)),
        base_rate=Decimal(str(base_rate)),
        maker_discount=None,
    )


def maker_fee_cents(
    price_cents: int,
    contracts: int,
    *,
    fee_multiplier: float = 1.0,
    base_rate: float = float(DEFAULT_BASE_RATE),
) -> int:
    """Internal helper: 25%-of-taker maker fee.

    Applicable only to series with ``fee_type="quadratic_with_maker_fees"``.
    Plain ``"quadratic"`` series (e.g. KXHIGHNY) charge a single rate to
    both makers and takers — calling this on such a series would
    overstate any maker discount that doesn't actually exist.

    NOT the harness's fee entrypoint — use ``fee_for_fill``.
    """
    _validate_fill_inputs(price_cents=price_cents, contracts=contracts)
    return _quadratic_fee_cents(
        price_cents=price_cents,
        contracts=contracts,
        multiplier=Decimal(str(fee_multiplier)),
        base_rate=Decimal(str(base_rate)),
        maker_discount=MAKER_DISCOUNT,
    )


def _quadratic_fee_cents(
    *,
    price_cents: int,
    contracts: int,
    multiplier: Decimal,
    base_rate: Decimal,
    maker_discount: Decimal | None,
) -> int:
    """Round-half-up-per-contract quadratic fee.

    Per-contract value (in cents) is

        base_rate * multiplier * P * (100 - P) / 100

    where ``P = price_cents``. An optional maker_discount factor is applied
    before rounding. The result is rounded HALF UP to the nearest cent
    per contract, then multiplied by ``contracts``.
    """
    p = Decimal(price_cents)
    per_contract_raw = base_rate * multiplier * p * (Decimal(100) - p) / Decimal(100)
    if maker_discount is not None:
        per_contract_raw *= maker_discount
    per_contract_cents = int(
        per_contract_raw.quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    )
    return per_contract_cents * contracts


def _validate_fill_inputs(*, price_cents: int, contracts: int) -> None:
    if not isinstance(price_cents, int) or isinstance(price_cents, bool):
        raise TypeError(
            f"price_cents must be int, got {type(price_cents).__name__}"
        )
    if not isinstance(contracts, int) or isinstance(contracts, bool):
        raise TypeError(
            f"contracts must be int, got {type(contracts).__name__}"
        )
    if not (1 <= price_cents <= 99):
        raise ValueError(f"price_cents must be in [1, 99], got {price_cents}")
    if contracts <= 0:
        raise ValueError(f"contracts must be > 0, got {contracts}")
