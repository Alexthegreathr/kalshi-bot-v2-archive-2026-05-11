"""Pydantic models for Kalshi REST responses.

Money handling rule: at the boundary, parse Kalshi's decimal-string
prices ("0.5600") into integer cents (56). All internal logic in
later phases works in cents. Floats are NEVER used for money.

Models accept extra fields silently — Kalshi may add fields without
warning, and we don't want a benign extension to crash the bot.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


_DOLLAR_QUANTUM = Decimal("0.01")


def dollars_string_to_cents(raw: str | None) -> int | None:
    """Convert a Kalshi decimal-string price to integer cents.

    Returns None if the input is None or an empty string. Never accepts
    floats — caller must hand us a string straight from the API.

    Examples:
        "0.5600" → 56
        "0.0100" → 1
        "1.0000" → 100
        ""       → None
    """
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise TypeError(
            f"Kalshi prices must be parsed from strings, got {type(raw).__name__}"
        )
    dollars = Decimal(raw)
    cents_decimal = (dollars / _DOLLAR_QUANTUM).quantize(Decimal("1"))
    return int(cents_decimal)


class _KalshiModel(BaseModel):
    """Base model: ignore unknown fields, immutable after construction."""

    model_config = ConfigDict(extra="ignore", frozen=True)


class ExchangeStatus(_KalshiModel):
    """Top-level exchange health flags."""

    exchange_active: bool
    trading_active: bool


class Market(_KalshiModel):
    """A single market summary from /markets or /markets/{ticker}.

    Prices are exposed as integer-cent fields, parsed at construction
    time from the API's decimal strings. Original strings are dropped.
    """

    ticker: str
    event_ticker: str | None = None
    market_type: str | None = None
    status: str | None = None
    yes_sub_title: str | None = None
    no_sub_title: str | None = None

    yes_bid_cents: int | None = Field(default=None)
    yes_ask_cents: int | None = Field(default=None)
    last_price_cents: int | None = Field(default=None)

    volume: str | None = Field(default=None)
    open_interest: str | None = Field(default=None)

    @field_validator("yes_bid_cents", mode="before")
    @classmethod
    def _parse_yes_bid(cls, v: Any, info: Any) -> Any:  # noqa: ANN401 — pydantic
        return _maybe_cents(v)

    @field_validator("yes_ask_cents", mode="before")
    @classmethod
    def _parse_yes_ask(cls, v: Any, info: Any) -> Any:  # noqa: ANN401
        return _maybe_cents(v)

    @field_validator("last_price_cents", mode="before")
    @classmethod
    def _parse_last(cls, v: Any, info: Any) -> Any:  # noqa: ANN401
        return _maybe_cents(v)


def _maybe_cents(v: Any) -> Any:  # noqa: ANN401 — pydantic validator
    """Validator helper: pass through None / int, convert string→cents."""
    if v is None or isinstance(v, int):
        return v
    if isinstance(v, str):
        return dollars_string_to_cents(v)
    return v


class OrderbookLevel(_KalshiModel):
    """One price level on either the yes or no side.

    Stored as (price_cents, contract_count_str). count is left as a
    string for now since Kalshi uses fixed-point strings ("100.00")
    and Phase 1 has no use for the precise quantity beyond display.
    """

    price_cents: int
    count: str


class Orderbook(_KalshiModel):
    """Full orderbook for one market.

    Kalshi returns two arrays: `yes_dollars` (yes bids, best→worst) and
    `no_dollars` (no bids, best→worst). Asks are derived elsewhere if
    needed.
    """

    ticker: str
    yes: list[OrderbookLevel]
    no: list[OrderbookLevel]


class Balance(_KalshiModel):
    """Portfolio cash balance.

    Kalshi returns balance in cents already as an integer field
    (`balance` / `balance_dollars` exist depending on endpoint
    version). We accept both shapes and normalise to cents.
    """

    balance_cents: int
    payout: int | None = None


class Position(_KalshiModel):
    """One position from /portfolio/positions.

    Stored shape is intentionally minimal for Phase 1 — Phase 4 will
    extend with realized/unrealized P&L fields once we need them.
    """

    ticker: str
    position: int
    market_exposure: int | None = None
    realized_pnl: int | None = None


def parse_orderbook(ticker: str, raw: dict[str, Any]) -> Orderbook:
    """Parse a Kalshi orderbook response into our typed shape.

    The API wraps the data under `orderbook` with sub-keys `yes` and
    `no` (each is a list of `[price_string, count_string]`). Levels
    are returned best-first.
    """
    book = raw.get("orderbook") or raw
    yes_levels = _parse_levels(book.get("yes") or book.get("yes_dollars") or [])
    no_levels = _parse_levels(book.get("no") or book.get("no_dollars") or [])
    return Orderbook(ticker=ticker, yes=yes_levels, no=no_levels)


def _parse_levels(raw_levels: list[Any]) -> list[OrderbookLevel]:
    out: list[OrderbookLevel] = []
    for entry in raw_levels:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        price_raw, count_raw = entry[0], entry[1]
        price_cents = _coerce_price_cents(price_raw)
        if price_cents is None:
            continue
        out.append(
            OrderbookLevel(price_cents=price_cents, count=str(count_raw))
        )
    return out


def _coerce_price_cents(raw: Any) -> int | None:
    """Accept either int cents (legacy) or decimal-string dollars (new)."""
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        if "." in raw:
            return dollars_string_to_cents(raw)
        try:
            return int(raw)
        except ValueError:
            return None
    return None


def parse_balance(raw: dict[str, Any]) -> Balance:
    """Parse a /portfolio/balance response into integer cents.

    Kalshi has historically returned `balance` in integer cents and
    in some places `balance_dollars` as a decimal string. Accept both.
    """
    if "balance" in raw and isinstance(raw["balance"], int):
        return Balance(balance_cents=raw["balance"], payout=raw.get("payout"))
    if "balance_dollars" in raw and isinstance(raw["balance_dollars"], str):
        cents = dollars_string_to_cents(raw["balance_dollars"])
        if cents is None:
            raise ValueError("balance_dollars present but unparsable")
        return Balance(balance_cents=cents, payout=raw.get("payout"))
    raise ValueError(
        "Balance response missing both 'balance' and 'balance_dollars'"
    )
