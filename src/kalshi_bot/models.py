"""Pydantic models for Kalshi REST responses.

Money handling rule: at the boundary, parse Kalshi's decimal-string
prices ("0.5600") into integer cents (56). All internal logic in
later phases works in cents. Floats are NEVER used for money.

Models accept extra fields silently — Kalshi may add fields without
warning, and we don't want a benign extension to crash the bot.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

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


OrderSide = Literal["yes", "no"]
OrderAction = Literal["buy", "sell"]
OrderType = Literal["limit", "market"]
OrderStatus = Literal["resting", "canceled", "executed"]


def _maybe_count(v: Any) -> Any:  # noqa: ANN401 — pydantic validator
    """Validator helper for Kalshi's count fields.

    Kalshi returns counts as either integers (legacy `count`) or
    fixed-point decimal strings with 2 decimals (newer `*_fp` fields,
    e.g. "5.00"). Phase 5 only deals in whole contracts, so we coerce
    to int and refuse fractional values rather than rounding silently.
    """
    if v is None or isinstance(v, int):
        return v
    if isinstance(v, str):
        if v == "":
            return None
        d = Decimal(v)
        as_int = d.to_integral_value()
        if as_int != d:
            raise ValueError(
                f"fractional contract count not supported in Phase 5: {v!r}"
            )
        return int(as_int)
    return v


class Order(_KalshiModel):
    """One order from /portfolio/orders or POST /portfolio/orders.

    Prices are exposed as integer cents. Counts are exposed as integers
    (whole contracts only — fractional counts raise at parse time).
    Timestamps are kept as ISO-8601 strings; Phase 5's executor uses
    these only for audit logging, not for control flow, so the cost of
    parsing them into datetime is unjustified here.
    """

    order_id: str
    client_order_id: str | None = None
    ticker: str
    side: OrderSide
    action: OrderAction
    type: OrderType | None = None
    status: OrderStatus

    yes_price_cents: int | None = Field(default=None)
    no_price_cents: int | None = Field(default=None)

    fill_count: int | None = Field(default=None)
    remaining_count: int | None = Field(default=None)
    initial_count: int | None = Field(default=None)

    created_time: str | None = None
    last_update_time: str | None = None
    expiration_time: str | None = None

    @field_validator("yes_price_cents", "no_price_cents", mode="before")
    @classmethod
    def _parse_price(cls, v: Any, info: Any) -> Any:  # noqa: ANN401
        return _maybe_cents(v)

    @field_validator(
        "fill_count", "remaining_count", "initial_count", mode="before"
    )
    @classmethod
    def _parse_count(cls, v: Any, info: Any) -> Any:  # noqa: ANN401
        return _maybe_count(v)


class Fill(_KalshiModel):
    """One user_fills WebSocket message, parsed.

    Field naming intentionally diverges from Kalshi's WS payload to
    match our internal vocabulary: `market_ticker` → `ticker`, `count_fp`
    → `count`, `*_dollars` → `*_cents`, `fee_cost` → `fee_cost_cents`,
    `post_position_fp` → `post_position`.
    """

    trade_id: str
    order_id: str
    client_order_id: str | None = None
    ticker: str
    side: OrderSide
    action: OrderAction
    count: int
    yes_price_cents: int | None = Field(default=None)
    no_price_cents: int | None = Field(default=None)
    is_taker: bool
    fee_cost_cents: int = Field(default=0)
    ts_ms: int
    post_position: int | None = Field(default=None)
    purchased_side: OrderSide | None = None

    @field_validator("yes_price_cents", "no_price_cents", mode="before")
    @classmethod
    def _parse_price(cls, v: Any, info: Any) -> Any:  # noqa: ANN401
        return _maybe_cents(v)

    @field_validator("count", "post_position", mode="before")
    @classmethod
    def _parse_count(cls, v: Any, info: Any) -> Any:  # noqa: ANN401
        return _maybe_count(v)

    @field_validator("fee_cost_cents", mode="before")
    @classmethod
    def _parse_fee(cls, v: Any, info: Any) -> Any:  # noqa: ANN401
        if v is None:
            return 0
        return _maybe_cents(v)


def parse_order(raw: dict[str, Any]) -> Order:
    """Parse a Kalshi order dict into our Order model.

    Handles both shapes Kalshi may return:
      - integer-cent fields (`yes_price`, `no_price`)
      - decimal-string fields (`yes_price_dollars`, `no_price_dollars`)
      - fixed-point count strings (`fill_count_fp`, `remaining_count_fp`,
        `initial_count_fp`) and legacy integer counts.
    """
    mapped = dict(raw)
    if "yes_price_dollars" in mapped:
        mapped.setdefault("yes_price_cents", mapped.pop("yes_price_dollars"))
    elif "yes_price" in mapped and "yes_price_cents" not in mapped:
        mapped["yes_price_cents"] = mapped.pop("yes_price")
    if "no_price_dollars" in mapped:
        mapped.setdefault("no_price_cents", mapped.pop("no_price_dollars"))
    elif "no_price" in mapped and "no_price_cents" not in mapped:
        mapped["no_price_cents"] = mapped.pop("no_price")
    for fp_key, target_key in (
        ("fill_count_fp", "fill_count"),
        ("remaining_count_fp", "remaining_count"),
        ("initial_count_fp", "initial_count"),
    ):
        if fp_key in mapped and target_key not in mapped:
            mapped[target_key] = mapped.pop(fp_key)
    return Order.model_validate(mapped)


def parse_fill(raw: dict[str, Any]) -> Fill:
    """Parse a fill WebSocket payload (the `msg` object) into our Fill model.

    Kalshi's WS uses `market_ticker`, `count_fp`, `yes_price_dollars`,
    `no_price_dollars`, `fee_cost` (decimal string), `ts_ms`,
    `post_position_fp`. Map them onto our internal names at the
    boundary.
    """
    mapped = dict(raw)
    if "market_ticker" in mapped and "ticker" not in mapped:
        mapped["ticker"] = mapped.pop("market_ticker")
    if "count_fp" in mapped and "count" not in mapped:
        mapped["count"] = mapped.pop("count_fp")
    if "yes_price_dollars" in mapped:
        mapped.setdefault("yes_price_cents", mapped.pop("yes_price_dollars"))
    if "no_price_dollars" in mapped:
        mapped.setdefault("no_price_cents", mapped.pop("no_price_dollars"))
    if "fee_cost" in mapped and "fee_cost_cents" not in mapped:
        mapped["fee_cost_cents"] = mapped.pop("fee_cost")
    if "post_position_fp" in mapped and "post_position" not in mapped:
        mapped["post_position"] = mapped.pop("post_position_fp")
    if "ts" in mapped and "ts_ms" not in mapped:
        # Legacy seconds-resolution field; convert to ms for parity.
        ts = mapped.pop("ts")
        if isinstance(ts, int):
            mapped["ts_ms"] = ts * 1000
    return Fill.model_validate(mapped)


MarketResult = Literal["yes", "no", "scalar", "void"]


class Settlement(_KalshiModel):
    """One row from GET /portfolio/settlements.

    Field naming mirrors Kalshi's payload but normalised to integer
    cents for money fields and integer contracts for counts. The raw
    decimal-string and fixed-point values are converted at parse time
    via the parser below; do not construct Settlement directly from
    Kalshi's wire format — use parse_settlement_record.

    Fields documented as nullable per Kalshi's schema:
      - ``value`` is the per-contract payout for binary markets;
        scalar markets may not populate it.
      - ``settled_at_ms`` is derived from Kalshi's ``settled_time`` ISO
        string at parse time. We normalise to milliseconds for parity
        with all other timestamps in the codebase.
    """

    ticker: str
    event_ticker: str
    market_result: MarketResult
    yes_count: int
    no_count: int
    yes_cost_basis_cents: int
    no_cost_basis_cents: int
    revenue_cents: int
    fee_cost_cents: int
    settled_at_ms: int
    value_cents: int | None = None


def parse_settlement_record(raw: dict[str, Any]) -> Settlement:
    """Parse one Kalshi /portfolio/settlements record into our Settlement
    model.

    Wire-format quirks handled here:
      - Counts arrive as fixed-point strings (``yes_count_fp``,
        ``no_count_fp``); converted to int via ``_maybe_count``.
      - Cost basis arrives as decimal-string dollars
        (``yes_total_cost_dollars``, ``no_total_cost_dollars``);
        converted to cents via ``dollars_string_to_cents``.
      - ``revenue`` arrives as integer cents — pass through.
      - ``fee_cost`` arrives as decimal-string dollars; convert.
      - ``settled_time`` arrives as ISO 8601 string; convert to
        milliseconds. Both UTC ('Z' suffix) and timezone-aware
        formats are accepted.
      - ``value`` may be absent or null (scalar markets); None passes
        through.
    """
    from datetime import datetime, timezone

    yes_count = _maybe_count(raw.get("yes_count_fp", 0)) or 0
    no_count = _maybe_count(raw.get("no_count_fp", 0)) or 0

    yes_cost = dollars_string_to_cents(raw.get("yes_total_cost_dollars")) or 0
    no_cost = dollars_string_to_cents(raw.get("no_total_cost_dollars")) or 0
    fee_cost = dollars_string_to_cents(raw.get("fee_cost")) or 0

    revenue = raw.get("revenue", 0)
    if not isinstance(revenue, int):
        raise ValueError(
            f"settlement.revenue must be integer cents, got "
            f"{type(revenue).__name__}: {revenue!r}"
        )

    settled_time = raw.get("settled_time")
    if not isinstance(settled_time, str) or not settled_time:
        raise ValueError(
            f"settlement.settled_time must be a non-empty ISO 8601 string, "
            f"got {settled_time!r}"
        )
    iso = settled_time.replace("Z", "+00:00")
    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    settled_at_ms = int(dt.timestamp() * 1000)

    value_raw = raw.get("value")
    value_cents: int | None
    if value_raw is None:
        value_cents = None
    elif isinstance(value_raw, int):
        value_cents = value_raw
    else:
        raise ValueError(
            f"settlement.value must be integer cents or null, got "
            f"{type(value_raw).__name__}: {value_raw!r}"
        )

    return Settlement(
        ticker=str(raw["ticker"]),
        event_ticker=str(raw.get("event_ticker", "")),
        market_result=raw["market_result"],
        yes_count=int(yes_count),
        no_count=int(no_count),
        yes_cost_basis_cents=int(yes_cost),
        no_cost_basis_cents=int(no_cost),
        revenue_cents=revenue,
        fee_cost_cents=int(fee_cost),
        settled_at_ms=settled_at_ms,
        value_cents=value_cents,
    )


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
