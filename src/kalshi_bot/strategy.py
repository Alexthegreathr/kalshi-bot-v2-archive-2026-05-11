"""Strategy protocol and value types for the backtest harness.

This module is the public contract between strategies and the harness.
Anything outside this module that wants to write a strategy imports
from here only — never from internals of `backtest/`.

## Type discipline

All value types in this module are ``@dataclass(frozen=True)``. Frozen
dataclasses give us shallow immutability: attribute reassignment after
construction raises ``FrozenInstanceError``. Inner ``Mapping`` values
are still mutable in principle; by convention the harness never mutates
them after handing the ``TickContext`` to the strategy. Strategies must
not mutate them either (this is checked indirectly by the
replay-determinism test in step 16, which would catch any accidental
in-place mutation as a byte-for-byte JSON inequality).

## The lookahead-bias invariant

``TickContext.__post_init__`` enforces that every input field with a
timestamp must be ``< now_ms``. This is a fatal-error invariant per the
brief — a strategy seeing data from ``now_ms`` or later is a bug, not
a warning. Step 16 adds a separate test that constructs a malformed
``TickContext`` and asserts the invariant fires.

The portfolio state is excluded from the timestamp invariant: it
represents the strategy's own derived state as of ``now_ms`` (computed
by the harness from prior fills), not "data observed before ``now_ms``".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Protocol, runtime_checkable


# ===== identifiers =====

Side = Literal["yes", "no"]
"""Side of a Kalshi binary contract."""

Direction = Literal["buy", "sell"]
"""Whether an intent opens a position (buy) or closes one (sell).

A sell is only meaningful if the strategy already holds a position on
the same (ticker, side). The harness rejects sells with no position
to close — see Q7 in PHASE_3A_BRIEF.md and the harness routing in
step 10.
"""


# ===== TradeIntent =====


@dataclass(frozen=True)
class TradeIntent:
    """A strategy's desire to place an order.

    The harness applies threshold filtering (for BUYS only — sells skip
    threshold classification and instead require an existing position
    to close), the fill simulator decides whether the limit price ever
    crosses, and the result is recorded. The strategy never reasons
    about thresholds or fills — only about its own model probability
    and the implied edge vs the market.

    ``model_probability`` is the strategy's estimate that the underlying
    contract resolves YES. For a ``side="no"`` intent, the strategy
    still reports its YES probability — interpretation as a NO bet is
    the harness's job (NO contract pays $1 if YES resolves NO).

    ``direction`` distinguishes opens (buys) from closes (sells). A
    ``sell`` intent only makes sense if the strategy already holds a
    position on the same ``(ticker, side)``; otherwise the harness
    rejects it with ``rejection_reason="no_position_to_close"``. This
    is the brief's intent per Q7, even though the bare TradeIntent
    spec was incomplete on this point.
    """

    ticker: str
    side: Side
    direction: Direction
    size_contracts: int
    limit_price_cents: int
    model_probability: float
    reason: str

    def __post_init__(self) -> None:
        if not self.ticker:
            raise ValueError("ticker must be non-empty")
        if self.side not in ("yes", "no"):
            raise ValueError(f"side must be 'yes' or 'no', got {self.side!r}")
        if self.direction not in ("buy", "sell"):
            raise ValueError(
                f"direction must be 'buy' or 'sell', got {self.direction!r}"
            )
        if not isinstance(self.size_contracts, int) or isinstance(
            self.size_contracts, bool
        ):
            raise TypeError(
                f"size_contracts must be int, got "
                f"{type(self.size_contracts).__name__}"
            )
        if self.size_contracts <= 0:
            raise ValueError(
                f"size_contracts must be > 0, got {self.size_contracts}"
            )
        if not isinstance(self.limit_price_cents, int) or isinstance(
            self.limit_price_cents, bool
        ):
            raise TypeError(
                f"limit_price_cents must be int, got "
                f"{type(self.limit_price_cents).__name__}"
            )
        if not (1 <= self.limit_price_cents <= 99):
            raise ValueError(
                f"limit_price_cents must be in [1, 99], got "
                f"{self.limit_price_cents}"
            )
        if not (0.0 <= self.model_probability <= 1.0):
            raise ValueError(
                f"model_probability must be in [0.0, 1.0], got "
                f"{self.model_probability}"
            )


# ===== MarketState — top-of-book + last trade per ticker =====


@dataclass(frozen=True)
class TickerSnapshot:
    """Top-of-book + last trade observation for one ticker, as of
    ``snapshot_at_ms``.

    Per the Phase 3a design (Q4 in the build brief), only top-of-book
    and last trade are exposed — full L2 reconstruction is deferred.
    See TECHDEBT.md "MarketState in backtest harness is top-of-book only".

    ``yes_bid_cents`` / ``yes_ask_cents`` may be ``None`` when the book
    has no resting order on that side.
    ``last_trade_price_cents`` / ``last_trade_at_ms`` are ``None`` until
    the first trade event is replayed for this ticker.
    """

    ticker: str
    yes_bid_cents: int | None
    yes_ask_cents: int | None
    last_trade_price_cents: int | None
    last_trade_at_ms: int | None
    snapshot_at_ms: int

    def __post_init__(self) -> None:
        if not self.ticker:
            raise ValueError("ticker must be non-empty")
        for field_name in ("yes_bid_cents", "yes_ask_cents", "last_trade_price_cents"):
            v = getattr(self, field_name)
            if v is not None and not (1 <= v <= 99):
                raise ValueError(
                    f"{field_name} must be in [1, 99] or None, got {v}"
                )
        if self.snapshot_at_ms < 0:
            raise ValueError(
                f"snapshot_at_ms must be >= 0, got {self.snapshot_at_ms}"
            )
        if (
            self.last_trade_at_ms is not None
            and self.last_trade_at_ms > self.snapshot_at_ms
        ):
            raise ValueError(
                "last_trade_at_ms cannot be after snapshot_at_ms"
            )

    @property
    def mid_price_cents(self) -> int | None:
        """Integer mid (bid + ask) // 2, or ``None`` if either side is missing."""
        if self.yes_bid_cents is None or self.yes_ask_cents is None:
            return None
        return (self.yes_bid_cents + self.yes_ask_cents) // 2

    @property
    def spread_cents(self) -> int | None:
        """ask - bid, or ``None`` if either side is missing."""
        if self.yes_bid_cents is None or self.yes_ask_cents is None:
            return None
        return self.yes_ask_cents - self.yes_bid_cents


@dataclass(frozen=True)
class MarketState:
    """All watchlist tickers' top-of-book + last-trade state at a tick.

    ``snapshots`` keys are ticker strings; values are ``TickerSnapshot``.
    The harness rebuilds this each tick from events with
    ``received_at < now_ms``.
    """

    snapshots: Mapping[str, TickerSnapshot] = field(default_factory=dict)

    def latest_event_at_ms(self) -> int | None:
        """The latest snapshot timestamp across all tickers, or ``None`` if
        no snapshots present. Used by ``TickContext.__post_init__`` for
        the lookahead invariant."""
        if not self.snapshots:
            return None
        return max(s.snapshot_at_ms for s in self.snapshots.values())


# ===== ForecastState =====

ForecastKey = tuple[str, str, int | None, str]
"""(model, target_date, target_hour, variable). target_hour is None for daily values."""


@dataclass(frozen=True)
class ForecastState:
    """All forecast rows visible at a tick.

    ``forecasts`` is a flat mapping from ``ForecastKey`` to value (°F or
    whatever Open-Meteo returned). The "latest forecast at this tick" is
    represented by ``latest_fetched_at_ms`` — the harness loads only
    rows whose ``fetched_at_ms < now_ms`` and keeps the most recent
    fetch's worth, so a strategy that wants "the most recent ECMWF
    daily-max for date X" looks up the key directly.

    ``latest_fetched_at_ms`` is ``None`` if no forecasts are present
    (e.g., backtest starts before the forecast collector did its first
    fetch). Strategies must handle this case gracefully.

    ``lead_times`` is a parallel mapping from the same ``ForecastKey``
    to the row's ``effective_lead_time_hours``. Phase 3d strategies
    use this to enforce lead-time discipline: a strategy that
    backtests against ~18 h-lead-time data must refuse to act on a
    forecast value whose lead time is wildly different. Live rows
    have computed lead times (target − fetched in NY local time);
    backfilled rows have a fixed 18 h tag from Phase 3c-iii. A value
    of ``None`` means the source row predates the lead-time backfill
    — strategies should treat it as "lead time unknown" and choose
    whether to use it.
    """

    forecasts: Mapping[ForecastKey, float] = field(default_factory=dict)
    lead_times: Mapping[ForecastKey, int | None] = field(default_factory=dict)
    latest_fetched_at_ms: int | None = None

    def __post_init__(self) -> None:
        if (
            self.latest_fetched_at_ms is not None
            and self.latest_fetched_at_ms < 0
        ):
            raise ValueError(
                f"latest_fetched_at_ms must be >= 0, got "
                f"{self.latest_fetched_at_ms}"
            )


# ===== PortfolioState =====


@dataclass(frozen=True)
class Position:
    """One side of one market.

    A strategy holding both a YES and a NO position on the same ticker
    has two ``Position`` records keyed separately. We do not net them
    here — the bookkeeping stays explicit so settlement P&L is easy
    to reason about.

    ``contracts`` is always positive. Going "short YES" on Kalshi is
    achieved by buying NO, which produces a ``side="no"`` position.

    ``cost_basis_cents`` is the sum of all buy-side cash outlays
    (price × contracts) accumulated as the position was extended.
    No "average entry price" is stored or computed internally — that
    introduces an integer-cent floor on every extend, which would
    bias realized P&L on closes. Instead, the harness divides the
    cost basis once at close time:

        portion_closed = cost_basis_cents * closed_contracts // total_contracts
        realized_pnl   = proceeds - portion_closed - fee

    The single floor in ``portion_closed`` is the only rounding;
    closes don't accumulate residue across position extends.
    """

    ticker: str
    side: Side
    contracts: int
    cost_basis_cents: int

    def __post_init__(self) -> None:
        if not self.ticker:
            raise ValueError("ticker must be non-empty")
        if self.side not in ("yes", "no"):
            raise ValueError(f"side must be 'yes' or 'no', got {self.side!r}")
        if self.contracts <= 0:
            raise ValueError(f"contracts must be > 0, got {self.contracts}")
        if self.cost_basis_cents < self.contracts:
            raise ValueError(
                f"cost_basis_cents must be >= contracts (each contract costs "
                f"at least 1¢); got cost_basis_cents={self.cost_basis_cents}, "
                f"contracts={self.contracts}"
            )
        # Implied per-contract average is cost_basis_cents/contracts.
        # It must lie in [1, 99] cents.
        # Lower bound checked via cost_basis_cents >= contracts above.
        # Upper bound: cost_basis_cents <= 99 * contracts.
        if self.cost_basis_cents > 99 * self.contracts:
            raise ValueError(
                f"cost_basis_cents implies avg > 99¢; got "
                f"{self.cost_basis_cents} on {self.contracts} contracts"
            )

    @property
    def implied_avg_entry_price_cents(self) -> int:
        """Reporting-only floor of cost basis ÷ contracts. NEVER use for
        P&L math — that's the bias we eliminated. Use ``cost_basis_cents``
        directly in calculations."""
        return self.cost_basis_cents // self.contracts


@dataclass(frozen=True)
class PortfolioState:
    """The strategy's books as of ``now_ms``.

    Maintained by the harness across ticks: starting from a configured
    bankroll, each fill debits cash and creates/extends a Position;
    each settlement closes positions and credits realized P&L.

    Open positions at ``now_ms`` are unrealized — they are NOT included
    in ``realized_pnl_cents``. End-of-backtest reporting separates open
    from closed.

    Keys in ``positions`` are ``(ticker, side)`` tuples so a YES and NO
    position on the same ticker coexist cleanly.
    """

    cash_cents: int
    realized_pnl_cents: int
    bankroll_cents: int
    positions: Mapping[tuple[str, Side], Position] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.bankroll_cents <= 0:
            raise ValueError(
                f"bankroll_cents must be > 0, got {self.bankroll_cents}"
            )
        # cash_cents and realized_pnl_cents may legitimately be negative
        # (cash drawn down by positions; PnL underwater). No sign check.


# ===== TickContext =====


@dataclass(frozen=True)
class TickContext:
    """Everything a strategy is allowed to see at one tick.

    Constructed by the harness; passed to ``Strategy.on_tick``.

    Lookahead invariant: every input field with an associated timestamp
    must be strictly less than ``now_ms``. The harness's replay layer
    constructs ``MarketState`` and ``ForecastState`` by filtering the
    historical data on this exact bound; ``__post_init__`` re-checks
    here as a defence-in-depth assertion. Constructing a malformed
    ``TickContext`` raises ``ValueError`` immediately.

    The portfolio state is intentionally NOT subject to the timestamp
    invariant — it is the strategy's own derived state as of ``now_ms``,
    not historical observation.
    """

    now_ms: int
    market_state: MarketState
    forecast_state: ForecastState
    portfolio: PortfolioState

    def __post_init__(self) -> None:
        if self.now_ms <= 0:
            raise ValueError(f"now_ms must be > 0, got {self.now_ms}")
        latest_market = self.market_state.latest_event_at_ms()
        if latest_market is not None and latest_market >= self.now_ms:
            raise ValueError(
                f"lookahead-bias violation: market_state contains data at "
                f"ts={latest_market} which is >= now_ms={self.now_ms}"
            )
        if (
            self.forecast_state.latest_fetched_at_ms is not None
            and self.forecast_state.latest_fetched_at_ms >= self.now_ms
        ):
            raise ValueError(
                f"lookahead-bias violation: forecast_state.latest_fetched_at_ms="
                f"{self.forecast_state.latest_fetched_at_ms} >= "
                f"now_ms={self.now_ms}"
            )


# ===== Strategy protocol =====


@runtime_checkable
class Strategy(Protocol):
    """The contract every strategy implements.

    Stateless across ticks: every ``on_tick`` call must be a pure
    function of the ``TickContext`` argument and the strategy's
    constructor arguments. No instance state should persist between
    calls (this is enforced by convention, not by the runtime — the
    replay-determinism test catches accidental state leakage).

    Strategies do NOT see thresholds, fees, fill semantics, or any
    decision-making the harness controls. They produce intents based
    on their own model and let the harness handle everything else.
    """

    def name(self) -> str:
        """Stable identifier for the strategy implementation. Used in
        report filenames and for distinguishing strategies in joint
        reports. Must not change across runs of the same strategy."""
        ...

    def on_tick(self, ctx: TickContext) -> list[TradeIntent]:
        """Return zero or more ``TradeIntent``s for the current tick.

        The harness invokes this once per cadence step. The returned
        list may be empty (e.g., NullStrategy always returns ``[]``).
        Order of intents in the list is preserved by the harness when
        evaluating thresholds and simulating fills, so deterministic
        ordering of intents is part of the strategy's contract.
        """
        ...
