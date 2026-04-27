"""Pessimistic fill simulator.

For each TradeIntent the harness submits to a tick window
``(intent_time_ms, next_tick_ms]`` and a list of trade events in that
window, this module decides whether the intent fills, and at what
quantity.

## Pessimistic semantics (Phase 3a)

A limit order fills if and only if a real ``trade`` event in the
historical data crosses the limit price during the window. The fill
price is the limit price (no improvement) and the fill quantity is
``min(intent_size, trade.contracts_fp)`` floored to an integer. If the
trade event's contracts is less than the intent size, the rest is
dropped — we do NOT carry the unfilled remainder to the next tick.

## Crossing conditions

Translating each (side, direction) combination to a yes-price test:

  - BUY  YES at L → fills when ``trade.yes_price_cents <= L``
  - SELL YES at L → fills when ``trade.yes_price_cents >= L``
  - BUY  NO  at L → equivalent to "selling YES at (100 - L)";
                    fills when ``trade.yes_price_cents >= (100 - L)``
  - SELL NO  at L → equivalent to "buying YES at (100 - L)";
                    fills when ``trade.yes_price_cents <= (100 - L)``

## Determinism

Trade events are walked in ``(received_at_ms, event_id)`` order. The
first crossing trade triggers the fill. Multiple intents on the same
ticker in the same tick window are filled independently against the
same trade stream — each takes its own first crossing. The harness
guarantees a stable order of intents (the order returned by
``Strategy.on_tick``).

## What this module does NOT do

  - Any maker/taker decision: the pessimistic model means every fill
    is a maker fill; the ``is_maker=True`` stamp is applied here.
  - Any fee math: that's ``kalshi_bot.fees.fee_for_fill``, called by
    the harness using the FillResult and the series fee config.
  - Any threshold filtering: that's ``thresholds.classify_intent``.
  - Any position bookkeeping: the harness applies fills to portfolio.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from kalshi_bot.backtest.replay import TradeEvent
from kalshi_bot.strategy import TradeIntent


@dataclass(frozen=True)
class FillResult:
    """One intent's fill outcome over the tick window.

    ``filled_contracts == 0`` means the intent did not fill in this
    window. The other timing/event fields are set to 0/empty in that
    case — callers should branch on ``filled_contracts``.

    Fill price is always the intent's limit price under the pessimistic
    model. Recorded explicitly so a future optimistic fill model can
    diverge without breaking the result schema.
    """

    intent: TradeIntent
    filled_contracts: int
    fill_price_cents: int
    fill_at_ms: int
    fill_event_id: int
    is_maker: bool

    @property
    def did_fill(self) -> bool:
        return self.filled_contracts > 0


_NO_FILL_FLAGS: dict[str, int | bool] = {
    "filled_contracts": 0,
    "fill_at_ms": 0,
    "fill_event_id": 0,
    "is_maker": True,
}


def simulate_fill(
    intent: TradeIntent,
    *,
    intent_time_ms: int,
    next_tick_ms: int,
    trade_events: Iterable[TradeEvent],
) -> FillResult:
    """Walk trade events in the tick window and find the first crossing.

    ``trade_events`` should be an iterable of all trades on the
    intent's ticker for the surrounding day; this function filters to
    the window itself. Caller may pass in a pre-filtered list — it
    just won't hurt to filter again here.

    Window semantics: ``(intent_time_ms, next_tick_ms]`` — open on the
    left, closed on the right. An intent generated at exactly the same
    millisecond as a trade does NOT fill against that trade (the trade
    happened before the intent was generated, by replay-time ordering).
    """
    is_buy = intent.direction == "buy"
    is_yes = intent.side == "yes"
    L = intent.limit_price_cents

    # Translate to a yes-price predicate.
    if is_yes and is_buy:
        threshold = L
        op = "le"
    elif is_yes and not is_buy:  # sell yes
        threshold = L
        op = "ge"
    elif not is_yes and is_buy:  # buy no
        threshold = 100 - L
        op = "ge"
    else:  # sell no
        threshold = 100 - L
        op = "le"

    # Walk in deterministic order; take the first crossing.
    for ev in sorted(trade_events, key=lambda t: (t.received_at_ms, t.event_id)):
        if ev.ticker != intent.ticker:
            continue
        if not (intent_time_ms < ev.received_at_ms <= next_tick_ms):
            continue
        if op == "le" and ev.yes_price_cents > threshold:
            continue
        if op == "ge" and ev.yes_price_cents < threshold:
            continue
        # Crossing! Fill at limit price; quantity = min(intent, trade).
        # contracts_fp can be fractional in Kalshi; we floor to int.
        trade_int = int(ev.contracts_fp)  # Decimal → int floors toward zero
        fill_qty = min(intent.size_contracts, trade_int)
        if fill_qty <= 0:
            # Trade had zero whole contracts — treat as no crossing
            # for this intent and keep walking.
            continue
        return FillResult(
            intent=intent,
            filled_contracts=fill_qty,
            fill_price_cents=L,
            fill_at_ms=ev.received_at_ms,
            fill_event_id=ev.event_id,
            is_maker=True,
        )

    return FillResult(
        intent=intent,
        filled_contracts=0,
        fill_price_cents=L,
        fill_at_ms=0,
        fill_event_id=0,
        is_maker=True,
    )
