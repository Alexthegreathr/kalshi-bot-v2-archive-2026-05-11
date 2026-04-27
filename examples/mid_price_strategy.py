"""MidPriceStrategy — deliberately-bad strategy used to exercise the
harness's order placement, fill simulation, and fee math end-to-end.

For each watchlist ticker, on every tick:

  - If yes_ask − yes_bid >= 4¢ AND mid ∈ [5, 95]:
      - Emit a BUY YES at (mid − 1) for 1 contract
      - Emit a SELL YES at (mid + 1) for 1 contract
      - model_probability = mid / 100
  - Otherwise emit nothing for this ticker

This is NOT a real strategy. It has no edge thesis — the
``model_probability = mid_price / 100`` assertion is just "the market
is right", which collapses the edge to zero by definition. Calibration
should look roughly flat and net P&L should be slightly negative
from fees.

The strategy lives in ``examples/`` (not ``src/``) by design — it
exists to test the harness, not to be used in real trading.

## What it exercises in the harness

  - BUY intent → threshold classification → fill simulation →
    portfolio update path
  - SELL intent on first tick (no position yet) →
    'no_position_to_close' rejection path
  - SELL intent on subsequent ticks (position exists) → bypass
    threshold → fill simulation → position-reduce path
  - Settlements while holding open positions → SettlementRecord
    emission (per the harness module docstring's settlement-emission
    contract — verified by the e2e test in
    ``tests/test_mid_price_strategy_e2e.py``)
"""

from __future__ import annotations

from kalshi_bot.strategy import TickContext, TradeIntent


_MIN_SPREAD_CENTS: int = 4
_MID_RANGE: tuple[int, int] = (5, 95)


class MidPriceStrategy:
    def name(self) -> str:
        return "MidPriceStrategy"

    def on_tick(self, ctx: TickContext) -> list[TradeIntent]:
        intents: list[TradeIntent] = []
        # Iterate in sorted ticker order so the harness's deterministic
        # intent-list ordering doesn't depend on Python dict iteration
        # order (it shouldn't with insertion-order dicts, but explicit
        # is better than implicit for the determinism test).
        for ticker in sorted(ctx.market_state.snapshots.keys()):
            snap = ctx.market_state.snapshots[ticker]
            spread = snap.spread_cents
            mid = snap.mid_price_cents
            if spread is None or mid is None:
                continue
            if spread < _MIN_SPREAD_CENTS:
                continue
            if not (_MID_RANGE[0] <= mid <= _MID_RANGE[1]):
                continue
            prob = mid / 100.0
            buy_price = mid - 1
            sell_price = mid + 1
            # Defensive: stay inside [1, 99] price range. If mid is at
            # the edge the spread filter and mid range usually keep
            # us safe, but cap explicitly.
            if not (1 <= buy_price <= 99 and 1 <= sell_price <= 99):
                continue
            intents.append(TradeIntent(
                ticker=ticker,
                side="yes",
                direction="buy",
                size_contracts=1,
                limit_price_cents=buy_price,
                model_probability=prob,
                reason=f"midprice buy mid={mid} spread={spread}",
            ))
            intents.append(TradeIntent(
                ticker=ticker,
                side="yes",
                direction="sell",
                size_contracts=1,
                limit_price_cents=sell_price,
                model_probability=prob,
                reason=f"midprice sell mid={mid} spread={spread}",
            ))
        return intents
