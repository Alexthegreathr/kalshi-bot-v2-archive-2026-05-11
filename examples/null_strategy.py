"""NullStrategy — the harness's "all-zeros" smoke test.

Returns no intents on every tick. The harness should produce zero
trades, zero P&L, zero fees, zero settlements (since we never hold a
position to be settled). If the report shows anything other than
zeros across the board, the harness has a bug — the e2e test in
``tests/test_null_strategy_e2e.py`` enforces this contract.

This file lives in ``examples/`` (not ``src/``) intentionally: it
exists to test the harness, not to be used as a real strategy.
"""

from __future__ import annotations

from kalshi_bot.strategy import TickContext, TradeIntent


class NullStrategy:
    def name(self) -> str:
        return "NullStrategy"

    def on_tick(self, ctx: TickContext) -> list[TradeIntent]:
        return []
