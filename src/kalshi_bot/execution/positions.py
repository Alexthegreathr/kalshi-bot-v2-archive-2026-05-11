"""Fills-derived position computation — Phase 5c.

Replaces the orders-aggregate proxy used in step 5a's reconciliation
(``Executor._compute_local_positions``). The proxy summed
``orders.count`` across non-terminal order rows per ticker, which is
wrong post-settlement and post-partial-fill: an order placed for 5
contracts that filled only 3 still contributed 5 to the proxy; a
fully-settled position whose orders rows are terminal contributed 0
even when fills exist showing a partial position.

This module's answer is unambiguous:

    held_count(ticker, side) = Σ filled_count(ticker, side, action='buy')
                             − Σ settled_count(ticker, side)

The fills table is append-only — fill rows are never decremented or
deleted when contracts settle. The settlements table is the
"consumption ledger" that records how many contracts have been
resolved by Kalshi. Their difference is what we hold.

## Cost basis policy (weighted-average over all fills)

For positions with multiple fills at different prices, the held
cost basis is the weighted average over ALL fills (settled and
held), times the held_count:

    weighted_cost_per_contract = fill_total_cost / filled_count_total
    weighted_cost_basis_cents = round(weighted_cost_per_contract × held_count)

This is FIFO/LIFO-agnostic by construction. Kalshi's settlement
records carry their own ``yes_total_cost_dollars`` /
``no_total_cost_dollars`` which we already use authoritatively for
``realized_pnl_cents``; the weighted-average here is a local
forensics number for status reports and post-trial analysis, not a
halt-check input.

## Settlement-detection lag (intended behavior)

There is an up-to-60s window between a settlement occurring at Kalshi
(T=0) and our next ``detect_and_record_settlements`` poll at the top
of a tick (T+≤60s). During this window:

  - Kalshi reports the position as zero (settled, position closed)
  - Our local fills table still has the buy fills (unchanged)
  - Our local settlements table doesn't yet have the settlement row
  - Therefore ``held_count`` reads as the pre-settlement count

This is INTENDED. Local data is local truth. Capital_unchanged
already fail-closes during the window because the cash-vs-position
identity will detect "extra cash" until ``realized_pnl_cents`` is
updated, which blocks new orders — exactly the safety property we
want. Reaching out to Kalshi inside this computation would create a
second source of truth that could disagree with the local
fills+settlements ledger; we deliberately don't do that.

The position reconciliation that compares local fills-derived counts
against Kalshi-side counts only happens at startup (and via
``reconcile_positions.py``); at those moments
``detect_and_record_settlements`` has just run and the local view is
fresh.

## Void resolution (counts toward settled like yes/no)

A void settlement has ``market_result='void'``,
``revenue_cents ≈ cost_basis_cents``, ``realized_pnl ≈ −fees``.
Kalshi populates ``yes_count_fp`` and ``no_count_fp`` reflecting the
user's holdings at void time. Our settlements table stores
``yes_count`` and ``no_count`` regardless of ``market_result``, so
the SQL aggregation below treats voids identically to yes/no
resolutions — exactly what we want for "is this position closed".
We never delete or mutate fills.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

from kalshi_bot.execution.store import ExecutionStore


Side = Literal["yes", "no"]


class PositionStateInvariantError(RuntimeError):
    """The settled count exceeds the filled count for some (ticker, side).

    This indicates either a bug in our code or data corruption — the
    fills table records what we bought, the settlements table records
    what Kalshi resolved; we can never have resolved more than we
    bought.

    When this fires, fail loudly. The executor catches it at startup
    reconciliation, halts trading, and requires operator
    intervention via ``scripts/reconcile_positions.py``. Do not
    silently compensate or clamp — silent compensation would mask
    the underlying bug forever.

    The message includes per-(ticker, side) breakdowns so the
    operator can immediately see which position triggered the
    invariant and at what numbers.
    """

    def __init__(
        self,
        *,
        violations: list[tuple[str, Side, int, int]],
    ) -> None:
        self.violations = list(violations)
        lines = [
            "PositionStateInvariantError: settled > filled for one or more "
            "(ticker, side) pairs. This should be impossible — investigate "
            "before resuming trading.",
            "",
            "Violations:",
        ]
        for ticker, side, filled, settled in violations:
            lines.append(
                f"  {ticker} side={side}: "
                f"filled_count_total={filled}, "
                f"settled_count_total={settled}, "
                f"delta={filled - settled}"
            )
        lines.append("")
        lines.append(
            "Resolve via: scripts/reconcile_positions.py --interactive"
        )
        super().__init__("\n".join(lines))


@dataclass(frozen=True)
class PositionState:
    """One per-(ticker, side) position summary.

    ``held_count`` is the load-bearing field used by reconciliation
    and the halt-check ctx. The diagnostic fields
    (``filled_count_total``, ``settled_count_total``,
    ``fill_total_cost_cents``) are exposed so the step-7 status
    reporter and ``reconcile_positions.py`` can show "filled −
    settled = held" math directly to the operator.
    """

    ticker: str
    side: Side
    held_count: int
    filled_count_total: int
    settled_count_total: int
    weighted_cost_basis_cents: int
    fill_total_cost_cents: int


def _weighted_cost_basis_cents(
    *, fill_total_cost_cents: int, filled_count_total: int, held_count: int,
) -> int:
    """Round-half-even weighted average × held_count.

    Returns 0 when held_count is 0 (no held cost basis to report) OR
    when filled_count_total is 0 (degenerate case — fills exist but
    every fill has count=0; defensive against pathological data).
    """
    if held_count == 0 or filled_count_total == 0:
        return 0
    # Integer rounding via banker's rounding for parity with the rest
    # of the codebase's money math (matches dollars_string_to_cents).
    # We compute (cost × held) // count first to avoid float drift.
    numerator = fill_total_cost_cents * held_count
    quotient, remainder = divmod(numerator, filled_count_total)
    half = filled_count_total / 2
    if remainder > half:
        return quotient + 1
    if remainder < half:
        return quotient
    # Exactly half — banker's rounding (round to even).
    if quotient % 2 == 0:
        return quotient
    return quotient + 1


def compute_position_states(
    store: ExecutionStore,
) -> list[PositionState]:
    """Aggregate fills + settlements into per-(ticker, side) PositionState.

    Returns one entry per (ticker, side) pair that has at least one
    fill OR one settlement. Settled-down-to-zero positions ARE
    returned with ``held_count=0`` — that's information for the
    forensic record, not noise.

    Raises ``PositionStateInvariantError`` if any (ticker, side) has
    ``settled_count_total > filled_count_total``. This is a sanity
    check that should never fire; when it does, the executor halts
    loudly rather than silently compensating.

    Returns an empty list when no fills or settlements exist (cold
    start).
    """
    raw = store.aggregate_position_data()

    violations: list[tuple[str, Side, int, int]] = []
    states: list[PositionState] = []

    for (ticker, side), agg in sorted(raw.items()):
        filled = int(agg.get("filled_count", 0))
        settled = int(agg.get("settled_count", 0))
        fill_cost = int(agg.get("fill_total_cost", 0))

        if filled == 0 and settled == 0:
            # Defensive — aggregate_position_data should not emit
            # entries with no activity, but if it does, skip them.
            continue

        if settled > filled:
            violations.append((ticker, side, filled, settled))  # type: ignore[arg-type]
            continue

        held = filled - settled
        cost = _weighted_cost_basis_cents(
            fill_total_cost_cents=fill_cost,
            filled_count_total=filled,
            held_count=held,
        )
        states.append(
            PositionState(
                ticker=ticker,
                side=side,  # type: ignore[arg-type]
                held_count=held,
                filled_count_total=filled,
                settled_count_total=settled,
                weighted_cost_basis_cents=cost,
                fill_total_cost_cents=fill_cost,
            )
        )

    if violations:
        raise PositionStateInvariantError(violations=violations)

    return states


def fold_positions_to_ticker_counts(
    states: Iterable[PositionState],
) -> dict[str, int]:
    """Reduce per-(ticker, side) states to {ticker: total_held_count}.

    Sums ``held_count`` across both yes and no sides per ticker.
    Tickers with zero held count across all sides are dropped — a
    closed position has nothing to reconcile against Kalshi, so
    showing it as ``ticker: 0`` would only add noise to mismatch
    diagnostics.

    Used by ``Executor._compute_local_positions`` to preserve the
    existing reconciliation comparison signature
    (``dict[str, int]``) so the rest of the executor's startup-
    reconciliation code doesn't change.
    """
    totals: dict[str, int] = {}
    for s in states:
        totals[s.ticker] = totals.get(s.ticker, 0) + s.held_count
    return {ticker: count for ticker, count in totals.items() if count > 0}


__all__ = [
    "PositionState",
    "PositionStateInvariantError",
    "Side",
    "compute_position_states",
    "fold_positions_to_ticker_counts",
]
