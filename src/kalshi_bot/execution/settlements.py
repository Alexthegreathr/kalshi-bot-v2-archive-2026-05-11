"""Settlement detection and recording — Phase 5b.

This module is the source of truth for "what positions closed and at
what payout". It uses Kalshi's ``/portfolio/settlements`` endpoint as
the authoritative data source. WebSocket-based settlement detection
(``market_positions`` channel) is a future accelerator that can layer
on top of this REST path without architectural change; for the trial,
REST polling at startup and at the top of each tick is sufficient and
strictly correct.

## Realized P&L computation

  ``realized_pnl_cents = revenue_cents - cost_basis_cents - fees_cents``

This works correctly for binary (yes/no) markets, which is all
KXHIGHNY produces. For scalar markets, the computation is
mathematically the same but the meaning of ``revenue`` is "total
payout based on realized scalar value" rather than "binary win/loss".
Extending this module to scalar markets would require additional
documentation but no algorithmic change.

## Cost-basis policy

ALWAYS trust Kalshi's ``yes_total_cost_dollars +
no_total_cost_dollars`` for ``cost_basis_cents``. Our local fills
computation may differ for legitimate reasons (rounding accumulation,
fee calc differences, partial-fill timing); Kalshi's number is
authoritative because Kalshi controls actual cash flow. When a
non-zero discrepancy is detected between Kalshi's reported cost basis
and our local fills sum for the same ticker, log a lifecycle row so
post-trial review can answer "do discrepancies trend toward zero or
accumulate?". Over-logging is intentional during the trial.

**Trust-policy implication.** Because ``realized_pnl_cents`` is
computed from Kalshi's cost basis (not our local fills sum), the
cost-basis discrepancy lifecycle entries are the ONLY signal that
our internal accounting is drifting from Kalshi's. **Symmetric
noise** in those entries (deltas distributed around zero, no clear
direction) is acceptable rounding drift. **Systematic accumulation**
in one direction (e.g., our local sum is consistently ≤ Kalshi's by
a growing margin) is a real bug — likely a missing fill, a wrong
side classification, or a fee-attribution error — and warrants
investigation BEFORE scaling capital beyond the $150 trial. The
step-9 24-hour demo report includes a count and magnitude
distribution of these entries as a first-class metric so this
signal isn't buried.

## Idempotency

The composite key ``(ticker, event_ticker, settled_at_ms)`` enforced
by the schema means duplicate inserts are safe. The watermark
returned by ``ExecutionStore.latest_settled_at_ms`` is purely a
polling efficiency tool — it filters the API request via ``min_ts``
but the composite UNIQUE handles dedup. A future "optimization" that
adds a local ``WHERE settled_at_ms > watermark`` filter would silently
skip backfilled settlements; do not add such a filter. The
``test_stale_watermark_settlement_still_ingested_via_composite_key``
test pins this invariant.

## Rate limits

Kalshi Basic tier provides 200 read tokens/sec with typical 10
tokens/req → ~20 requests/sec. Our normal-tick poll is one request
returning 0–1 records; catch-up after 30-day downtime fits in a
single 1000-record page at our scale. No inter-page delay added; if
a 429 ever hits mid-pagination the existing no-retry policy surfaces
it as KalshiAPIError, the next tick re-polls from the same watermark,
and composite-key idempotency handles any overlap.
"""

from __future__ import annotations

import json
import logging
from contextlib import closing
from dataclasses import dataclass

from kalshi_bot.client import KalshiClient
from kalshi_bot.execution.store import ExecutionStore
from kalshi_bot.models import Settlement


_LOG = logging.getLogger("kalshi_bot.execution.settlements")


# Page size for /portfolio/settlements pagination. 1000 is the
# documented maximum; a single page covers ~30 days of KXHIGHNY at
# our scale, so the catch-up-after-downtime case rarely needs more
# than one round-trip. Settable from tests for paging coverage.
DEFAULT_SETTLEMENTS_PAGE_LIMIT = 1000


@dataclass(frozen=True)
class SettlementsDetectionResult:
    """Summary of one ``detect_and_record_settlements`` call.

    Used by the executor's halt-check loop to log a lifecycle row
    summarising what was ingested at each tick. ``new_count`` is
    typically 0 (no new settlements since last poll); a non-zero
    value during a normal tick means a market just settled.
    """

    new_count: int
    duplicates_skipped: int
    pages_fetched: int
    cost_basis_discrepancies: int


# ----- pure functions -----


def compute_realized_pnl_cents(
    *,
    revenue_cents: int,
    cost_basis_cents: int,
    fees_cents: int,
) -> int:
    """Authoritative formula. Stored at insert time, never recomputed.

    Identity: actual_balance = starting + Σrealized_pnl - Σunsettled_cost
    when fees are accounted for separately by the capital_unchanged
    halt check (which subtracts ``sum_fees_paid_cents`` independently).
    """
    return revenue_cents - cost_basis_cents - fees_cents


def settlement_composite_key(s: Settlement) -> tuple[str, str, int]:
    """The natural unique key for a settlement record.

    Kalshi's API does not expose a unique settlement event ID; this
    composite (ticker, event_ticker, settled_at_ms) is the closest
    natural unique identifier. Used for idempotency at the DB layer
    via the schema's UNIQUE constraint and (occasionally) for log
    correlation in this module.
    """
    return (s.ticker, s.event_ticker, s.settled_at_ms)


def watermark_min_ts_seconds(latest_settled_at_ms: int | None) -> int | None:
    """Convert the local watermark (ms) to Kalshi's API parameter (sec).

    Kalshi's ``/portfolio/settlements`` ``min_ts`` is documented as
    Unix seconds. The watermark is stored in our local schema as ms
    for parity with all other timestamps. Returns None on cold start
    so the API returns the full history.

    ============================================================
    THE -1 SECOND ADJUSTMENT BELOW IS LOAD-BEARING. DO NOT REMOVE.
    ============================================================
    Kalshi's ``min_ts`` semantics are not explicitly documented as
    inclusive vs. exclusive. If a settlement occurs at exactly the
    watermark second and ``min_ts`` is exclusive, sending
    ``min_ts == watermark_seconds`` would skip that settlement
    forever. Subtracting 1 second guarantees the boundary record is
    re-fetched on the next poll, and the composite-key UNIQUE
    constraint on the ``settlements`` table handles the resulting
    duplicate cheaply (one extra ``record_settlement`` call returning
    False).

    A future reader may be tempted to "clean this up" as defensive
    over-engineering. It is not — it prevents a silent miss of any
    settlement landing on a whole-second boundary that coincides
    with the previous poll's watermark. ``test_watermark_min_ts_
    seconds_subtracts_one_for_inclusivity`` and
    ``test_stale_watermark_settlement_still_ingested_via_composite_
    key`` pin this together.
    """
    if latest_settled_at_ms is None:
        return None
    floor_seconds = latest_settled_at_ms // 1000
    return max(0, floor_seconds - 1)


# ----- orchestrator -----


def detect_and_record_settlements(
    *,
    client: KalshiClient,
    store: ExecutionStore,
    page_limit: int = DEFAULT_SETTLEMENTS_PAGE_LIMIT,
) -> SettlementsDetectionResult:
    """Poll Kalshi for new settlements since the local watermark and
    record each one idempotently.

    Called by the executor at startup (once) and at the top of each
    halt-check evaluation. Pure REST — no WebSocket. Idempotent
    across retries: the composite UNIQUE key handles overlap, so
    calling this twice in succession against the same Kalshi state
    produces the same local table.

    On any KalshiAPIError raised from the client, the exception
    propagates to the caller. The executor's existing no-retry policy
    means the surrounding tick re-attempts on the next cadence
    boundary. Composite-key idempotency means partial pagination
    progress is safe — already-inserted rows on the next attempt
    return ``False`` from ``record_settlement`` and are counted as
    duplicates_skipped, not re-inserted.
    """
    latest_local = store.latest_settled_at_ms()
    min_ts = watermark_min_ts_seconds(latest_local)

    new_count = 0
    duplicates_skipped = 0
    pages_fetched = 0
    cost_basis_discrepancies = 0
    cursor: str | None = None

    while True:
        page, next_cursor = client.get_settlements(
            min_ts=min_ts,
            limit=page_limit,
            cursor=cursor,
        )
        pages_fetched += 1
        for settlement in page:
            inserted, discrepancy_logged = _record_one(
                settlement=settlement, store=store,
            )
            if inserted:
                new_count += 1
            else:
                duplicates_skipped += 1
            if discrepancy_logged:
                cost_basis_discrepancies += 1
        if not next_cursor:
            break
        cursor = next_cursor

    return SettlementsDetectionResult(
        new_count=new_count,
        duplicates_skipped=duplicates_skipped,
        pages_fetched=pages_fetched,
        cost_basis_discrepancies=cost_basis_discrepancies,
    )


def _record_one(
    *,
    settlement: Settlement,
    store: ExecutionStore,
) -> tuple[bool, bool]:
    """Insert one settlement, computing realized_pnl from Kalshi's
    authoritative cost basis. Returns (inserted, discrepancy_logged).

    Cost-basis policy: trust Kalshi's number for the canonical
    ``cost_basis_cents``. Compare against our local fills sum for
    the same ticker; log a lifecycle row for any non-zero delta so
    post-trial analysis can answer the "drift toward zero or
    accumulate?" question.
    """
    cost_basis_cents = (
        settlement.yes_cost_basis_cents + settlement.no_cost_basis_cents
    )
    realized_pnl_cents = compute_realized_pnl_cents(
        revenue_cents=settlement.revenue_cents,
        cost_basis_cents=cost_basis_cents,
        fees_cents=settlement.fee_cost_cents,
    )

    raw_payload = {
        "ticker": settlement.ticker,
        "event_ticker": settlement.event_ticker,
        "market_result": settlement.market_result,
        "yes_count": settlement.yes_count,
        "no_count": settlement.no_count,
        "yes_cost_basis_cents": settlement.yes_cost_basis_cents,
        "no_cost_basis_cents": settlement.no_cost_basis_cents,
        "revenue_cents": settlement.revenue_cents,
        "fee_cost_cents": settlement.fee_cost_cents,
        "settled_at_ms": settlement.settled_at_ms,
        "value_cents": settlement.value_cents,
    }

    inserted = store.record_settlement(
        ticker=settlement.ticker,
        event_ticker=settlement.event_ticker,
        market_result=settlement.market_result,
        settled_at_ms=settlement.settled_at_ms,
        yes_count=settlement.yes_count,
        no_count=settlement.no_count,
        cost_basis_cents=cost_basis_cents,
        revenue_cents=settlement.revenue_cents,
        fee_cost_cents=settlement.fee_cost_cents,
        realized_pnl_cents=realized_pnl_cents,
        raw_payload_json=json.dumps(raw_payload, sort_keys=True),
    )

    discrepancy_logged = False
    if inserted:
        local_fills_cost = _local_fills_cost_basis_cents(
            store=store, ticker=settlement.ticker,
        )
        delta = cost_basis_cents - local_fills_cost
        if delta != 0:
            store.record_lifecycle(
                kind="reconciliation",
                payload={
                    "type": "settlement_cost_basis_discrepancy",
                    "ticker": settlement.ticker,
                    "event_ticker": settlement.event_ticker,
                    "settled_at_ms": settlement.settled_at_ms,
                    "kalshi_cost_basis_cents": cost_basis_cents,
                    "local_fills_cost_basis_cents": local_fills_cost,
                    "delta_cents": delta,
                },
            )
            _LOG.info(
                "settlements: cost-basis discrepancy on %s — kalshi=%dc "
                "local_fills=%dc delta=%dc (logged for post-trial review)",
                settlement.ticker, cost_basis_cents, local_fills_cost,
                delta,
            )
            discrepancy_logged = True

    return inserted, discrepancy_logged


def _local_fills_cost_basis_cents(
    *,
    store: ExecutionStore,
    ticker: str,
) -> int:
    """Sum cost basis from our local fills table for the ticker.

    Cost basis per fill = price × count, summed across both yes/no
    sides. Used only for the discrepancy comparison; never used for
    the canonical ``cost_basis_cents`` stored in the settlements row.
    """
    with closing(store._conn.execute(  # noqa: SLF001 — tightly coupled by design
        "SELECT side, count, yes_price_cents, no_price_cents "
        "FROM fills WHERE ticker = ? AND action = 'buy'",
        (ticker,),
    )) as cur:
        rows = cur.fetchall()

    total = 0
    for side, count, yes_price, no_price in rows:
        if side == "yes" and yes_price is not None:
            total += int(yes_price) * int(count)
        elif side == "no" and no_price is not None:
            total += int(no_price) * int(count)
    return total


__all__ = [
    "DEFAULT_SETTLEMENTS_PAGE_LIMIT",
    "SettlementsDetectionResult",
    "compute_realized_pnl_cents",
    "detect_and_record_settlements",
    "settlement_composite_key",
    "watermark_min_ts_seconds",
]
