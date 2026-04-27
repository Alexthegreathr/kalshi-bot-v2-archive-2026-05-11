"""Backtest harness: wires every Phase-3a piece into a deterministic loop.

This is the trust-layer engine. Every backtest result the user ever
looks at flows through it. Correctness > everything else.

## Buys vs sells

Thresholds are a safety net for **new exposure** — the harness applies
them to every BUY intent and tags each "live", "shadow_only", or
"rejected". Sells are **position management** — the strategy is
responsible for deciding whether selling is a good idea given its
own view of the contract. The harness only validates structural
correctness on sells:

  - Matching position must exist (else ``rejection_reason=
    "no_position_to_close"`` per Q7).
  - Fill quantity cannot exceed position size (defensive raise from
    ``_apply_fill`` if the router contract is somehow violated).
  - Limit price must be in [1, 99] (enforced at TradeIntent
    construction).

This means a strategy can choose to take a profit at any price — the
harness will not refuse, even if the sell crystallises a worse-than-
fair-value exit. That's a deliberate choice: forcing thresholds on
exits would conflict with a strategy that wants to harvest realised
profit before settlement uncertainty resolves.

## Tick loop

For each tick at ``cadence_seconds`` intervals from ``start_ms`` to
``end_ms`` (exclusive on the right):

  1. Apply pending settlements with ``settled_at_ms < now_ms``.
     (Settlements are sorted by ``settled_at_ms`` and applied in
     order; once applied a settlement is removed from the pending
     set so it cannot fire twice.)
  2. Build ``TickContext`` from data with ``ts < now_ms`` (strict).
     The ``TickContext.__post_init__`` lookahead invariant runs as
     defence in depth.
  3. Call ``Strategy.on_tick(ctx)`` to produce a list of intents.
  4. Route each intent:
     - SELL with no matching position → reject "no_position_to_close"
     - BUY whose ``limit_price * size`` exceeds the position cap →
       reject "position_cap_exceeded"
     - BUY otherwise → ``classify_intent`` against live + shadow
       thresholds; result determines whether it's filled.
     - SELL with matching position → bypass threshold; queue for fill.
  5. Simulate fills against trade events in
     ``(now_ms, next_tick_ms]``. ``filled_contracts == 0`` records
     no FillRecord (the IntentRecord captures the attempt).
  6. Apply each fill to the portfolio: cash debit/credit, position
     open / extend / reduce, realized P&L on closes.

## Intent ordering

Strategies return a list of intents per tick; order is preserved by
the harness when routing and when simulating fills. Two intents on
the same ticker in the same window race for the first crossing trade
in tape order. This is deterministic but does mean a reorder of the
strategy's output changes results — strategies should produce a
stable order.

## What this module does NOT do

  - Choose the strategy: the caller imports and constructs it.
  - Persist the result: that's ``report.py`` (step 12 in the build
    sequence).
  - Make decisions about maker/taker: only ``fees.py`` does, and only
    for series that distinguish them. KXHIGHNY doesn't.

## Settlement emission contract (relevant for step-13 e2e tests)

``_drain_settlements_due`` emits one ``SettlementRecord`` per
``(ticker, side)`` pair held at the moment of settlement. Strategies
like NullStrategy that never open positions produce zero settlement
records even when watchlist tickers settle inside the window — that's
correct (the harness only logs settlements that affected our
portfolio).

Strategies like MidPriceStrategy that DO hold positions across
settlement should produce a non-empty ``settlements`` list with one
entry per held-at-settlement ticker-side. The step-13 e2e test
verifies this explicitly as a regression check on the
``_drain_settlements_due`` timing logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from kalshi_bot.backtest.config import BacktestConfig
from kalshi_bot.backtest.fills import FillResult, simulate_fill
from kalshi_bot.backtest.replay import (
    TickerUpdate,
    TradeEvent,
    forecast_state_at,
    load_forecast_rows,
    load_market_data,
    market_state_at,
)
from kalshi_bot.backtest.result import (
    BacktestResult,
    FillRecord,
    IntentRecord,
    SettlementRecord,
)
from kalshi_bot.backtest.series_fees import (
    SeriesFeeStore,
    assert_all_cached,
    series_fees_db_path,
)
from kalshi_bot.backtest.settlements import (
    Settlement,
    SettlementsStore,
    assert_all_settled,
    settlements_db_path,
)
from kalshi_bot.backtest.thresholds import (
    ClassificationResult,
    classify_intent,
)
from kalshi_bot.fees import SeriesFeeConfig, fee_for_fill
from kalshi_bot.strategy import (
    PortfolioState,
    Position,
    Side,
    Strategy,
    TickContext,
    TradeIntent,
)


_FORECAST_LOOKBACK_DAYS: int = 7
_MS_PER_SECOND: int = 1000


@dataclass(frozen=True)
class HarnessInputs:
    """Everything the harness needs to run, bundled.

    The CLI in step 14 builds this from flags; tests build it in
    memory. Keeping it a dataclass makes the run() function's
    signature small and testable.
    """

    strategy: Strategy
    config: BacktestConfig
    watchlist: tuple[str, ...]
    start_ms: int
    end_ms: int
    events_db: Path
    forecasts_db: Path
    settlements_db: Path
    series_fees_db: Path


def run(inputs: HarnessInputs) -> BacktestResult:
    """Execute a backtest end-to-end and return the result."""
    if inputs.start_ms >= inputs.end_ms:
        raise ValueError(
            f"start_ms ({inputs.start_ms}) must be < end_ms "
            f"({inputs.end_ms})"
        )
    if inputs.config.cadence_seconds <= 0:
        raise ValueError("cadence_seconds must be > 0")
    if not inputs.watchlist:
        raise ValueError("watchlist must be non-empty")

    # ---- pre-flight: settlement + series-fee caches ----
    series_tickers = sorted({_ticker_to_series(t) for t in inputs.watchlist})
    with SettlementsStore(inputs.settlements_db) as sett_store:
        settlements_map: dict[str, Settlement] = assert_all_settled(
            sett_store, list(inputs.watchlist)
        )
    with SeriesFeeStore(inputs.series_fees_db) as fee_store:
        fee_cfgs: dict[str, SeriesFeeConfig] = assert_all_cached(
            fee_store, series_tickers
        )

    # ---- pre-load market + forecast tape ----
    lookback_ms = _FORECAST_LOOKBACK_DAYS * 24 * 3600 * _MS_PER_SECOND
    market_warmup_ms = (
        inputs.config.market_data_warmup_seconds * _MS_PER_SECOND
    )
    # Market data warmup: load events from before start_ms so the first
    # tick has a populated MarketState. The strategy is NEVER invoked
    # at any tick before start_ms — the warmup is purely for state
    # reconstruction. The lookahead invariant (data ts < now_ms) still
    # filters everything correctly at tick-time.
    ticker_updates, trade_events = load_market_data(
        events_db=inputs.events_db,
        watchlist=list(inputs.watchlist),
        start_ms=inputs.start_ms - market_warmup_ms,
        end_ms=inputs.end_ms,
    )
    forecast_rows = load_forecast_rows(
        forecasts_db=inputs.forecasts_db,
        start_ms=inputs.start_ms - lookback_ms,
        end_ms=inputs.end_ms,
    )
    # Index trades by ticker for the per-tick window lookup.
    trades_by_ticker: dict[str, list[TradeEvent]] = {}
    for ev in trade_events:
        trades_by_ticker.setdefault(ev.ticker, []).append(ev)

    # ---- mutable run state ----
    portfolio = PortfolioState(
        cash_cents=inputs.config.bankroll_cents,
        realized_pnl_cents=0,
        bankroll_cents=inputs.config.bankroll_cents,
    )
    pending_settlements: list[Settlement] = sorted(
        settlements_map.values(), key=lambda s: s.settled_at_ms
    )
    intents_log: list[IntentRecord] = []
    fills_log: list[FillRecord] = []
    settlements_log: list[SettlementRecord] = []

    cadence_ms = inputs.config.cadence_seconds * _MS_PER_SECOND
    # Both caps are computed ONCE at run start from the configured bankroll.
    # They do NOT float with realized P&L — see config docstring.
    per_position_cap_cents = int(
        inputs.config.bankroll_cents * inputs.config.max_position_pct_bankroll
    )
    aggregate_cap_cents = int(
        inputs.config.bankroll_cents * inputs.config.max_total_exposure_pct
    )

    # ---- tick loop ----
    now_ms = inputs.start_ms
    while now_ms < inputs.end_ms:
        next_tick_ms = min(now_ms + cadence_ms, inputs.end_ms)

        # 1. Apply settlements due before now_ms (strict).
        portfolio, pending_settlements = _drain_settlements_due(
            portfolio,
            pending_settlements,
            cutoff_ms=now_ms,
            settlements_log=settlements_log,
        )

        # 2. Build TickContext.
        market_state = market_state_at(
            ticker_updates,
            trade_events,
            watchlist=list(inputs.watchlist),
            now_ms=now_ms,
        )
        forecast_state = forecast_state_at(forecast_rows, now_ms=now_ms)
        # If now_ms is the very first tick (== start_ms), force a positive value
        # so TickContext doesn't reject now_ms <= 0.
        if now_ms <= 0:
            raise ValueError(
                f"now_ms must be > 0; backtest start_ms was {inputs.start_ms}"
            )
        ctx = TickContext(
            now_ms=now_ms,
            market_state=market_state,
            forecast_state=forecast_state,
            portfolio=portfolio,
        )

        # 3. Call strategy.
        intents = inputs.strategy.on_tick(ctx)

        # 4. Route each intent; collect fillables.
        fillables: list[tuple[TradeIntent, ClassificationResult | None]] = []
        for intent in intents:
            series = _ticker_to_series(intent.ticker)
            fee_cfg = fee_cfgs.get(series)
            if fee_cfg is None:
                # The strategy emitted an intent on a ticker outside the
                # watchlist's series set. Pre-flight wouldn't have cached
                # the fee config. Reject loudly.
                intents_log.append(
                    IntentRecord(
                        tick_now_ms=now_ms,
                        intent=intent,
                        classification=None,
                        rejection_reason=(
                            f"series_fee_config_missing for "
                            f"series={series}"
                        ),
                    )
                )
                continue

            if intent.direction == "sell":
                key = (intent.ticker, intent.side)
                if key not in portfolio.positions:
                    intents_log.append(
                        IntentRecord(
                            tick_now_ms=now_ms,
                            intent=intent,
                            classification=None,
                            rejection_reason="no_position_to_close",
                        )
                    )
                    continue
                # Sells skip thresholds; queue for fill simulation.
                intents_log.append(
                    IntentRecord(
                        tick_now_ms=now_ms,
                        intent=intent,
                        classification=None,
                        rejection_reason=None,
                    )
                )
                fillables.append((intent, None))
                continue

            # BUY: per-position cap check.
            cost = intent.limit_price_cents * intent.size_contracts
            if cost > per_position_cap_cents:
                intents_log.append(
                    IntentRecord(
                        tick_now_ms=now_ms,
                        intent=intent,
                        classification=None,
                        rejection_reason=(
                            f"position_cap_exceeded "
                            f"(cost={cost} > cap={per_position_cap_cents})"
                        ),
                    )
                )
                continue

            # BUY: aggregate exposure cap, correlation-aware. Sum the
            # cost basis of all open positions in the same correlation
            # group as this intent's ticker, plus already-queued buys
            # for this tick (so multi-intent ticks can't sneak past
            # the cap by being evaluated independently).
            group = correlation_group(intent.ticker)
            existing_group_exposure = _sum_group_exposure(
                portfolio, group
            )
            queued_group_exposure = sum(
                i.limit_price_cents * i.size_contracts
                for i, _cls in fillables
                if i.direction == "buy"
                and correlation_group(i.ticker) == group
            )
            total_after = (
                existing_group_exposure + queued_group_exposure + cost
            )
            if total_after > aggregate_cap_cents:
                intents_log.append(
                    IntentRecord(
                        tick_now_ms=now_ms,
                        intent=intent,
                        classification=None,
                        rejection_reason=(
                            f"aggregate_exposure_cap_exceeded "
                            f"(group={group!r} "
                            f"existing={existing_group_exposure} "
                            f"queued={queued_group_exposure} "
                            f"this={cost} > cap={aggregate_cap_cents})"
                        ),
                    )
                )
                continue

            # BUY: threshold classification.
            cls = classify_intent(
                intent,
                fee_cfg=fee_cfg,
                live_threshold=inputs.config.live_threshold,
                shadow_threshold=inputs.config.shadow_threshold,
            )
            intents_log.append(
                IntentRecord(
                    tick_now_ms=now_ms,
                    intent=intent,
                    classification=cls,
                    rejection_reason=None,
                )
            )
            if cls.category in ("live", "shadow_only"):
                fillables.append((intent, cls))

        # 5. Simulate fills in the window for fillable intents.
        for intent, cls in fillables:
            window_trades = trades_by_ticker.get(intent.ticker, [])
            fill = simulate_fill(
                intent,
                intent_time_ms=now_ms,
                next_tick_ms=next_tick_ms,
                trade_events=window_trades,
            )
            if not fill.did_fill:
                continue

            series = _ticker_to_series(intent.ticker)
            fee_cfg = fee_cfgs[series]
            fee_cents = fee_for_fill(
                fee_cfg,
                price_cents=fill.fill_price_cents,
                contracts=fill.filled_contracts,
                is_maker=fill.is_maker,
            )
            is_live = cls is not None and cls.category == "live"

            fills_log.append(
                FillRecord(
                    tick_now_ms=now_ms,
                    intent=intent,
                    classification=cls,
                    fill=fill,
                    fee_cents=fee_cents,
                    is_live=is_live,
                )
            )
            portfolio = _apply_fill(portfolio, intent, fill, fee_cents)

        now_ms = next_tick_ms

    # Drain any settlements due before end_ms (strict).
    portfolio, pending_settlements = _drain_settlements_due(
        portfolio,
        pending_settlements,
        cutoff_ms=inputs.end_ms,
        settlements_log=settlements_log,
    )

    return BacktestResult(
        strategy_name=inputs.strategy.name(),
        start_ms=inputs.start_ms,
        end_ms=inputs.end_ms,
        config=inputs.config,
        watchlist=tuple(inputs.watchlist),
        intents=tuple(intents_log),
        fills=tuple(fills_log),
        settlements=tuple(settlements_log),
        final_portfolio=portfolio,
    )


# ===== helpers =====


def _ticker_to_series(ticker: str) -> str:
    """KXHIGHNY-26APR27-B66.5 → KXHIGHNY."""
    if "-" not in ticker:
        return ticker
    return ticker.split("-", 1)[0]


def correlation_group(ticker: str) -> str:
    """Group tickers that share a settlement underlying.

    For KXHIGHNY-26APR27-B66.5 → 'KXHIGHNY-26APR27'. The two-component
    prefix matches Kalshi's event_ticker concept: same series, same
    settlement date. Markets with different strike levels at the same
    settlement are perfectly correlated for risk purposes — three
    positions of $6 each in correlated tickers is $18 of real risk,
    not three independent $6 risks.

    For tickers with non-standard structure (only one or zero dashes,
    or series with multi-component event_tickers like a hypothetical
    'KXBTC-15M-2026MAR15-T100K'), this falls back to the leading two
    components or the full ticker. Tracked in TECHDEBT.md when we
    expand the watchlist beyond KXHIGHNY.
    """
    parts = ticker.split("-")
    if len(parts) >= 2:
        return f"{parts[0]}-{parts[1]}"
    return ticker


def _sum_group_exposure(
    portfolio: PortfolioState, group: str
) -> int:
    """Sum the cost basis of all open positions whose ticker belongs
    to ``group``. Used for the aggregate-exposure cap check."""
    total = 0
    for (ticker, _side), pos in portfolio.positions.items():
        if correlation_group(ticker) == group:
            total += pos.cost_basis_cents
    return total


def _drain_settlements_due(
    portfolio: PortfolioState,
    pending: list[Settlement],
    *,
    cutoff_ms: int,
    settlements_log: list[SettlementRecord],
) -> tuple[PortfolioState, list[Settlement]]:
    """Apply every settlement with ``settled_at_ms < cutoff_ms`` to the
    portfolio (strict-less-than to mirror the lookahead invariant).

    Returns (new_portfolio, remaining_pending). Logged settlements are
    appended to ``settlements_log`` in chronological order.
    """
    if not pending:
        return portfolio, pending
    remaining: list[Settlement] = []
    p = portfolio
    for sett in pending:
        if sett.settled_at_ms >= cutoff_ms:
            remaining.append(sett)
            continue
        p = _apply_settlement(p, sett, settlements_log)
    return p, remaining


def _apply_settlement(
    portfolio: PortfolioState,
    sett: Settlement,
    settlements_log: list[SettlementRecord],
) -> PortfolioState:
    """Close any positions on ``sett.ticker`` (both YES and NO sides),
    credit the appropriate settlement value to cash + realized P&L,
    and remove the positions.

    Settlement value per contract:
      - YES position, result='yes' → 100 cents
      - YES position, result='no'  → 0 cents
      - NO  position, result='yes' → 0 cents
      - NO  position, result='no'  → 100 cents
      - Either side, result='void' → cost-basis refund (no P&L change)

    Realized P&L: ``payout - cost_basis_cents`` (single arithmetic
    step on integer cents — no rounding, no accumulated bias).
    """
    new_positions: dict[tuple[str, Side], Position] = dict(portfolio.positions)
    cash_delta = 0
    realized_delta = 0

    for side in ("yes", "no"):
        key = (sett.ticker, side)
        pos = new_positions.get(key)  # type: ignore[arg-type]
        if pos is None:
            continue

        if sett.result == "void":
            # Refund the cost basis exactly; no realized P&L impact.
            payout = pos.cost_basis_cents
        elif (side == "yes" and sett.result == "yes") or (
            side == "no" and sett.result == "no"
        ):
            payout = pos.contracts * 100
        else:
            payout = 0

        position_realized = payout - pos.cost_basis_cents
        cash_delta += payout
        realized_delta += position_realized

        # Determine if this position counted toward live P&L.
        # We can infer from FillRecords (was the position opened by a
        # live fill?) but for now we mark all closes as live=True since
        # the harness presently treats opens identically. A future
        # extension can carry "is_live" forward on the Position.
        settlements_log.append(
            SettlementRecord(
                settled_at_ms=sett.settled_at_ms,
                ticker=sett.ticker,
                side=side,  # type: ignore[arg-type]
                contracts=pos.contracts,
                cost_basis_cents=pos.cost_basis_cents,
                settlement_result=sett.result,
                settlement_value_cents=(
                    100 if (side == "yes" and sett.result == "yes")
                    or (side == "no" and sett.result == "no")
                    else 0
                ),
                realized_pnl_cents=position_realized,
                is_live=True,
            )
        )
        del new_positions[key]  # type: ignore[arg-type]

    if cash_delta == 0 and realized_delta == 0 and not _had_positions(
        portfolio, sett.ticker
    ):
        # Nothing to apply — settlement on a ticker we never traded.
        return portfolio

    return PortfolioState(
        cash_cents=portfolio.cash_cents + cash_delta,
        realized_pnl_cents=portfolio.realized_pnl_cents + realized_delta,
        bankroll_cents=portfolio.bankroll_cents,
        positions=new_positions,
    )


def _had_positions(portfolio: PortfolioState, ticker: str) -> bool:
    return any(t == ticker for t, _ in portfolio.positions.keys())


def _apply_fill(
    portfolio: PortfolioState,
    intent: TradeIntent,
    fill: FillResult,
    fee_cents: int,
) -> PortfolioState:
    """Apply a single fill to the portfolio.

    Buys: debit cash by ``price * contracts + fee``; open or extend
    the (ticker, side) position with weighted-average entry price.

    Sells: credit cash by ``price * contracts - fee``; reduce the
    position by ``contracts``. Realized P&L delta =
    ``(price - avg_entry) * contracts - fee``. If the sell exhausts
    the position, remove it from the map.
    """
    key: tuple[str, Side] = (intent.ticker, intent.side)
    new_positions: dict[tuple[str, Side], Position] = dict(portfolio.positions)
    cash = portfolio.cash_cents
    realized = portfolio.realized_pnl_cents

    if intent.direction == "buy":
        buy_outlay = fill.fill_price_cents * fill.filled_contracts
        cost = buy_outlay + fee_cents
        cash -= cost
        existing = new_positions.get(key)
        if existing is None:
            new_positions[key] = Position(
                ticker=intent.ticker,
                side=intent.side,
                contracts=fill.filled_contracts,
                cost_basis_cents=buy_outlay,
            )
        else:
            # Cost basis is summed exactly — no per-extend rounding.
            new_positions[key] = Position(
                ticker=intent.ticker,
                side=intent.side,
                contracts=existing.contracts + fill.filled_contracts,
                cost_basis_cents=existing.cost_basis_cents + buy_outlay,
            )
    else:  # sell
        existing = new_positions.get(key)
        if existing is None or existing.contracts < fill.filled_contracts:
            # Should not happen — the intent router only queues sells with
            # an existing position. Defensive raise.
            raise RuntimeError(
                f"sell fill exceeds position: ticker={intent.ticker} "
                f"side={intent.side} pos={existing} "
                f"fill_contracts={fill.filled_contracts}"
            )
        proceeds = fill.fill_price_cents * fill.filled_contracts - fee_cents
        cash += proceeds
        # Single integer floor at close — no accumulated bias.
        portion_of_basis_closed = (
            existing.cost_basis_cents * fill.filled_contracts
        ) // existing.contracts
        position_realized = (
            fill.fill_price_cents * fill.filled_contracts
            - portion_of_basis_closed
            - fee_cents
        )
        realized += position_realized
        remaining_contracts = existing.contracts - fill.filled_contracts
        if remaining_contracts == 0:
            del new_positions[key]
        else:
            new_positions[key] = Position(
                ticker=existing.ticker,
                side=existing.side,
                contracts=remaining_contracts,
                cost_basis_cents=existing.cost_basis_cents
                - portion_of_basis_closed,
            )

    return PortfolioState(
        cash_cents=cash,
        realized_pnl_cents=realized,
        bankroll_cents=portfolio.bankroll_cents,
        positions=new_positions,
    )


# ===== convenience defaults for CLI / tests =====


def default_settlements_db_path(*, data_dir: Path, env: str) -> Path:
    return settlements_db_path(data_dir=data_dir, env=env)


def default_series_fees_db_path(*, data_dir: Path, env: str) -> Path:
    return series_fees_db_path(data_dir=data_dir, env=env)


# Avoid unused-import warnings — these are re-exported for callers that
# want to construct HarnessInputs without importing from sub-modules.
__all__ = [
    "HarnessInputs",
    "TickerUpdate",
    "default_series_fees_db_path",
    "default_settlements_db_path",
    "run",
]


# Suppress F401 — TickerUpdate is re-exported via __all__.
_ = TickerUpdate
_ = Mapping  # used in original signature design notes
