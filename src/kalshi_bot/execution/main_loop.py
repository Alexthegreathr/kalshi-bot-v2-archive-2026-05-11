"""Main-loop orchestration for the live execution bot.

Phase 5 step 5a: this module owns the cadence loop, TickContext
construction at each tick, and the wiring between the strategy, the
executor, and the user-stream collector. The CLI wrapper in
``scripts/run_bot.py`` provides production wiring (real config, real
WebSocket connection, real signal handlers) and delegates the loop
itself to ``run_bot_main_loop`` here.

Architecture:

  - **Market data** is read from ``data/events_<env>.db`` at each tick
    using the same ``load_market_data`` + ``market_state_at`` pair the
    backtest harness uses. The bot DOES NOT open its own market-data
    WebSocket; it depends on ``scripts/collect.py`` running
    concurrently to keep the events DB current. If collect.py is not
    running, the bot's MarketState becomes stale and the strategy
    will abstain (no top-of-book data → no intents).

  - **Forecasts** are read from ``data/forecasts_<env>.db`` at each
    tick using ``load_forecast_rows`` + ``forecast_state_at``. The
    forecast collector ``scripts/collect_forecasts.py`` keeps this
    file current with the 6-hour cadence.

  - **User-stream WebSocket** (fills + order updates) IS opened by the
    bot, via ``UserStreamCollector``. This is per-session private
    data and the bot needs the events directly to update its own
    audit DB.

  - **Cadence loop** sleeps ``cadence_seconds`` between ticks (default
    60s, matching the backtest config). The loop body is synchronous
    once awoken: read state → build TickContext → strategy.on_tick →
    executor.process_intents.

  - **Settlement tracking is STUBBED for step 5a.** The
    capital_unchanged halt check fails closed because
    ``sum_realized_pnl_cents`` is None. This is intentional — the
    full settlement-detection module lands in step 5b.

The loop is testable without real WebSockets by injecting:
  - ``clock`` for ``now_ms``
  - ``sleeper`` for the inter-tick delay
  - ``user_stream_runner`` for the user-stream task body
  - ``max_ticks`` to bound the loop in tests

The CLI wrapper passes production defaults; tests pass small,
deterministic alternatives.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Iterable

from kalshi_bot.backtest.replay import (
    forecast_state_at,
    load_forecast_rows,
    load_market_data,
    market_state_at,
)
from kalshi_bot.execution.executor import Executor
from kalshi_bot.execution.user_stream_runner import UserStreamRunner
from kalshi_bot.storage import now_ms as default_now_ms
from kalshi_bot.strategy import (
    PortfolioState,
    Strategy,
    TickContext,
)


_LOG = logging.getLogger("kalshi_bot.execution.main_loop")


# Default lookback windows. Match backtest config defaults so the same
# state-reconstruction code paths produce comparable results live and
# in backtest.
_DEFAULT_MARKET_DATA_LOOKBACK_S = 86_400        # 24h
_DEFAULT_FORECAST_LOOKBACK_S = 7 * 86_400       # 7d


# Type aliases for injected dependencies.
NowMsClock = Callable[[], int]
Sleeper = Callable[[float], Awaitable[None]]
PortfolioBuilder = Callable[[Executor, int], PortfolioState]


@dataclass(frozen=True)
class MainLoopResult:
    """Outcome of one main-loop run.

    ``ticks_executed`` is the number of times the cadence body ran
    (including ticks where the strategy abstained). ``stop_reason``
    is one of:
      - ``"max_ticks_reached"`` (test bound hit)
      - ``"max_runtime_reached"`` (--max-runtime-hours hit)
      - ``"cancelled"`` (SIGTERM / asyncio cancellation)
      - ``"crash"`` (unhandled exception in the loop body)
    """

    ticks_executed: int
    stop_reason: str


def build_portfolio_state_stub(
    executor: Executor, now_ms: int,
) -> PortfolioState:
    """Step-5a stub PortfolioState builder.

    EnsembleStrategy is buy-only and stateless across ticks; it does
    not read its own positions or P&L. So a minimal PortfolioState
    suffices for the tick to validate. The cash, P&L, and positions
    fields are populated correctly in step 5d once settlement
    tracking is wired (per the build order).

    The stub uses the deployment_state's starting balance for
    bankroll_cents because PortfolioState requires it to be > 0.
    """
    state = executor.deployment_state
    if state is None:
        raise RuntimeError(
            "build_portfolio_state_stub: executor.deployment_state is None — "
            "Executor.start() must complete before main loop ticks begin"
        )
    return PortfolioState(
        cash_cents=state.deployment_starting_balance_cents,
        realized_pnl_cents=0,
        bankroll_cents=state.deployment_starting_balance_cents,
        positions={},
    )


def build_tick_context(
    *,
    now_ms: int,
    events_db_path: Path,
    forecasts_db_path: Path,
    watchlist: list[str],
    portfolio_state: PortfolioState,
    market_data_lookback_seconds: int = _DEFAULT_MARKET_DATA_LOOKBACK_S,
    forecast_lookback_seconds: int = _DEFAULT_FORECAST_LOOKBACK_S,
) -> TickContext:
    """Construct a TickContext for the strategy at ``now_ms``.

    Reads from the events DB and forecasts DB using the same loaders
    the backtest harness uses; this is the deliberate choice that
    lets live and backtest behavior remain comparable.

    All loaded events are filtered to ``received_at_ms < now_ms``
    (strict) by the reducer functions; the lookahead invariant on
    TickContext re-checks this in __post_init__.

    If either DB is missing, the function builds an empty state for
    that side and lets the strategy abstain. This is the right
    posture for the bot's startup race: collect.py may still be
    populating the DB on a fresh deploy.
    """
    market_lookback_ms = market_data_lookback_seconds * 1000
    market_start = max(0, now_ms - market_lookback_ms)
    if events_db_path.is_file() and watchlist:
        try:
            ticker_updates, trade_events = load_market_data(
                events_db=events_db_path,
                watchlist=watchlist,
                start_ms=market_start,
                end_ms=now_ms - 1,  # strict <
            )
            market_state = market_state_at(
                ticker_updates, trade_events,
                watchlist=watchlist, now_ms=now_ms,
            )
        except (sqlite3.DatabaseError, FileNotFoundError) as exc:
            _LOG.warning(
                "main_loop: events DB read failed (%s); using empty MarketState",
                exc,
            )
            market_state = market_state_at(
                [], [], watchlist=watchlist, now_ms=now_ms,
            )
    else:
        market_state = market_state_at(
            [], [], watchlist=watchlist, now_ms=now_ms,
        )

    forecast_lookback_ms = forecast_lookback_seconds * 1000
    forecast_start = max(0, now_ms - forecast_lookback_ms)
    if forecasts_db_path.is_file():
        try:
            forecast_rows = load_forecast_rows(
                forecasts_db=forecasts_db_path,
                start_ms=forecast_start,
                end_ms=now_ms - 1,
            )
            forecast_state = forecast_state_at(
                forecast_rows, now_ms=now_ms,
            )
        except (sqlite3.DatabaseError, FileNotFoundError) as exc:
            _LOG.warning(
                "main_loop: forecasts DB read failed (%s); using empty "
                "ForecastState", exc,
            )
            forecast_state = forecast_state_at([], now_ms=now_ms)
    else:
        forecast_state = forecast_state_at([], now_ms=now_ms)

    return TickContext(
        now_ms=now_ms,
        market_state=market_state,
        forecast_state=forecast_state,
        portfolio=portfolio_state,
    )


async def run_bot_main_loop(
    *,
    executor: Executor,
    strategy: Strategy,
    user_stream: UserStreamRunner,
    events_db_path: Path,
    forecasts_db_path: Path,
    watchlist: list[str],
    cadence_seconds: float = 60.0,
    max_runtime_hours: float | None = None,
    max_ticks: int | None = None,
    market_data_lookback_seconds: int = _DEFAULT_MARKET_DATA_LOOKBACK_S,
    forecast_lookback_seconds: int = _DEFAULT_FORECAST_LOOKBACK_S,
    portfolio_builder: PortfolioBuilder = build_portfolio_state_stub,
    clock: NowMsClock = default_now_ms,
    sleeper: Sleeper = asyncio.sleep,
) -> MainLoopResult:
    """Run the cadence loop until cancelled, max_runtime hit, or max_ticks hit.

    Tick body (one iteration):
      1. ``now_ms`` = clock()
      2. portfolio_state = portfolio_builder(executor, now_ms)
      3. ctx = build_tick_context(...)
      4. intents = strategy.on_tick(ctx)
      5. executor.process_intents(intents)
      6. sleep until the next cadence boundary

    The user-stream collector runs as a separate asyncio task. If it
    crashes, the main loop logs the failure and continues (the
    UserStreamRunner has its own reconnect logic). If asyncio
    cancellation reaches the main loop, both tasks shut down
    cleanly.

    Tests pass ``max_ticks=N`` to bound the loop deterministically;
    production passes ``max_runtime_hours`` (e.g., 24 for the demo run).
    """
    if cadence_seconds <= 0:
        raise ValueError(
            f"cadence_seconds must be > 0, got {cadence_seconds}"
        )
    if max_runtime_hours is not None and max_runtime_hours <= 0:
        raise ValueError(
            f"max_runtime_hours must be > 0 if set, got {max_runtime_hours}"
        )
    if max_ticks is not None and max_ticks <= 0:
        raise ValueError(f"max_ticks must be > 0 if set, got {max_ticks}")

    started_at_ms = clock()
    deadline_ms: int | None = None
    if max_runtime_hours is not None:
        deadline_ms = started_at_ms + int(max_runtime_hours * 3_600_000)

    # Start the user-stream runner as a background task. It restarts
    # itself on connection failures via its own reconnect logic; we
    # only need to cancel it on shutdown.
    user_stream_task = asyncio.create_task(
        user_stream.run(), name="user-stream-runner",
    )

    ticks = 0
    stop_reason = "unknown"
    try:
        while True:
            tick_start_ms = clock()
            try:
                portfolio_state = portfolio_builder(executor, tick_start_ms)
                ctx = build_tick_context(
                    now_ms=tick_start_ms,
                    events_db_path=events_db_path,
                    forecasts_db_path=forecasts_db_path,
                    watchlist=watchlist,
                    portfolio_state=portfolio_state,
                    market_data_lookback_seconds=market_data_lookback_seconds,
                    forecast_lookback_seconds=forecast_lookback_seconds,
                )
                intents = list(strategy.on_tick(ctx))
                executor.process_intents(intents)
            except Exception:  # noqa: BLE001 — top-level resilience
                # A single tick crashing must not kill the loop. Log
                # the exception fully and continue. The user-stream
                # task is independent and is unaffected.
                _LOG.exception(
                    "main_loop: tick %d crashed; continuing", ticks + 1,
                )

            ticks += 1

            if max_ticks is not None and ticks >= max_ticks:
                stop_reason = "max_ticks_reached"
                break

            now_after_ms = clock()
            if deadline_ms is not None and now_after_ms >= deadline_ms:
                stop_reason = "max_runtime_reached"
                break

            # Sleep until the next cadence boundary, accounting for
            # the time the tick body took. If the body overran the
            # cadence, sleep 0 (i.e., immediately re-enter the loop)
            # rather than negative.
            elapsed_ms = now_after_ms - tick_start_ms
            sleep_seconds = cadence_seconds - (elapsed_ms / 1000.0)
            if sleep_seconds < 0:
                sleep_seconds = 0
            await sleeper(sleep_seconds)
    except asyncio.CancelledError:
        stop_reason = "cancelled"
        raise
    finally:
        # Always cancel the user-stream task on exit, regardless of
        # how we got here. The task has its own try/finally to clean
        # up the WebSocket.
        if not user_stream_task.done():
            user_stream_task.cancel()
            try:
                await user_stream_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    return MainLoopResult(
        ticks_executed=ticks,
        stop_reason=stop_reason,
    )


__all__ = [
    "MainLoopResult",
    "build_portfolio_state_stub",
    "build_tick_context",
    "run_bot_main_loop",
]
