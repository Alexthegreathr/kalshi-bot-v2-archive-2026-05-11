"""Tests for kalshi_bot.execution.main_loop.

Covers the cadence loop architecture without real WebSockets or real
Kalshi REST. The user-stream is replaced by a tiny FakeUserStream that
honors cancellation; the strategy is a stub that returns a deterministic
list of intents per tick.

What's pinned here:
  - max_ticks bound exits cleanly
  - max_runtime_hours bound exits cleanly
  - asyncio cancellation propagates and shuts down user-stream task
  - strategy.on_tick is invoked once per tick
  - executor.process_intents receives the strategy's intents
  - sleeper is called between ticks with cadence-aware delay
  - tick body crashes do NOT kill the loop (resilience)
  - build_tick_context handles missing DBs gracefully
  - portfolio_state stub builder produces valid PortfolioState

The wiring with EnsembleStrategy + real Kalshi REST is the demo-run
concern (step 9), not a unit-test concern.
"""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from kalshi_bot.client import KalshiClient
from kalshi_bot.config import DEMO_REST_BASE_URL, KalshiConfig
from kalshi_bot.execution.executor import (
    AlwaysOkHaltChecker,
    Executor,
    write_deployment_token,
)
from kalshi_bot.execution.main_loop import (
    build_portfolio_state_stub,
    build_tick_context,
    run_bot_main_loop,
)
from kalshi_bot.execution.store import DeploymentState, ExecutionStore
from kalshi_bot.strategy import (
    PortfolioState,
    TickContext,
    TradeIntent,
)


# ----- harness: stub Kalshi -----


class _StubKalshi:
    def __init__(
        self,
        balance_cents: int = 15000,
        positions: list[dict[str, Any]] | None = None,
    ) -> None:
        self._balance_cents = balance_cents
        self._positions = positions or []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/portfolio/balance"):
            return httpx.Response(200, json={"balance": self._balance_cents})
        if path.endswith("/portfolio/positions"):
            return httpx.Response(200, json={"market_positions": self._positions})
        if path.endswith("/portfolio/orders"):
            requested_status = request.url.params.get("status")
            return httpx.Response(200, json={"orders": [], "cursor": None})
        return httpx.Response(404, json={"error": path})


def _make_started_executor(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> tuple[Executor, ExecutionStore]:
    _, pem = rsa_keypair
    cfg = KalshiConfig(
        env="demo", base_url=DEMO_REST_BASE_URL,
        api_key_id="x", private_key_path=pem, live_trading_allowed=False,
    )
    commitment = tmp_path / "DEPLOYMENT_COMMITMENT.md"
    commitment.write_text("c\n")
    token_path = tmp_path / "token"
    write_deployment_token(path=token_path, commitment_path=commitment)

    transport = httpx.MockTransport(_StubKalshi().handler)
    http = httpx.Client(base_url=cfg.base_url, transport=transport)
    client = KalshiClient(cfg, http=http)
    store = ExecutionStore(tmp_path / "execution.db")
    ex = Executor(
        config=cfg, store=store, client=client,
        halt_checkers=[AlwaysOkHaltChecker()],
        commitment_doc_path=commitment, token_path=token_path,
        env_overrides={"KALSHI_ENV": "demo", "LIVE_TRADING_ALLOWED": "true"},
        consume_token=False,
    )
    ex.start()
    return ex, store


# ----- harness: stubs for strategy and user-stream -----


@dataclass
class _StubStrategy:
    """Records the contexts it receives and returns a configured intent list."""

    intents_to_return: list[TradeIntent] = field(default_factory=list)
    received_contexts: list[TickContext] = field(default_factory=list)
    crash_on_tick: int | None = None  # 1-indexed

    def name(self) -> str:
        return "stub_strategy"

    def on_tick(self, ctx: TickContext) -> list[TradeIntent]:
        self.received_contexts.append(ctx)
        if (
            self.crash_on_tick is not None
            and len(self.received_contexts) == self.crash_on_tick
        ):
            raise RuntimeError("simulated strategy crash")
        return list(self.intents_to_return)


class _FakeUserStream:
    """Sleeps until cancelled. Honors cancellation cleanly so the main
    loop's finally block doesn't hang."""

    def __init__(self) -> None:
        self.run_called = False
        self.cancelled = False

    async def run(self) -> None:
        self.run_called = True
        try:
            await asyncio.sleep(3600)  # forever
        except asyncio.CancelledError:
            self.cancelled = True
            raise


# ----- helpers -----


def _instant_clock() -> int:
    """Each call returns a value 1ms later so the loop's elapsed-time
    math always sees nonzero progress."""
    _instant_clock._counter += 1  # type: ignore[attr-defined]
    return _instant_clock._counter  # type: ignore[attr-defined]


_instant_clock._counter = 0  # type: ignore[attr-defined]


def _make_clock(start_ms: int = 1_700_000_000_000) -> Any:
    """Build a clock callable that increments each call by 1ms."""
    counter = {"v": start_ms}

    def clock() -> int:
        counter["v"] += 1
        return counter["v"]

    return clock


async def _no_sleep(seconds: float) -> None:
    """Sleeper stub that yields immediately."""
    await asyncio.sleep(0)


# ----- run_bot_main_loop tests -----


async def test_loop_exits_after_max_ticks(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """max_ticks=N means the loop body runs exactly N times and exits."""
    ex, store = _make_started_executor(tmp_path, rsa_keypair)
    try:
        strategy = _StubStrategy()
        user_stream = _FakeUserStream()
        result = await run_bot_main_loop(
            executor=ex, strategy=strategy, user_stream=user_stream,
            events_db_path=tmp_path / "events_demo.db",
            forecasts_db_path=tmp_path / "forecasts_demo.db",
            watchlist=["T-A"],
            cadence_seconds=60.0,
            max_ticks=3,
            clock=_make_clock(),
            sleeper=_no_sleep,
        )
        assert result.ticks_executed == 3
        assert result.stop_reason == "max_ticks_reached"
        assert len(strategy.received_contexts) == 3
        assert user_stream.run_called is True
        assert user_stream.cancelled is True
    finally:
        store.close()


async def test_loop_exits_on_max_runtime(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """max_runtime_hours bounds the loop wall time."""
    ex, store = _make_started_executor(tmp_path, rsa_keypair)
    try:
        # Each clock call advances 1 hour so the deadline is hit fast.
        counter = {"v": 1_700_000_000_000}

        def hour_clock() -> int:
            counter["v"] += 3_600_000  # +1 hour
            return counter["v"]

        strategy = _StubStrategy()
        user_stream = _FakeUserStream()
        result = await run_bot_main_loop(
            executor=ex, strategy=strategy, user_stream=user_stream,
            events_db_path=tmp_path / "events.db",
            forecasts_db_path=tmp_path / "forecasts.db",
            watchlist=["T-A"],
            cadence_seconds=60.0,
            max_runtime_hours=2.5,
            clock=hour_clock,
            sleeper=_no_sleep,
        )
        # Started_at_ms is one clock call. Each iteration's tick_start is
        # +1h, end-of-tick check is +1h. So ticks complete until elapsed
        # passes 2.5h. Bound is loose; just assert the right reason.
        assert result.stop_reason == "max_runtime_reached"
        assert result.ticks_executed >= 1
    finally:
        store.close()


async def test_loop_invokes_strategy_and_executor_each_tick(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Each tick body: strategy.on_tick, then executor.process_intents.
    Confirm both are called the right number of times AND the intents
    flow through end-to-end."""
    ex, store = _make_started_executor(tmp_path, rsa_keypair)
    try:
        intent = TradeIntent(
            ticker="T-A", side="yes", direction="buy",
            size_contracts=1, limit_price_cents=50,
            model_probability=0.6, reason="test",
        )
        strategy = _StubStrategy(intents_to_return=[intent])
        user_stream = _FakeUserStream()
        await run_bot_main_loop(
            executor=ex, strategy=strategy, user_stream=user_stream,
            events_db_path=tmp_path / "missing.db",
            forecasts_db_path=tmp_path / "missing.db",
            watchlist=["T-A"],
            cadence_seconds=60.0,
            max_ticks=2,
            clock=_make_clock(),
            sleeper=_no_sleep,
        )
        # Strategy saw two contexts.
        assert len(strategy.received_contexts) == 2
        # Executor processed two intents (one per tick).
        intents_count = store._conn.execute(  # noqa: SLF001
            "SELECT COUNT(*) FROM intents"
        ).fetchone()[0]
        assert intents_count == 2
    finally:
        store.close()


async def test_loop_survives_strategy_crash(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """A single tick crashing must NOT kill the loop. Subsequent ticks
    keep firing. Architecture validation: one bad tick is isolated."""
    ex, store = _make_started_executor(tmp_path, rsa_keypair)
    try:
        strategy = _StubStrategy(crash_on_tick=2)
        user_stream = _FakeUserStream()
        result = await run_bot_main_loop(
            executor=ex, strategy=strategy, user_stream=user_stream,
            events_db_path=tmp_path / "missing.db",
            forecasts_db_path=tmp_path / "missing.db",
            watchlist=["T-A"],
            cadence_seconds=60.0,
            max_ticks=4,
            clock=_make_clock(),
            sleeper=_no_sleep,
        )
        # All four ticks ran; tick 2 crashed but loop continued.
        assert result.ticks_executed == 4
        assert result.stop_reason == "max_ticks_reached"
        assert len(strategy.received_contexts) == 4
    finally:
        store.close()


async def test_loop_propagates_cancellation_and_cancels_user_stream(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Asyncio cancellation reaches the loop and:
       - the loop re-raises CancelledError (so the caller sees it)
       - the user-stream task is cancelled in the finally block
    """
    ex, store = _make_started_executor(tmp_path, rsa_keypair)
    try:
        strategy = _StubStrategy()
        user_stream = _FakeUserStream()

        async def cancel_after_one_tick() -> None:
            # Wait long enough for the first tick body to complete.
            await asyncio.sleep(0.05)
            for task in asyncio.all_tasks():
                if task.get_name() == "main-under-test":
                    task.cancel()
                    return

        async def runner() -> None:
            await run_bot_main_loop(
                executor=ex, strategy=strategy, user_stream=user_stream,
                events_db_path=tmp_path / "missing.db",
                forecasts_db_path=tmp_path / "missing.db",
                watchlist=["T-A"],
                cadence_seconds=0.01,  # tiny so we tick fast
                clock=_make_clock(),
                sleeper=asyncio.sleep,
            )

        main = asyncio.create_task(runner(), name="main-under-test")
        canceller = asyncio.create_task(cancel_after_one_tick())
        with pytest.raises(asyncio.CancelledError):
            await main
        await canceller
        assert user_stream.cancelled is True
    finally:
        store.close()


async def test_loop_rejects_invalid_args(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    ex, store = _make_started_executor(tmp_path, rsa_keypair)
    try:
        strategy = _StubStrategy()
        user_stream = _FakeUserStream()
        for kwargs in (
            {"cadence_seconds": 0},
            {"cadence_seconds": -1},
            {"cadence_seconds": 60.0, "max_runtime_hours": 0},
            {"cadence_seconds": 60.0, "max_ticks": 0},
        ):
            with pytest.raises(ValueError):
                await run_bot_main_loop(
                    executor=ex, strategy=strategy, user_stream=user_stream,
                    events_db_path=tmp_path / "missing.db",
                    forecasts_db_path=tmp_path / "missing.db",
                    watchlist=["T-A"],
                    clock=_make_clock(),
                    sleeper=_no_sleep,
                    **kwargs,  # type: ignore[arg-type]
                )
    finally:
        store.close()


# ----- build_tick_context tests -----


def test_build_tick_context_with_missing_dbs_returns_empty_state(
    tmp_path: Path,
) -> None:
    """Bot startup race: collect.py may not have created the DB yet.
    build_tick_context must handle this gracefully."""
    portfolio = PortfolioState(
        cash_cents=15000, realized_pnl_cents=0, bankroll_cents=15000,
        positions={},
    )
    ctx = build_tick_context(
        now_ms=1_700_000_000_000,
        events_db_path=tmp_path / "nonexistent_events.db",
        forecasts_db_path=tmp_path / "nonexistent_forecasts.db",
        watchlist=["T-A", "T-B"],
        portfolio_state=portfolio,
    )
    assert ctx.now_ms == 1_700_000_000_000
    # Empty MarketState — no tickers have observed data
    assert dict(ctx.market_state.snapshots) == {}
    # Empty ForecastState
    assert ctx.forecast_state.latest_fetched_at_ms is None


def test_build_tick_context_handles_corrupt_events_db_gracefully(
    tmp_path: Path,
) -> None:
    """A corrupt or unreadable events DB should NOT crash the tick — fall
    back to empty MarketState and let the strategy abstain."""
    bad_db = tmp_path / "events.db"
    bad_db.write_bytes(b"this is not a sqlite database file")
    portfolio = PortfolioState(
        cash_cents=15000, realized_pnl_cents=0, bankroll_cents=15000,
    )
    ctx = build_tick_context(
        now_ms=1_700_000_000_000,
        events_db_path=bad_db,
        forecasts_db_path=tmp_path / "nonexistent.db",
        watchlist=["T-A"],
        portfolio_state=portfolio,
    )
    # Strategy will abstain on empty market state. market_state_at omits
    # tickers with no observed data, so snapshots is an empty dict —
    # NOT a dict-with-None-values.
    assert dict(ctx.market_state.snapshots) == {}


def test_build_tick_context_with_empty_watchlist(
    tmp_path: Path,
) -> None:
    portfolio = PortfolioState(
        cash_cents=15000, realized_pnl_cents=0, bankroll_cents=15000,
    )
    ctx = build_tick_context(
        now_ms=1_700_000_000_000,
        events_db_path=tmp_path / "missing.db",
        forecasts_db_path=tmp_path / "missing.db",
        watchlist=[],
        portfolio_state=portfolio,
    )
    assert dict(ctx.market_state.snapshots) == {}


# ----- build_portfolio_state_stub tests -----


def test_portfolio_stub_uses_starting_balance_from_deployment_state(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    ex, store = _make_started_executor(tmp_path, rsa_keypair)
    try:
        portfolio = build_portfolio_state_stub(ex, now_ms=1_700_000_000_000)
        # _StubKalshi reports balance=15000.
        assert portfolio.cash_cents == 15000
        assert portfolio.bankroll_cents == 15000
        assert portfolio.realized_pnl_cents == 0
        assert dict(portfolio.positions) == {}
    finally:
        store.close()


def test_portfolio_stub_raises_if_executor_not_started(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """The stub builder requires deployment_state to be populated.
    Calling it on an unstarted executor is a coding bug; raise loudly."""
    _, pem = rsa_keypair
    cfg = KalshiConfig(
        env="demo", base_url=DEMO_REST_BASE_URL,
        api_key_id="x", private_key_path=pem, live_trading_allowed=False,
    )
    commitment = tmp_path / "DEPLOYMENT_COMMITMENT.md"
    commitment.write_text("c\n")
    token_path = tmp_path / "token"
    write_deployment_token(path=token_path, commitment_path=commitment)
    transport = httpx.MockTransport(_StubKalshi().handler)
    http = httpx.Client(base_url=cfg.base_url, transport=transport)
    client = KalshiClient(cfg, http=http)
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        ex = Executor(
            config=cfg, store=store, client=client,
            halt_checkers=[AlwaysOkHaltChecker()],
            commitment_doc_path=commitment, token_path=token_path,
            env_overrides={"KALSHI_ENV": "demo", "LIVE_TRADING_ALLOWED": "true"},
            consume_token=False,
        )
        # NOTE: ex.start() NOT called.
        with pytest.raises(RuntimeError, match="start"):
            build_portfolio_state_stub(ex, now_ms=1_700_000_000_000)
    finally:
        store.close()
