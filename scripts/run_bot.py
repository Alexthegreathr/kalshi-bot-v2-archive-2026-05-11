"""Live execution bot — Phase 5 step 5a main-loop scaffolding.

Usage:
    python scripts/run_bot.py [--max-runtime-hours 24] [--cadence-seconds 60]

Prerequisites for a live run:
  1. Preflight script ran successfully (writes data/.deployment_token)
  2. ``scripts/collect.py`` is running concurrently (keeps
     data/events_<env>.db current)
  3. ``scripts/collect_forecasts.py`` is running concurrently (keeps
     data/forecasts_<env>.db current)
  4. config/risk.yaml's bankroll_cents matches the actual Kalshi
     account balance at deployment go-live
  5. EnsembleStrategy's calibration_config.yaml is locked at the
     hash recorded in deployment_state

The bot:
  - Loads KalshiConfig from .env
  - Opens ExecutionStore at data/execution_<env>.db
  - Constructs KalshiClient (REST), EnsembleStrategy (with locked
    calibration), the four real halt checkers, and Executor
  - Constructs UserStreamCollector with executor's on_fill /
    on_order_update / on_control callbacks
  - Runs Executor.start() (unified startup reconciliation)
  - Enters the main cadence loop: every 60s, build TickContext,
    call strategy.on_tick, hand intents to executor.process_intents
  - Catches SIGINT/SIGTERM and shuts down gracefully (cancels the
    user-stream task, writes a shutdown lifecycle row)

Step 5a status:
  - Settlement tracking is STUBBED. capital_unchanged halts every
    tick because sum_realized_pnl_cents is None. This is intentional
    — the full settlement-detection module lands in step 5b.
  - PortfolioState is a minimal stub (empty positions, cash from
    starting balance). EnsembleStrategy v1 is buy-only and stateless,
    so this works for the loop architecture validation.
  - Position computation in startup reconciliation uses the
    orders-aggregate proxy. fills-derived computation lands in
    step 5c.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path

from kalshi_bot.client import KalshiClient
from kalshi_bot.config import ConfigError, load_config, load_risk_config, load_watchlist
from kalshi_bot.execution import (
    CapitalFloorChecker,
    CapitalUnchangedChecker,
    EdgeEvidenceAgeChecker,
    Executor,
    ExecutionStore,
    ExecutorGateError,
    PositionMismatchError,
    ThresholdUnmodifiedChecker,
)
from kalshi_bot.execution.main_loop import run_bot_main_loop
from kalshi_bot.execution.schema import execution_db_path
from kalshi_bot.user_stream import UserStreamCollector


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_BACKTEST_CONFIG_PATH = _PROJECT_ROOT / "config" / "backtest.yaml"
_RISK_CONFIG_PATH = _PROJECT_ROOT / "config" / "risk.yaml"
_WATCHLIST_PATH = _PROJECT_ROOT / "config" / "watchlist.yaml"
_COMMITMENT_DOC_PATH = _PROJECT_ROOT / "DEPLOYMENT_COMMITMENT.md"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 5 live execution bot. Runs the EnsembleStrategy "
                    "against Kalshi via the executor's halt-check loop.",
    )
    parser.add_argument(
        "--max-runtime-hours",
        type=float,
        default=None,
        help="If set, the bot self-terminates after this many hours. "
             "Used by the step-9 24h demo run.",
    )
    parser.add_argument(
        "--cadence-seconds",
        type=float,
        default=60.0,
        help="Tick cadence (default 60s, matching backtest config).",
    )
    parser.add_argument(
        "--calibration-config",
        type=Path,
        required=True,
        help="Path to the locked calibration_config.yaml produced by "
             "the Phase 3d calibration tool.",
    )
    return parser.parse_args()


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )


def _import_ensemble_strategy() -> type:
    """Import EnsembleStrategy lazily.

    The strategy lives in ``examples/`` and is not part of the main
    package. Importing it eagerly at module top would couple this
    script to the example, so we resolve the path at runtime.
    """
    examples_dir = _PROJECT_ROOT / "examples"
    if str(examples_dir) not in sys.path:
        sys.path.insert(0, str(examples_dir))
    from ensemble_strategy import EnsembleStrategy  # noqa: PLC0415
    return EnsembleStrategy


async def _amain(args: argparse.Namespace) -> int:
    log = logging.getLogger("kalshi_bot.run_bot")

    # ----- Load all configuration up front so any error happens
    # ----- before we open the WebSocket or instantiate the executor.
    try:
        config = load_config()
        risk_config = load_risk_config(_RISK_CONFIG_PATH)
        watchlist = load_watchlist(_WATCHLIST_PATH)
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2

    if not args.calibration_config.is_file():
        print(
            f"Calibration config not found at {args.calibration_config}",
            file=sys.stderr,
        )
        return 2

    events_db_path = _PROJECT_ROOT / f"data/events_{config.env}.db"
    forecasts_db_path = _PROJECT_ROOT / f"data/forecasts_{config.env}.db"
    execution_db = _PROJECT_ROOT / execution_db_path(config.env)

    log.info(
        "run_bot: env=%s base_url=%s execution_db=%s",
        config.env, config.base_url, execution_db,
    )
    log.info(
        "run_bot: events_db=%s forecasts_db=%s",
        events_db_path, forecasts_db_path,
    )
    if not events_db_path.is_file():
        log.warning(
            "run_bot: events DB does not exist at %s. The bot will run "
            "with empty MarketState until collect.py populates it. Make "
            "sure scripts/collect.py is running concurrently.",
            events_db_path,
        )
    if not forecasts_db_path.is_file():
        log.warning(
            "run_bot: forecasts DB does not exist at %s. Make sure "
            "scripts/collect_forecasts.py is running concurrently.",
            forecasts_db_path,
        )

    # ----- Construct strategy, client, store, halt checkers, executor.
    EnsembleStrategy = _import_ensemble_strategy()
    strategy = EnsembleStrategy(args.calibration_config)
    client = KalshiClient(config)
    store = ExecutionStore(execution_db)

    halt_checkers = [
        CapitalFloorChecker(),
        EdgeEvidenceAgeChecker(),
        ThresholdUnmodifiedChecker(
            backtest_config_path=_BACKTEST_CONFIG_PATH,
            calibration_config_path=args.calibration_config,
        ),
        CapitalUnchangedChecker(),
    ]

    try:
        executor = Executor(
            config=config,
            store=store,
            client=client,
            halt_checkers=halt_checkers,
            commitment_doc_path=_COMMITMENT_DOC_PATH,
            backtest_config_path=_BACKTEST_CONFIG_PATH,
            calibration_config_path=args.calibration_config,
        )
    except ExecutorGateError as exc:
        print(f"EXECUTOR GATE: {exc}", file=sys.stderr)
        store.close()
        client.close()
        return 2

    user_stream = UserStreamCollector(
        config=config,
        on_fill=executor.on_fill,
        on_order_update=executor.on_order_update,
        on_control=executor.on_control,
    )

    # ----- Run startup reconciliation. Halt loudly on any mismatch.
    try:
        executor.start()
    except PositionMismatchError as exc:
        print(str(exc), file=sys.stderr)
        store.close()
        client.close()
        return 1
    except ExecutorGateError as exc:
        print(f"EXECUTOR GATE (start): {exc}", file=sys.stderr)
        store.close()
        client.close()
        return 2

    # ----- Wire SIGTERM/SIGINT to cancel the loop.
    loop = asyncio.get_running_loop()
    main_task: asyncio.Task[object] | None = None

    def _request_stop(signum: int) -> None:
        signame = signal.Signals(signum).name
        log.info("run_bot: %s received; requesting graceful shutdown", signame)
        if main_task is not None and not main_task.done():
            main_task.cancel()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop, sig.value)
        except NotImplementedError:
            pass  # Windows / restricted env

    # ----- Run the main loop.
    rc = 0
    main_task = asyncio.create_task(
        run_bot_main_loop(
            executor=executor,
            strategy=strategy,
            user_stream=user_stream,
            events_db_path=events_db_path,
            forecasts_db_path=forecasts_db_path,
            watchlist=watchlist,
            cadence_seconds=args.cadence_seconds,
            max_runtime_hours=args.max_runtime_hours,
        ),
        name="run-bot-main-loop",
    )
    try:
        result = await main_task
        log.info(
            "run_bot: main loop exited normally — ticks=%d stop_reason=%s",
            result.ticks_executed, result.stop_reason,
        )
    except asyncio.CancelledError:
        log.info("run_bot: main loop cancelled")
        rc = 0
    except Exception as exc:  # noqa: BLE001 — top-level guard
        log.exception("run_bot: main loop crashed: %s", exc)
        rc = 1
    finally:
        executor.shutdown(reason="run_bot_exit")
        store.close()
        client.close()

    return rc


def main() -> int:
    _configure_logging()
    args = _parse_args()
    try:
        return asyncio.run(_amain(args))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
