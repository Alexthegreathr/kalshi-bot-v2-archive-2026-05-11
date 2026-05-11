"""Phase 3a entrypoint: run a backtest end-to-end and write a report.

Usage:

    python scripts/backtest.py \\
        --start-ts 2026-04-26T14:00:00Z \\
        --end-ts   2026-04-27T05:59:00Z \\
        --strategy examples.null_strategy:NullStrategy \\
        --watchlist KXHIGHNY-26APR26-T58 \\
        --watchlist KXHIGHNY-26APR26-B57.5 \\
        --watchlist KXHIGHNY-26APR26-B53.5

Defaults:
    --config         config/backtest.yaml
    --events-db      data/events_prod.db
    --forecasts-db   data/forecasts_prod.db
    --settlements-db data/settlements_prod.db
    --series-fees-db data/series_fees_prod.db
    --report-out     backtests/<UTC ISO timestamp>/

Production safety: refuses to run on ``data/events_demo.db`` unless
``--allow-demo`` is passed. Refuses to run on a demo events DB
silently because backtest results consumed by Phase 5 risk decisions
must be from real production tape.

Pre-flight: the harness will fail loud if any settled ticker in the
window is absent from the settlements cache, or if any series in the
watchlist is absent from the series-fees cache. Run
``scripts/fetch_settlements.py`` and ``scripts/fetch_series_fees.py``
before this script if those caches are stale.

The report directory contains:
  - result.json     canonical JSON of the BacktestResult
  - summary.md      human-readable headline metrics
  - config.yaml     echoed config for reproducibility
  - replay_seed.txt explicit no-seeds audit message
"""

from __future__ import annotations

import argparse
import importlib
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

# Make src/ importable without `pip install -e .`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from kalshi_bot.backtest.config import (  # noqa: E402
    BacktestConfigError,
    load_backtest_config,
)
from kalshi_bot.backtest.harness import HarnessInputs, run  # noqa: E402
from kalshi_bot.backtest.report import write_report  # noqa: E402
from kalshi_bot.metrics import (  # noqa: E402
    compute_brier,
    compute_fee_drag,
    compute_max_drawdown,
    compute_pnl,
)
from kalshi_bot.strategy import Strategy  # noqa: E402


def _parse_iso_to_ms(s: str) -> int:
    """ISO-8601 UTC → epoch milliseconds."""
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _import_strategy(
    import_path: str,
    *,
    strategy_config: Path | None = None,
) -> Strategy:
    """Import a Strategy from 'module.path:ClassName' notation.

    If ``strategy_config`` is provided, the class is constructed with
    that path as the sole positional argument — this is the convention
    the Phase 3d ``EnsembleStrategy`` uses to load its calibration
    parameters. Strategies that don't need configuration (NullStrategy,
    MidPriceStrategy) are constructed with no args; if the user passes
    ``--strategy-config`` to one of them the construction will fail
    loudly because the strategy's ``__init__`` won't accept it.
    """
    if ":" not in import_path:
        raise SystemExit(
            f"--strategy must be 'module.path:ClassName', got "
            f"{import_path!r}"
        )
    mod_path, cls_name = import_path.rsplit(":", 1)
    try:
        mod = importlib.import_module(mod_path)
    except ImportError as exc:
        raise SystemExit(f"could not import {mod_path}: {exc}") from exc
    if not hasattr(mod, cls_name):
        raise SystemExit(f"{mod_path} has no attribute {cls_name}")
    cls = getattr(mod, cls_name)
    try:
        if strategy_config is not None:
            instance = cls(strategy_config)
        else:
            instance = cls()
    except TypeError as exc:
        raise SystemExit(
            f"could not construct {import_path}: {exc}. "
            f"Strategies that need a calibration config require "
            f"--strategy-config <path>."
        ) from exc
    if not isinstance(instance, Strategy):
        raise SystemExit(
            f"{import_path} does not satisfy the Strategy protocol "
            f"(needs name() and on_tick() methods)"
        )
    return instance


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--start-ts", required=True,
        help="ISO-8601 UTC start timestamp (e.g. 2026-04-26T14:00:00Z).",
    )
    parser.add_argument(
        "--end-ts", required=True,
        help="ISO-8601 UTC end timestamp.",
    )
    parser.add_argument(
        "--strategy", required=True,
        help=(
            "Python import path to a Strategy class, e.g. "
            "'examples.null_strategy:NullStrategy'."
        ),
    )
    parser.add_argument(
        "--watchlist", action="append", default=[],
        help="Ticker to include (repeatable). At least one required.",
    )
    parser.add_argument(
        "--config",
        default=str(_PROJECT_ROOT / "config" / "backtest.yaml"),
        help="Backtest config YAML path (default: config/backtest.yaml).",
    )
    parser.add_argument(
        "--events-db",
        default=str(_PROJECT_ROOT / "data" / "events_prod.db"),
        help="Path to events DB (default: data/events_prod.db).",
    )
    parser.add_argument(
        "--forecasts-db",
        default=str(_PROJECT_ROOT / "data" / "forecasts_prod.db"),
        help="Path to forecasts DB (default: data/forecasts_prod.db).",
    )
    parser.add_argument(
        "--settlements-db",
        default=str(_PROJECT_ROOT / "data" / "settlements_prod.db"),
        help="Path to settlements cache DB (default: data/settlements_prod.db).",
    )
    parser.add_argument(
        "--series-fees-db",
        default=str(_PROJECT_ROOT / "data" / "series_fees_prod.db"),
        help="Path to series-fees cache DB (default: data/series_fees_prod.db).",
    )
    parser.add_argument(
        "--report-out", default=None,
        help=(
            "Report output directory. Default: "
            "backtests/<UTC ISO timestamp>/."
        ),
    )
    parser.add_argument(
        "--allow-demo", action="store_true",
        help="Allow running on a demo events DB (default: refuse).",
    )
    parser.add_argument(
        "--strategy-config", default=None,
        help=(
            "Optional path to a strategy-specific config file (e.g. "
            "the calibration_config.yaml produced by "
            "scripts/calibrate_ensemble.py for EnsembleStrategy). "
            "Strategies without configuration (NullStrategy, "
            "MidPriceStrategy) ignore this and must be invoked "
            "without it."
        ),
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    log = logging.getLogger("backtest")

    if not args.watchlist:
        log.error("--watchlist is required (pass at least one)")
        return 2

    # Demo-DB guard.
    events_db = Path(args.events_db)
    if "demo" in events_db.name and not args.allow_demo:
        log.error(
            "refusing to run on demo events DB (%s) without --allow-demo",
            events_db,
        )
        log.error(
            "backtest results consumed downstream must be from real "
            "production tape; pass --allow-demo only for harness "
            "smoke tests."
        )
        return 2
    if "demo" in events_db.name and args.allow_demo:
        log.warning(
            "running on demo events DB %s — results NOT suitable for "
            "Phase 5 risk decisions",
            events_db,
        )

    try:
        cfg = load_backtest_config(Path(args.config))
    except BacktestConfigError as exc:
        log.error("config error: %s", exc)
        return 2

    try:
        start_ms = _parse_iso_to_ms(args.start_ts)
        end_ms = _parse_iso_to_ms(args.end_ts)
    except ValueError as exc:
        log.error("invalid --start-ts / --end-ts: %s", exc)
        return 2
    if start_ms >= end_ms:
        log.error(
            "--start-ts (%d ms) must be < --end-ts (%d ms)",
            start_ms, end_ms,
        )
        return 2

    strategy_config = (
        Path(args.strategy_config) if args.strategy_config else None
    )
    strategy = _import_strategy(
        args.strategy, strategy_config=strategy_config,
    )

    inputs = HarnessInputs(
        strategy=strategy,
        config=cfg,
        watchlist=tuple(args.watchlist),
        start_ms=start_ms,
        end_ms=end_ms,
        events_db=events_db,
        forecasts_db=Path(args.forecasts_db),
        settlements_db=Path(args.settlements_db),
        series_fees_db=Path(args.series_fees_db),
    )

    log.info(
        "backtest: strategy=%s start=%s end=%s watchlist=%d tickers",
        strategy.name(), args.start_ts, args.end_ts, len(args.watchlist),
    )

    result = run(inputs)

    # Default report_out: backtests/<run timestamp>/
    if args.report_out is None:
        run_stamp = datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H-%M-%SZ"
        )
        out_dir = _PROJECT_ROOT / "backtests" / run_stamp
    else:
        out_dir = Path(args.report_out)

    write_report(result, out_dir)
    log.info("backtest: wrote report to %s", out_dir)

    # stdout summary table
    pnl = compute_pnl(result)
    drag = compute_fee_drag(result)
    brier = compute_brier(result)
    dd = compute_max_drawdown(result)
    print()
    print("=" * 64)
    print(f"  Backtest summary — {strategy.name()}")
    print("=" * 64)
    print(f"  Window:          {args.start_ts} → {args.end_ts}")
    print(f"  Watchlist:       {', '.join(args.watchlist)}")
    print(f"  Intents:         {len(result.intents)}")
    print(f"  Fills:           {len(result.fills)}")
    print(f"  Settlements:     {len(result.settlements)}")
    print(f"  Net P&L:         {pnl.net_pnl_cents:+}¢")
    print(f"  Fees paid:       {pnl.fees_paid_cents}¢")
    print(f"  Fee drag:        {drag.drag_pct * 100:.2f}%")
    if brier.live_brier_score is not None:
        print(
            f"  Brier (live):    {brier.live_brier_score:.4f} "
            f"(skill {brier.live_brier_skill_score:+.4f}, "
            f"n={brier.live_n})"
        )
    print(f"  Max drawdown:    {dd.max_drawdown_cents}¢")
    print(f"  Open positions:  {pnl.open_position_count}")
    print()
    print(f"  Full report:     {out_dir}/summary.md")
    print("=" * 64)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
