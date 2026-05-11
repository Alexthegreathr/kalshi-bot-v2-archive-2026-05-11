"""Phase 3d calibration CLI.

Loads forecasts and observations from the prod databases, fits the
two ``EnsembleStrategy`` parameters on the 70-day training slice,
evaluates on the 19-day held-out test slice, classifies the verdict,
and writes the four artefacts the brief specifies under
``data/calibration/ensemble_calibration_<timestamp>/``.

Outcome 3 (overconfident) triggers a single σ × 1.2 retry per the
Phase 3d pre-commitment. The retry re-evaluates the test set with
inflated σ and re-classifies; if the retry is still Outcome 3 the
report surfaces the result without further tuning.

Usage::

    .venv/bin/python -m scripts.calibrate_ensemble \\
        --forecasts data/forecasts_prod.db \\
        --observations data/observations_prod.db \\
        --output-root data/calibration

The defaults match the Phase 3d brief: training 2026-01-28 through
2026-04-07 inclusive, test 2026-04-08 through 2026-04-26 inclusive.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path

from kalshi_bot.calibration.evaluate import (
    EvaluationResult,
    compute_climate_baseline,
    evaluate_test_set,
)
from kalshi_bot.calibration.fit import (
    DEFAULT_K_GRID,
    SweepResult,
    fit_base_sigma,
    sweep_k,
)
from kalshi_bot.calibration.loader import (
    CalibrationDataset,
    load_calibration_dataset,
)
from kalshi_bot.calibration.reports import (
    CalibrationArtefacts,
    write_reports,
)
from kalshi_bot.calibration.verdict import Outcome, classify_verdict


_DEFAULT_TRAIN_START = date(2026, 1, 28)
_DEFAULT_TRAIN_END = date(2026, 4, 7)
_DEFAULT_TEST_START = date(2026, 4, 8)
_DEFAULT_TEST_END = date(2026, 4, 26)
_SIGMA_RETRY_SCALE = 1.2


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3d ensemble calibration analysis"
    )
    parser.add_argument(
        "--forecasts", type=Path, required=True,
        help="Path to forecasts_prod.db",
    )
    parser.add_argument(
        "--observations", type=Path, required=True,
        help="Path to observations_prod.db",
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=Path("data/calibration"),
        help="Directory under which a timestamped run dir is created",
    )
    parser.add_argument(
        "--train-start", type=date.fromisoformat,
        default=_DEFAULT_TRAIN_START,
    )
    parser.add_argument(
        "--train-end", type=date.fromisoformat,
        default=_DEFAULT_TRAIN_END,
    )
    parser.add_argument(
        "--test-start", type=date.fromisoformat,
        default=_DEFAULT_TEST_START,
    )
    parser.add_argument(
        "--test-end", type=date.fromisoformat,
        default=_DEFAULT_TEST_END,
    )
    parser.add_argument(
        "--n-bootstrap", type=int, default=1000,
        help="Bootstrap iterations for BSS CI (default 1000)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Bootstrap RNG seed for determinism",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    output_dir = args.output_root / f"ensemble_calibration_{timestamp}"

    print(f"[calibrate] loading dataset from {args.forecasts} + {args.observations}")
    dataset = load_calibration_dataset(
        forecasts_db_path=args.forecasts,
        observations_db_path=args.observations,
        train_start=args.train_start,
        train_end=args.train_end,
        test_start=args.test_start,
        test_end=args.test_end,
    )
    print(
        f"[calibrate] training={len(dataset.training)} days, "
        f"test={len(dataset.test)} days, "
        f"excluded={len(dataset.excluded_dates)}"
    )
    if not dataset.training:
        print("[calibrate] FATAL: no usable training days", file=sys.stderr)
        return 2
    if not dataset.test:
        print("[calibrate] FATAL: no usable test days", file=sys.stderr)
        return 2

    print("[calibrate] Stage 1: fitting base_sigma_f")
    base_sigma_f = fit_base_sigma(dataset.training)
    print(f"[calibrate]   base_sigma_f = {base_sigma_f:.4f}")

    print("[calibrate] Stage 2: sweeping k")
    sweep = sweep_k(
        training=dataset.training,
        base_sigma_f=base_sigma_f,
        k_grid=DEFAULT_K_GRID,
    )
    for k, brier in sorted(sweep.per_k_brier.items()):
        marker = "←" if k == sweep.best_k else " "
        print(f"[calibrate]   k={k:.1f} brier={brier:.6f} {marker}")
    print(f"[calibrate]   best_k = {sweep.best_k}")

    climate = compute_climate_baseline(dataset.training)
    print(
        f"[calibrate] climate baseline: thresholds={climate.threshold_yes_rate:.3f}, "
        f"ranges={climate.range_yes_rate:.3f}"
    )

    eval_result, sweep_used, sigma_retry_applied = _evaluate_with_retry(
        dataset=dataset,
        sweep=sweep,
        climate=climate,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )

    verdict = classify_verdict(eval_result)
    print("[calibrate] " + verdict.summary.splitlines()[0])

    artefacts = CalibrationArtefacts(
        dataset=dataset,
        sweep=sweep_used,
        climate=climate,
        evaluation=eval_result,
        verdict=verdict,
        sigma_retry_applied=sigma_retry_applied,
        run_timestamp_iso=timestamp,
    )
    write_reports(artefacts=artefacts, output_dir=output_dir)
    print(f"[calibrate] wrote artefacts to {output_dir}")
    return 0


def _evaluate_with_retry(
    *,
    dataset: CalibrationDataset,
    sweep: SweepResult,
    climate,
    n_bootstrap: int,
    seed: int,
) -> tuple[EvaluationResult, SweepResult, bool]:
    """Evaluate the test set; retry once with σ × 1.2 if Outcome 3."""
    eval_result = evaluate_test_set(
        test=dataset.test,
        base_sigma_f=sweep.base_sigma_f,
        k=sweep.best_k,
        climate=climate,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    verdict = classify_verdict(eval_result)
    if verdict.outcome != Outcome.OVERCONFIDENT:
        return eval_result, sweep, False
    print(
        f"[calibrate] Outcome 3 detected; retrying with σ × {_SIGMA_RETRY_SCALE}"
    )
    inflated_sigma = sweep.base_sigma_f * _SIGMA_RETRY_SCALE
    retry_eval = evaluate_test_set(
        test=dataset.test,
        base_sigma_f=inflated_sigma,
        k=sweep.best_k,
        climate=climate,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    retry_sweep = replace(sweep, base_sigma_f=inflated_sigma)
    return retry_eval, retry_sweep, True


if __name__ == "__main__":
    raise SystemExit(main())
