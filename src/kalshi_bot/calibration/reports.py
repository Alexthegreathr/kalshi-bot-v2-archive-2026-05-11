"""Report writers for the Phase 3d calibration tool.

Produces four artefacts in a per-run output directory:

  - ``calibration_config.yaml`` — the runtime contract for
    ``EnsembleStrategy``. Two numeric keys (``base_sigma_f``, ``k``)
    plus a ``meta`` block with the run timestamp and the dataset
    fingerprint so a future debug session can match a strategy
    config back to the calibration that produced it.

  - ``training_summary.md`` — fitting context. Documents the
    synthetic ±15°F contract universe (a load-bearing assumption
    flagged in the Phase 3d Q&A round), the 70/19 split sizes,
    excluded dates and reasons, the Stage 1 base_σ result, and the
    full Stage 2 k-sweep curve.

  - ``test_summary.md`` — held-out evaluation. Brier on test,
    baseline Brier, BSS with both record-level and day-level
    bootstrap CIs, sharpness criterion outcome, the reliability
    table for both contract shapes, and the post-deployment
    validation note from Tradeoff 4 of the Q&A round.

  - ``verdict.md`` and ``verdict.json`` — outcome classification
    plus recommended action. ``verdict.md`` opens with the outcome
    on the first non-heading line so the result isn't buried.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from kalshi_bot.calibration.evaluate import (
    ClimateBaseline,
    EvaluationResult,
)
from kalshi_bot.calibration.fit import SweepResult
from kalshi_bot.calibration.loader import CalibrationDataset
from kalshi_bot.calibration.verdict import Verdict


@dataclass(frozen=True)
class CalibrationArtefacts:
    """Bundle passed to ``write_reports``.

    ``sigma_retry_applied`` flags whether the σ × 1.2 retry was
    triggered (Outcome 3 pre-commit) — reports surface this so the
    operator knows whether they're looking at the original fit or
    the post-retry fit.
    """

    dataset: CalibrationDataset
    sweep: SweepResult
    climate: ClimateBaseline
    evaluation: EvaluationResult
    verdict: Verdict
    sigma_retry_applied: bool
    run_timestamp_iso: str


def write_reports(
    *,
    artefacts: CalibrationArtefacts,
    output_dir: Path,
) -> None:
    """Render all four artefacts under ``output_dir``.

    Creates the directory if it doesn't exist (the CLI passes a
    timestamped path under ``data/calibration/``).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_config(artefacts=artefacts, output_dir=output_dir)
    _write_training_summary(artefacts=artefacts, output_dir=output_dir)
    _write_test_summary(artefacts=artefacts, output_dir=output_dir)
    _write_verdict(artefacts=artefacts, output_dir=output_dir)


# ===== calibration_config.yaml =====


def _write_config(
    *, artefacts: CalibrationArtefacts, output_dir: Path,
) -> None:
    payload = {
        "base_sigma_f": float(artefacts.sweep.base_sigma_f),
        "k": float(artefacts.sweep.best_k),
        "meta": {
            "run_timestamp": artefacts.run_timestamp_iso,
            "training_days": len(artefacts.dataset.training),
            "test_days": len(artefacts.dataset.test),
            "sigma_retry_applied": artefacts.sigma_retry_applied,
            "verdict_outcome": artefacts.verdict.outcome.value,
        },
    }
    (output_dir / "calibration_config.yaml").write_text(
        yaml.safe_dump(payload, sort_keys=False)
    )


# ===== training_summary.md =====


def _write_training_summary(
    *, artefacts: CalibrationArtefacts, output_dir: Path,
) -> None:
    sweep_lines = [
        f"| {k:.2f} | {brier:.6f} |"
        for k, brier in sorted(artefacts.sweep.per_k_brier.items())
    ]
    excluded_train = [
        e for e in artefacts.dataset.excluded_dates
        if e.split == "training"
    ]
    excluded_lines = [
        f"- {e.target_date.isoformat()}: {e.reason}"
        for e in excluded_train
    ] or ["(none)"]
    body = f"""# Phase 3d calibration — training summary

Run timestamp: `{artefacts.run_timestamp_iso}`

## Synthetic ±15°F contract universe (load-bearing assumption)

The calibration tool evaluates the Gaussian forecast distribution
against a deterministic synthetic contract universe per day, NOT
against the contracts Kalshi actually listed on those dates. Per
day:

- 31 threshold contracts at integer T from `obs - 15` to `obs + 15`
  inclusive (each "≥ T"). 16 are YES on the day, 15 are NO.
- 30 range contracts at `[n, n+1]` for integer n from `obs - 15` to
  `obs + 14` inclusive. 2 are YES on the day, 28 are NO.

This is the Phase 3d Q&A-round commitment Q1: "synthetic ±15°F …
both threshold and range contracts at every integer in envelope".
The pooled climate base rates are 16/31 ≈ {artefacts.climate.threshold_yes_rate:.3f}
for thresholds and 2/30 ≈ {artefacts.climate.range_yes_rate:.3f} for ranges.

## Dataset

- Training days used: {len(artefacts.dataset.training)}
- Test days used: {len(artefacts.dataset.test)}
- Excluded training days: {len(excluded_train)}

Excluded training dates:

{chr(10).join(excluded_lines)}

## Stage 1: base_sigma_f

base_sigma_f = **{artefacts.sweep.base_sigma_f:.4f}** °F

Computed as the sample stdev (ddof=1) of `(ensemble_mean -
observed_high_f)` across the training set.

## Stage 2: k sweep

The k grid is `{{0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0}}`. Per-grid
training Brier:

| k | Brier (training) |
|---|------------------|
{chr(10).join(sweep_lines)}

Selected k: **{artefacts.sweep.best_k}** (minimum Brier; ties broken
by lowest k).

## Locked parameters

- `base_sigma_f` = {artefacts.sweep.base_sigma_f:.4f}
- `k` = {artefacts.sweep.best_k}

These are written to `calibration_config.yaml` and consumed by
`EnsembleStrategy` at strategy-construction time.
"""
    (output_dir / "training_summary.md").write_text(body)


# ===== test_summary.md =====


def _write_test_summary(
    *, artefacts: CalibrationArtefacts, output_dir: Path,
) -> None:
    eval_result = artefacts.evaluation
    bss = eval_result.bss_ci
    bss_day = eval_result.bss_ci_by_day
    rel_thr_lines = [
        _reliability_line(b) for b in eval_result.reliability_threshold
    ]
    rel_rng_lines = [
        _reliability_line(b) for b in eval_result.reliability_range
    ]
    sharp_status = "passes" if eval_result.sharpness_passes else "fails"
    sigma_note = ""
    if artefacts.sigma_retry_applied:
        sigma_note = (
            "\n\n## σ × 1.2 retry applied\n\n"
            "The original fit produced an Outcome 3 (overconfident) "
            "verdict; per the Phase 3d pre-commitment, σ was scaled by "
            "1.2x and the test set re-evaluated. The numbers above "
            "reflect the post-retry fit.\n"
        )
    body = f"""# Phase 3d calibration — test summary (held-out)

Run timestamp: `{artefacts.run_timestamp_iso}`

## Headline numbers

- N test days: {eval_result.n_days}
- N predictions (61 contracts × test days): {eval_result.n_predictions}
- Brier (model on test set): **{eval_result.brier_score:.4f}**
- Brier (climate baseline, pooled by shape): **{eval_result.baseline_brier_score:.4f}**
- Brier skill score: **{bss.estimate:+.4f}**
  - Record-level bootstrap 95% CI: [{bss.lower:+.4f}, {bss.upper:+.4f}]
  - Day-level bootstrap 95% CI: [{bss_day.lower:+.4f}, {bss_day.upper:+.4f}]
- Sharpness criterion: **{sharp_status}** ({eval_result.sharpness_far_fraction*100:.1f}% of
  predictions are >10pp from the climate base rate of their shape){sigma_note}

## Sample-size acknowledgment

19 test days is small. The day-level bootstrap CI captures the
within-day correlation that single-record resampling under-counts;
even so, with N≈19 days the CI is wide. The verdict classifier
includes an "Outcome 1-underpowered" branch (Phase 3d Q&A round Q7)
for cases where the point estimate is encouraging but the CI lower
bound crosses zero — these get the underpowered first-tranche $150
deployment per the pre-commitment.

## Reliability — threshold contracts

| Bin | Count | Mean predicted | Observed YES rate | Wilson 95% CI |
|---|---|---|---|---|
{chr(10).join(rel_thr_lines)}

## Reliability — range contracts

| Bin | Count | Mean predicted | Observed YES rate | Wilson 95% CI |
|---|---|---|---|---|
{chr(10).join(rel_rng_lines)}

## Post-deployment validation note

(From Tradeoff 4 of the Phase 3d Q&A round.)

Calibration here measures forecast-vs-observation skill. Whether
that skill produces edge over Kalshi market prices requires
post-deployment measurement against real fills. The first ~19
days of live trading should be treated as a second validation leg;
if live calibration diverges meaningfully from this backtest
calibration, investigate before scaling capital.
"""
    (output_dir / "test_summary.md").write_text(body)


def _reliability_line(b) -> str:
    if b.count == 0:
        return f"| [{b.lo:.2f}, {b.hi:.2f}) | 0 | — | — | — |"
    return (
        f"| [{b.lo:.2f}, {b.hi:.2f}) | {b.count} | "
        f"{b.mean_predicted:.3f} | {b.observed_yes_rate:.3f} | "
        f"[{b.lower_ci:.3f}, {b.upper_ci:.3f}] |"
    )


# ===== verdict.md and verdict.json =====


def _write_verdict(
    *, artefacts: CalibrationArtefacts, output_dir: Path,
) -> None:
    verdict = artefacts.verdict
    eval_result = artefacts.evaluation
    notes_block = "\n".join(
        f"- {note}" for note in verdict.diagnostic_notes
    ) or "- (none)"
    body = f"""# Phase 3d calibration — verdict

{verdict.summary}

## Recommended action

{verdict.recommended_action}

## Diagnostic notes

{notes_block}
"""
    (output_dir / "verdict.md").write_text(body)
    json_payload = {
        "outcome": verdict.outcome.value,
        "outcome_label": verdict.outcome.name,
        "recommended_action": verdict.recommended_action,
        "diagnostic_notes": list(verdict.diagnostic_notes),
        "brier_score": eval_result.brier_score,
        "baseline_brier_score": eval_result.baseline_brier_score,
        "bss_estimate": eval_result.bss_ci.estimate,
        "bss_record_lower": eval_result.bss_ci.lower,
        "bss_record_upper": eval_result.bss_ci.upper,
        "bss_day_lower": eval_result.bss_ci_by_day.lower,
        "bss_day_upper": eval_result.bss_ci_by_day.upper,
        "sharpness_passes": eval_result.sharpness_passes,
        "sharpness_far_fraction": eval_result.sharpness_far_fraction,
        "n_predictions": eval_result.n_predictions,
        "n_test_days": eval_result.n_days,
        "n_training_days": len(artefacts.dataset.training),
        "base_sigma_f": artefacts.sweep.base_sigma_f,
        "k": artefacts.sweep.best_k,
        "sigma_retry_applied": artefacts.sigma_retry_applied,
        "run_timestamp": artefacts.run_timestamp_iso,
    }
    (output_dir / "verdict.json").write_text(
        json.dumps(json_payload, indent=2)
    )


__all__ = ["CalibrationArtefacts", "write_reports"]
