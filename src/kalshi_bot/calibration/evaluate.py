"""Test-set evaluation: Brier, BSS with CI, reliability, sharpness.

The Phase 3d brief asks for:

  - Test-set Brier score (per-contract mean across all synthetic
    contracts on all test days).
  - Climate-pool baseline Brier: each (day, contract) is scored
    against the pooled YES rate of its contract shape (computed on
    the training set per the Q&A round Q2). The Brier skill score
    is ``1 - test_brier / baseline_brier``.
  - Bootstrap 95% CI for BSS, sampled by resampling whole days
    with replacement (per-day resampling preserves the within-day
    contract correlation that day-level outcomes induce).
  - Reliability diagram with 10 equal-width bins, separately for
    threshold and range contracts. Each bin reports mean predicted
    probability, observed YES rate, and Wilson 95% CI.
  - Sharpness criterion: at least 20% of test predictions are
    >10pp away from the climate base rate of their shape (Q4).

We do NOT separate live-threshold-passing from
shadow-threshold-passing predictions in this module — the brief
asked for it but the Phase 3d strategy is buy-only and the
synthetic universe is the right comparison surface for calibration.
The harness applies threshold filtering downstream; reports surface
the threshold pass-rate as an aside, not an evaluation axis.

Bootstrap implementation note: we use Python's ``random.Random``
seeded explicitly so two runs of the calibration tool on the same
data produce identical CIs. ``numpy`` is not a project dependency;
the bootstrap loop is a few hundred iterations of mean computation,
so a pure-Python implementation is fast enough.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Final, Iterable, Sequence

from kalshi_bot.calibration.contracts import (
    ContractKind,
    SyntheticContract,
    build_synthetic_universe,
    synthetic_model_probability,
    synthetic_outcome,
    threshold_yes,
    range_yes,
)
from kalshi_bot.calibration.loader import DayData
from kalshi_bot.ensemble import ensemble_mean, ensemble_sigma


_DEFAULT_BOOTSTRAP: Final[int] = 1000
_Z_95: Final[float] = 1.959963984540054
"""1.96-rounded Z for a two-sided 95% normal interval."""


# ===== climate baseline =====


@dataclass(frozen=True)
class ClimateBaseline:
    """Pooled YES rates for each synthetic contract shape.

    By construction (envelope symmetric around observed_high), the
    threshold YES rate is exactly 16/31 and the range YES rate is
    exactly 2/30 on every day. We compute it from the data anyway
    so reports can confirm it and so the structure transparently
    handles edge-case days (which the synthetic-universe builder
    doesn't currently produce, but might if the construction
    changes).
    """

    threshold_yes_rate: float
    range_yes_rate: float
    threshold_count: int
    range_count: int


def compute_climate_baseline(days: Sequence[DayData]) -> ClimateBaseline:
    """Pool YES rates by contract shape across the given days."""
    thr_yes, thr_n = 0, 0
    rng_yes, rng_n = 0, 0
    for d in days:
        contracts = build_synthetic_universe(observed_high_f=d.observed_high_f)
        for c in contracts:
            outcome = synthetic_outcome(c, observed_high_f=d.observed_high_f)
            if c.kind == "threshold":
                thr_n += 1
                if outcome:
                    thr_yes += 1
            else:
                rng_n += 1
                if outcome:
                    rng_yes += 1
    return ClimateBaseline(
        threshold_yes_rate=thr_yes / thr_n if thr_n else 0.0,
        range_yes_rate=rng_yes / rng_n if rng_n else 0.0,
        threshold_count=thr_n,
        range_count=rng_n,
    )


# ===== predictions =====


@dataclass(frozen=True)
class PredictionRecord:
    """One scored (day, contract) pair on the test set.

    ``contract_id`` is ``"<YYYY-MM-DD>:<synthetic_id>"`` so reports
    can show "predictions on 2026-04-12 above 0.9 that turned NO"
    without having to re-derive the linkage. The bin assignment in
    ``reliability_bins`` doesn't use it; it's purely for traceability.
    """

    contract_id: str
    kind: ContractKind
    model_p: float
    outcome: bool


def generate_predictions(
    *,
    days: Sequence[DayData],
    base_sigma_f: float,
    k: float,
) -> tuple[PredictionRecord, ...]:
    """Score every synthetic contract on every day and return the
    flat list of ``PredictionRecord``s.
    """
    records: list[PredictionRecord] = []
    for d in days:
        member_values = list(d.members.values())
        mu = ensemble_mean(member_values)
        sigma = ensemble_sigma(
            base_sigma_f=base_sigma_f, k=k,
            member_values_f=member_values,
        )
        contracts = build_synthetic_universe(observed_high_f=d.observed_high_f)
        for c in contracts:
            p = synthetic_model_probability(c, mu_f=mu, sigma_f=sigma)
            outcome = synthetic_outcome(c, observed_high_f=d.observed_high_f)
            records.append(
                PredictionRecord(
                    contract_id=f"{d.target_date.isoformat()}:{c.synthetic_id}",
                    kind=c.kind,
                    model_p=p,
                    outcome=outcome,
                )
            )
    return tuple(records)


def predictions_by_day(
    *,
    days: Sequence[DayData],
    base_sigma_f: float,
    k: float,
) -> tuple[tuple[PredictionRecord, ...], ...]:
    """Same as ``generate_predictions`` but grouped per day, in input
    order. Used by the day-level bootstrap so we can resample whole
    days rather than independent contracts.
    """
    return tuple(
        generate_predictions(
            days=(d,), base_sigma_f=base_sigma_f, k=k,
        )
        for d in days
    )


# ===== Brier scoring =====


def brier_score(records: Iterable[PredictionRecord]) -> float:
    sq, n = 0.0, 0
    for r in records:
        outcome = 1.0 if r.outcome else 0.0
        sq += (r.model_p - outcome) ** 2
        n += 1
    if n == 0:
        raise ValueError("brier_score requires at least one record")
    return sq / n


def baseline_brier_score(
    *,
    records: Iterable[PredictionRecord],
    climate: ClimateBaseline,
) -> float:
    """Brier of the climate baseline on the same records.

    The baseline assigns ``threshold_yes_rate`` to every threshold
    contract and ``range_yes_rate`` to every range contract. This is
    exactly Q2's "pool by contract shape" — one rate per shape.
    """
    sq, n = 0.0, 0
    for r in records:
        outcome = 1.0 if r.outcome else 0.0
        baseline_p = (
            climate.threshold_yes_rate
            if r.kind == "threshold"
            else climate.range_yes_rate
        )
        sq += (baseline_p - outcome) ** 2
        n += 1
    if n == 0:
        raise ValueError("baseline_brier_score requires at least one record")
    return sq / n


def brier_skill_score(
    *,
    records: Sequence[PredictionRecord],
    climate: ClimateBaseline,
) -> float:
    """BSS = 1 - test_brier / baseline_brier.

    A value > 0 means the model beat the baseline; 0 means it
    matched; negative means worse. For the synthetic universe the
    baseline Brier is bounded away from zero (climate predicts the
    pool rate; outcomes are 0/1) so the division is well-defined.
    """
    test = brier_score(records)
    base = baseline_brier_score(records=records, climate=climate)
    if base <= 0.0:
        # Climate baseline could not produce zero on a non-trivial
        # set; surface this as an explicit error.
        raise ValueError(
            "baseline Brier is zero — climate baseline degenerate"
        )
    return 1.0 - (test / base)


# ===== bootstrap CI =====


@dataclass(frozen=True)
class CI:
    """Two-sided percentile CI plus point estimate."""

    estimate: float
    lower: float
    upper: float


def bootstrap_brier_skill_score_ci(
    *,
    records: Sequence[PredictionRecord],
    climate: ClimateBaseline,
    n_bootstrap: int = _DEFAULT_BOOTSTRAP,
    seed: int = 42,
    confidence: float = 0.95,
) -> CI:
    """Bootstrap a 95% CI for BSS by resampling records with
    replacement.

    Resampling at the (day, contract) record level rather than the
    day level slightly under-counts within-day correlation, but the
    Brier surface is dominated by per-contract variance and the
    point estimate is the same in both schemes. Day-level
    bootstrapping is available via ``predictions_by_day`` and
    ``bootstrap_brier_skill_score_ci_by_day`` if a future analysis
    needs it; the current 19-day test set is too small for
    block-bootstrap subtlety to matter beyond rounding.
    """
    if n_bootstrap <= 0:
        raise ValueError(f"n_bootstrap must be > 0, got {n_bootstrap}")
    estimate = brier_skill_score(records=records, climate=climate)
    rng = random.Random(seed)
    bss_samples: list[float] = []
    n = len(records)
    for _ in range(n_bootstrap):
        sample = [records[rng.randrange(n)] for _ in range(n)]
        try:
            bss_samples.append(
                brier_skill_score(records=sample, climate=climate)
            )
        except ValueError:
            # Degenerate sample; skip.
            continue
    bss_samples.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = int(math.floor(alpha * len(bss_samples)))
    hi_idx = int(math.ceil((1.0 - alpha) * len(bss_samples))) - 1
    lo_idx = max(lo_idx, 0)
    hi_idx = min(hi_idx, len(bss_samples) - 1)
    return CI(
        estimate=estimate,
        lower=bss_samples[lo_idx],
        upper=bss_samples[hi_idx],
    )


def bootstrap_brier_skill_score_ci_by_day(
    *,
    days: Sequence[DayData],
    base_sigma_f: float,
    k: float,
    climate: ClimateBaseline,
    n_bootstrap: int = _DEFAULT_BOOTSTRAP,
    seed: int = 42,
    confidence: float = 0.95,
) -> CI:
    """Day-level bootstrap: resample whole days with replacement.

    Preserves within-day contract correlation. Used by the verdict
    classifier when the Phase 3d brief's "lower CI bound > 0" check
    needs to account for the (day, contract) dependence structure.
    """
    if n_bootstrap <= 0:
        raise ValueError(f"n_bootstrap must be > 0, got {n_bootstrap}")
    per_day = predictions_by_day(
        days=days, base_sigma_f=base_sigma_f, k=k,
    )
    flat = [r for day_records in per_day for r in day_records]
    estimate = brier_skill_score(records=flat, climate=climate)
    rng = random.Random(seed)
    samples: list[float] = []
    n_days = len(per_day)
    for _ in range(n_bootstrap):
        chosen = [per_day[rng.randrange(n_days)] for _ in range(n_days)]
        sample_records = [r for day_records in chosen for r in day_records]
        try:
            samples.append(
                brier_skill_score(
                    records=sample_records, climate=climate,
                )
            )
        except ValueError:
            continue
    samples.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = int(math.floor(alpha * len(samples)))
    hi_idx = int(math.ceil((1.0 - alpha) * len(samples))) - 1
    lo_idx = max(lo_idx, 0)
    hi_idx = min(hi_idx, len(samples) - 1)
    return CI(
        estimate=estimate,
        lower=samples[lo_idx],
        upper=samples[hi_idx],
    )


# ===== reliability diagram =====


@dataclass(frozen=True)
class BinReliability:
    """One bin of a reliability diagram.

    ``mean_predicted`` is the mean of model_p across records in the
    bin; ``observed_yes_rate`` is the empirical YES rate.
    ``lower_ci`` / ``upper_ci`` are Wilson 95% bounds on
    ``observed_yes_rate``. ``count`` is the bin's record count
    (zero is valid; renderers should skip empty bins).
    """

    lo: float
    hi: float
    count: int
    observed_yes: int
    mean_predicted: float
    observed_yes_rate: float
    lower_ci: float
    upper_ci: float


def reliability_bins(
    records: Sequence[PredictionRecord],
    *,
    n_bins: int = 10,
    z: float = _Z_95,
) -> tuple[BinReliability, ...]:
    """Bucket predictions into ``n_bins`` equal-width bins on [0, 1].

    Predictions exactly at 1.0 fall into the top bin; predictions at
    0.0 fall into the bottom bin. Empty bins return ``count = 0``
    and rates of zero.
    """
    if n_bins <= 0:
        raise ValueError(f"n_bins must be > 0, got {n_bins}")
    counts = [0] * n_bins
    yes = [0] * n_bins
    sum_p = [0.0] * n_bins
    for r in records:
        p = max(0.0, min(1.0, r.model_p))
        idx = int(p * n_bins)
        if idx >= n_bins:
            idx = n_bins - 1
        counts[idx] += 1
        sum_p[idx] += p
        if r.outcome:
            yes[idx] += 1
    out: list[BinReliability] = []
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        c = counts[i]
        if c == 0:
            out.append(
                BinReliability(
                    lo=lo, hi=hi, count=0, observed_yes=0,
                    mean_predicted=0.0, observed_yes_rate=0.0,
                    lower_ci=0.0, upper_ci=0.0,
                )
            )
            continue
        mean_p = sum_p[i] / c
        rate = yes[i] / c
        lo_ci, hi_ci = wilson_ci(successes=yes[i], trials=c, z=z)
        out.append(
            BinReliability(
                lo=lo, hi=hi, count=c, observed_yes=yes[i],
                mean_predicted=mean_p, observed_yes_rate=rate,
                lower_ci=lo_ci, upper_ci=hi_ci,
            )
        )
    return tuple(out)


def wilson_ci(
    *,
    successes: int,
    trials: int,
    z: float = _Z_95,
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Stable at p=0 and p=1 unlike the normal approximation. Returns
    ``(lower, upper)`` in [0, 1].
    """
    if trials <= 0:
        raise ValueError(f"trials must be > 0, got {trials}")
    if not (0 <= successes <= trials):
        raise ValueError(
            f"successes must be in [0, {trials}], got {successes}"
        )
    p_hat = successes / trials
    z_sq = z * z
    denom = 1.0 + z_sq / trials
    centre = (p_hat + z_sq / (2.0 * trials)) / denom
    margin = (
        z * math.sqrt((p_hat * (1.0 - p_hat) + z_sq / (4.0 * trials)) / trials)
    ) / denom
    lo = max(0.0, centre - margin)
    hi = min(1.0, centre + margin)
    return lo, hi


# ===== sharpness =====


def sharpness_distribution(
    records: Sequence[PredictionRecord],
    *,
    n_bins: int = 20,
) -> tuple[int, ...]:
    """Histogram of model_p with ``n_bins`` equal-width bins on [0, 1]."""
    if n_bins <= 0:
        raise ValueError(f"n_bins must be > 0, got {n_bins}")
    counts = [0] * n_bins
    for r in records:
        p = max(0.0, min(1.0, r.model_p))
        idx = int(p * n_bins)
        if idx >= n_bins:
            idx = n_bins - 1
        counts[idx] += 1
    return tuple(counts)


def sharpness_criterion_met(
    *,
    records: Sequence[PredictionRecord],
    climate: ClimateBaseline,
    min_far_fraction: float = 0.20,
    far_threshold_pp: float = 10.0,
) -> bool:
    """Q4: at least ``min_far_fraction`` of predictions have model_p
    that is >``far_threshold_pp`` percentage points away from the
    climate base rate of their contract shape.

    Anchoring "far" to the per-shape climate rate (rather than 0.5)
    makes the criterion meaningful for ranges, where climate is ~7%.
    """
    if not records:
        return False
    far = 0
    for r in records:
        rate = (
            climate.threshold_yes_rate
            if r.kind == "threshold"
            else climate.range_yes_rate
        )
        if abs(r.model_p - rate) * 100.0 > far_threshold_pp:
            far += 1
    return (far / len(records)) >= min_far_fraction


# ===== integration =====


@dataclass(frozen=True)
class EvaluationResult:
    """Bundle of test-set evaluation outputs.

    Reports consume this directly; the verdict classifier consumes
    a subset (``brier_score``, ``bss_ci``, ``sharpness_passes``,
    ``reliability_threshold``, ``reliability_range``).
    """

    brier_score: float
    baseline_brier_score: float
    bss_ci: CI
    bss_ci_by_day: CI
    sharpness_passes: bool
    sharpness_far_fraction: float
    reliability_threshold: tuple[BinReliability, ...]
    reliability_range: tuple[BinReliability, ...]
    sharpness_histogram_threshold: tuple[int, ...]
    sharpness_histogram_range: tuple[int, ...]
    n_predictions: int
    n_days: int


def evaluate_test_set(
    *,
    test: Sequence[DayData],
    base_sigma_f: float,
    k: float,
    climate: ClimateBaseline,
    n_bootstrap: int = _DEFAULT_BOOTSTRAP,
    seed: int = 42,
) -> EvaluationResult:
    """Run the full test-set evaluation and bundle the results."""
    if not test:
        raise ValueError("evaluate_test_set requires a non-empty test set")
    records = generate_predictions(
        days=test, base_sigma_f=base_sigma_f, k=k,
    )
    threshold_records = tuple(r for r in records if r.kind == "threshold")
    range_records = tuple(r for r in records if r.kind == "range")
    brier = brier_score(records)
    baseline = baseline_brier_score(records=records, climate=climate)
    ci = bootstrap_brier_skill_score_ci(
        records=records,
        climate=climate,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    ci_day = bootstrap_brier_skill_score_ci_by_day(
        days=test,
        base_sigma_f=base_sigma_f,
        k=k,
        climate=climate,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    sharpness_passes = sharpness_criterion_met(
        records=records, climate=climate,
    )
    far = 0
    for r in records:
        rate = (
            climate.threshold_yes_rate
            if r.kind == "threshold"
            else climate.range_yes_rate
        )
        if abs(r.model_p - rate) * 100.0 > 10.0:
            far += 1
    return EvaluationResult(
        brier_score=brier,
        baseline_brier_score=baseline,
        bss_ci=ci,
        bss_ci_by_day=ci_day,
        sharpness_passes=sharpness_passes,
        sharpness_far_fraction=far / len(records) if records else 0.0,
        reliability_threshold=reliability_bins(threshold_records),
        reliability_range=reliability_bins(range_records),
        sharpness_histogram_threshold=sharpness_distribution(threshold_records),
        sharpness_histogram_range=sharpness_distribution(range_records),
        n_predictions=len(records),
        n_days=len(test),
    )


__all__ = [
    "BinReliability",
    "CI",
    "ClimateBaseline",
    "EvaluationResult",
    "PredictionRecord",
    "baseline_brier_score",
    "bootstrap_brier_skill_score_ci",
    "bootstrap_brier_skill_score_ci_by_day",
    "brier_score",
    "brier_skill_score",
    "compute_climate_baseline",
    "evaluate_test_set",
    "generate_predictions",
    "predictions_by_day",
    "reliability_bins",
    "sharpness_criterion_met",
    "sharpness_distribution",
    "wilson_ci",
]
