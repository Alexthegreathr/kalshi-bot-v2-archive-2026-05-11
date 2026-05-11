"""Two-stage parameter fitting for the EnsembleStrategy.

Stage 1: ``base_sigma_f`` is the sample stdev (ddof=1) of the
``ensemble_mean - observed_high_f`` residuals across the training set.
This captures the baseline "everyone misses by this much" floor that
even a perfectly-calibrated ensemble can't shrink, before the
spread-dependent ``k`` term widens or narrows σ around it.

Stage 2: ``k`` is chosen by sweeping a fixed grid and picking the
value that minimises the synthetic-universe Brier score on the
training set. The grid is deliberate: per the brief's Decision 1
lock, fitting is intentionally simple. We do not do MLE,
within-training cross-validation, or gradient-based optimisation;
those introduce moving parts that make a small-N calibration result
harder to interpret, and the Phase 3d goal is "is there any edge at
all", not "what's the optimal edge".
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Final, Mapping, Sequence

from kalshi_bot.calibration.contracts import (
    SyntheticContract,
    build_synthetic_universe,
    synthetic_model_probability,
    synthetic_outcome,
)
from kalshi_bot.calibration.loader import DayData
from kalshi_bot.ensemble import ensemble_mean, ensemble_sigma


_MIN_DAYS_FOR_BASE_SIGMA: Final[int] = 2
"""Sample stdev with ddof=1 requires >= 2 observations."""


DEFAULT_K_GRID: Final[tuple[float, ...]] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0,
)
"""The k-sweep grid locked in the Phase 3d brief. Lifted to a module
constant so reports can quote it without re-importing the CLI."""


def fit_base_sigma(training: Sequence[DayData]) -> float:
    """Estimate ``base_sigma_f`` from the training residuals.

    Residual = ensemble_mean(canonical members) - observed_high_f.
    Returns the sample stdev (ddof=1) in °F.
    """
    if len(training) < _MIN_DAYS_FOR_BASE_SIGMA:
        raise ValueError(
            f"fit_base_sigma requires >= {_MIN_DAYS_FOR_BASE_SIGMA} "
            f"training days, got {len(training)}"
        )
    residuals = [
        statistics.fmean(d.members.values()) - float(d.observed_high_f)
        for d in training
    ]
    return statistics.stdev(residuals)


# ===== Brier helpers =====


@dataclass(frozen=True)
class BrierBreakdown:
    """Per-day Brier accounting split by contract shape.

    ``threshold_brier`` and ``range_brier`` are mean Brier across
    each shape's contracts on the day. ``threshold_count`` and
    ``range_count`` are 31 and 30 respectively for every well-formed
    day; we surface them so reports can confirm the synthetic
    universe didn't drift.
    """

    threshold_brier: float
    range_brier: float
    threshold_count: int
    range_count: int


def day_brier_breakdown(
    *,
    day: DayData,
    base_sigma_f: float,
    k: float,
) -> BrierBreakdown:
    """Compute mean Brier across thresholds and ranges for one day.

    The day's Gaussian forecast is ``Normal(ensemble_mean, σ)`` where
    ``σ = base_sigma_f + k × ensemble_spread``. Contracts come from
    the synthetic ±15°F universe centred on the observed high.
    """
    member_values = list(day.members.values())
    mu = ensemble_mean(member_values)
    sigma = ensemble_sigma(
        base_sigma_f=base_sigma_f,
        k=k,
        member_values_f=member_values,
    )
    contracts = build_synthetic_universe(
        observed_high_f=day.observed_high_f,
    )
    thr_sq, thr_n = 0.0, 0
    rng_sq, rng_n = 0.0, 0
    for c in contracts:
        p = synthetic_model_probability(c, mu_f=mu, sigma_f=sigma)
        outcome = 1.0 if synthetic_outcome(
            c, observed_high_f=day.observed_high_f,
        ) else 0.0
        sq = (p - outcome) ** 2
        if c.kind == "threshold":
            thr_sq += sq
            thr_n += 1
        else:
            rng_sq += sq
            rng_n += 1
    return BrierBreakdown(
        threshold_brier=thr_sq / thr_n if thr_n else 0.0,
        range_brier=rng_sq / rng_n if rng_n else 0.0,
        threshold_count=thr_n,
        range_count=rng_n,
    )


def aggregate_brier(
    *,
    days: Sequence[DayData],
    base_sigma_f: float,
    k: float,
) -> float:
    """Return the per-contract mean Brier across all days.

    Equally weights each (day, contract) pair — a day with the
    standard 61 synthetic contracts contributes 61 squared-error
    terms to the average. Weighting per-contract rather than per-day
    keeps the Brier score directly comparable across calibration
    runs whose dataset sizes differ.
    """
    total_sq = 0.0
    total_n = 0
    for d in days:
        breakdown = day_brier_breakdown(
            day=d, base_sigma_f=base_sigma_f, k=k,
        )
        total_sq += (
            breakdown.threshold_brier * breakdown.threshold_count
            + breakdown.range_brier * breakdown.range_count
        )
        total_n += breakdown.threshold_count + breakdown.range_count
    if total_n == 0:
        raise ValueError("aggregate_brier requires at least one day")
    return total_sq / total_n


# ===== Stage 2 sweep =====


@dataclass(frozen=True)
class SweepResult:
    """Result of the Stage-2 k sweep.

    ``per_k_brier`` maps each grid point to its training Brier; the
    full mapping is preserved (rather than just the minimum) so
    reports can render the entire curve.

    Tie-breaking: when two k values produce the same Brier within
    ``1e-12``, the lower k wins. Identical members → identical Brier
    across every k; selecting the lowest is the most parsimonious
    choice (no spread amplification when the spread is uninformative).
    """

    base_sigma_f: float
    per_k_brier: Mapping[float, float]
    best_k: float


def sweep_k(
    *,
    training: Sequence[DayData],
    base_sigma_f: float,
    k_grid: Sequence[float] = DEFAULT_K_GRID,
) -> SweepResult:
    """Sweep ``k_grid`` and return the value that minimises Brier on
    the training set.
    """
    if not training:
        raise ValueError("sweep_k requires at least one training day")
    if not k_grid:
        raise ValueError("sweep_k requires a non-empty k_grid")
    per_k: dict[float, float] = {}
    for k in k_grid:
        per_k[k] = aggregate_brier(
            days=training, base_sigma_f=base_sigma_f, k=k,
        )
    best_k = _min_with_tie_break(per_k)
    return SweepResult(
        base_sigma_f=base_sigma_f,
        per_k_brier=per_k,
        best_k=best_k,
    )


def _min_with_tie_break(per_k: Mapping[float, float]) -> float:
    """Return the k with the smallest Brier; on ties pick smaller k."""
    items = sorted(per_k.items(), key=lambda kv: (kv[1], kv[0]))
    return items[0][0]


__all__ = [
    "BrierBreakdown",
    "DEFAULT_K_GRID",
    "SweepResult",
    "aggregate_brier",
    "day_brier_breakdown",
    "fit_base_sigma",
    "sweep_k",
]
