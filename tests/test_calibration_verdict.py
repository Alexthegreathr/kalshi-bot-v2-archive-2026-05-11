"""Tests for kalshi_bot.calibration.verdict.

The verdict classifier is the consequential output of Phase 3d. The
brief locks five outcomes (Outcome 1 / 1-underpowered / 2 / 3 / 4)
with strict pre-committed responses. These tests construct crafted
``EvaluationResult`` fixtures that hit each branch.
"""

from __future__ import annotations

import pytest

from kalshi_bot.calibration.evaluate import (
    BinReliability,
    CI,
    ClimateBaseline,
    EvaluationResult,
)
from kalshi_bot.calibration.verdict import (
    Outcome,
    Verdict,
    classify_verdict,
)


# ===== fixture helpers =====


def _bin(
    *, lo: float, hi: float, count: int, observed_yes: int,
    mean_p: float | None = None,
) -> BinReliability:
    if count == 0:
        return BinReliability(
            lo=lo, hi=hi, count=0, observed_yes=0,
            mean_predicted=0.0, observed_yes_rate=0.0,
            lower_ci=0.0, upper_ci=0.0,
        )
    rate = observed_yes / count
    # Use a tight CI by setting Wilson manually (not part of the
    # contract; we only need lower_ci and upper_ci to drive the
    # classifier's diagonal checks).
    margin = 0.05
    lower_ci = max(0.0, rate - margin)
    upper_ci = min(1.0, rate + margin)
    return BinReliability(
        lo=lo, hi=hi, count=count, observed_yes=observed_yes,
        mean_predicted=mean_p if mean_p is not None else (lo + hi) / 2,
        observed_yes_rate=rate,
        lower_ci=lower_ci, upper_ci=upper_ci,
    )


def _diagonal_bins() -> tuple[BinReliability, ...]:
    """Build a 10-bin reliability that follows the diagonal closely.

    Each bin centered at (lo+hi)/2 has observed_yes_rate ≈ that
    centre. Used for Outcome 1 / 1-underpowered / 2 fixtures where
    reliability is fine and we're testing BSS branches.
    """
    bins = []
    for i in range(10):
        lo = i / 10
        hi = (i + 1) / 10
        # 100 observations per bin; observed YES rate equals centre.
        centre = (lo + hi) / 2
        observed_yes = int(round(100 * centre))
        bins.append(
            _bin(lo=lo, hi=hi, count=100, observed_yes=observed_yes,
                 mean_p=centre)
        )
    return tuple(bins)


def _overconfident_bins() -> tuple[BinReliability, ...]:
    """High-p bins predict 0.85 / 0.95 but only 0.40 / 0.50 actually
    settle YES — well below the diagonal. Low-p bins are on diagonal.
    """
    bins = []
    for i in range(10):
        lo = i / 10
        hi = (i + 1) / 10
        centre = (lo + hi) / 2
        if i >= 7:
            # Severely overconfident.
            observed_yes = int(round(100 * (centre - 0.4)))
            observed_yes = max(observed_yes, 0)
        else:
            observed_yes = int(round(100 * centre))
        bins.append(
            _bin(lo=lo, hi=hi, count=100, observed_yes=observed_yes,
                 mean_p=centre)
        )
    return tuple(bins)


def _irregular_bins() -> tuple[BinReliability, ...]:
    """Non-monotonic shape: high then low then high observed_yes_rate
    across consecutive bins in [0.4, 0.7]."""
    bins = []
    for i in range(10):
        lo = i / 10
        hi = (i + 1) / 10
        centre = (lo + hi) / 2
        if i == 4:
            observed_yes = 90
        elif i == 5:
            observed_yes = 20
        elif i == 6:
            observed_yes = 80
        else:
            observed_yes = int(round(100 * centre))
        bins.append(
            _bin(lo=lo, hi=hi, count=100, observed_yes=observed_yes,
                 mean_p=centre)
        )
    return tuple(bins)


def _make_eval_result(
    *,
    bss_estimate: float,
    bss_lower: float,
    bss_upper: float,
    sharpness_passes: bool,
    threshold_bins: tuple[BinReliability, ...] | None = None,
    range_bins: tuple[BinReliability, ...] | None = None,
) -> EvaluationResult:
    bins = _diagonal_bins()
    return EvaluationResult(
        brier_score=0.20,
        baseline_brier_score=0.25,
        bss_ci=CI(estimate=bss_estimate, lower=bss_lower, upper=bss_upper),
        bss_ci_by_day=CI(
            estimate=bss_estimate, lower=bss_lower, upper=bss_upper,
        ),
        sharpness_passes=sharpness_passes,
        sharpness_far_fraction=0.30 if sharpness_passes else 0.05,
        reliability_threshold=threshold_bins or bins,
        reliability_range=range_bins or bins,
        sharpness_histogram_threshold=tuple([10] * 20),
        sharpness_histogram_range=tuple([10] * 20),
        n_predictions=2000,
        n_days=19,
    )


# ===== outcome branches =====


class TestOutcome1Clear:
    def test_high_bss_with_positive_lower_ci_and_sharpness_passes(
        self,
    ) -> None:
        result = _make_eval_result(
            bss_estimate=0.10,
            bss_lower=0.02,
            bss_upper=0.18,
            sharpness_passes=True,
        )
        verdict = classify_verdict(result)
        assert verdict.outcome == Outcome.CLEAR
        assert "deploy" in verdict.summary.lower() or "lock" in verdict.summary.lower()


class TestOutcome1Underpowered:
    def test_high_bss_sharpness_passes_but_lower_ci_zero(
        self,
    ) -> None:
        result = _make_eval_result(
            bss_estimate=0.07,
            bss_lower=-0.02,  # CI crosses zero
            bss_upper=0.16,
            sharpness_passes=True,
        )
        verdict = classify_verdict(result)
        assert verdict.outcome == Outcome.CLEAR_UNDERPOWERED
        assert "$150" in verdict.summary


class TestOutcome2:
    def test_low_bss_yields_outcome_2(self) -> None:
        result = _make_eval_result(
            bss_estimate=0.005,
            bss_lower=-0.03,
            bss_upper=0.05,
            sharpness_passes=True,
        )
        verdict = classify_verdict(result)
        assert verdict.outcome == Outcome.UNSHARP_OR_FLAT

    def test_unsharp_yields_outcome_2_even_if_bss_high(self) -> None:
        result = _make_eval_result(
            bss_estimate=0.10,
            bss_lower=0.02,
            bss_upper=0.18,
            sharpness_passes=False,
        )
        verdict = classify_verdict(result)
        assert verdict.outcome == Outcome.UNSHARP_OR_FLAT


class TestOutcome3:
    def test_overconfident_high_bins_yields_outcome_3(self) -> None:
        result = _make_eval_result(
            bss_estimate=0.05,
            bss_lower=0.0,
            bss_upper=0.1,
            sharpness_passes=True,
            threshold_bins=_overconfident_bins(),
        )
        verdict = classify_verdict(result)
        assert verdict.outcome == Outcome.OVERCONFIDENT


class TestOutcome4:
    def test_irregular_reliability_yields_outcome_4(self) -> None:
        result = _make_eval_result(
            bss_estimate=0.05,
            bss_lower=0.0,
            bss_upper=0.1,
            sharpness_passes=True,
            threshold_bins=_irregular_bins(),
        )
        verdict = classify_verdict(result)
        assert verdict.outcome == Outcome.IRREGULAR


class TestVerdictMessages:
    def test_verdict_first_line_is_outcome_in_clear_language(self) -> None:
        result = _make_eval_result(
            bss_estimate=0.10, bss_lower=0.02, bss_upper=0.18,
            sharpness_passes=True,
        )
        verdict = classify_verdict(result)
        first_line = verdict.summary.splitlines()[0]
        # The first line MUST surface the outcome name without burying.
        assert "Outcome 1" in first_line or "CLEAR" in first_line.upper()
