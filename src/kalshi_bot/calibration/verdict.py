"""Five-way verdict classifier for Phase 3d calibration results.

The Phase 3d brief locks four outcomes; the Q&A round added a fifth
(``CLEAR_UNDERPOWERED``) for the case where the point estimate is
encouraging but the CI lower bound crosses zero — sample-size
limited rather than skill-limited.

Decision tree (in order):

  1. **IRREGULAR** — reliability shape is non-monotonic or mixed
     above/below the diagonal. Phase 3d pre-commit: stop, do not
     auto-tune. The CLI surfaces this without retry.
  2. **OVERCONFIDENT** — high-probability bins are systematically
     below the diagonal. Phase 3d pre-commit: one σ × 1.2 retry,
     then surface. The verdict module classifies; the CLI executes
     the retry.
  3. **CLEAR** — BSS point estimate > 0.05, sharpness criterion
     passes, AND day-level CI lower bound > 0. Lock parameters,
     prepare for deployment. Strategy launches at full first
     tranche ($250 per the pre-commitment).
  4. **CLEAR_UNDERPOWERED** — BSS > 0.05 and sharpness passes, but
     CI lower bound ≤ 0. Locked first-tranche $150 (Q7 (a)
     pre-commit) with first month of live treated as continued
     validation.
  5. **UNSHARP_OR_FLAT** — anything else (BSS too low, sharpness
     fails, etc.). Phase 3d pre-commit: do not iterate parameters,
     surface and discuss.

The summary string always begins with the outcome name in clear
language so reports render the verdict without burying.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final, Sequence

from kalshi_bot.calibration.evaluate import (
    BinReliability,
    EvaluationResult,
)


_BSS_CLEAR_THRESHOLD: Final[float] = 0.05
"""BSS point estimate cutoff for any "Clear" verdict (Outcome 1
or 1-underpowered). Below this we route to UNSHARP_OR_FLAT."""

_HIGH_BIN_INDEX_MIN: Final[int] = 7
"""Bins 7..9 (mean_predicted ≥ 0.7) are the "high-probability"
region the brief refers to in Outcome 3."""

_LOW_BIN_INDEX_MAX: Final[int] = 2
"""Bins 0..2 (mean_predicted ≤ 0.3) are the "low-probability"
region; we use them to disambiguate Outcome 3 from Outcome 4."""

_OVERCONFIDENCE_GAP_PP: Final[float] = 10.0
"""Minimum percentage-point gap between predicted and observed
required to flag a high bin as overconfident."""

_INVERSION_TOLERANCE_PP: Final[float] = 10.0
"""How much an observed_yes_rate can decrease moving up a bin
before it counts as a non-monotonic inversion. We use a 10pp
threshold (rather than 5pp) so single-bin sampling noise on
small datasets doesn't trip Outcome 4 — the brief explicitly
calls out small N as a known limitation."""

_MIN_INVERSIONS_FOR_IRREGULAR: Final[int] = 1
"""Even one >10pp inversion in observed_yes_rate is enough to call
the reliability shape irregular: a well-calibrated diagram should
be monotonic up to sampling noise, and the 10pp threshold already
exceeds what 100-bin samples can produce by chance."""

_MIN_BIN_COUNT_FOR_DIAGONAL: Final[int] = 20
"""Empty / sparse bins are noisy; we ignore bins with fewer
records when judging reliability shape."""


class Outcome(str, Enum):
    """The five Phase 3d outcomes.

    Subclassing ``str`` so the value serialises as a plain string in
    the verdict JSON without a custom encoder.
    """

    CLEAR = "outcome_1_clear"
    CLEAR_UNDERPOWERED = "outcome_1_underpowered"
    UNSHARP_OR_FLAT = "outcome_2_unsharp_or_flat"
    OVERCONFIDENT = "outcome_3_overconfident"
    IRREGULAR = "outcome_4_irregular"


_OUTCOME_LABELS: Final[dict[Outcome, str]] = {
    Outcome.CLEAR:
        "Outcome 1 (clear): well-calibrated, sharp, statistically distinguishable",
    Outcome.CLEAR_UNDERPOWERED:
        "Outcome 1-underpowered: encouraging point estimate, CI sample-size limited",
    Outcome.UNSHARP_OR_FLAT:
        "Outcome 2 (well-calibrated but unsharp or flat): no measurable edge",
    Outcome.OVERCONFIDENT:
        "Outcome 3 (overconfident): high-probability bins below the diagonal",
    Outcome.IRREGULAR:
        "Outcome 4 (irregular): reliability shape is non-monotonic",
}


@dataclass(frozen=True)
class Verdict:
    """The classified outcome plus a human-readable summary.

    ``recommended_action`` is the operational response per the
    Phase 3d pre-commitments. Reports render this verbatim so the
    response is locked-in by the brief, not invented at run time.
    """

    outcome: Outcome
    summary: str
    recommended_action: str
    diagnostic_notes: tuple[str, ...]


def classify_verdict(
    eval_result: EvaluationResult,
    *,
    bss_clear_threshold: float = _BSS_CLEAR_THRESHOLD,
) -> Verdict:
    """Classify a calibration result into one of the five outcomes."""
    notes: list[str] = []

    shape_thr = _classify_reliability_shape(
        eval_result.reliability_threshold, notes, "threshold",
    )
    shape_rng = _classify_reliability_shape(
        eval_result.reliability_range, notes, "range",
    )

    # Order: any IRREGULAR signal outranks OVERCONFIDENT — a
    # weirdly-shaped diagram can't be "fixed" by one σ tweak.
    if "irregular" in (shape_thr, shape_rng):
        return _build_verdict(Outcome.IRREGULAR, eval_result, notes)
    if "overconfident" in (shape_thr, shape_rng):
        return _build_verdict(Outcome.OVERCONFIDENT, eval_result, notes)

    if (
        eval_result.bss_ci.estimate > bss_clear_threshold
        and eval_result.sharpness_passes
    ):
        if eval_result.bss_ci_by_day.lower > 0.0:
            return _build_verdict(Outcome.CLEAR, eval_result, notes)
        return _build_verdict(
            Outcome.CLEAR_UNDERPOWERED, eval_result, notes,
        )
    return _build_verdict(Outcome.UNSHARP_OR_FLAT, eval_result, notes)


def _build_verdict(
    outcome: Outcome,
    eval_result: EvaluationResult,
    notes: list[str],
) -> Verdict:
    """Render the textual fields for a classified outcome."""
    summary = _OUTCOME_LABELS[outcome]
    bss = eval_result.bss_ci
    bss_day = eval_result.bss_ci_by_day
    body_lines = [
        summary,
        "",
        f"  Brier score: {eval_result.brier_score:.4f}",
        f"  Baseline Brier: {eval_result.baseline_brier_score:.4f}",
        (
            f"  BSS estimate: {bss.estimate:+.4f} "
            f"(record CI [{bss.lower:+.4f}, {bss.upper:+.4f}], "
            f"day CI [{bss_day.lower:+.4f}, {bss_day.upper:+.4f}])"
        ),
        (
            f"  Sharpness: {'passes' if eval_result.sharpness_passes else 'fails'} "
            f"({eval_result.sharpness_far_fraction*100:.1f}% of predictions "
            f">10pp from climate)"
        ),
        f"  N predictions: {eval_result.n_predictions} across {eval_result.n_days} test days",
    ]
    action = _action_for_outcome(outcome)
    body_lines.extend(["", "Recommended action:", f"  {action}"])
    body = "\n".join(body_lines)
    return Verdict(
        outcome=outcome,
        summary=body,
        recommended_action=action,
        diagnostic_notes=tuple(notes),
    )


def _action_for_outcome(outcome: Outcome) -> str:
    """Pre-committed operational response per the Phase 3d brief."""
    if outcome == Outcome.CLEAR:
        return (
            "Lock parameters and deploy at the full first tranche "
            "(per the pre-commitment, $250). Treat the first month "
            "of live results as a normal validation pass."
        )
    if outcome == Outcome.CLEAR_UNDERPOWERED:
        return (
            "Deploy at the underpowered first tranche of $150 "
            "(per Q7 (a) pre-commitment). Treat the first month "
            "of live results as a continued validation leg; scale "
            "to the full first tranche only if live calibration "
            "matches expected."
        )
    if outcome == Outcome.UNSHARP_OR_FLAT:
        return (
            "Do not iterate parameters (per pre-commitment). "
            "Surface the result and discuss whether to filter for "
            "rare sharp predictions only or rethink the strategy."
        )
    if outcome == Outcome.OVERCONFIDENT:
        return (
            "Do one automated retry with σ scaled by 1.2x "
            "(per pre-commitment). If still overconfident, surface "
            "without further tuning and treat as a reliability fail."
        )
    if outcome == Outcome.IRREGULAR:
        return (
            "Stop and investigate (per pre-commitment). Do not "
            "auto-tune; weirdly-shaped reliability is a signal of "
            "structural model error, not a tuning problem."
        )
    raise ValueError(f"unknown outcome: {outcome!r}")


# ===== reliability shape detectors =====


def _classify_reliability_shape(
    bins: Sequence[BinReliability],
    notes: list[str],
    label: str,
) -> str:
    """Classify a reliability diagram as 'ok', 'overconfident', or
    'irregular'.

    Decision:
      - Find every bin (with enough records) whose observed_yes_rate
        falls outside ``[lo - tolerance, hi + tolerance]``. These
        are diagonal violations.
      - If every violation is in a high-probability bin (index
        >= 7) AND every violation is downward (rate < lo - tol):
        → 'overconfident'.
      - Otherwise, if any violation exists at all: → 'irregular'.
      - Else: → 'ok'.

    A "high-bin-below" violation is the brief's Outcome 3
    signature; a wider σ scales the high tail down toward the
    diagonal. Any other deviation pattern (mid-range bins off
    diagonal, low bins above, mixed directions) is structural and
    not σ-tunable, hence Outcome 4.
    """
    tol = _OVERCONFIDENCE_GAP_PP / 100.0
    high_below_count = 0
    other_violation_count = 0
    for i, b in enumerate(bins):
        if b.count < _MIN_BIN_COUNT_FOR_DIAGONAL:
            continue
        rate_below = b.observed_yes_rate < b.lo - tol
        rate_above = b.observed_yes_rate > b.hi + tol
        if rate_below and i >= _HIGH_BIN_INDEX_MIN:
            high_below_count += 1
        elif rate_below or rate_above:
            other_violation_count += 1
    if other_violation_count > 0:
        notes.append(
            f"{label}: {other_violation_count} mid/low-bin diagonal "
            f"violation(s) — structural reliability mis-shape"
        )
        return "irregular"
    if high_below_count > 0:
        notes.append(
            f"{label}: {high_below_count} high-probability bin(s) "
            f"below the diagonal"
        )
        return "overconfident"
    return "ok"


__all__ = ["Outcome", "Verdict", "classify_verdict"]
