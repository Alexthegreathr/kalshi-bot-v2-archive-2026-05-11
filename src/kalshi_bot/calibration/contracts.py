"""Synthetic ±15°F contract universe used by the calibration tool.

The Phase 3d Q&A round locked the synthetic universe as a load-
bearing assumption for the calibration analysis: real Kalshi
listings on KXHIGHNY don't span the full ±15°F envelope every day,
so any "did the model beat the market" measurement on real listings
would be confounded by listing selection. The synthetic universe is
a deterministic per-day set the model is scored against in isolation.

Per-day construction (centred on the observed daily high ``h``):

  - 31 threshold contracts at ``T = h - 15 .. h + 15`` inclusive,
    each "≥ T". The set is symmetric around ``h``, so 16 are YES and
    15 are NO on any given day (``T <= h`` is YES; ``T > h`` is NO).
  - 30 range contracts at ``[n, n + 1]`` for ``n = h - 15 .. h + 14``
    inclusive, with overlap (``[h-1, h]`` and ``[h, h+1]`` both
    contain ``h``). Two are YES and 28 are NO on any given day.

Implications the calibration analysis depends on:

  - The "climate base rate" pooled across all training days is
    16/31 ≈ 0.516 for thresholds and 2/30 ≈ 0.067 for ranges,
    because the per-day envelope is symmetric on observed_high.
  - The sharpness criterion (|model_p - climate_p| > 10pp) is
    well-defined: a model that always predicts climate would never
    be sharp, regardless of contract type.
  - Brier-on-thresholds weights every (day, threshold) pair equally;
    the upper-tail and lower-tail thresholds are sharpness-friendly
    (model_p is near 0 or 1) while T = h is hardest. This is the
    intended difficulty profile.

Building the envelope around ``observed_high`` (rather than
``ensemble_mean``) is deliberate: the model's mean is being
evaluated, so the contracts must not depend on the same quantity
the model produces. Anchoring to the observation creates a fair
target for both training-set fitting and held-out testing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from kalshi_bot.ensemble import range_probability, threshold_probability


_ENVELOPE_RADIUS_F: Final[int] = 15
"""Half-width of the synthetic contract envelope in °F."""


ContractKind = Literal["threshold", "range"]


@dataclass(frozen=True)
class SyntheticContract:
    """One contract in the synthetic universe.

    ``synthetic_id`` is a deterministic short string for reports —
    not a Kalshi ticker (these contracts may not exist on Kalshi).
    Threshold IDs are ``T-<n>``; range IDs are ``B-<lo>-<hi>``.
    """

    kind: ContractKind
    synthetic_id: str
    threshold_f: int | None
    lo_f: int | None
    hi_f: int | None


def build_synthetic_universe(
    *,
    observed_high_f: int,
) -> tuple[SyntheticContract, ...]:
    """Return the 61 synthetic contracts (31 threshold + 30 range)
    centred on ``observed_high_f``.

    Order: thresholds in ascending T, then ranges in ascending lo_f.
    The order is part of the contract — reports rely on stable
    iteration to keep diffs across calibration runs deterministic.
    """
    h = observed_high_f
    contracts: list[SyntheticContract] = []
    for t in range(h - _ENVELOPE_RADIUS_F, h + _ENVELOPE_RADIUS_F + 1):
        contracts.append(
            SyntheticContract(
                kind="threshold",
                synthetic_id=f"T-{t}",
                threshold_f=t,
                lo_f=None,
                hi_f=None,
            )
        )
    for n in range(h - _ENVELOPE_RADIUS_F, h + _ENVELOPE_RADIUS_F):
        contracts.append(
            SyntheticContract(
                kind="range",
                synthetic_id=f"B-{n}-{n + 1}",
                threshold_f=None,
                lo_f=n,
                hi_f=n + 1,
            )
        )
    return tuple(contracts)


def threshold_yes(*, observed_high_f: int, threshold_f: int) -> bool:
    """Outcome rule for threshold contracts: YES iff observed >= T."""
    return observed_high_f >= threshold_f


def range_yes(*, observed_high_f: int, lo_f: int, hi_f: int) -> bool:
    """Outcome rule for range contracts: YES iff observed ∈ [lo, hi]."""
    return lo_f <= observed_high_f <= hi_f


def synthetic_model_probability(
    contract: SyntheticContract,
    *,
    mu_f: float,
    sigma_f: float,
) -> float:
    """Compute the YES probability for a synthetic contract under the
    Gaussian forecast Normal(mu_f, sigma_f).

    Dispatches to ``threshold_probability`` (direction='ge') or
    ``range_probability`` per the brief's boundary-shift formulas.
    """
    if contract.kind == "threshold":
        if contract.threshold_f is None:
            raise ValueError(
                f"threshold contract missing threshold_f: {contract!r}"
            )
        return threshold_probability(
            mu_f=mu_f,
            sigma_f=sigma_f,
            threshold_f=contract.threshold_f,
            direction="ge",
        )
    if contract.kind == "range":
        if contract.lo_f is None or contract.hi_f is None:
            raise ValueError(
                f"range contract missing lo/hi: {contract!r}"
            )
        return range_probability(
            mu_f=mu_f,
            sigma_f=sigma_f,
            lo_f=contract.lo_f,
            hi_f=contract.hi_f,
        )
    raise ValueError(f"unknown contract kind: {contract.kind!r}")


def synthetic_outcome(
    contract: SyntheticContract,
    *,
    observed_high_f: int,
) -> bool:
    """Compute the YES/NO outcome for a synthetic contract."""
    if contract.kind == "threshold":
        if contract.threshold_f is None:
            raise ValueError(f"missing threshold_f: {contract!r}")
        return threshold_yes(
            observed_high_f=observed_high_f,
            threshold_f=contract.threshold_f,
        )
    if contract.kind == "range":
        if contract.lo_f is None or contract.hi_f is None:
            raise ValueError(f"missing lo/hi: {contract!r}")
        return range_yes(
            observed_high_f=observed_high_f,
            lo_f=contract.lo_f,
            hi_f=contract.hi_f,
        )
    raise ValueError(f"unknown contract kind: {contract.kind!r}")


__all__ = [
    "ContractKind",
    "SyntheticContract",
    "build_synthetic_universe",
    "range_yes",
    "synthetic_model_probability",
    "synthetic_outcome",
    "threshold_yes",
]
