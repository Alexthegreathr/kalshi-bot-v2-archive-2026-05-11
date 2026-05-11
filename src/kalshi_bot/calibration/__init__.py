"""Phase 3d ensemble calibration analysis.

The calibration package is the offline analysis tool that fits the
``EnsembleStrategy``'s two parameters (``base_sigma_f`` and ``k``) on a
training slice of the backfilled forecast/observation data and renders
a verdict on whether the resulting model has edge on the held-out test
slice.

Public surfaces:

  - ``loader`` — reads forecasts_prod.db + observations_prod.db,
    canonicalises the 5 raw Open-Meteo models into 4 ensemble members
    (``best_match`` and ``gfs_seamless`` collapse), pairs forecasts
    with observed daily highs, and applies the date-bound 70/19 split
    documented in the brief (training: 2026-01-28..2026-04-07,
    test: 2026-04-08..2026-04-26).

  - ``contracts`` — the synthetic ±15°F contract universe per day
    (31 threshold contracts + 30 range contracts, centered on the
    observed daily high). This is the load-bearing assumption noted
    in the Phase 3d Q&A round: real Kalshi listings don't span the
    full envelope every day, so we evaluate calibration on a
    deterministic synthetic universe and accept that "did this beat
    the market" is a separate post-deployment measurement.

  - ``fit`` — Stage 1 (``base_sigma_f`` from training residual stdev)
    and Stage 2 (sweep of ``k`` over a fixed grid, picking the value
    that minimises Brier on training).

  - ``evaluate`` — test-set Brier, climate-pool baseline (one base
    rate per contract shape), Brier skill score with bootstrap CI,
    reliability diagram with Wilson 95% CIs per bin, sharpness
    distribution, and the sharpness criterion (|model_p - climate_p|
    > 10pp on at least 20% of test predictions).

  - ``verdict`` — five-way classifier (Outcome 1 / 1-underpowered /
    2 / 3 / 4) per the pre-commitments locked in the Q&A round.

  - ``reports`` — writers for ``training_summary.md``, ``test_summary.md``,
    ``verdict.md`` (markdown + JSON), and ``calibration_config.yaml``.

The calibration tool is invoked via ``scripts/calibrate_ensemble.py``.
The strategy itself does not import from this package — only the YAML
config is the runtime contract.
"""
