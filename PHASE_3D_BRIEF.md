# Phase 3d — Ensemble probability strategy and calibration analysis

Read this whole brief before writing code. Ask clarifying questions before
scaffolding. Stop after the implementation outline phase for review before
writing production code. Same discipline as Phase 3a.

## Goal

Build the actual ensemble-vs-market probability strategy and the
calibration analysis tooling that determines whether it has edge. This is
the first phase where strategy *content* is built, not just strategy
*infrastructure*. The output is two things: a Strategy implementation that
can be plugged into the existing harness, and a calibration analysis tool
that runs the strategy across historical data and produces a verdict on
whether it has edge.

The trust layer is already built. Phase 3a's harness, fee math, fill
simulator, threshold classification, settlement logic, lookahead
enforcement, and metrics module all stand. Phase 3d builds on top.

## Ensemble construction

Four ensemble members:
- `best_match_gfs`: the equivalence class. `best_match` and
  `gfs_seamless` are byte-equivalent in our archive (verified across
  all 22 probe dates and all 89 backfill dates). Treat as one member.
  At read time, prefer `best_match`'s value; if missing, fall back to
  `gfs_seamless`.
- `ecmwf_ifs025`
- `icon_seamless`
- `gem_seamless`

If any of the four members has missing data for a given (date,
target_hour) tuple, the ensemble for that tuple has fewer members. Do
not impute missing forecasts. Strategies should handle 2–4 member cases
gracefully; a 1-member or 0-member case at evaluation time should result
in no intent generated (the strategy abstains).

Document this in the strategy module's docstring: "We collapsed
`best_match` and `gfs_seamless` after empirical verification of
byte-equivalence across 111 (model, date) pairs. Re-validate this
equivalence per the TECHDEBT review trigger."

## Probability model

For any given target date and target hour:
1. Pull the 4 ensemble member forecasts at the chosen lead time
2. Compute `ensemble_mean` = mean of member predictions
3. Compute `ensemble_spread` = standard deviation of member predictions
   (use sample stdev, ddof=1)
4. Compute `σ = base_σ + k × ensemble_spread`
5. The temperature distribution is `Normal(ensemble_mean, σ)`

`base_σ` and `k` are parameters fit during calibration analysis (see
below). Do not hardcode them in the strategy; load from a calibration
config file produced by the analysis tool.

For a contract with reported-high range `[lo_F, hi_F]` (inclusive integer
endpoints):
- `model_probability = Φ((hi_F + 0.5 - μ) / σ) - Φ((lo_F - 0.5 - μ) / σ)`
- The 0.5°F shifts handle integer rounding of the observed high

For a threshold contract with "≥ T_F" (where T_F is the smallest
qualifying integer):
- `model_probability = 1 - Φ((T_F - 0.5 - μ) / σ)`

For a threshold contract with "≤ T_F":
- `model_probability = Φ((T_F + 0.5 - μ) / σ)`

Use `scipy.stats.norm` or equivalent for the CDF. Float math is fine
here — we're producing a probability, not a money quantity. The
probability is converted to integer ¢ to compare to market price.

Do not clip extreme tail probabilities. The threshold filtering at the
harness layer (price ∈ [5¢, 95¢] for live, [3¢, 97¢] for shadow)
handles tail-skepticism.

## Lead-time discipline

The strategy reads `forecast_state.effective_lead_time_hours` for each
forecast row. Two rules:

1. Hard cutoff at 14:00 ET. The strategy generates no intents for any
   tick where `now_ms` (converted to America/New_York) is at or after
   14:00 ET on the same calendar day as the contract's settlement.

2. Ignore stale forecasts. The strategy only uses forecasts where
   `effective_lead_time_hours` is between 6 and 24 inclusive. Forecasts
   older than 24 hours are discarded; forecasts younger than 6 hours
   are also discarded (those are essentially "current observations" and
   represent the regime we explicitly chose not to compete in).

If after both filters fewer than 2 ensemble members have valid
forecasts for the target, the strategy abstains for that tick.

## Strategy class

Implement `examples/ensemble_strategy.py` as `EnsembleStrategy`:

```python
class EnsembleStrategy:
    def __init__(self, calibration_config_path: Path) -> None:
        # Load base_σ and k from the YAML produced by calibration analysis
        ...

    def name(self) -> str:
        return "EnsembleStrategy"

    def on_tick(self, ctx: TickContext) -> list[TradeIntent]:
        # 1. Check hard cutoff. If after 14:00 ET, return [].
        # 2. For each ticker in ctx.market_state:
        #    a. Pull ensemble forecasts subject to lead-time discipline
        #    b. If <2 valid members, skip ticker
        #    c. Compute (μ, σ) per the probability model
        #    d. Identify contract range from ticker
        #    e. Compute model_probability per the boundary-shift formulas
        #    f. Get current market mid-price (from yes_bid/yes_ask)
        #    g. If model_probability > market_mid by enough to clear the
        #       threshold, emit a buy intent. Limit price = market_ask
        #       (immediate fill at ask) OR mid-1 cent (resting limit, save
        #       fees) — see "limit pricing" below.
        # 3. Return list of intents.
```

Constraints on this class:
- Stateless across ticks (no instance variables other than calibration
  parameters)
- No data access except through `ctx`
- All intents are buys; we never short on KXHIGHNY (Kalshi semantics —
  if we want to exit a position, that's a separate sell intent which
  the harness handles, but `EnsembleStrategy` doesn't generate sells in
  v1)
- Document in the docstring: "v1 of EnsembleStrategy is buy-only.
  Position management (selling to close) is a v2 concern. Current
  behavior: held positions exit only at settlement."

## Limit pricing

For each buy intent, set `limit_price_cents = market_yes_ask_cents - 1`.

Reasoning:
- `market_yes_ask` is the price an aggressive taker would pay
- `(ask - 1)` is one cent inside the spread, on our side
- This makes us a maker (resting limit order) most of the time, paying
  lower fees
- If the market moves toward us, we get filled at our limit
- If the market moves away, we don't get filled — which is the right
  outcome for a strategy that wants to capture edge, not chase

Edge cases:
- If `market_yes_ask` is 1¢ (already at floor), `limit_price_cents = 0`
  is invalid. In this case, abstain (no intent) — the contract is too
  cheap for this strategy to add value.
- If `market_yes_ask - 1` is at or below `market_yes_bid`, also abstain
  — the spread is too tight for our maker pricing to apply.
- If `market_yes_ask` is unavailable (no ask in the book), abstain.

Document these explicitly in the strategy.

## Calibration analysis tool

Build `scripts/calibrate_ensemble.py`. This is the heart of Phase 3d.

The tool:
1. Loads the 89 days of backfilled forecast data + observations
2. Splits time-based: 70/19. First 70 days (2026-01-28 through
   2026-04-07 inclusive) for fitting. Last 19 days (2026-04-08 through
   2026-04-26) held out for testing.
3. Fits parameters `base_σ` and `k` using a simple two-stage procedure:
   - Stage 1: Estimate `base_σ` as the standard deviation of
     `(ensemble_mean - observed_high)` across the 70-day training set
   - Stage 2: Sweep `k` across {0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0}. For
     each `k` value, compute Brier score on the 70-day training set
     across all (date, contract) combinations the strategy would have
     evaluated. Pick the `k` that minimizes Brier on training.
   - Note: this is "simple" parameter fitting per Decision 1's lock. We
     are deliberately not doing maximum likelihood, cross-validation
     within training, or any more sophisticated optimization.
4. With the fit `(base_σ, k)`, evaluate on the 19-day held-out test
   set. Compute:
   - Calibration: reliability diagram with 10 bins, Wilson 95% CIs,
     separately for live-threshold-passing and shadow-threshold-passing
     trades
   - Brier score on test set
   - Brier skill score vs. baseline (baseline = predict the
     climatological YES rate of each contract type, computed from the
     70-day training data)
   - Sharpness: distribution of predicted probabilities (histogram). A
     sharp model has predictions spread across the [0,1] range; an
     unsharp model has predictions clumped near the base rate.
5. Produce a verdict report at
   `data/calibration/ensemble_calibration_<timestamp>/` with:
   - `calibration_config.yaml` (the fit `base_σ` and `k`, ready to be
     loaded by `EnsembleStrategy`)
   - `training_summary.md` (calibration on training set, sharpness on
     training, parameter sweep results)
   - `test_summary.md` (calibration on test set with explicit
     confidence intervals, Brier skill score with CI, sharpness on
     test, sample size acknowledgment)
   - `verdict.md` (machine-readable JSON + human-readable Markdown
     classification of the result into Outcome 1/2/3/4 per the
     pre-commitments)

The verdict classification:
- Outcome 1 (well-calibrated and sharp): test Brier skill score > 0.05
  with lower CI bound > 0, AND prediction distribution shows
  non-trivial sharpness (e.g., at least 20% of predictions are >10pp
  away from the climatological base rate). Lock parameters, ready for
  deployment.
- Outcome 2 (well-calibrated but unsharp): calibration is good
  (reliability diagram on diagonal within CIs) but Brier skill score is
  near zero or its CI crosses zero, OR predictions are clumped near
  base rate. Per pre-commitment: do not iterate parameters. Surface the
  result, note that strategy may need to filter for rare sharp
  predictions only.
- Outcome 3 (poorly calibrated, overconfident): reliability diagram
  below diagonal at high probabilities. Per pre-commitment: increase σ
  (the calibration tool can do one automated retry with σ scaled by
  1.2x; if still overconfident, surface the result without further
  tuning).
- Outcome 4 (other irregular pattern): non-monotonic or weirdly-shaped
  reliability diagram. Per pre-commitment: stop and investigate, do not
  auto-tune.

The verdict report's first line is the outcome classification in clear
language. No burying.

## What goes into the strategy's reasoning field

For every `TradeIntent` the strategy emits, populate the reason field
with structured content:

```
f"ensemble_mean={μ:.2f} sigma={σ:.2f} model_p={p:.3f} market_mid={mid:.3f} edge={edge_pp:.1f}pp lead_time={lt}h n_members={n}"
```

This makes every intent debuggable without having to re-run the
strategy. The metrics layer can parse these for analysis.

## Tests required

1. `EnsembleStrategy` unit tests:
   - On synthetic forecast data with known μ and σ, verify the
     probability calculation matches `scipy.stats.norm.cdf` within 1e-9
   - Verify the boundary-shift correctly produces P(reported_high == 57)
     when the contract is "57 to 57"
   - Verify the hard cutoff at 14:00 ET (test with a tick at 13:59 ET
     emits intents, tick at 14:00 ET emits `[]`)
   - Verify lead-time filtering (forecasts <6h or >24h are excluded)
   - Verify abstention when <2 valid members
   - Verify the limit pricing edge cases (ask=1, tight spread, missing
     ask)
   - Verify buy-only behavior (no sells generated even with held
     positions)

2. Calibration tool tests:
   - 70/19 split is correct and date-bounded
   - Two-stage parameter fitting produces deterministic results given
     fixed input data
   - Verdict classifier correctly identifies known synthetic Outcome 1,
     2, 3, 4 cases
   - Wilson CIs computed correctly for small bin sizes

3. End-to-end:
   - `EnsembleStrategy` with a known calibration config produces
     deterministic output on the same backtest input
   - Calibration tool's `training_summary` and `test_summary` are
     self-consistent (test set never overlaps training)

## What I do NOT want in 3d

- Position management (closing trades, taking profit, cutting losses).
  v1 holds to settlement.
- Real-time observation ingestion. We chose 4a (hard cutoff) explicitly;
  observation blending is not in scope.
- Multi-day strategies, multi-session state, learning across days, etc.
- ML models, LLM-based decisioning, RL.
- More than two tunable parameters in the probability model. `base_σ`
  and `k` only.
- Sophisticated bias correction (per-model offsets, seasonal
  adjustments, etc.). Phase 3d is the simple version. If calibration
  shows systematic bias by model or season, that's data we use to
  inform a possible Phase 3e — not a workaround during fitting.

## Build order

1. `EnsembleStrategy` class + unit tests (no calibration yet, parameters
   hardcoded for testing)
2. Calibration tool: data loading + 70/19 split + Stage 1 `base_σ`
   estimation
3. Calibration tool: Stage 2 parameter sweep
4. Calibration tool: test-set evaluation + reliability diagram + Brier
   + sharpness
5. Verdict classifier with the four pre-committed outcomes
6. Report writers (`training_summary.md`, `test_summary.md`,
   `verdict.md`, `calibration_config.yaml`)
7. End-to-end run on the actual 89 days of backfilled data
8. STOP. Present the verdict report for review.

The verdict review is the consequential checkpoint. Do not auto-proceed
to Phase 5 or anything else after the verdict; the result determines
what happens next, and that's a conversation, not an automation.

## Your first action

Do not start coding. Read the whole brief. Then:
1. Ask clarifying questions about scope or design
2. Propose the directory layout and confirm the build order
3. Flag any tradeoffs you see worth surfacing
4. Wait for go-ahead before implementation

Same discipline as Phase 3a. Stop at the proposed-layout stage for
review.
