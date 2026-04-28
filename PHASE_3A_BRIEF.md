# Phase 3a — Backtest harness

Read this whole brief before writing code. Ask clarifying questions before
scaffolding. Stop after the implementation outline phase for my review
before you write production code.

## Goal

Build a backtest harness that replays historical market and forecast data
through a Strategy and produces a defensible performance report. The
harness is the trust layer of the entire bot — every backtest result we
ever look at depends on this code being correct. Prioritize correctness,
replay determinism, and explicit handling of lookahead bias over
performance, features, or elegance.

This is NOT the strategy itself. We're building the engine + two
reference strategies. The real ensemble-vs-market strategy is Phase 3d.

## Constraints from Phase 3c-i validation (read first)

The Phase 3c-i probe of Open-Meteo's historical-forecast archive
(2026-04-28; full report under
`data/validation/forecast_validation_3c-iii_probe/`) surfaced three
constraints that must be reflected in this harness from day one. Don't
treat these as Phase 3d concerns to defer — getting them wrong in 3a
will silently invalidate every backtest result we ever produce.

1. **The ensemble has 4 members, not 5.** Open-Meteo's `best_match`
   resolves to GFS for our location and is byte-equivalent to
   `gfs_seamless` in both the archive and live data. Anywhere this
   harness or its reference strategies aggregate per-model error,
   compute model spread, or describe ensemble size, treat
   `best_match` and `gfs_seamless` as a single member. The
   collector keeps pulling both because the redundancy is a free
   canary on the equivalence (see TECHDEBT.md).

   In code: when reading from `forecasts_db`, the harness should
   not treat the 5 model strings as 5 independent observations.
   Either dedupe at read time (canonicalize `best_match` →
   `gfs_seamless`), or expose a `canonical_model` column derived in
   the harness so reference strategies and metrics can opt in. The
   ensemble-vs-market strategy in 3d will need this to be
   unambiguous; expose it cleanly here.

2. **ICON gets neither preferential nor punitive weighting.** ICON's
   archive shows anomalously high apparent skill on the probe dates
   (~13 km grid resolution vs. ~25 km for the other models is the
   benign explanation; archive curation is the alarming
   explanation; we don't know yet). The reference strategies and
   any later ensemble-mean code must weight ICON the same as the
   other 3 models. Do not introduce any per-model weight
   parameter pre-emptively biased toward or against ICON. Live
   calibration data over coming months will decide.

3. **The archive serves short-lead-time forecasts (~12–24h).** Per
   Open-Meteo's documentation and confirmed empirically, the
   archive endpoint returns "the first hours of each model
   update" — i.e., short-lead forecasts, not multi-day-ahead
   snapshots. The harness must:

   - Refuse to admit a strategy that consumes forecast data more
     than ~24 hours stale. Concretely: when constructing
     `TickContext.forecast_state`, the harness should record the
     `effective_lead_time_hours` for each (model, target_date,
     target_hour) row and surface it to the strategy. Strategies
     can choose to filter, but the harness must make this visible
     so a strategy can't accidentally use a 5-day-old forecast as
     if it were day-ahead skill.
   - The reference `MidPriceStrategy` and `NullStrategy` don't use
     forecast data and aren't affected. Phase 3d will be the first
     real consumer.

   Document this constraint in `docs/backtest_constraints.md` (new
   file, terse) so a future maintainer sees it before reading the
   strategy code.

These three constraints come from a probe of 32 historical-vs-observed
pairs across 7 dates spanning 2018-01-15 to 2026-04-27. An extended
probe (22 dates total) is queued before Phase 3c-iii's full 60-day
backfill runs. If the extended probe materially changes the picture,
this section will be updated *before* you start coding 3a — if you
read this section and the validation report referenced above is older
than `git log -1 -- PHASE_3A_BRIEF.md`, ask before scaffolding.

## Strategy protocol

Define a Strategy protocol in `src/kalshi_bot/strategy.py`:

```python
class Strategy(Protocol):
    def name(self) -> str: ...
    def on_tick(self, ctx: TickContext) -> list[TradeIntent]: ...
```

`TickContext` is a frozen dataclass containing:
- `now_ms: int` — current backtest timestamp in epoch milliseconds
- `market_state: MarketState` — order books, last trades, current bid/ask
  for each watchlist ticker, reconstructed by replaying market events with
  `received_at < now_ms`
- `forecast_state: ForecastState` — all forecast rows where
  `fetched_at < now_ms`, indexed by `(model, target_date, target_hour, variable)`
- `portfolio: PortfolioState` — strategy's current open positions, cash
  balance, realized P&L so far

CRITICAL: `TickContext` must be constructed using only data with
timestamps strictly less than `now_ms`. The harness must enforce this in
code, not just by convention. A strategy receiving any data from `now_ms`
or after is a bug we treat as a fatal error, not a warning. Add a
runtime assertion that verifies this invariant on every `TickContext`
construction.

`TradeIntent` is a frozen dataclass containing:
- `ticker: str`
- `side: Literal["yes", "no"]`
- `size_contracts: int` — must be > 0
- `limit_price_cents: int` — must be in `[1, 99]`
- `model_probability: float` — strategy's estimate for the YES outcome
  of this contract, in `[0.0, 1.0]`
- `reason: str` — free-text explanation, logged but not parsed

The strategy never returns settlement outcomes, future prices, or
anything other than `TradeIntent`s. The strategy is stateless across
ticks for now — every `on_tick` call gets fresh `TickContext`, no
instance variables persist between calls. We may relax this later;
design the protocol so it's possible but not required to add state.

## Tick scheduling

The harness needs to decide when to invoke `on_tick`. Two options I
considered:

- Option A: Tick on every market event in the historical data.
- Option B: Tick on a regular cadence (e.g., every 60 seconds).

Use Option B with cadence configurable via `config/backtest.yaml`
(default: 60 seconds). Reasons:

- Option A would invoke the strategy thousands of times per minute on
  busy markets, which serves no purpose for a strategy whose signal
  updates at most every 6 hours (forecast cycle).
- Option B gives the strategy a stable temporal grid that makes results
  comparable across runs.
- The strategy can still react quickly enough — 60 seconds is plenty
  for daily-resolution weather contracts.

The configurable cadence lets us tighten it later if we ever build
strategies that need finer resolution. Don't try to support multiple
cadences in the same run. One cadence per backtest.

## Fee math

Implement Kalshi's actual fee formula in a single dedicated module
`src/kalshi_bot/fees.py`:

```python
def taker_fee_cents(price_cents: int, contracts: int) -> int:
    # Round HALF UP to nearest cent per contract, then multiply by contracts.
    # Kalshi's actual rounding rule per their fee schedule.
    # 0.07 * (price_cents/100) * (1 - price_cents/100) * 100 cents per contract
    # i.e. 7 * p * (100 - p) / 100 / 100 cents = 7 * p * (100-p) / 10000 cents per contract
    # round half up to nearest cent, then multiply.

def maker_fee_cents(price_cents: int, contracts: int) -> int:
    # 25% of taker fee, same rounding rule.
```

Fee math must be in integer cents end-to-end. No floats anywhere in the
money path. Add property tests that verify:

- Fee at 50¢ is approximately 1.75 cents per contract (round half up → 2
  cents per contract)
- Fee at 5¢ and 95¢ are equal (symmetry)
- Fee at 1¢ and 99¢ are equal (symmetry, near-zero)
- Maker fee is 25% of taker fee at every price point that doesn't hit
  rounding edge cases

Verify your formula against Kalshi's official fee schedule before
writing tests. If their published examples disagree with your formula,
fix the formula, not the tests.

## Fill model

Pessimistic only for now. A limit order from a `TradeIntent` counts as
filled if and only if a real `public_trade` event in the historical data
crosses the limit price during the period after the intent is generated
and before the next tick. Specifically:

For a YES limit buy at price `L`:

- Look for any trade event with `received_at` in
  `(intent_time, next_tick_time]` where the trade's `yes_price <= L`.
- If found, the intent is filled at `L` (the limit price), not at the
  trade's actual price — this is a conservative assumption that we
  don't get price improvement.
- Fill quantity is the minimum of intent size and the trade event's
  count.
- If the trade event's count is less than the intent size, the rest of
  the intent is dropped (we do NOT carry it forward to the next tick —
  that's a separate design we can add later).

For a YES limit sell at price `L`: symmetric, with `yes_price >= L`.

Add a configuration option `fill_model: Literal["pessimistic"]` in
`config/backtest.yaml` — only `"pessimistic"` is implemented in 3a, but
the field exists so we can add an `"optimistic"` model later for
upper-bound analysis. If config requests anything other than
`"pessimistic"`, fail loudly at startup.

Fees apply on fill: maker fee for limit orders that rest before fill,
taker fee for orders that fill immediately on placement (which under
our pessimistic model means... never, by definition; all our fills are
maker fills under this fill model). Document this clearly. The fee math
module should be agnostic to maker/taker — the harness is the thing
that decides which to apply.

## Two reference strategies

Implement these in `examples/`, not `src/`. They're for testing the
harness, not for use:

1. `examples/null_strategy.py` — `NullStrategy`. `on_tick` always
   returns `[]`. The harness should produce zero trades, zero P&L, zero
   fees on this strategy. If the report shows anything other than zeros
   across the board, the harness has a bug.

2. `examples/mid_price_strategy.py` — `MidPriceStrategy`. `on_tick`
   examines each watchlist ticker. If the spread is at least 4 cents
   AND the mid is in `[5, 95]`, place a YES limit buy at `(mid - 1)`
   and a YES limit sell at `(mid + 1)` for 1 contract each, with
   `model_probability = mid_price/100`. This is a deliberately bad
   strategy — it has no edge thesis, it's just a smoke test that the
   order placement, fill simulation, and fee math all work end-to-end.
   Expected outcome: small negative P&L from fees, zero or near-zero
   realized edge. Calibration plot should be roughly flat
   (`model_probability` has no actual relationship to outcomes).

These reference strategies are required deliverables. Without them we
can't trust the harness on the real strategy.

## Metrics module

Implement `src/kalshi_bot/metrics.py` with these computations. Each
takes the full backtest result (list of placed trades, list of fills,
list of settlements) and returns a structured result object.

1. `compute_pnl(trades, fills, settlements) -> PnLResult`
   - `gross_pnl_cents: int` — settlement value of fills minus cost basis
   - `fees_paid_cents: int` — sum of all fees on filled trades
   - `net_pnl_cents: int` — gross minus fees
   - Realized only: P&L is only counted for fills whose contract has
     settled. Open positions at end of backtest are reported separately,
     never included in P&L.

2. `compute_fee_drag(trades, fills) -> FeeDragResult`
   - `total_fees_cents: int`
   - `total_capital_deployed_cents: int` — sum of `(limit_price * size)`
     for each fill
   - `drag_pct: float` — fees / capital_deployed
   - `drag_pct_per_month: float` — annualized to monthly rate, with
     caveat in docstring that this is unreliable on short backtests

3. `compute_calibration(trades, fills, settlements, n_bins: int = 10) -> CalibrationResult`
   - For each filled trade, the
     `(model_probability, actual_settlement_outcome)` pair where
     outcome is 1 for YES settlement, 0 for NO
   - Bin by `model_probability` into `n_bins` equal-width bins on
     `[0, 1]`
   - For each bin: `avg_predicted`, `avg_observed`, `n_trades`,
     `wilson_95_ci_lower`, `wilson_95_ci_upper`
   - Returns a list of bins suitable for plotting on a reliability
     diagram
   - Shadow trades and live trades computed separately and returned in
     the same result for comparison
   - Use Wilson confidence intervals, not normal-approximation, because
     bin counts will often be small

4. `compute_brier(trades, fills, settlements) -> BrierResult`
   - `brier_score: float` — mean squared error between
     `model_probability` and outcome
   - `naive_baseline: float` — Brier of predicting the historical YES
     rate for every trade
   - `brier_skill_score: float` — `1 - (brier / naive_baseline)`.
     Positive means model beats baseline.
   - Computed separately for live trades vs. shadow+live combined

5. `compute_hit_rate_by_edge(trades, fills, settlements) -> HitRateResult`
   - Edge buckets: `[(0.5, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 100)]`
     in percentage points
   - For each bucket: `n_trades`, `win_rate`, `avg_realized_pnl_cents`,
     `wilson_95_ci` on win_rate
   - Edge measured as
     `(model_probability * 100 - market_price_cents)` at time of intent
   - Shadow and live trades reported separately

6. `compute_max_drawdown(fills, settlements) -> DrawdownResult`
   - Sort all settlements chronologically
   - Compute cumulative P&L curve (realized only)
   - Find peak-to-trough max drawdown in cents
   - Also report drawdown as percentage of peak P&L (with explicit
     handling of the peak being negative — in that case, return the
     percentage as `None` and explain in the docstring)

Each metric's docstring includes the "how it lies" caveat from our
design discussion — e.g., the calibration docstring should note that
small bin counts make calibration plot noisy and the Wilson CIs are
critical to read alongside the point estimates. These docstrings are
not optional.

## Shadow logging

The harness handles shadow logging, not the strategy. Specifically:

For each tick, the strategy returns whatever `TradeIntent`s pass the
strategy's own logic. The harness then evaluates each intent against
TWO threshold sets, defined in `config/backtest.yaml`:

```yaml
live_threshold:
  min_edge_multiple_of_fees: 2.0
  min_edge_pp: 5.0
  price_min_cents: 5
  price_max_cents: 95

shadow_threshold:
  min_edge_multiple_of_fees: 1.2
  min_edge_pp: 2.0
  price_min_cents: 3
  price_max_cents: 97
```

Each `TradeIntent` is classified at evaluation time as:

- `"live"` — passes `live_threshold`, would be placed in real trading,
  included in real-money P&L
- `"shadow_only"` — passes `shadow_threshold` but not `live_threshold`,
  recorded but not "placed" with real money
- `"rejected"` — passes neither, recorded with rejection reason but no
  further processing

All three classifications are persisted in the backtest result, so we
can analyze any of them. Live and shadow trades both go through the
fill simulator — the only difference is that live trades count toward
"real-money P&L" while shadow trades count toward "shadow P&L."

The strategy itself doesn't know about thresholds. The strategy returns
its full set of intents based on its model; the harness applies the
threshold filtering. This separation is important: strategies should
not be reasoning about thresholds, only about model probabilities and
edge.

## Replay determinism

Critical requirement: running the same backtest twice on the same data
with the same config must produce byte-for-byte identical results.
This means:

- All ordering of events must be deterministic. When two events have
  the same timestamp, define a stable secondary sort (event id, ticker
  name alphabetical, channel name alphabetical — pick a deterministic
  order).
- No use of unseeded random number generation anywhere in the harness.
- No reliance on dict iteration order for anything that affects results
  (Python 3.7+ guarantees insertion order, which is fine, but don't
  rely on hash order).
- No floating-point math in the money path. Cents are integers.
- No reliance on system time, network calls, or environment-dependent
  values during a backtest run.

Add a test that runs the same backtest twice and asserts the
`BacktestResult` objects are byte-for-byte identical when serialized to
JSON. This is non-negotiable.

## Backtest CLI

Build `scripts/backtest.py` with these flags:

- `--start-ts`, `--end-ts`: ISO timestamps bounding the backtest window
- `--strategy`: Python import path to a Strategy implementation,
  e.g., `examples.null_strategy:NullStrategy`
- `--config`: path to a backtest config YAML, default
  `config/backtest.yaml`
- `--events-db`: path to `events_prod.db` (default), should refuse to
  run on `events_demo.db` unless `--allow-demo` is also passed (loud
  warning)
- `--forecasts-db`: path to `forecasts_prod.db` (default)
- `--report-out`: directory to write the report (default:
  `backtests/<ISO_timestamp>/`)

The script:

1. Loads market events from the events DB within the time window
2. Loads forecast snapshots from the forecasts DB within the time
   window plus a 7-day lookback (forecasts published before the start
   window may still be the most recent at the start)
3. Validates the data is non-empty and that the requested watchlist
   tickers are present
4. Runs the harness
5. Writes a structured report (JSON for machine consumption + Markdown
   for human reading) to the report directory
6. Prints a summary table to stdout

The report directory contains:

- `summary.md` — human-readable report with the metric values,
  calibration plot rendered as ASCII or saved as PNG, headline P&L and
  Brier
- `result.json` — full structured result with every trade, every fill,
  every settlement, every rejected intent
- `config.yaml` — copy of the config used for this run
- `replay_seed.txt` — any random seeds used (should be empty for a
  deterministic backtest)

## Tests

Required test coverage:

1. Fee math: property tests for symmetry, monotonicity, agreement with
   Kalshi's published examples
2. Fill simulator: tests that a known sequence of trade events produces
   the expected fills given known intents
3. Lookahead bias: a test that explicitly tries to leak future data
   (e.g., a malicious strategy that tries to access data with
   timestamp > `now_ms`) and verifies the harness catches it as a
   fatal error
4. Replay determinism: identical-result test
5. Threshold classification: tests that the same `TradeIntent` is
   classified live/shadow/rejected correctly under varying thresholds
   and prices
6. Both reference strategies run cleanly end-to-end on a small
   synthetic dataset
7. Metrics: each metric's known cases — e.g., `NullStrategy` produces
   all-zeros, `MidPriceStrategy` produces nonzero fee drag and roughly
   flat calibration

## What I do NOT want in 3a

- The actual ensemble probability model. That's 3d.
- Historical forecast backfill. That's 3c.
- Any live execution code or order-placement logic.
- ML, agents, or LLM-based decisioning.
- Sharpe ratio, raw hit rate without buckets, or annualized return.
- Optimization for runtime performance. Correctness first; we can
  profile later if needed.

## Your first action

Do not start coding. Instead:

1. Read this whole brief once.
2. Ask any clarifying questions about scope, edge cases, or design
   decisions that aren't clear.
3. Propose the directory layout you'll use, the order in which you'll
   build components, and any aspects of the design where you see a
   tradeoff worth flagging.
4. Wait for my go-ahead before writing implementation code.
