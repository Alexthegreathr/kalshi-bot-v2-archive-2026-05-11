# Tech Debt Register

Items deferred during normal development that need future revisit.
Each entry has an opened date, a review-by date (when applicable),
and explicit context so a future maintainer (or future-you) doesn't
have to reverse-engineer the rationale.

## Open items

### 2026-04-27 — correlation_group convention may not generalize beyond KXHIGHNY

**Opened:** 2026-04-27
**Review by:** 2026-10-27 (6 months) OR first time we add a non-KXHIGHNY series, whichever comes first
**Component:** `src/kalshi_bot/backtest/harness.py` (`correlation_group`)

The aggregate-exposure cap groups tickers by their Kalshi
event_ticker (same series + same settlement underlying). Today
``correlation_group(ticker)`` extracts this by taking the leading
two dash-separated components, e.g.:

  ``KXHIGHNY-26APR27-B66.5`` → ``KXHIGHNY-26APR27``

This convention works for KXHIGHNY-style daily-settlement series.
**It may not generalize when we add a second series.** Kalshi ticker
formats vary across series — some have multi-component event_tickers
(e.g., a hypothetical ``KXBTC-15M-2026MAR15-T100K`` where the event
spans three components, not two), and others have entirely different
structures.

**Action when triggered:**

1. Pull a sample ticker from the new series and decode its
   event_ticker structure. Cross-check via the Kalshi API
   ``GET /events/{event_ticker}`` to confirm the boundary.
2. Verify that ``correlation_group(ticker)`` produces the right
   grouping — it should map every ticker on the same settlement
   underlying to the same group key.
3. If it doesn't, refactor: dispatch on series prefix to a
   per-series correlation function. Add a registry pattern with the
   new series's correlation rule.
4. Update tests in ``test_backtest_harness.py`` to cover the new
   series's grouping behaviour.
5. Document the new convention in this entry and resolve.

The risk if this is missed: a strategy concentrating exposure on
one event of the new series would slip past the aggregate cap by
appearing in multiple "correlation groups" that should actually be
one.

---

### 2026-04-27 — Fee model is conservative approximation, not Kalshi's actual mechanic

**Opened:** 2026-04-27
**Review by:** 2026-10-27 (6 months) OR after ~50 settled live trades, whichever comes first
**Component:** `src/kalshi_bot/fees.py`

`fees.py` implements the Phase 3a brief's conservative approximation:

```
per_contract_fee = round_half_up( base_rate * fee_multiplier * P * (100-P) / 100 ) cents
total_fee        = per_contract_fee * contracts
```

Kalshi's actual mechanic, per
https://docs.kalshi.com/getting_started/fee_rounding, is materially
different:

1. Trade fee is rounded UP (not half-up) to the nearest $0.0001 (one
   hundredth of a cent), not to a whole cent per contract.
2. The user's balance change is floored to the nearest cent.
3. The sub-penny gap accumulates across all fills of a single order.
4. When the accumulator exceeds $0.01, a whole-cent rebate is issued
   and the accumulator drops by $0.01.

Net effect: real Kalshi fees are typically slightly lower per fill than
the round-half-up approximation, especially on small fills where the
sub-penny accumulator absorbs the rounding overpayment. Our backtest
will systematically report fee numbers a bit higher than reality, which
biases predicted P&L *low* — the safer direction for an unproven
strategy that we don't want to over-promise on.

**Series-specific note:** KXHIGHNY's live `fee_type` is plain
`"quadratic"` (not `"quadratic_with_maker_fees"`), confirmed via
`/series/KXHIGHNY` on 2026-04-27 — `fee_multiplier=1`. KXHIGHNY charges
the same to makers and takers; no maker discount applies. The
`fee_for_fill` dispatch in `fees.py` already handles this — the
`MAKER_DISCOUNT` constant only kicks in for series whose live config
returns `"quadratic_with_maker_fees"`.

**Empirical verification still owed:** the constant `DEFAULT_BASE_RATE
= 0.07` is the long-standing public Kalshi rate but not directly
confirmed against current behavior. Verify by placing one demo (or
small live) 1-contract fill on a mid-priced KXHIGHNY market and
comparing the fee Kalshi actually charges to what `fees.py` predicts.
If they disagree, update `DEFAULT_BASE_RATE` and re-run the fee tests.

**Trigger conditions for upgrading to the real sub-penny mechanic:**

1. ~50+ settled live trades have accumulated AND
2. Calibration analysis shows systematic fee-side bias (predicted P&L
   underperforms actual P&L by an amount consistent with our fee
   overestimate — concretely, mean(predicted_fee - actual_fee) > 0
   with statistical significance on the live trade set).

**Action when triggered:**

1. Implement the sub-penny rounding + accumulator + rebate mechanic in
   a parallel function (e.g., `_kalshi_actual_fee_cents`) so backtests
   can compare both models side-by-side before switchover.
2. Add tests against captured live fee receipts (collect 10-20 of
   these from settled trades).
3. Replace the round-half-up approximation in `_quadratic_fee_cents`
   only after the parallel run agrees with reality within 1¢ per fill.
4. Update this TECHDEBT entry to "Resolved" with the date and the
   commit that landed the change.

---

### 2026-04-27 — MarketState in backtest harness is top-of-book only

**Opened:** 2026-04-27
**Review by:** 2026-10-27 (6 months) OR when Phase 3d strategy starts
**Component:** `src/kalshi_bot/backtest/replay.py` (built in step 4)

Phase 3a's `MarketState` exposes only top-of-book (`yes_bid_cents`,
`yes_ask_cents`, `last_trade_price_cents`) plus last trade time per
ticker. Full L2 order-book reconstruction from `orderbook_snapshot +
orderbook_delta` is deferred.

This is sufficient for:
- the pessimistic fill model (which only needs the trade event stream),
- `MidPriceStrategy` (needs spread + mid),
- the ensemble-vs-market strategy in Phase 3d as currently scoped (acts
  on forecast-vs-implied-probability, not microstructure).

**Trigger condition for upgrading to L2 depth:**
A Phase 3d-or-later strategy needs to reason about depth (e.g.,
"there's only 5 contracts at the inner ask, so my 50-contract intent
will sweep 4 levels"). At that point:

1. Add an L2 reconstruction layer to `replay.py` that consumes
   `orderbook_snapshot` and `orderbook_delta` events.
2. Extend `MarketState` with depth fields, keeping the top-of-book
   fields for backward compatibility.
3. Update strategies that need depth to read the new fields. Strategies
   that only need top-of-book continue to work unchanged.

This is a localised refactor of `replay.py` and `MarketState`, not a
harness-wide redesign — `WsCollector` already captures the full delta
stream so the historical data is already there.

---

### 2026-04-27 — Open-Meteo model identifier drift (ecmwf_ifs04 → ecmwf_ifs025)

**Opened:** 2026-04-27
**Review by:** 2026-10-27 (6 months)
**Component:** `src/kalshi_bot/forecast.py` (`DEFAULT_MODELS`)

`ecmwf_ifs04` returned all-null payloads (HTTP 200 with 168 hourly +
7 daily slots, every value `None`) from the very first cycle of this
run on 2026-04-26 onwards. Other 4 models (`best_match`, `gfs_seamless`,
`icon_seamless`, `gem_seamless`) returned 182 rows/cycle as expected.
Switched the identifier to `ecmwf_ifs025` on 2026-04-27 to test whether
the renamed model is now what Open-Meteo serves.

Confirm via Open-Meteo's docs (https://open-meteo.com/en/docs) that
`ecmwf_ifs025` is the current identifier. If `ecmwf_ifs025` also returns
nulls within 24h of this change, ECMWF may not be available on the
free tier any more and we'll need to plan around its absence — either
drop ECMWF from `DEFAULT_MODELS` and document the loss of one model in
the ensemble, or pivot to ECMWF open data via S3 (see the contingency
list in the Open-Meteo free-tier dependency entry below).

**Action on review (or sooner if ecmwf_ifs025 also returns nulls):**

1. Query `data/forecasts_prod.db` for `ecmwf_ifs025` row count after at
   least 4 cycles since the rename. Zero rows = the rename did not help.
2. Visit Open-Meteo's API docs page and confirm the canonical ECMWF
   model identifier(s) on the free tier.
3. If ECMWF is genuinely unavailable on the free tier, remove from
   `DEFAULT_MODELS` and update `forecast.py` docstring (currently says
   "5 models × 4 cycles/day = 20 calls/day").
4. If a paid or alternative path is needed, follow the contingency
   list in the Open-Meteo free-tier dependency entry below.

---

### 2026-04-26 — websockets library pinning for ping/pong behavior

**Opened:** 2026-04-26
**Review by:** 2026-10-26 (6 months)
**Component:** `src/kalshi_bot/ws.py`, `pyproject.toml`

The collector's connection-liveness design depends on the `websockets`
library's built-in PING/PONG keepalive: we pass `ping_interval=20s` and
`ping_timeout=15s` to `websockets.connect()` and rely on the library to
raise `ConnectionClosedError` on a missed pong. This is the contract
that replaced the broken application-data idle timer (see Phase 2
review).

If the `websockets` library changes:
- Default ping behavior, OR
- Semantics / inheritance of `ConnectionClosedError`, OR
- Internal handling of inbound server-side PING frames (Kalshi sends
  `PING 'heartbeat'` every ~10s; the library auto-PONGs them)

…the collector's liveness model breaks silently — pings keep flowing
or stop flowing without the application code knowing.

Currently `pyproject.toml` declares `websockets>=12.0` (a minimum, not
a pin). Validated against installed version `16.0` as of 2026-04-26.

**Action on review (or earlier if a websockets release ships):**
1. Re-run `scripts/diag_ws_keepalive.py` against demo and confirm
   inbound PINGs still arrive at ~10s cadence and our pongs go out.
2. Re-run the unit test `test_run_records_disconnect_and_retries_on_connection_closed`
   which constructs a real `ConnectionClosedError(Close(1011, ...), None)`
   — verify the library's exception API still accepts that constructor.
3. Consider tightening `pyproject.toml` to `websockets>=16,<17` if a
   major version bump is on the horizon.
4. Document any observed behavior change in this register before
   bumping the dependency.

---

### 2026-04-26 — Open-Meteo free-tier dependency

**Opened:** 2026-04-26
**Review by:** 2026-10-26 (6 months)
**Component:** `src/kalshi_bot/forecast.py`, `scripts/collect_forecasts.py`

The forecast collector pulls weather data from Open-Meteo's public free
tier (https://open-meteo.com/en/docs). No API key, 10,000 requests/day
limit. Current usage:

- 5 models × 4 cycles/day = **20 requests/day** on the steady-state
  cadence (00/06/12/18 UTC)
- Plus 1 request per model on each manual restart (5 extra per restart)

Well under the 10k/day cap. The retry logic absorbs transient blips
(3 attempts with exponential backoff) but does not paper over a
sustained outage — by design, the failure mode is "skip this cycle,
log WARNING, try again at the next 6h tick."

**Risks worth a 6-month review:**

1. Open-Meteo changes its rate-limit policy or retires the free tier.
2. The 5 named models we pull (`best_match`, `gfs_seamless`,
   `ecmwf_ifs04`, `icon_seamless`, `gem_seamless`) are renamed or
   removed.
3. Response schema changes (timestamp format, field naming).
4. NYC daily extremes returned with `timezone=America/New_York` change
   their semantics around DST transitions in a way that breaks our
   `target_date` alignment with KXHIGHNY ticker dates.

**Contingencies if the free tier becomes unviable:**

- Open-Meteo's paid commercial license (drop-in compatible API).
- NOAA / NWS direct via api.weather.gov — free, rate-limited per
  User-Agent, US-only coverage.
- ECMWF open data via S3 (https://www.ecmwf.int/en/forecasts/datasets/open-data)
  — no rate limit but GRIB2 format requires more parsing work.
- NCEP/GFS direct (NOMADS) — similar tradeoff to ECMWF.

**Action on review:**

1. Re-read Open-Meteo's terms-of-service for any changes.
2. Check `data/forecasts_prod.db` for the 30-day daily request rate
   (`SELECT COUNT(*) FROM forecasts WHERE fetched_at >= ?`) to confirm
   we're still well under 10k/day.
3. Verify the 5 model names in `DEFAULT_MODELS` are still valid by
   spot-checking the Open-Meteo docs.
4. If any contingency is triggered, document the migration in this
   register before bumping the dependency.

---

### 2026-04-28 — `best_match` and `gfs_seamless` are byte-equivalent in Open-Meteo

**Opened:** 2026-04-28
**Review by:** 2026-10-28 (6 months) OR if Open-Meteo announces a change to `best_match`'s model-selection algorithm, whichever comes first
**Component:** Phase 3c (`scripts/validate_historical_forecast.py`),
Phase 3d (ensemble probability model)

The Phase 3c-i probe-validation run on 2026-04-28 found that
Open-Meteo returns **identical hourly temperature values** for
``best_match`` and ``gfs_seamless`` across every probe date tested
(7 dates spanning 2018-01-15 through 2026-04-27, hour-by-hour
agreement to two decimal places, in both the historical-forecast
endpoint and our live-collected forecast stream). Open-Meteo's
``best_match`` is documented as "select the best available model
per location and time", but for Central Park, NY at our chosen
latitude/longitude it currently always resolves to GFS in the
archive and in live data.

**Implication for Phase 3d:** the watchlist forecast collector
queries 5 models (``best_match``, ``gfs_seamless``, ``ecmwf_ifs025``,
``icon_seamless``, ``gem_seamless``), but we have a **4-member
ensemble**, not 5. Treating ``best_match`` as an independent model
in any ensemble-averaging or disagreement metric would double-count
GFS and silently bias the result. This applies to:

- Phase 3d ensemble-vs-market probability calculation
- Any "model-spread" or "model-disagreement" feature
- Any backtest metric that aggregates per-model errors

**Action when triggered (review):**

1. Re-run ``scripts/validate_historical_forecast.py --probe-dates``
   on a fresh set of dates that includes a hot summer day, a cold
   winter day, and a coastal-storm day. Confirm whether
   ``best_match`` and ``gfs_seamless`` are still byte-equivalent.
2. If equivalence holds: extend the 6-month review window. Document
   the renewed verification in this entry.
3. If equivalence breaks (best_match now picks ECMWF or ICON for
   some date class): treat ``best_match`` as an independent
   ensemble member again. Update Phase 3d ensemble code and any
   model-disagreement metrics. Re-run a Phase 3a backtest on the
   updated ensemble and note the change in metrics.

**Why we keep collecting `best_match` despite the equivalence:**
the live collector should keep pulling it for free (it's a separate
HTTP request that costs ~1 second of API budget per cycle but
gives us a continuous canary on the equivalence). If Open-Meteo
ever changes the resolution rule, we want to detect it from our
own data, not by reading their changelog.

### 2026-04-28 — Open-Meteo historical-forecast archive serves short-lead forecasts only

**Opened:** 2026-04-28
**Review by:** when Phase 3d strategy design is finalized, OR if
the extended probe (2026-04-28) flips this conclusion
**Component:** Phase 3c-iii backfill, Phase 3d strategy framing

Per Open-Meteo's own documentation the historical-forecast endpoint
is "continuously assembling weather forecasts, concatenating the
first hours of each model update". The Phase 3c-i probe validation
confirms this empirically: across 32 historical-forecast-vs-observed
pairs the mean ``|forecast_peak − observed_high|`` is roughly 1°F
with **zero** large_misses (≥6°F) — consistent with **12–24 hour
lead time**, not multi-day-ahead skill.

**Implication for Phase 3d:** any backtest built on the
historical-forecast archive can only validate strategies that make
their decisions at the same lead time the archive represents.
Phase 3d strategy design must:

- Frame ensemble probability as a *short-lead* (≈1-day-ahead)
  signal, not a multi-day-out signal
- Only allow trade entries at the equivalent lead time relative to
  KXHIGHNY settlement (i.e., the morning before settlement, or the
  same trading day) — entries 3+ days out cannot be honestly
  backtested with this data
- Document this constraint inline in the strategy code, not just
  in commits

For KXHIGHNY this is probably fine: retail trading volume on these
markets concentrates 0–2 days before settlement (per the price-
discovery curve in the RUNBOOK appendix), and the live collector
pulls forecasts every 6 hours, so day-ahead is the natural framing
anyway.

**Action when triggered:**

1. If Phase 3d ever needs longer-lead-time signals, do not synthesize
   them from this archive. Instead, either (a) pay for Open-Meteo's
   full archive product if it provides multi-day-ahead snapshots,
   (b) collect live forecasts for long enough to build a true
   multi-day archive ourselves, or (c) drop the multi-day signal
   from the strategy.
2. Re-run the extended-probe validator if you suspect the archive
   has been updated to serve longer-lead-time data.

### 2026-04-26 — per-series silence threshold may need tuning beyond KXHIGHNY

**Opened:** 2026-04-26
**Review by:** when the watchlist first includes a non-KXHIGHNY series
**Component:** `src/kalshi_bot/ws.py` (`APPLICATION_SILENCE_WARNING_S`)

The `_application_silence_warning` threshold is currently a single
global value (`APPLICATION_SILENCE_WARNING_S = 30 * 60.0` seconds).
It was chosen for KXHIGHNY (NYC daily high temperature) where:

- Markets settle once per day with a long quiet tail
- A 30-min all-channel silence is an unusual operational signal
- 60-min validation run produced exactly one warning at the threshold,
  no spurious early fires

When the watchlist expands to other series, the right threshold may
differ:

- **High-frequency series** (e.g. KXBTC15M-style 15-minute BTC binaries
  the previous bot iteration traded): a 30-min silence is catastrophic
  and should warn far sooner — possibly 2–3 minutes.
- **Sport / event series** with multi-day windows and pre-event quiet:
  30 min may be too aggressive and produce noise.

**Action when triggered:**
1. Move `APPLICATION_SILENCE_WARNING_S` from a module-level constant to
   a per-series mapping (e.g. dict keyed by series prefix).
2. Wire that mapping through `WsCollector.__init__` and apply per
   ticker the right per-series threshold instead of one global.
3. Update the watchdog logic to evaluate gaps per-series rather than
   collapsing across all watchlist tickers.
4. Add tests for at least two distinct thresholds being honored on
   the same collector instance.

Note: the `silence_threshold_s` constructor parameter already exists
and is test-overridable, so this is a refactor (constant → mapping)
rather than a from-scratch redesign.

---

### 2026-05-01 — `expiration_ts` unit interpretation (Unix seconds) unverified per Kalshi docs

**Opened:** 2026-05-01
**Review by:** Step 9 demo run (BLOCKING) — must verify before further demo trading
**Component:** `src/kalshi_bot/client.py` (`_ORDER_EXPIRY_SECONDS`, `place_order`)

The `expiration_ts` request field on `POST /portfolio/orders` is
documented in the Kalshi OpenAPI spec only as `integer (int64)` —
no unit is stated (seconds vs milliseconds). We currently send
`int(time.time()) + 65`, treating it as **Unix seconds**, inferred
from naming convention: Kalshi's WebSocket payloads explicitly use
the `_ts_ms` suffix when they mean milliseconds (e.g., `created_ts_ms`,
`last_updated_ts_ms`, `expiration_ts_ms`, `ts_ms`), and the unsuffixed
`expiration_ts` is therefore presumed to be seconds.

This presumption is unverified against actual exchange behavior.

**Verification procedure (FIRST ACTION of step 9 demo run):**

1. Place one demo order with `expiration_ts = int(time.time()) + 65`.
2. Wait 30 seconds.
3. Query the order's status via `GET /portfolio/orders/{order_id}` (or
   the `get_orders` listing).
4. Interpret:
   - **Status `resting`** → unit is seconds, our interpretation is
     correct. Resolve this entry.
   - **Status `canceled` already** → unit is milliseconds (we sent
     a timestamp that is far in the past in ms-terms, so the order
     auto-cancelled instantly). Multiply our constant by 1000 (or
     compute `int(time.time() * 1000) + 65_000`) and re-test.
   - **Status `executed` or anything else** → investigate before
     proceeding; do not assume.
5. Whichever interpretation passes, pin it in
   `tests/test_client_orders.py::test_place_order_expiration_ts_is_unix_seconds`
   (or `_is_unix_milliseconds`) and update both the constant and this
   entry to "resolved on YYYY-MM-DD".

**This entry is BLOCKING for step 9 demo execution.** Step 2
(executor) and step 3+ (halt checks, deployment state, preflight,
tests) can proceed without it; the executor is unit-agnostic until
it actually places orders.

The risk if this is missed: every order is rejected or auto-cancelled
silently and the demo run reports zero fills, looking like a
strategy/edge problem rather than a units bug.

---

### 2026-05-01 — Banker's rounding on half-cent fee values

**Opened:** 2026-05-01
**Review by:** 2026-11-01 (6 months) OR before scaling beyond $1000 trial capital, whichever comes first
**Component:** `src/kalshi_bot/models.py` (`dollars_string_to_cents`)

`dollars_string_to_cents` quantizes Kalshi's decimal-string prices
and fees with `Decimal.quantize(Decimal("1"))`, which uses
`ROUND_HALF_EVEN` (banker's rounding) by default. A reported fee of
`"0.0050"` (half a cent) parses to **0 cents**, not 1, and a fee of
`"0.0150"` parses to **2 cents**, not 1.

For the Phase 5 trial at $150 capital, the cumulative drift is
sub-dollar across the entire trial (per-fill rounding error is
≤ 0.5 cents, fill volume across 30 days at this scale is bounded by
the per-day intent volume × number of trading days), so this is not
worth fixing during the trial.

**Action when triggered (6-month review or before scaling):**

1. Sample the actual fee distribution from the trial's
   `data/execution_<env>.db` to count how many fills landed on
   exact half-cent boundaries.
2. If non-trivial (>5% of fills), switch to `ROUND_HALF_UP` or
   match whatever rounding convention Kalshi's settlement system
   uses (verify by reconciling our computed `fee_cost_cents` total
   against Kalshi's reported total fees on a sample of orders).
3. Add a regression test that pins the chosen rounding mode against
   a half-cent input.

The risk if this is missed at scale: at $5,000+ capital with
order volume scaling proportionally, the cumulative half-cent
rounding error can exceed $1 over 30 days, which materially
distorts the live-vs-backtest fee reconciliation that the
calibration framework relies on.

---

### 2026-05-01 — fcntl-based file lock around ExecutionStore initialisation

**Opened:** 2026-05-01
**Review by:** Triggered if and when we plan to run multiple executor processes simultaneously (not planned for this trial)
**Component:** `src/kalshi_bot/execution/store.py`

The single-writer invariant on ``data/execution_<env>.db`` is documented
in three places:

  - ``src/kalshi_bot/execution/__init__.py`` module docstring
  - ``src/kalshi_bot/execution/store.py`` module docstring (block-comment
    banner at top)
  - ``src/kalshi_bot/execution/executor.py`` module docstring

Structurally, the architecture guarantees a single writer because:

  - Only the Executor instantiates ExecutionStore in production code
    paths (run_bot.py creates exactly one).
  - UserStreamCollector receives WS events via callbacks and forwards
    them through the executor — it does not open its own DB connection.
  - All read-only consumers (status report, preflight, reconciliation
    scripts) open in read-only mode.

This is sufficient as long as we run exactly one executor process at a
time, which is the binding constraint for the entire Phase 5 trial.

**Action when triggered (if/when we plan to run multiple executor processes):**

1. Add fcntl-based exclusive file lock acquired in ``ExecutionStore.__init__``,
   released in ``ExecutionStore.close``.
2. The lock file path is ``data/execution_<env>.db.lock`` (separate file
   so SQLite's own locking doesn't conflict).
3. On lock-acquisition failure, raise a typed exception
   ``ExecutionStoreLockError`` with the PID of the existing holder
   (read from the lock file's content).
4. Update the module docstring to remove "documented contract" language
   and replace with "enforced via fcntl lock".
5. Add tests: two ExecutionStore instances against the same path; the
   second must fail loudly with the typed exception.

The risk if missed: a second executor process opening the same DB file
would corrupt the audit trail, since SQLite WAL mode permits concurrent
writers but our executor logic assumes exclusive ownership of the
``deployment_state`` row, the ``orders.client_order_id`` UNIQUE
constraint timing, and so on.

---

### 2026-05-01 — Position computation must switch from orders-aggregate proxy to fills-derived in step 5

**Opened:** 2026-05-01
**Review by:** Phase 5 step 5 (run_bot.py build) — BLOCKING for production deployment
**Component:** `src/kalshi_bot/execution/executor.py` (`_compute_local_positions`)

In step 2, ``Executor._compute_local_positions`` aggregates non-terminal
``orders.count`` per ticker as a proxy for "what positions does our
local DB believe we hold." This is sufficient for step 2's
reconciliation surface (cold start vs. resume vs. mismatch on first
boot), but it is NOT correct production behavior:

  - An order placed for 5 contracts that fills only 3 still contributes
    5 to the proxy, even though the actual position is 3.
  - A cancelled-after-partial-fill order contributes 0 (terminal status)
    even though the partial fill is still a real position.

**Required action (step 5 build requirement, NOT a step 9 contingency):**

In step 5's ``run_bot.py``, the position computation switches to
fills-derived:

  position(ticker) = sum(fill.count for fill in fills where fill.ticker = ticker
                         and fill.action = 'buy')
                   - sum(fill.count for fill in fills where fill.ticker = ticker
                         and fill.action = 'sell')

The orders-aggregate proxy may stay as a fallback/diagnostic (for
example, used only when fills are unavailable, or surfaced as a
secondary sanity check), but the primary "what is my position" answer
must come from the fills table.

**Specific tests to add in step 5:**

1. Partial-fill case: order for 5, fill for 3, terminal status → fills-derived
   says position=3 (proxy says 5, would be wrong).
2. Cancelled-after-partial: order for 5, fill for 2, then cancelled →
   fills-derived says position=2 (proxy says 0, would be wrong).
3. Multiple orders same ticker: sum across orders correctly.
4. Reconciliation against Kalshi positions is computed with the same
   fills-derived value, so the cold-start/match/mismatch verdicts
   continue to work.

The risk if this is missed at step 5: position reconciliation in
production would surface false-positive mismatches (proxy-vs-Kalshi
divergence is real and grows with every partial fill) and lock the
executor at startup with a `PositionMismatchError` that is actually
the bot's own accounting flaw, not a real account-level discrepancy.

---

### 2026-05-01 — Step 9 demo-run report must include cost-basis discrepancy distribution

**Opened:** 2026-05-01
**Review by:** Step 9 demo-run report design (BLOCKING for the 24-hour summary)
**Component:** `scripts/run_bot.py` exit summary, step-9 demo-run report

The step-5b settlements module logs a
`lifecycle.kind='reconciliation'` row of type
`settlement_cost_basis_discrepancy` whenever Kalshi's reported cost
basis differs from our local fills' sum for the same ticker. Per the
trust-policy implication documented in
`src/kalshi_bot/execution/settlements.py`, these lifecycle entries
are the ONLY signal that our internal accounting is drifting from
Kalshi's authoritative numbers.

**Required action when designing the step-9 24-hour demo report:**

The report must surface as a first-class metric:

1. Total count of `settlement_cost_basis_discrepancy` lifecycle
   entries during the 24-hour window.
2. Magnitude distribution: min, p50, p90, p99, max of the absolute
   value of `delta_cents` across those entries.
3. Directional sign distribution: count of positive deltas
   (kalshi > local) vs. negative deltas (kalshi < local). A roughly
   50/50 split is rounding noise. Skewed splits indicate systematic
   drift.
4. The list of discrepant tickers with each individual delta — small
   enough to fit in the report at trial scale.

A directional skew or growing-magnitude pattern over a longer trial
is the early signal that bears investigation BEFORE scaling capital
beyond the $150 trial. The step-9 review should not greenlight
production deployment if the distribution shows systematic
accumulation in one direction.

The report's first paragraph after the headline should call this
out explicitly even when the numbers look fine — "no systematic
drift detected" is the right finding to record, but it must be
recorded, not omitted.

---

### 2026-05-01 — Step 7 reconcile_positions.py must emit fills-derived diagnostic detail

**Opened:** 2026-05-01
**Review by:** Step 7 (`scripts/reconcile_positions.py` build) — BLOCKING for that script's UX
**Component:** `scripts/reconcile_positions.py` (not yet implemented)

When `reconcile_positions.py` lands in step 7, it will use the
fills-derived position computation from
`src/kalshi_bot/execution/positions.py` (introduced in step 5c).

For each mismatched ticker between local DB and Kalshi, the
diagnostic output must show:

  - Local `held_count` (output of `compute_position_states`)
  - Kalshi `held_count` (from `/portfolio/positions`)
  - Local `filled_count_total` for the ticker (from fills aggregation)
  - Local `settled_count_total` for the ticker (from settlements
    aggregation)
  - The computation: `filled - settled = held` shown explicitly so
    the operator can verify the math
  - Per-side breakdown when both yes and no are present

This level of detail is what makes operator-at-11pm investigation
possible. Without it, halts are black boxes. The output should be
copy-pasteable into a debugging notebook or a Linear ticket without
needing additional queries.

The `PositionStateInvariantError` raised by
`compute_position_states` (when settled > filled for any (ticker,
side)) must surface the same level of detail in its message, since
the executor's startup path catches that error and exits before
`reconcile_positions.py` would normally run.

The risk if this is missed at step 7: a real production
position mismatch would leave the operator staring at "halt:
position mismatch on KXHIGHNY-26MAY01-B57.5" with no further
context, having to write ad-hoc SQL queries against
`data/execution_<env>.db` at 11pm to figure out whether it's a
settlement-detection bug, a fill-attribution bug, or a real
account-level discrepancy. Designing the diagnostic shape now,
when the data model is fresh, is much cheaper than retrofitting
under pressure.
