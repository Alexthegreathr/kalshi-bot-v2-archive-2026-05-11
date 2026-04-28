# RUNBOOK

> **STATUS: stub.** This file will be filled out fully in Phase 6.
> Phase 1 only contains the daily watchlist rotation procedure that was
> requested up front so the operational pattern is captured early.

## Daily watchlist rotation

KXHIGHNY markets settle daily, so the watchlist in `config/watchlist.yaml`
must be rotated each morning until Phase 6 implements series-prefix
auto-discovery.

Run this checklist at the start of each trading day:

1. Verify yesterday's tickers settled correctly. Inspect logs for the
   settlement event for every ticker that was in the watchlist. Any
   missing settlement is an investigation flag — do not roll forward
   until reconciled.
2. Query the Kalshi API for tomorrow's KXHIGHNY active tickers:
   ```
   curl -s "https://api.elections.kalshi.com/trade-api/v2/markets?series_ticker=KXHIGHNY&status=open&limit=50" | jq '.markets[] | {ticker, yes_sub_title, yes_bid_dollars, yes_ask_dollars, volume_fp}'
   ```
3. Update `config/watchlist.yaml` with the new ticker set.
   Prefer markets with mid-range prices and non-trivial volume —
   avoid markets where bid or ask sits at 0.00 or 0.99.
4. Stop the market collector, then start it again — the collector does
   NOT hot-reload `watchlist.yaml`. The new `runs` row records the
   updated `watchlist_snapshot`, so backtest can tell which tickers
   were live during which time windows.

   ```
   kill -TERM $(cat collect.pid) && rm collect.pid
   nohup .venv/bin/python scripts/collect.py >/dev/null 2>&1 &
   echo $! > collect.pid
   ```

   Graceful shutdown typically completes in under 5 seconds; the run
   row is updated with `stop_reason='sigterm'` and `stopped_at` set.
   See ["Phase 2 — collector"](#phase-2--collector) for full details.
5. Verify the new run picked up the new watchlist (note: env-suffixed
   db filename, e.g. `events_prod.db` for prod):

   ```
   sqlite3 -header -column data/events_${KALSHI_ENV}.db "
     SELECT id, datetime(started_at/1000,'unixepoch') AS started,
            stop_reason, watchlist_snapshot
     FROM runs ORDER BY id DESC LIMIT 2;
   "
   ```

   The latest row should show your new tickers in `watchlist_snapshot`
   with `stopped_at`/`stop_reason` empty (run still active).
6. Verify all watchlist tickers are receiving WebSocket events within
   60 seconds of restart for **active** markets:

   ```
   sqlite3 -header -column data/events_${KALSHI_ENV}.db "
     WITH r AS (SELECT id, started_at FROM runs ORDER BY id DESC LIMIT 1)
     SELECT ticker, channel, COUNT(*) AS n
     FROM events, r
     WHERE received_at BETWEEN r.started_at AND r.started_at + 60000
       AND ticker IS NOT NULL
     GROUP BY ticker, channel ORDER BY ticker, channel;
   "
   ```

   For markets that are legitimately quiet (just-opened, off-hours, or
   already settled-but-still-listed) it is normal to see only the
   initial `orderbook_snapshot` and then nothing for many minutes.
   This is NOT a connection problem — see "Connection liveness vs
   application silence" below.
7. (Optional) If you want a fresh forecast cycle right now rather than
   waiting for the next 6h tick, restart the forecast collector — it
   runs an immediate fetch on startup:

   ```
   kill -TERM $(cat forecasts.pid) && rm forecasts.pid
   nohup .venv/bin/python scripts/collect_forecasts.py \
       >logs/collect_forecasts_stdout.log 2>&1 &
   echo $! > forecasts.pid
   ```

   This is the de facto force-fetch — useful after editing
   `DEFAULT_MODELS` or when you want fresh data ahead of the cadence.
8. Check that the risk engine's bankroll figure still matches your
   intended capital. If it has drifted (it should not — bankroll is
   manual-only), use `scripts/reset_bankroll.py` to correct it.

## Connection liveness vs application silence

Two distinct failure modes that look superficially similar but mean
different things:

| Symptom | What it means | What to do |
|---|---|---|
| `_disconnect` _control row appears | The WebSocket library's keepalive PING went unanswered for `ping_timeout` seconds, OR the server closed the socket. This is a real connection failure. The collector reconnects with exponential backoff automatically. | Investigate only if rate is unusually high (e.g. >1/hour sustained). One-off `_disconnect` rows during platform incidents (HTTP 503 bursts) are normal. |
| `_application_silence_warning` _control row appears | All three data channels (`orderbook_delta`, `ticker`, `trade`) went simultaneously silent for >30 minutes while the WebSocket connection was healthy at the protocol level. This is observational — quiet markets are not a connection problem. | No automatic action. Check whether any market in the watchlist has been settled or paused. |

A healthy connection during a quiet period exchanges Kalshi-side
PING `'heartbeat'` frames every ~10s and our client-side keepalive
PINGs every 20s — none of which appear in the events table. Genuine
liveness is a property of the protocol layer, not the application
data rate.

### Troubleshooting queries

If something seems wrong, run these against `data/events_${KALSHI_ENV}.db`
(events DB is env-suffixed — `events_prod.db` for prod, `events_demo.db`
for demo):

```sql
-- Count of real disconnects in the latest run
SELECT COUNT(*) FROM events
WHERE channel='_control'
  AND json_extract(payload_json, '$.type') = '_disconnect';

-- Distinct error types (look for HTTP 503 clustering = Kalshi-side outage)
SELECT json_extract(payload_json, '$.error') AS err, COUNT(*) AS n
FROM events
WHERE channel='_control'
  AND json_extract(payload_json, '$.type') = '_disconnect'
GROUP BY err ORDER BY n DESC;

-- Application silence anomaly events (informational only)
SELECT datetime(received_at/1000,'unixepoch') AS ts, payload_json
FROM events
WHERE channel='_control'
  AND json_extract(payload_json, '$.type') = '_application_silence_warning'
ORDER BY received_at;

-- If you ever see `_idle_reconnect` rows, the old (pre-fix) collector
-- was running. The current collector does not produce these.
SELECT COUNT(*) FROM events
WHERE channel='_control'
  AND json_extract(payload_json, '$.type') = '_idle_reconnect';
```

## Bankroll changes

Bankroll is set in `config/risk.yaml` as `bankroll_cents` and never
auto-updates. To change it:

```
python scripts/reset_bankroll.py --reason "deposited additional $50"
```

The script prompts for confirmation and appends an audit line to
`config/bankroll_history.log`.

## Phase 2 — collector

Start the collector:

```
cd /root/kalshi-bot-v2
.venv/bin/python scripts/collect.py
```

It will print a banner showing `KALSHI_ENV`, base URL, key suffix,
`LIVE_TRADING_ALLOWED` flag, watchlist, and DB path. Logs stream to
both stdout and `logs/collect.log`. Stop with Ctrl-C — graceful.

To run in background and detach:

```
nohup .venv/bin/python scripts/collect.py >/dev/null 2>&1 &
echo $! > collect.pid
```

Stop the background process:

```
kill -TERM $(cat collect.pid) && rm collect.pid
```

After a run completes, verify event capture quality:

```
.venv/bin/python scripts/verify_collection.py
```

Reports total events, per-channel breakdown, and per-ticker
event counts in the ±60min window around each ticker's last seen
event. Exits non-zero if any watchlist ticker had zero events
in either window.

## First real reconnect event — verification checklist

The 60-minute Phase 2 validation run did not produce a single
`_disconnect` _control row, so the live-traffic ping-timeout reconnect
path has been exercised by unit tests but never by real network
turbulence. The first time production sees one, do a manual inspection
to confirm the design behaves correctly under genuine failure.

Trigger: a new `_disconnect`-typed row appears in the events table:

```sql
SELECT id, datetime(received_at/1000,'unixepoch') AS ts, payload_json
FROM events
WHERE channel='_control'
  AND json_extract(payload_json,'$.type') = '_disconnect'
ORDER BY received_at DESC LIMIT 5;
```

For the most recent row, perform all three checks:

### (a) Error class is sensible

The `error` field should name a recognisable transport / protocol
error class:

- `ConnectionClosedError` — the library's keepalive PING went
  unanswered for `ping_timeout_s`. Most common, expected.
- `ConnectionClosedOK` — server closed cleanly (rare; usually a
  Kalshi platform action).
- `InvalidStatus` — handshake-time HTTP failure (`HTTP 503` etc).
  Usually appears in clusters during platform incidents.
- `OSError` / `TimeoutError` — TCP-level failure.

If the error class is something exotic (assertion, attribute,
parse error), that points at a code bug rather than a network
event — investigate the stack trace in `logs/collect.log`.

### (b) Reconnect completed cleanly

Pull the events around the disconnect:

```sql
WITH discon AS (
  SELECT id, received_at FROM events
  WHERE channel='_control'
    AND json_extract(payload_json,'$.type') = '_disconnect'
  ORDER BY id LIMIT 1
)
SELECT
  e.id,
  datetime(e.received_at/1000,'unixepoch') AS ts,
  e.channel,
  e.ticker,
  json_extract(e.payload_json, '$.type') AS type
FROM events e, discon d
WHERE e.id BETWEEN d.id - 3 AND d.id + 6
ORDER BY e.id;
```

What you should see immediately AFTER the `_disconnect` row:

1. Three new `subscribed`-type `_control` rows (the post-reconnect
   subscribe acks for orderbook_delta / ticker / trade).
2. Then `orderbook_snapshot` rows for each watchlist ticker.
3. Then ordinary `orderbook_delta` / `ticker` / `trade` events resume.

If the sequence breaks (e.g. `_disconnect` is the last row in the
table, or the next subscribe acks are absent), the reconnect did NOT
complete and the collector is dead — investigate `logs/collect.log`
for stack traces.

### (c) No event loss across the boundary

Compute the wall-clock gap between the disconnect and the first
post-reconnect data event:

```sql
WITH d AS (
  SELECT received_at AS ts FROM events
  WHERE channel='_control'
    AND json_extract(payload_json,'$.type') = '_disconnect'
  ORDER BY id LIMIT 1
),
nxt AS (
  SELECT MIN(received_at) AS ts FROM events e, d
  WHERE e.received_at > d.ts AND e.channel != '_control'
)
SELECT (nxt.ts - d.ts) / 1000.0 AS gap_seconds FROM nxt, d;
```

What "no event loss" means in this design: the post-reconnect
`orderbook_snapshot` arriving immediately is the recovery — Kalshi
re-establishes the full book state, so any deltas missed during the
disconnect are subsumed by the snapshot. **There is no replay or
sequence-number gap-fill.** This is by design and is acceptable
because backtest replay starts from snapshots anyway.

Sanity bounds for the gap:
- Under 5 seconds: trivial reconnect, healthy
- 5–60 seconds: backoff was triggered (one or more retries)
- Over 5 minutes: investigate; either Kalshi was down for an extended
  window or our backoff hit its 60s cap repeatedly. Cross-reference
  the count of `_disconnect` rows in the same minute window.

### Action after the first inspection

Once you've verified all three points and the collector is healthy,
add a one-line entry to TECHDEBT.md noting the date and error class
of the first real disconnect, so future rare cases can be compared
against the baseline.

## Forecast collector — operations

Independent Open-Meteo poller. Pulls weather forecasts for Central Park
NYC (the official KXHIGHNY observation site) every 6 hours UTC ±5 min
jitter. Runs in its own process with its own database. No shared state
with the market collector — either can be restarted without touching
the other.

### Start

```
cd /root/kalshi-bot-v2
nohup .venv/bin/python scripts/collect_forecasts.py \
    >logs/collect_forecasts_stdout.log 2>&1 &
echo $! > forecasts.pid
```

The startup banner prints to stdout with target location, model list,
schedule, and database path. An immediate fetch runs on startup so you
get data right away; the regular 00/06/12/18 UTC cadence kicks in after
that.

### Stop

```
kill -TERM $(cat forecasts.pid) && rm forecasts.pid
```

Graceful: the current cycle finishes, the run row is finalised, the
process exits 0.

### Inspect

Latest forecast snapshot for daily extremes (one row per model per day):

```
sqlite3 -header -column "file:data/forecasts_prod.db?mode=ro" "
SELECT model, target_date, variable, value, forecast_horizon_hours
FROM forecasts
WHERE fetched_at = (SELECT MAX(fetched_at) FROM forecasts)
  AND target_hour IS NULL
ORDER BY target_date, model, variable;
"
```

Row counts by model (sanity check that all 5 models are returning data):

```
sqlite3 "file:data/forecasts_prod.db?mode=ro" "
SELECT model, COUNT(*) FROM forecasts GROUP BY model ORDER BY model;
"
```

Run history:

```
sqlite3 -header -column "file:data/forecasts_prod.db?mode=ro" "
SELECT id, datetime(started_at/1000, 'unixepoch') AS started,
       datetime(stopped_at/1000, 'unixepoch') AS stopped,
       stop_reason, kalshi_env, host
FROM forecast_runs ORDER BY id;
"
```

Convergence between models for a specific KXHIGHNY settlement date —
useful sanity check that forecasts are reasonable:

```
sqlite3 -header -column "file:data/forecasts_prod.db?mode=ro" "
SELECT model, value AS forecast_high_F
FROM forecasts
WHERE variable = 'temperature_2m_max'
  AND target_date = '2026-04-26'
  AND target_hour IS NULL
  AND fetched_at = (SELECT MAX(fetched_at) FROM forecasts)
ORDER BY model;
"
```

### Cross-collector queries

Both collectors stamp run rows with `kalshi_env` and (on graceful
shutdown) `stop_reason='sigterm'`. To see all runs across both
collectors in one place, use SQLite's `ATTACH DATABASE`:

```
sqlite3 -header -column "file:data/events_prod.db?mode=ro" "
ATTACH DATABASE 'file:data/forecasts_prod.db?mode=ro' AS f;

SELECT 'market' AS collector, id, kalshi_env,
       datetime(started_at/1000, 'unixepoch') AS started,
       datetime(stopped_at/1000, 'unixepoch') AS stopped,
       (stopped_at - started_at) / 1000 / 60.0 AS duration_min,
       stop_reason
FROM main.runs
WHERE started_at >= strftime('%s','now','-7 days') * 1000

UNION ALL

SELECT 'forecast' AS collector, id, kalshi_env,
       datetime(started_at/1000, 'unixepoch') AS started,
       datetime(stopped_at/1000, 'unixepoch') AS stopped,
       (stopped_at - started_at) / 1000 / 60.0 AS duration_min,
       stop_reason
FROM f.forecast_runs
WHERE started_at >= strftime('%s','now','-7 days') * 1000

ORDER BY started DESC;
"
```

Use this when triaging "did anything restart unexpectedly?" — abandoned
or `crash:*` rows on either collector are the signal worth investigating.

### Failure modes

- Single-model fetch failure: 3 attempts with exponential backoff,
  then logs WARNING with the error class and skips that model for
  this cycle. Other models still complete. Next cycle 6h later
  retries from scratch.
- Sustained Open-Meteo outage: every cycle logs WARNINGs but the
  service keeps running and tries again at the next tick. No data
  for outage windows; backtest must accept gaps in
  `forecasts.fetched_at`.
- See `TECHDEBT.md` for the contingency plan if Open-Meteo's free
  tier is rate-limited or removed.

## Observation backfill operations (Phase 3c-ii)

The backtest harness needs ground-truth daily-high temperatures to
score forecast skill. We pull these from Iowa State Mesonet's archive
of NWS-NY/Upton (KOKX) CLINYC reports — the same source used to verify
the 2026-04-26 settlement manually.

### Run the backfill

```
cd /root/kalshi-bot-v2

# Default: 90 days back from yesterday
.venv/bin/python scripts/backfill_observations.py

# Specific date range
.venv/bin/python scripts/backfill_observations.py \
    --start-date 2026-01-26 --end-date 2026-04-26

# Re-pull a single date (idempotent — safe to re-run)
.venv/bin/python scripts/backfill_observations.py \
    --start-date 2026-04-26 --end-date 2026-04-26
```

Rate-limited at 1 request per 2 seconds out of respect for Iowa
State's free service. A 90-day backfill takes ~6 minutes.

### Spot-check after backfill

The backfill is silent on accuracy — it writes whatever the parser
extracts. Always spot-check 5 random dates against an independent
source (weather.com, wunderground, or NWS direct) before trusting
the data for backtest evaluation.

```
sqlite3 -header -column data/observations_prod.db "
SELECT date, observed_high_f, observed_low_f, time_of_high, time_of_low
FROM observations
ORDER BY RANDOM() LIMIT 5;
"
```

The 2026-04-26 row should always show **high=57°F** — that matches
our manual settlement-day verification and is the canonical
sanity-check date for this backfill.

### Parse failures

The script logs a WARNING for each date that:

  - Has no CLINYC issuance (rare — usually a NWS service outage)
  - Has both temperature fields as `MM` (extremely rare; typically
    a sensor outage at Central Park)
  - Has a parser failure (the regex didn't match the format)

Parse failures get an entry in TECHDEBT.md with the failing date
and a sample of the raw text. The raw_cli_text column on every
stored row preserves the source so we can re-parse later if the
parser turns out to be wrong on edge cases.

### Schema

```sql
CREATE TABLE observations (
    date            TEXT PRIMARY KEY,    -- ISO YYYY-MM-DD
    station_id      TEXT NOT NULL,        -- 'KNYC' (Central Park)
    observed_high_f INTEGER,              -- NULL if MM
    observed_low_f  INTEGER,              -- NULL if MM
    time_of_high    TEXT,                 -- 'DDD AM/PM' or NULL
    time_of_low     TEXT,
    fetched_at_ms   INTEGER NOT NULL,
    source          TEXT NOT NULL,        -- 'iastate_mesonet_clinyc'
    raw_cli_text    TEXT NOT NULL         -- full report body for re-parse
);
```

## Validating historical forecast data (Phase 3c-i)

Open-Meteo offers a historical-forecast endpoint at
``https://historical-forecast-api.open-meteo.com/v1/forecast`` whose
documentation describes the dataset as *"continuously assembling
weather forecasts, concatenating the first hours of each model
update."* That language indicates **predictions made at the time**,
not reanalysis. The Phase 3c-iii backfill plan depends on this being
true — if the historical-forecast values are silently reanalysis-
contaminated, every backtest result becomes suspect.

### When to run validation

  - Before any large-scale historical-forecast backfill (3c-iii).
  - Re-run periodically (~quarterly) to catch any silent provider-
    side change to the dataset.
  - After Open-Meteo announces any change to the historical API.

### Run

```
cd /root/kalshi-bot-v2

# Validate against all dates in our live forecast DB
.venv/bin/python scripts/validate_historical_forecast.py

# Specific date range
.venv/bin/python scripts/validate_historical_forecast.py \
    --start-date 2026-04-26 --end-date 2026-04-26

# Override report directory
.venv/bin/python scripts/validate_historical_forecast.py \
    --report-out /tmp/my-validation-run
```

Default report path: ``data/validation/forecast_validation_<UTC>/``.
Each run creates two files: ``validation.json`` (full structured
result) and ``summary.md`` (human-readable tables).

Rate-limited at 1 request per second; a 5-model × N-date validation
takes roughly 5N seconds.

### Reading the result

The script tags each (model, target_date) pair as one of:

| Classification        | Meaning |
|-----------------------|---------|
| ``tight``             | max_abs_diff ≤ 0.5 °F — strong fidelity |
| ``loose``             | 0.5 < max_abs_diff ≤ 2.0 °F — acceptable noise |
| ``suspicious``        | max_abs_diff > 2.0 °F — possible reanalysis taint |
| ``no_live_data``      | gap on our side; comparison not possible |
| ``no_historical_data``| gap on Open-Meteo's side |

The script does NOT decide pass/fail. Read ``summary.md`` and look at:

  - **Per-model summary table** — does any model have many
    `suspicious` entries? Pattern matters more than a single point.
  - **Pair-level results table** — are suspicious entries
    concentrated on specific dates (suggests one bad model run) or
    spread across all dates (suggests systematic reanalysis taint)?
  - **Pair-level hour data in validation.json** — for any
    suspicious entry, look at which hour of day has the largest
    delta. Reanalysis taint typically shows up at the hours when
    the actual observed extremes occurred (i.e., the historical
    "forecast" magically nailed the observed peak).

### Greenlight criteria for 3c-iii

Suggested rule of thumb (operator's call, not script's):

  - All models tight or loose with ≤ 5% suspicious → greenlight.
  - One model with > 20% suspicious, others clean → exclude that
    model from backfill, greenlight the rest, document the exclusion
    in TECHDEBT.md.
  - Multiple models with > 20% suspicious → DO NOT backfill.
    Investigate Open-Meteo's dataset construction; consider
    alternative sources (NOAA, ECMWF S3 open data).

The validation report is the input to that decision — never skip it.

## Pinning a forecasts-DB snapshot for reproducibility

The Phase 3c-iii backfill writes new rows into `data/forecasts_prod.db`
alongside the live-collected stream. If you need to reproduce a
backtest result against a frozen snapshot of the data — for paper
review, regulatory inspection, or comparing two strategy variants
fairly — copy the DB file before the next collector cycle modifies it:

```bash
cp data/forecasts_prod.db data/forecasts_prod.db.snapshot-$(date -u +%Y%m%d)
```

To run a backtest against the snapshot, point the harness at the
snapshot path instead of the live DB:

```bash
python scripts/backtest.py --forecasts-db data/forecasts_prod.db.snapshot-20260428
```

Snapshots are deliberately out-of-script — there is no programmatic
"freeze" inside the backfill or validator scripts because:

1. The cost of a `cp` of a few-MB SQLite file is negligible
2. Snapshots are reviewable with normal SQLite tooling
3. Multiple snapshots can coexist with different naming
4. The semantics of "reproducibility" are the operator's call, not
   the script's — different downstream consumers want different
   freeze points

For long-term archival, gzip the snapshot. The backfill rows are
small (~10k rows per backfill window) so even a year of snapshots is
< 100 MB compressed.

## Phase 6 will add

- Manual flatten procedure
- Log inspection cheatsheet
- Error message catalog
- Pre-flight check usage

---

## Appendix: Operator intuition — settlement-day price discovery

This appendix is **observational, not operational**. It records what the
real trade tape looked like on actual settlement days so future operators
(and future-you) don't have to re-derive intuitions about how KXHIGHNY
markets price-discover. Update it as more settlement days accumulate;
single-day data is suggestive at best.

### What we learned from KXHIGHNY-26APR26-B57.5

B57.5 (the "57° to 58°" range) settled YES on 2026-04-26 — Central Park
hit a high of 57°F at 4:38 PM EDT per the NWS daily climate report
(`CLINYC` issued 2026-04-27 02:19 EDT). The market was open from 10:14 AM
ET until 11:59 PM ET on 2026-04-26 (close = 04:59 UTC on 2026-04-27).

We have full per-trade event capture for the day (run id=1, 300,805
events). The 15-minute volume-weighted price progression looked like:

| ET time | yes_price (avg) | trades / 15min | Phase |
|---|---|---|---|
| 10:18 AM | 0.486 | 30 | Open — priced near coin flip |
| 12:28 PM | 0.552 | 44 | Slow morning drift |
| 2:00 PM | 0.568 | 77 | Wider 0.38–0.64 range; uncertainty still high |
| 3:42 PM | 0.616 | 59 | Climbing as afternoon temp data trickles in |
| **4:03 PM** | **0.719** | **40** | **Break above 0.70 — peak temp imminent** |
| **4:23 PM** | **0.808** | **100** | **Volume spike (highest of the day) on real-temp confirmation** |
| 4:50 PM | 0.915 | 80 | Convergence within ~12 min of the actual 4:38 PM peak |
| 6:04 PM | 0.934 | 35 | Settled into the 0.92–0.97 zone |
| 7:53 PM | 0.979 | 23 | Locked at 0.99 |
| 8 PM ET → close | 0.990 | flat (~50 trades total) | Pure liquidation |

The actual peak temperature was observed by NWS at **4:38 PM ET**.
Within **12 minutes** the market had moved from 0.72 to 0.92 — fastest
repricing of the day. Within **75 minutes** it was at 0.99 and never
moved again.

### What the curve implies for strategy

These are hypotheses to test in Phase 3 backtest, not rules to encode
in production:

1. **Price discovery is bimodal.** Pre-3:30 PM ET, the market reflects
   forecast consensus — a probability distribution over possible highs.
   Post-3:30 PM ET, the market reflects observation — what the
   thermometer is actually doing right now. The transition window
   (~3:30–6:00 PM ET) is where the bulk of the day's price movement
   happens.

2. **Forecast-based edge concentrates in the morning-to-early-afternoon
   window.** If our forecast ensemble disagrees with the market's
   implied probability before observations start dominating (~3:30 PM ET),
   that disagreement is our entry signal. After 4:30 PM ET the market
   knows things our forecast can't — chasing it is hopeless.

3. **The convergence is fast.** A position entered at 0.50 in the
   morning and held through settlement gained 0.49 — but most of the
   move happened in the final 90 minutes of the trading day. Holding
   through the convergence window with size requires either correct
   directional conviction (bot signal) or accepting heavy late-day
   volatility.

4. **Volume is the convergence-onset signal.** The 100-trade 15-min
   bucket at 4:23 PM ET was the single most active window of the day,
   exactly matching peak-temperature realization. A simple "are we in
   the convergence window yet?" detector could probably watch for a
   volume regime shift on the watchlist tickers.

5. **Final-hour trading is liquidation, not opinion.** Eight trades
   in the last 60 minutes, all at 0.99, all `taker_side='no'` (sellers
   of YES converting). No price discovery is happening here — these
   are positions getting closed before the close. Don't infer anything
   from final-hour tape.

### Caveats

- This is **one day, one market, one weather pattern** (cool, partly
  cloudy, low intra-day temperature variance). Days with bigger
  uncertainty (clouds breaking late, frontal passage near the peak
  hour, strong sea-breeze influence) likely show wider intraday ranges
  and slower convergence. Re-test these intuitions on each new
  settlement day before relying on them.
- The 26APR26 trading day ran from 10:14 AM ET — the collector started
  mid-morning, so the very-early-morning tape is missing. Future days
  with the collector running pre-open will tell us whether the same
  curve shape holds at the open.
- We have no demo-environment baseline yet, so we can't tell whether
  the fast post-peak convergence is intrinsic to KXHIGHNY or a quirk
  of this particular market's liquidity profile.
- Settlement was **3 hours after** the peak temp (peak 4:38 PM, close
  04:59 UTC = 11:59 PM ET). That's a long quiet tail of low-information
  trading — the silence warnings we logged from 05:30 UTC onward
  reflect this, not a problem.

Update this appendix when:
- A new settlement day has data that contradicts or refines any of the
  five hypotheses above.
- Phase 3 backtest produces quantitative evidence for or against any
  of them.
- The watchlist expands beyond KXHIGHNY (the curve shape may be
  series-specific).

### Validators can lie as confidently as the data they validate

On 2026-04-27, the first run of `scripts/validate_historical_forecast.py`
returned a strong negative verdict: **9 of 9 pairs flagged
`suspicious`, with max_abs_diff values clustered between 8°F and 20°F**.
Read literally, this would have killed Phase 3c-iii — historical-forecast
fidelity that bad would mean Open-Meteo's archive endpoint is reanalysis
(future-information contamination), and any backtest built on it would
be fiction.

The actual cause was a timezone bug in the validator itself. The live
collector requests forecasts in `America/New_York`, so its hourly
indexing is local. The validator's first cut requested
`historical-forecast` in UTC and indexed by UTC hour, then paired by
hour-number against local-time live data. The 4-hour shift mapped onto
the EDT offset almost exactly — a structural fingerprint, not data
corruption.

**Lesson — when a validator returns a strong negative verdict,
sanity-check the validator before acting on the verdict.** Specifically:

- A discrepancy pattern that is *too consistent* — every pair fails by
  roughly the same amount, in the same direction — is much more often a
  bug in the validator than a uniform property of the data.
- A discrepancy pattern with *suspicious structure* — multiples of 4 or
  5 hours, multiples of 24, exact unit-conversion factors (5/9, 9/5,
  1.8, 273.15) — is almost certainly a units/timezone/index issue in
  the comparator.
- Before drawing conclusions from a "fail" verdict, run the validator
  against a control where you *know* the answer (e.g., compare a model
  against itself, or against a hand-picked pair you've already verified
  by eye). If the control fails too, the validator is broken.
- Negative verdicts that would cancel a phase deserve at least the same
  scrutiny as positive verdicts that would greenlight a phase. The cost
  of a false-fail is abandoned work; the cost of a false-pass is a
  silently wrong backtest. Both are expensive — neither should be
  rubber-stamped.

The fix on the validator side was to pin the historical-forecast request
to `America/New_York` so its hour indexing matches the live collector
(`forecast.py:TIMEZONE`, also documented in the validator source).

Bonus operational note: when iterating on the validator, you do not
need to restart the forecast collector. The live forecasts the
validator reads are produced by the collector; the validator itself is
read-only. Restarts thrash a long-running process for no benefit.

### Three fingerprints of a subtly-different historical-forecast archive

Historical forecast archives — anywhere we get historical model output
from, not just Open-Meteo — can be subtly different from the live
forecast stream they appear to be archiving, and the difference is not
always disclosed. The 2026-04-28 probe of Open-Meteo's
historical-forecast endpoint surfaced three fingerprints worth knowing.
None are catastrophic if recognized; they just mean the archive
answers a different question than the operator assumed. Catching them
*before* they shape strategy design is the work.

1. **Suspicious accuracy across all dates (reanalysis pinning).** If
   every model on every date is within ½°F of the observed value,
   the archive is almost certainly model-fitted-to-observations
   reanalysis, not real forecasts. Real day-ahead skill on daily
   highs is 1–3°F average error; a uniform sub-½°F result is more
   precise than the underlying forecast process can produce. Detect
   by counting `suspiciously_accurate` (signal #2 in the validator)
   across many dates and many models — if it dominates the
   distribution, suspect contamination.

2. **Zero or near-zero `large_miss` events (curation).** Real
   forecasts bust occasionally: cold fronts arrive late, sea-breezes
   surprise, severe-convective blow-ups change the temperature
   regime mid-afternoon. A real archive should contain forecast
   busts of 6°F+ at roughly 5–15% of dates depending on season and
   location. An archive with **zero** large_misses across 30+ pairs
   is a yellow flag: it might be (a) honestly serving short-lead
   forecasts where skill is high, or (b) selectively serving the
   "best available forecast in retrospect" rather than the forecast
   that was actually delivered at the time. The validator's signal
   #2 distribution makes this visible. Distinguishing (a) from (b)
   needs to extend the probe to dates where forecasts *should* fail
   (frontal passages, sudden warm-ups) and check whether the archive
   at least sometimes lets a real bust through.

3. **Models converging on truth too uniformly (post-hoc averaging).**
   If five models on the same date all land within 0.5°F of each
   other AND of the observation, the archive may be serving a
   post-hoc ensemble mean dressed up as five separate model runs.
   Real models disagree with each other — at least 1–2°F spread per
   day is normal, and 4°F+ spread on hard-to-forecast days is
   common. Detect by computing per-date model-spread (max − min
   across models) on signal #2 and flagging any extended sequence of
   sub-1°F spread.

Two operational notes from the 2026-04-28 probe:

- **`best_match` and `gfs_seamless` are byte-equivalent in
  Open-Meteo as of 2026-04-28** (verified: 7 dates, 2018-01-15 to
  2026-04-27, identical to two decimal places, both in archive and
  in live data). For any ensemble or model-disagreement metric this
  is a 4-model ensemble (best_match/gfs as one), not a 5-model
  ensemble. See TECHDEBT.md for the 6-month re-validation plan.
- **`icon_seamless` was suspiciously_accurate on 5 of 6 probe dates
  (≤0.5°F vs observed)**, while the other models behaved more like
  real forecasts. This is *not* automatically bad — DWD ICON's
  ~13km grid resolves Central Park's microclimate better than the
  ~25km grids of the other models, and genuine resolution advantage
  can show up as anomalously good Central-Park-specific skill. But
  it could also be archive policy. **The right operator response is
  not to up- or down-weight ICON pre-emptively in any ensemble** —
  let live-calibration data over time decide which interpretation is
  right. Document the observation now so we don't re-litigate it
  later. If after a few months of live data ICON's calibration looks
  unusually good across many genuinely-hard forecast days, the
  resolution-advantage hypothesis is winning. If it looks
  artificially smooth, suspect curation.
