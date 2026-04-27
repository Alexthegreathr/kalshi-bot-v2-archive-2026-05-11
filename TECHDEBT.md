# Tech Debt Register

Items deferred during normal development that need future revisit.
Each entry has an opened date, a review-by date (when applicable),
and explicit context so a future maintainer (or future-you) doesn't
have to reverse-engineer the rationale.

## Open items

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
