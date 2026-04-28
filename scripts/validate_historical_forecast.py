"""Phase 3c-i entrypoint: validate Open-Meteo's historical-forecast API.

The Phase 3c-iii backfill plan depends on Open-Meteo's historical-
forecast endpoint returning **actual past predictions** (what was
forecast at the time) rather than reanalysis (model fits to observed
weather). Reanalysis would silently contaminate backtest results
with future information; the strategy would look great in backtest
and lose money in production.

This script doesn't decide pass/fail — it builds a structured
comparison report against our LIVE-COLLECTED forecast data and
hands the operator the evidence to decide whether to greenlight
3c-iii.

## Endpoint and identifiers

  ``https://historical-forecast-api.open-meteo.com/v1/forecast``

  Different host from the live ``api.open-meteo.com`` endpoint, but
  the same parameter shape: ``latitude``, ``longitude``,
  ``start_date``, ``end_date``, ``hourly`` (variable list), ``models``,
  ``temperature_unit``, ``timezone``.

  Model identifier quirks discovered on 2026-04-27:
    - Our DEFAULT_MODELS values (``best_match``, ``gfs_seamless``,
      ``ecmwf_ifs025``, ``icon_seamless``, ``gem_seamless``) all work
      on the historical-forecast endpoint as-is, even though the
      Open-Meteo docs page for the historical API lists different
      identifiers (e.g., ``ecmwf_ifs_025`` with underscore — which
      actually returns an error).
    - The endpoint accepts only a date range; the "issuance time"
      is implicit — Open-Meteo returns "the most recent forecast
      that was available for hour H at hour H" per their
      documentation: *"continuously assembling weather forecasts,
      concatenating the first hours of each model update"*.

## Comparison method

For each (model, target_date) pair where:
  - ``target_date`` is in the past (i.e., now > target_date)
  - we have live forecast data in ``data/forecasts_<env>.db``

The script:

  1. Fetches historical-forecast hourly ``temperature_2m`` for
     target_date with the model identifier.
  2. For each hour H in [0..23], pairs the historical value against
     our live data's value where ``target_hour=H`` and the live
     fetch was the most recent before midnight UTC of target_date+1.
  3. Computes per-hour ``abs_difference`` and per-day summary stats
     (max, mean, count of paired hours).

## Threshold encoding

The report tags each (model, target_date) pair as one of:

  - ``"tight"``       max_abs_diff ≤ 0.5 °F  (excellent fidelity)
  - ``"loose"``       0.5 < max_abs_diff ≤ 2.0 °F (acceptable noise)
  - ``"suspicious"``  max_abs_diff > 2.0 °F (likely reanalysis
                      contamination — investigate)
  - ``"no_live_data"`` we have no live data for this pair to compare
  - ``"no_historical_data"`` Open-Meteo returned no/null data

The script makes NO pass/fail decision — that's the operator's call
after reading the report.

## Rate limiting

Open-Meteo's free tier permits ~10k requests/day. We rate-limit at
1 request per second; even a 90-day × 5-model validation is 450
requests in ~8 minutes, well under any free-tier ceiling.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
import time as _time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Final

import httpx


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from kalshi_bot.config import ConfigError, load_config  # noqa: E402
from kalshi_bot.forecast import (  # noqa: E402
    CENTRAL_PARK_LAT,
    CENTRAL_PARK_LON,
    DEFAULT_MODELS,
    TIMEZONE,
    forecast_db_path,
)
from kalshi_bot.observations import observations_db_path  # noqa: E402


_DATA_DIR = _PROJECT_ROOT / "data"
_VALIDATION_DIR = _DATA_DIR / "validation"

_HIST_BASE_URL: Final[str] = (
    "https://historical-forecast-api.open-meteo.com/v1/forecast"
)
_USER_AGENT: Final[str] = (
    "kalshi-bot-historical-validate alexanderyro@icloud.com"
)
_RATE_LIMIT_SEC: Final[float] = 1.0
_HTTP_TIMEOUT_SEC: Final[float] = 30.0

_TIGHT_F: Final[float] = 0.5
_LOOSE_F: Final[float] = 2.0

# Per-model `suspiciously_accurate` warn thresholds for post-backfill
# validation. Single-threshold approaches force a tradeoff between
# flagging real pathology and accommodating models with naturally
# higher accuracy baselines. Per-model thresholds are honest:
#
#   - best_match, gfs_seamless, ecmwf_ifs025, gem_seamless: 40 %.
#     These four operate at ~25 km grid resolution and should miss
#     daily highs by ≥0.5 °F most of the time on a 90-day sample.
#   - icon_seamless: 55 %. ICON's ~13 km grid plausibly resolves
#     Central Park's microclimate substantially better than the
#     others; the Phase 3c-i extended probe showed ICON at 32 %
#     suspiciously_accurate. We allow elevated baseline before
#     flagging.
_SUSP_WARN_BY_MODEL: Final[dict[str, float]] = {
    "best_match": 0.40,
    "gfs_seamless": 0.40,
    "ecmwf_ifs025": 0.40,
    "gem_seamless": 0.40,
    "icon_seamless": 0.55,
}
_SUSP_WARN_DEFAULT: Final[float] = 0.40

# Historical-forecast-vs-observed thresholds (signal #2). These look at
# whether a "historical-forecast" daily peak is *too good to be true*.
# Real day-ahead forecasts for the daily-high typically miss by 1-3 °F
# on average and 4-8 °F on hard-to-forecast days. If Open-Meteo's
# archive endpoint is silently returning reanalysis (model fits to
# observed weather), the forecast peaks will be unrealistically tight
# against actuals across the board.
_VS_OBS_SUSPICIOUS_F: Final[float] = 0.5  # below = suspiciously_accurate
_VS_OBS_REALISTIC_F: Final[float] = 3.0   # below = realistic forecast skill
_VS_OBS_LARGE_MISS_F: Final[float] = 6.0  # above = large miss


# ===== value types =====


@dataclass(frozen=True)
class HourPair:
    target_hour: int
    live_value: float
    historical_value: float
    abs_difference: float


@dataclass
class PairResult:
    model: str
    target_date: str  # ISO YYYY-MM-DD
    classification: str
    paired_hours: int
    max_abs_diff: float | None
    mean_abs_diff: float | None
    # ----- historical-vs-observed (signal #2) -----
    historical_peak_f: float | None = None
    observed_high_f: int | None = None
    abs_diff_vs_observed: float | None = None
    vs_observed_class: str = "no_observation"
    # ----- raw hourly pairs and notes -----
    hours: list[HourPair] = field(default_factory=list)
    note: str = ""


# ===== backfill-vs-live overlap =====


@dataclass
class OverlapResult:
    """Comparison of backfill rows against live rows on the same
    (model, target_date) — both partitions describe the same
    forecasts being served twice (live capture vs. archive replay).
    A discrepancy here means the backfill diverged from the archive
    that originally sourced live capture, which is a backfill bug —
    not the inherent live-vs-historical noise the validator already
    characterizes as ``loose``.
    """

    model: str
    target_date: str
    paired_hours: int
    max_abs_diff: float | None
    mean_abs_diff: float | None
    classification: str  # 'tight' / 'loose' / 'suspicious' / 'no_overlap'
    note: str = ""


def compare_backfill_vs_live(
    conn: sqlite3.Connection,
    *,
    model: str,
    target_date: date,
) -> OverlapResult:
    """Compare backfill and live hourly values for one (model, date).

    Uses the same tight/loose/suspicious thresholds as signal #1,
    but with a much stricter expectation: anything beyond ``tight``
    on an overlap pair is a backfill bug, not noise. Same archive
    serving the same forecasts; differences should be sub-degree.
    """
    live = _load_live_hourly(conn, model, target_date)
    bf = _load_backfill_hourly(conn, model, target_date)
    iso = target_date.isoformat()
    if not live or not bf:
        return OverlapResult(
            model=model, target_date=iso, paired_hours=0,
            max_abs_diff=None, mean_abs_diff=None,
            classification="no_overlap",
            note=(
                f"missing partition: live={len(live)} bf={len(bf)}"
            ),
        )
    diffs: list[float] = []
    for hour in sorted(live.keys() & bf.keys()):
        diffs.append(abs(live[hour] - bf[hour]))
    if not diffs:
        return OverlapResult(
            model=model, target_date=iso, paired_hours=0,
            max_abs_diff=None, mean_abs_diff=None,
            classification="no_overlap",
            note="no shared hours between live and backfill",
        )
    max_d = max(diffs)
    mean_d = sum(diffs) / len(diffs)
    if max_d <= _TIGHT_F:
        cls = "tight"
    elif max_d <= _LOOSE_F:
        cls = "loose"
    else:
        cls = "suspicious"
    return OverlapResult(
        model=model, target_date=iso, paired_hours=len(diffs),
        max_abs_diff=max_d, mean_abs_diff=mean_d, classification=cls,
    )


def find_overlap_dates(
    conn: sqlite3.Connection, model: str,
) -> list[date]:
    """Return target_dates for which both live and backfill rows
    exist for the given model (for the temperature_2m hourly
    variable). Caller pairs these against ``compare_backfill_vs_live``.
    """
    if not _has_source_column(conn):
        return []
    rows = conn.execute(
        """
        SELECT DISTINCT a.target_date
        FROM forecasts a
        WHERE a.model = ?
          AND a.source = 'live'
          AND a.variable = 'temperature_2m'
          AND a.target_hour IS NOT NULL
          AND EXISTS (
            SELECT 1 FROM forecasts b
            WHERE b.model = a.model
              AND b.target_date = a.target_date
              AND b.source = 'backfill'
              AND b.variable = 'temperature_2m'
              AND b.target_hour IS NOT NULL
          )
        ORDER BY a.target_date
        """,
        (model,),
    ).fetchall()
    out: list[date] = []
    for (d,) in rows:
        try:
            out.append(date.fromisoformat(str(d)))
        except (TypeError, ValueError):
            continue
    return out


# ===== HTTP layer =====


class HistoricalForecastClient:
    def __init__(
        self,
        *,
        client: httpx.Client | None = None,
        rate_limit_sec: float = _RATE_LIMIT_SEC,
    ) -> None:
        self._own_client = client is None
        self._client: httpx.Client = client or httpx.Client(
            timeout=_HTTP_TIMEOUT_SEC,
            headers={"User-Agent": _USER_AGENT},
        )
        self._rate_limit_sec = rate_limit_sec
        self._last_at: float = 0.0

    def close(self) -> None:
        if self._own_client:
            self._client.close()

    def __enter__(self) -> "HistoricalForecastClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def fetch(
        self, *, model: str, target_date: date,
    ) -> dict[int, float] | None:
        """Return ``{hour: temperature_f}`` for the 24 hours of
        ``target_date`` (UTC), or ``None`` on any failure / all-null.
        """
        wait = self._rate_limit_sec - (_time.monotonic() - self._last_at)
        if wait > 0:
            _time.sleep(wait)
        try:
            resp = self._client.get(
                _HIST_BASE_URL,
                params={
                    "latitude": str(CENTRAL_PARK_LAT),
                    "longitude": str(CENTRAL_PARK_LON),
                    "start_date": target_date.isoformat(),
                    "end_date": target_date.isoformat(),
                    "hourly": "temperature_2m",
                    "temperature_unit": "fahrenheit",
                    # CRITICAL: must match the live collector's
                    # timezone (America/New_York) or hour-by-hour
                    # comparison will be off by 4-5 hours depending
                    # on EDT/EST. See forecast.py:TIMEZONE.
                    "timezone": TIMEZONE,
                    "models": model,
                },
            )
            self._last_at = _time.monotonic()
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError):
            return None

        hourly = (payload or {}).get("hourly") or {}
        times = hourly.get("time") or []
        temps = hourly.get("temperature_2m") or []
        if not times or not temps or len(times) != len(temps):
            return None
        out: dict[int, float] = {}
        for ts_str, val in zip(times, temps):
            if val is None:
                continue
            try:
                # 'YYYY-MM-DDTHH:MM' UTC
                hour = int(ts_str[11:13])
            except (TypeError, ValueError, IndexError):
                continue
            out[hour] = float(val)
        return out if out else None


# ===== live-data accessor =====


def _load_live_hourly(
    conn: sqlite3.Connection, model: str, target_date: date,
) -> dict[int, float]:
    """Pull the most-recent **live-collected** hourly temperature_2m
    values for the given (model, target_date). For each target_hour
    we keep the row with the largest fetched_at_ms (i.e. the most
    recent forecast issuance the live collector captured).

    Backfilled rows (``source='backfill'``) are excluded by design.
    Mixing live and backfill in this query would mask actual live
    data on overlap dates where backfill rows have a more recent
    ``fetched_at``. The validator's signal #1 is "live-vs-archive";
    counting backfill rows as live would make the comparison trivial
    (backfill IS the archive).

    The ``source`` column is added by ``backfill_forecasts.py``'s
    migration. If the column is absent (DB pre-dates Phase 3c-iii),
    we fall back to the unfiltered query so existing live-only DBs
    keep working.
    """
    has_source = _has_source_column(conn)
    if has_source:
        sql = """
            SELECT target_hour, value
            FROM forecasts
            WHERE model = ?
              AND target_date = ?
              AND target_hour IS NOT NULL
              AND variable = 'temperature_2m'
              AND source = 'live'
              AND fetched_at = (
                SELECT MAX(fetched_at) FROM forecasts f2
                WHERE f2.model = forecasts.model
                  AND f2.target_date = forecasts.target_date
                  AND f2.target_hour = forecasts.target_hour
                  AND f2.variable = forecasts.variable
                  AND f2.source = 'live'
              )
            ORDER BY target_hour
        """
    else:
        sql = """
            SELECT target_hour, value
            FROM forecasts
            WHERE model = ?
              AND target_date = ?
              AND target_hour IS NOT NULL
              AND variable = 'temperature_2m'
              AND fetched_at = (
                SELECT MAX(fetched_at) FROM forecasts f2
                WHERE f2.model = forecasts.model
                  AND f2.target_date = forecasts.target_date
                  AND f2.target_hour = forecasts.target_hour
                  AND f2.variable = forecasts.variable
              )
            ORDER BY target_hour
        """
    rows = conn.execute(sql, (model, target_date.isoformat())).fetchall()
    return {int(h): float(v) for h, v in rows if h is not None}


def _has_source_column(conn: sqlite3.Connection) -> bool:
    """Cheap detection: probe `forecasts` table info for ``source``."""
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(forecasts)")}
    except sqlite3.DatabaseError:
        return False
    return "source" in cols


def _load_backfill_hourly(
    conn: sqlite3.Connection, model: str, target_date: date,
) -> dict[int, float]:
    """Pull backfilled hourly temperature_2m values for the given
    (model, target_date). Returns ``{}`` if no backfill rows exist or
    the ``source`` column is absent.
    """
    if not _has_source_column(conn):
        return {}
    rows = conn.execute(
        """
        SELECT target_hour, value
        FROM forecasts
        WHERE model = ?
          AND target_date = ?
          AND target_hour IS NOT NULL
          AND variable = 'temperature_2m'
          AND source = 'backfill'
        ORDER BY target_hour
        """,
        (model, target_date.isoformat()),
    ).fetchall()
    return {int(h): float(v) for h, v in rows if h is not None}


def _load_observed_high(
    obs_conn: sqlite3.Connection | None, target_date: date,
) -> int | None:
    """Return the observed daily high for ``target_date`` from the
    observations DB, or ``None`` if no row exists / DB unavailable.
    """
    if obs_conn is None:
        return None
    row = obs_conn.execute(
        "SELECT observed_high_f FROM observations WHERE date = ?",
        (target_date.isoformat(),),
    ).fetchone()
    if row is None:
        return None
    val = row[0]
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _classify_vs_observed(
    diff: float,
) -> str:
    """Classify a historical-forecast-peak vs observed-high difference.

      - ``suspiciously_accurate``  diff ≤ 0.5 °F (better than typical
        day-ahead forecast skill — fingerprint of reanalysis if it
        happens repeatedly)
      - ``realistic``              0.5 < diff ≤ 3.0 °F (typical forecast
        error)
      - ``loose``                  3.0 < diff ≤ 6.0 °F (a meaningful
        miss — exactly what real forecasts produce on hard days)
      - ``large_miss``             diff > 6.0 °F (a big bust — strong
        evidence the historical-forecast really is a forecast and was
        not corrected after the fact)
    """
    if diff <= _VS_OBS_SUSPICIOUS_F:
        return "suspiciously_accurate"
    if diff <= _VS_OBS_REALISTIC_F:
        return "realistic"
    if diff <= _VS_OBS_LARGE_MISS_F:
        return "loose"
    return "large_miss"


def _live_target_dates(
    conn: sqlite3.Connection, model: str,
) -> list[date]:
    rows = conn.execute(
        """
        SELECT DISTINCT target_date FROM forecasts
        WHERE model = ?
          AND variable = 'temperature_2m'
          AND target_hour IS NOT NULL
        ORDER BY target_date
        """,
        (model,),
    ).fetchall()
    out: list[date] = []
    for (d,) in rows:
        try:
            out.append(date.fromisoformat(str(d)))
        except (TypeError, ValueError):
            continue
    return out


# ===== comparison =====


def compare_pair(
    *,
    model: str,
    target_date: date,
    live_hourly: dict[int, float],
    historical_hourly: dict[int, float] | None,
    observed_high_f: int | None = None,
) -> PairResult:
    """Build a PairResult for one (model, target_date) comparison.

    Two independent signals are populated when the inputs allow:

      1. **live-vs-historical**: per-hour temperature comparison
         between our live-collected forecasts and Open-Meteo's
         historical-forecast for the same date. Drives
         ``classification`` (``tight`` / ``loose`` / ``suspicious``).
      2. **historical-vs-observed**: peak of the historical-forecast
         hourly values compared against the observed daily high (if
         available). Drives ``vs_observed_class``
         (``suspiciously_accurate`` / ``realistic`` / ``loose`` /
         ``large_miss`` / ``no_observation``).

    The two signals catch different failure modes. Live-vs-historical
    catches the case where Open-Meteo retroactively corrected its
    forecast. Historical-vs-observed catches the case where the entire
    archive endpoint is silently reanalysis — that one will look fine
    on signal #1 (we have no live data going back far enough to spot
    drift) but pathologically tight on signal #2.
    """
    # ----- signal #2: historical peak vs observed high -----
    historical_peak: float | None = None
    abs_diff_vs_obs: float | None = None
    vs_obs_class: str = "no_observation"
    if historical_hourly:
        historical_peak = max(historical_hourly.values())
        if observed_high_f is not None:
            abs_diff_vs_obs = abs(historical_peak - float(observed_high_f))
            vs_obs_class = _classify_vs_observed(abs_diff_vs_obs)

    # ----- signal #1: live vs historical -----
    if not live_hourly:
        return PairResult(
            model=model,
            target_date=target_date.isoformat(),
            classification="no_live_data",
            paired_hours=0,
            max_abs_diff=None,
            mean_abs_diff=None,
            historical_peak_f=historical_peak,
            observed_high_f=observed_high_f,
            abs_diff_vs_observed=abs_diff_vs_obs,
            vs_observed_class=vs_obs_class,
            note="no live forecast rows for this (model, target_date)",
        )
    if historical_hourly is None or not historical_hourly:
        return PairResult(
            model=model,
            target_date=target_date.isoformat(),
            classification="no_historical_data",
            paired_hours=0,
            max_abs_diff=None,
            mean_abs_diff=None,
            historical_peak_f=historical_peak,
            observed_high_f=observed_high_f,
            abs_diff_vs_observed=abs_diff_vs_obs,
            vs_observed_class=vs_obs_class,
            note=(
                "Open-Meteo historical-forecast returned no data or "
                "all-null values"
            ),
        )

    pairs: list[HourPair] = []
    for hour in sorted(live_hourly.keys()):
        if hour not in historical_hourly:
            continue
        live = live_hourly[hour]
        hist = historical_hourly[hour]
        pairs.append(HourPair(
            target_hour=hour,
            live_value=live,
            historical_value=hist,
            abs_difference=abs(live - hist),
        ))
    if not pairs:
        return PairResult(
            model=model,
            target_date=target_date.isoformat(),
            classification="no_historical_data",
            paired_hours=0,
            max_abs_diff=None,
            mean_abs_diff=None,
            historical_peak_f=historical_peak,
            observed_high_f=observed_high_f,
            abs_diff_vs_observed=abs_diff_vs_obs,
            vs_observed_class=vs_obs_class,
            note="no overlap between live target_hours and historical hours",
        )
    diffs = [p.abs_difference for p in pairs]
    max_d = max(diffs)
    mean_d = sum(diffs) / len(diffs)
    if max_d <= _TIGHT_F:
        classification = "tight"
    elif max_d <= _LOOSE_F:
        classification = "loose"
    else:
        classification = "suspicious"
    return PairResult(
        model=model,
        target_date=target_date.isoformat(),
        classification=classification,
        paired_hours=len(pairs),
        max_abs_diff=max_d,
        mean_abs_diff=mean_d,
        historical_peak_f=historical_peak,
        observed_high_f=observed_high_f,
        abs_diff_vs_observed=abs_diff_vs_obs,
        vs_observed_class=vs_obs_class,
        hours=pairs,
    )


# ===== archive-cutoff probe =====


_CUTOFF_PROBE_CANDIDATES: Final[tuple[date, ...]] = (
    # Open-Meteo's historical-forecast archive starts at 2018-01-01 for
    # ``best_match`` (verified empirically 2026-04-28 — 2018-01-01 ✓,
    # 2017-12-15 ✗, 2017-12-01 ✗). Other models start later (DWD ICON
    # ~2022-03, GFS ~2021); on those models a "no data" result for
    # pre-cutoff dates is expected, not a failure.
    date(2024, 1, 1),
    date(2023, 1, 1),
    date(2022, 1, 1),
    date(2021, 1, 1),
    date(2020, 1, 1),
    date(2019, 1, 1),
    date(2018, 6, 1),
    date(2018, 1, 1),
    date(2017, 12, 1),
    date(2017, 1, 1),
)


def probe_archive_cutoff(
    *,
    hist_client: HistoricalForecastClient,
    model: str = "best_match",
    log: logging.Logger,
) -> date | None:
    """Walk a sparse list of historical dates and return the OLDEST
    one that yields any data, as a proxy for Open-Meteo's archive
    cutoff. Stops at the first None to keep the probe small.

    Returns None if even the most recent candidate failed (in which
    case the validator is probably broken or the API is down).
    """
    oldest_ok: date | None = None
    for d in _CUTOFF_PROBE_CANDIDATES:
        result = hist_client.fetch(model=model, target_date=d)
        if result:
            oldest_ok = d
            log.info(
                "cutoff_probe: model=%s date=%s OK (%d hours)",
                model, d, len(result),
            )
        else:
            log.info(
                "cutoff_probe: model=%s date=%s no data — stop",
                model, d,
            )
            break
    return oldest_ok


# ===== top-level run =====


def validate(
    *,
    forecasts_db: Path,
    models: Iterable[str],
    start_date: date | None,
    end_date: date | None,
    log: logging.Logger,
    hist_client: HistoricalForecastClient,
    observations_db: Path | None = None,
    probe_dates: Iterable[date] | None = None,
) -> list[PairResult]:
    """Run validation across (model, target_date) pairs.

    Two date sources contribute pairs:

      1. **Live-data dates**: every (model, target_date) for which we
         have live forecast rows in ``forecasts_db`` and target_date
         is in ``[start_date, end_date]`` (defaults: full live-data
         range, capped at yesterday). Signal #1 (live-vs-historical)
         and signal #2 (historical-vs-observed) both apply.
      2. **Probe dates**: dates supplied by the operator that need not
         have live data. Signal #1 will be ``no_live_data``; signal
         #2 still applies if an observation exists.

    ``observations_db`` is optional. When provided, signal #2 is
    populated from ``observations.observed_high_f``; when omitted, all
    pairs report ``vs_observed_class = "no_observation"``.

    Returns a list of PairResult; caller renders the report.
    """
    today = date.today()
    cap = end_date if end_date else today
    if cap >= today:
        cap = today  # historical-forecast for today is unreliable

    obs_conn: sqlite3.Connection | None = None
    if observations_db is not None and observations_db.exists():
        obs_conn = sqlite3.connect(
            f"file:{observations_db}?mode=ro", uri=True,
        )
    elif observations_db is not None:
        log.warning(
            "validate: observations_db not found: %s — "
            "signal #2 (vs observed) disabled",
            observations_db,
        )

    probe_set: list[date] = sorted(set(probe_dates or []))

    results: list[PairResult] = []
    try:
        with sqlite3.connect(
            f"file:{forecasts_db}?mode=ro", uri=True,
        ) as conn:
            for model in models:
                live_dates = _live_target_dates(conn, model)
                if start_date:
                    live_dates = [d for d in live_dates if d >= start_date]
                live_dates = [d for d in live_dates if d < cap]
                # union with probe_dates (probe dates may overlap or
                # extend beyond the live-data window)
                all_dates = sorted(
                    set(live_dates)
                    | {d for d in probe_set if d < cap}
                )
                if not all_dates:
                    log.info(
                        "validate: model=%s no past target_dates "
                        "with live data and no probe dates", model,
                    )
                    continue
                for d in all_dates:
                    live = _load_live_hourly(conn, model, d)
                    hist = hist_client.fetch(model=model, target_date=d)
                    observed = _load_observed_high(obs_conn, d)
                    pair = compare_pair(
                        model=model,
                        target_date=d,
                        live_hourly=live,
                        historical_hourly=hist,
                        observed_high_f=observed,
                    )
                    results.append(pair)
                    log.info(
                        "validate: model=%s date=%s class=%s paired=%d "
                        "max_diff=%s peak_f=%s obs_high=%s "
                        "vs_obs_class=%s",
                        model, d, pair.classification,
                        pair.paired_hours,
                        f"{pair.max_abs_diff:.3f}"
                        if pair.max_abs_diff is not None else "-",
                        f"{pair.historical_peak_f:.2f}"
                        if pair.historical_peak_f is not None else "-",
                        pair.observed_high_f
                        if pair.observed_high_f is not None else "-",
                        pair.vs_observed_class,
                    )
    finally:
        if obs_conn is not None:
            obs_conn.close()
    return results


def collect_overlaps(
    *,
    forecasts_db: Path,
    models: Iterable[str],
    log: logging.Logger,
) -> list[OverlapResult]:
    """Compute backfill-vs-live overlap for every (model,
    target_date) where both partitions exist. No-op when no backfill
    rows are present (returns empty list).
    """
    out: list[OverlapResult] = []
    with sqlite3.connect(
        f"file:{forecasts_db}?mode=ro", uri=True,
    ) as conn:
        for model in models:
            for d in find_overlap_dates(conn, model):
                res = compare_backfill_vs_live(
                    conn, model=model, target_date=d,
                )
                out.append(res)
                log.info(
                    "overlap: model=%s date=%s class=%s paired=%d "
                    "max_diff=%s",
                    model, d, res.classification, res.paired_hours,
                    f"{res.max_abs_diff:.3f}"
                    if res.max_abs_diff is not None else "-",
                )
    return out


def per_model_threshold_flags(
    results: list[PairResult],
) -> list[dict[str, Any]]:
    """Flag any model whose suspiciously_accurate share over the
    paired observations exceeds the per-model warn threshold. The
    denominator is pairs with a non-NULL observation; pairs in
    ``no_observation`` are excluded so a sparse observation backfill
    doesn't artificially deflate the rate.
    """
    by_model: dict[str, list[PairResult]] = {}
    for p in results:
        if p.vs_observed_class == "no_observation":
            continue
        by_model.setdefault(p.model, []).append(p)
    flags: list[dict[str, Any]] = []
    for model in sorted(by_model):
        pairs = by_model[model]
        n = len(pairs)
        if n == 0:
            continue
        susp = sum(
            1 for p in pairs
            if p.vs_observed_class == "suspiciously_accurate"
        )
        rate = susp / n
        threshold = _SUSP_WARN_BY_MODEL.get(model, _SUSP_WARN_DEFAULT)
        flags.append({
            "model": model,
            "suspiciously_accurate": susp,
            "total_with_observation": n,
            "rate": rate,
            "threshold": threshold,
            "warn": rate > threshold,
        })
    return flags


# ===== report rendering =====


def render_json(
    results: list[PairResult],
    *,
    archive_cutoff_iso: str | None = None,
    overlaps: list[OverlapResult] | None = None,
    threshold_flags: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    by_model: dict[str, list[dict[str, Any]]] = {}
    classification_counts: dict[str, int] = {}
    vs_observed_counts: dict[str, int] = {}
    for pair in results:
        by_model.setdefault(pair.model, []).append(_pair_dict(pair))
        classification_counts[pair.classification] = (
            classification_counts.get(pair.classification, 0) + 1
        )
        vs_observed_counts[pair.vs_observed_class] = (
            vs_observed_counts.get(pair.vs_observed_class, 0) + 1
        )
    summary: dict[str, dict[str, Any]] = {}
    for model, pairs in by_model.items():
        summary[model] = {
            "total_pairs": len(pairs),
            "tight": sum(1 for p in pairs if p["classification"] == "tight"),
            "loose": sum(1 for p in pairs if p["classification"] == "loose"),
            "suspicious": sum(
                1 for p in pairs if p["classification"] == "suspicious"
            ),
            "no_live_data": sum(
                1 for p in pairs if p["classification"] == "no_live_data"
            ),
            "no_historical_data": sum(
                1 for p in pairs
                if p["classification"] == "no_historical_data"
            ),
            "suspiciously_accurate": sum(
                1 for p in pairs
                if p["vs_observed_class"] == "suspiciously_accurate"
            ),
            "realistic": sum(
                1 for p in pairs if p["vs_observed_class"] == "realistic"
            ),
            "vs_obs_loose": sum(
                1 for p in pairs if p["vs_observed_class"] == "loose"
            ),
            "large_miss": sum(
                1 for p in pairs if p["vs_observed_class"] == "large_miss"
            ),
            "no_observation": sum(
                1 for p in pairs
                if p["vs_observed_class"] == "no_observation"
            ),
        }
    overlap_payload: list[dict[str, Any]] | None = None
    if overlaps is not None:
        overlap_payload = [asdict(o) for o in overlaps]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "thresholds": {
            "tight_f": _TIGHT_F,
            "loose_f": _LOOSE_F,
            "vs_obs_suspicious_f": _VS_OBS_SUSPICIOUS_F,
            "vs_obs_realistic_f": _VS_OBS_REALISTIC_F,
            "vs_obs_large_miss_f": _VS_OBS_LARGE_MISS_F,
            "susp_warn_by_model": dict(_SUSP_WARN_BY_MODEL),
            "susp_warn_default": _SUSP_WARN_DEFAULT,
        },
        "archive_cutoff": archive_cutoff_iso,
        "classification_counts": classification_counts,
        "vs_observed_counts": vs_observed_counts,
        "per_model_summary": summary,
        "pairs": [_pair_dict(p) for p in results],
        "overlap_pairs": overlap_payload,
        "threshold_flags": threshold_flags,
    }


def _pair_dict(p: PairResult) -> dict[str, Any]:
    base = asdict(p)
    # asdict converts inner dataclass instances; nothing to do.
    return base


def render_markdown(report: dict[str, Any]) -> str:
    th = report["thresholds"]
    lines: list[str] = []
    lines.append("# Historical-forecast validation report")
    lines.append("")
    lines.append(f"Generated: {report['generated_at']}")
    if report.get("archive_cutoff"):
        lines.append(
            f"Open-Meteo archive cutoff (oldest date observed to "
            f"return data): **{report['archive_cutoff']}**"
        )
    lines.append("")
    lines.append("## Thresholds")
    lines.append("")
    lines.append("**Signal #1 — live-vs-historical (per-hour temperature):**")
    lines.append("")
    lines.append(
        f"- tight:      max_abs_diff ≤ {th['tight_f']} °F"
    )
    lines.append(
        f"- loose:      "
        f"{th['tight_f']} < max_abs_diff ≤ "
        f"{th['loose_f']} °F"
    )
    lines.append(
        f"- suspicious: max_abs_diff > {th['loose_f']} °F"
    )
    lines.append("")
    lines.append("**Signal #2 — historical-peak vs observed daily high:**")
    lines.append("")
    lines.append(
        f"- suspiciously_accurate: |peak − obs| ≤ "
        f"{th['vs_obs_suspicious_f']} °F (better than typical "
        "day-ahead skill)"
    )
    lines.append(
        f"- realistic:             "
        f"{th['vs_obs_suspicious_f']} < |peak − obs| ≤ "
        f"{th['vs_obs_realistic_f']} °F (typical forecast error)"
    )
    lines.append(
        f"- loose:                 "
        f"{th['vs_obs_realistic_f']} < |peak − obs| ≤ "
        f"{th['vs_obs_large_miss_f']} °F (a meaningful miss)"
    )
    lines.append(
        f"- large_miss:            |peak − obs| > "
        f"{th['vs_obs_large_miss_f']} °F (a big bust)"
    )
    lines.append("")
    lines.append("## Per-model summary")
    lines.append("")
    lines.append(
        "| model | total | tight | loose | suspicious | no_live | "
        "no_hist | susp_acc | realistic | vs_obs_loose | "
        "large_miss | no_obs |"
    )
    lines.append(
        "|-------|-------|-------|-------|------------|---------|"
        "---------|----------|-----------|--------------|"
        "------------|--------|"
    )
    for model in sorted(report["per_model_summary"]):
        s = report["per_model_summary"][model]
        lines.append(
            f"| {model} | {s['total_pairs']} | {s['tight']} | "
            f"{s['loose']} | {s['suspicious']} | "
            f"{s['no_live_data']} | {s['no_historical_data']} | "
            f"{s['suspiciously_accurate']} | {s['realistic']} | "
            f"{s['vs_obs_loose']} | {s['large_miss']} | "
            f"{s['no_observation']} |"
        )
    lines.append("")
    # Per-model suspiciously_accurate threshold flags
    flags = report.get("threshold_flags") or []
    if flags:
        lines.append("## Per-model suspiciously_accurate flags")
        lines.append("")
        lines.append(
            "Per-model warn thresholds: 40 % for the four 25 km-grid "
            "models, 55 % for ICON (resolution-advantage hypothesis "
            "allows elevated baseline). See validator docstring."
        )
        lines.append("")
        lines.append(
            "| model | susp / total | rate | threshold | warn |"
        )
        lines.append(
            "|-------|--------------|------|-----------|------|"
        )
        for f in flags:
            warn = "⚠ WARN" if f["warn"] else "ok"
            lines.append(
                f"| {f['model']} | "
                f"{f['suspiciously_accurate']}/"
                f"{f['total_with_observation']} | "
                f"{f['rate']:.1%} | "
                f"{f['threshold']:.0%} | {warn} |"
            )
        lines.append("")
    # Backfill-vs-live overlap
    overlaps = report.get("overlap_pairs") or []
    if overlaps:
        lines.append("## Backfill-vs-live overlap check")
        lines.append("")
        lines.append(
            "Dates where both ``source='live'`` and "
            "``source='backfill'`` rows exist for the same model. "
            "These describe the same forecasts being served twice; "
            "anything beyond ``tight`` indicates a backfill bug, not "
            "the live-vs-historical noise the validator already "
            "characterizes."
        )
        lines.append("")
        lines.append(
            "| model | target_date | classification | paired_hours | "
            "max_abs_diff | mean_abs_diff |"
        )
        lines.append(
            "|-------|-------------|----------------|--------------|"
            "--------------|---------------|"
        )
        for o in overlaps:
            md = (
                f"{o['max_abs_diff']:.3f}"
                if o.get("max_abs_diff") is not None else "-"
            )
            mn = (
                f"{o['mean_abs_diff']:.3f}"
                if o.get("mean_abs_diff") is not None else "-"
            )
            lines.append(
                f"| {o['model']} | {o['target_date']} | "
                f"{o['classification']} | {o['paired_hours']} | "
                f"{md} | {mn} |"
            )
        lines.append("")
    lines.append("## Pair-level results")
    lines.append("")
    lines.append(
        "| model | target_date | classification | paired_hours | "
        "max_abs_diff | mean_abs_diff | hist_peak_f | obs_high_f | "
        "abs_diff_vs_obs | vs_observed_class |"
    )
    lines.append(
        "|-------|-------------|----------------|--------------|"
        "--------------|---------------|-------------|------------|"
        "-----------------|-------------------|"
    )
    for p in report["pairs"]:
        max_d = (
            f"{p['max_abs_diff']:.3f}" if p["max_abs_diff"] is not None
            else "-"
        )
        mean_d = (
            f"{p['mean_abs_diff']:.3f}" if p["mean_abs_diff"] is not None
            else "-"
        )
        peak = (
            f"{p['historical_peak_f']:.2f}"
            if p.get("historical_peak_f") is not None else "-"
        )
        obs = (
            str(p["observed_high_f"])
            if p.get("observed_high_f") is not None else "-"
        )
        diff_obs = (
            f"{p['abs_diff_vs_observed']:.2f}"
            if p.get("abs_diff_vs_observed") is not None else "-"
        )
        lines.append(
            f"| {p['model']} | {p['target_date']} | "
            f"{p['classification']} | {p['paired_hours']} | "
            f"{max_d} | {mean_d} | {peak} | {obs} | {diff_obs} | "
            f"{p['vs_observed_class']} |"
        )
    lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append("**Signal #1 — live-vs-historical:**")
    lines.append("")
    lines.append(
        "  - **tight**: Open-Meteo's historical-forecast values match "
        "our live-collected values for this date and model within ½°F. "
        "Strong evidence of fidelity to past predictions."
    )
    lines.append(
        "  - **loose**: differences ≤ 2°F. Acceptable forecast noise "
        "(model runs at slightly different times can produce small "
        "deltas)."
    )
    lines.append(
        "  - **suspicious**: differences > 2°F. Possible reanalysis "
        "contamination — *or* a validator bug; before acting on this "
        "verdict, sanity-check the validator (timezone, units, "
        "indexing). See RUNBOOK appendix."
    )
    lines.append(
        "  - **no_live_data** / **no_historical_data**: comparison not "
        "possible. For probe dates this is expected on signal #1 — use "
        "signal #2 (vs observed) instead."
    )
    lines.append("")
    lines.append("**Signal #2 — historical-vs-observed:**")
    lines.append("")
    lines.append(
        "  - **suspiciously_accurate**: the historical-forecast peak "
        "is within ½°F of the actual observed high. Day-ahead "
        "forecasts are not normally this skilled. If many pairs land "
        "here, the archive is likely reanalysis, not real forecasts."
    )
    lines.append(
        "  - **realistic**: 0.5–3°F miss. This is what a real "
        "day-ahead forecast looks like. Strong evidence the archive "
        "really is forecasts."
    )
    lines.append(
        "  - **loose**: 3–6°F miss. Real forecasts produce these on "
        "harder days. Reanalysis would not."
    )
    lines.append(
        "  - **large_miss**: >6°F miss. A genuine forecast bust. The "
        "presence of *any* large_miss is a strong positive signal — "
        "reanalysis can't fake bad predictions."
    )
    lines.append(
        "  - **no_observation**: we have no observed daily high for "
        "this date. Backfill `observations_<env>.db` to cover it."
    )
    lines.append("")
    lines.append("## Greenlight rule of thumb for 3c-iii")
    lines.append("")
    lines.append(
        "Look at the *distribution* across signal #2, not any single "
        "pair. A healthy archive looks like:"
    )
    lines.append("")
    lines.append(
        "  - mean abs_diff_vs_obs ≈ 1.5–3 °F"
    )
    lines.append(
        "  - some `realistic`, some `loose`, occasional `large_miss`"
    )
    lines.append(
        "  - few or no `suspiciously_accurate` (especially across "
        "different models on the same date)"
    )
    lines.append("")
    lines.append(
        "If every model on every date is `suspiciously_accurate`, the "
        "archive is contaminated. If models disagree with each other "
        "the way they do in live data, the archive is real."
    )
    return "\n".join(lines) + "\n"


# ===== CLI =====


def _parse_probe_dates(arg: str | None) -> list[date]:
    if not arg:
        return []
    out: list[date] = []
    for token in arg.split(","):
        token = token.strip()
        if not token:
            continue
        out.append(date.fromisoformat(token))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--start-date", help="ISO start (inclusive). Default: full live-data range.",
    )
    parser.add_argument(
        "--end-date", help="ISO end (inclusive). Default: yesterday (UTC).",
    )
    parser.add_argument(
        "--probe-dates", help=(
            "Comma-separated ISO dates to probe in addition to dates "
            "that have live data. Probe dates exercise signal #2 "
            "(historical-vs-observed) for dates we never collected "
            "live forecasts for."
        ),
    )
    parser.add_argument(
        "--probe-archive-cutoff", action="store_true",
        help=(
            "Walk a sparse list of historical dates back to 2018 to "
            "discover Open-Meteo's archive cutoff. Slow (a few extra "
            "requests) but only needed once."
        ),
    )
    parser.add_argument(
        "--report-out", help=(
            "Override the report directory. Default: "
            "data/validation/forecast_validation_<timestamp>/."
        ),
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    log = logging.getLogger("validate_historical_forecast")

    try:
        cfg = load_config()
    except ConfigError as exc:
        log.error("config error: %s", exc)
        return 2

    start = date.fromisoformat(args.start_date) if args.start_date else None
    end = date.fromisoformat(args.end_date) if args.end_date else None
    try:
        probe_dates = _parse_probe_dates(args.probe_dates)
    except ValueError as exc:
        log.error("invalid --probe-dates: %s", exc)
        return 2

    forecasts_db = forecast_db_path(data_dir=_DATA_DIR, env=cfg.env)
    if not forecasts_db.exists():
        log.error("forecasts DB not found: %s", forecasts_db)
        return 2
    obs_db = observations_db_path(data_dir=_DATA_DIR, env=cfg.env)

    log.info(
        "validate: env=%s forecasts_db=%s observations_db=%s models=%s",
        cfg.env, forecasts_db, obs_db, ",".join(DEFAULT_MODELS),
    )
    if probe_dates:
        log.info(
            "validate: probe_dates=%s",
            ",".join(d.isoformat() for d in probe_dates),
        )

    archive_cutoff_iso: str | None = None
    with HistoricalForecastClient() as hist_client:
        if args.probe_archive_cutoff:
            cutoff = probe_archive_cutoff(
                hist_client=hist_client, log=log,
            )
            archive_cutoff_iso = cutoff.isoformat() if cutoff else None
            log.info("validate: archive_cutoff=%s", archive_cutoff_iso)
        results = validate(
            forecasts_db=forecasts_db,
            models=DEFAULT_MODELS,
            start_date=start,
            end_date=end,
            log=log,
            hist_client=hist_client,
            observations_db=obs_db,
            probe_dates=probe_dates,
        )
    overlaps = collect_overlaps(
        forecasts_db=forecasts_db, models=DEFAULT_MODELS, log=log,
    )
    flags = per_model_threshold_flags(results)

    # Write report
    if args.report_out:
        out_dir = Path(args.report_out)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
        out_dir = _VALIDATION_DIR / f"forecast_validation_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    report = render_json(
        results,
        archive_cutoff_iso=archive_cutoff_iso,
        overlaps=overlaps,
        threshold_flags=flags,
    )
    (out_dir / "validation.json").write_text(json.dumps(report, indent=2))
    (out_dir / "summary.md").write_text(render_markdown(report))

    log.info(
        "validate: wrote %d pair results to %s",
        len(results), out_dir,
    )
    # stdout headline summary
    counts = report["classification_counts"]
    vs_obs = report["vs_observed_counts"]
    print()
    print("=" * 64)
    print("  Historical-forecast validation summary")
    print("=" * 64)
    print("  Signal #1 — live-vs-historical:")
    for classification in (
        "tight", "loose", "suspicious",
        "no_live_data", "no_historical_data",
    ):
        n = counts.get(classification, 0)
        print(f"    {classification:<22} {n}")
    print("  Signal #2 — historical-vs-observed:")
    for classification in (
        "suspiciously_accurate", "realistic", "loose",
        "large_miss", "no_observation",
    ):
        n = vs_obs.get(classification, 0)
        print(f"    {classification:<22} {n}")
    if archive_cutoff_iso:
        print(f"  Archive cutoff observed: {archive_cutoff_iso}")
    if flags:
        print("  Per-model suspiciously_accurate threshold flags:")
        for f in flags:
            mark = "WARN" if f["warn"] else "ok"
            print(
                f"    {f['model']:<16} "
                f"{f['suspiciously_accurate']}/"
                f"{f['total_with_observation']} "
                f"({f['rate']:.1%}) vs {f['threshold']:.0%}  {mark}"
            )
    if overlaps:
        bad = [o for o in overlaps if o.classification != "tight"]
        print(
            f"  Overlap pairs: {len(overlaps)} total, "
            f"{len(bad)} non-tight"
        )
    print()
    print(f"  Full report: {out_dir}/summary.md")
    print("=" * 64)
    # Exit-code policy:
    #   - Per-model suspiciously_accurate threshold breach → exit 1
    #   - Overlap classification 'suspicious' (>2 °F) → exit 1
    # Overlap 'loose' (0.5-2 °F) is NOT a halt: it reproduces the
    # signal-#1 noise the validator already characterizes (live
    # capture sees one model issuance, archive replay sees another).
    # That's the same forecast-noise root cause documented in Phase
    # 3c-i, not a backfill bug.
    has_warn = any(f["warn"] for f in flags)
    has_overlap_suspicious = any(
        o.classification == "suspicious" for o in overlaps
    )
    return 0 if not (has_warn or has_overlap_suspicious) else 1


if __name__ == "__main__":
    raise SystemExit(main())
