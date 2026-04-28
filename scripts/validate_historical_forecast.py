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
    hours: list[HourPair] = field(default_factory=list)
    note: str = ""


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
    """Pull the most-recent live hourly temperature_2m values for the
    given (model, target_date). For each target_hour we keep the row
    with the largest fetched_at_ms (i.e. the most recent forecast
    issuance the live collector captured).
    """
    rows = conn.execute(
        """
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
        """,
        (model, target_date.isoformat()),
    ).fetchall()
    return {int(h): float(v) for h, v in rows if h is not None}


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
) -> PairResult:
    """Build a PairResult for one (model, target_date) comparison."""
    if not live_hourly:
        return PairResult(
            model=model,
            target_date=target_date.isoformat(),
            classification="no_live_data",
            paired_hours=0,
            max_abs_diff=None,
            mean_abs_diff=None,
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
        hours=pairs,
    )


# ===== top-level run =====


def validate(
    *,
    forecasts_db: Path,
    models: Iterable[str],
    start_date: date | None,
    end_date: date | None,
    log: logging.Logger,
    hist_client: HistoricalForecastClient,
) -> list[PairResult]:
    """Run validation across every (model, target_date) pair where
    we have live data and target_date is in [start_date, end_date]
    (defaults: full live-data range, capped at yesterday).

    Returns a list of PairResult; caller renders the report.
    """
    today = date.today()
    cap = end_date if end_date else today
    if cap >= today:
        cap = today  # historical-forecast for today is unreliable

    results: list[PairResult] = []
    with sqlite3.connect(
        f"file:{forecasts_db}?mode=ro", uri=True,
    ) as conn:
        for model in models:
            dates = _live_target_dates(conn, model)
            if start_date:
                dates = [d for d in dates if d >= start_date]
            dates = [d for d in dates if d < cap]
            if not dates:
                log.info(
                    "validate: model=%s no past target_dates "
                    "with live data", model,
                )
                continue
            for d in dates:
                live = _load_live_hourly(conn, model, d)
                hist = hist_client.fetch(model=model, target_date=d)
                pair = compare_pair(
                    model=model,
                    target_date=d,
                    live_hourly=live,
                    historical_hourly=hist,
                )
                results.append(pair)
                log.info(
                    "validate: model=%s date=%s class=%s paired=%d "
                    "max_diff=%s",
                    model, d, pair.classification,
                    pair.paired_hours,
                    f"{pair.max_abs_diff:.3f}"
                    if pair.max_abs_diff is not None else "-",
                )
    return results


# ===== report rendering =====


def render_json(results: list[PairResult]) -> dict[str, Any]:
    by_model: dict[str, list[dict[str, Any]]] = {}
    classification_counts: dict[str, int] = {}
    for pair in results:
        by_model.setdefault(pair.model, []).append(_pair_dict(pair))
        classification_counts[pair.classification] = (
            classification_counts.get(pair.classification, 0) + 1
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
        }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "thresholds": {"tight_f": _TIGHT_F, "loose_f": _LOOSE_F},
        "classification_counts": classification_counts,
        "per_model_summary": summary,
        "pairs": [_pair_dict(p) for p in results],
    }


def _pair_dict(p: PairResult) -> dict[str, Any]:
    base = asdict(p)
    # asdict converts inner dataclass instances; nothing to do.
    return base


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Historical-forecast validation report")
    lines.append("")
    lines.append(f"Generated: {report['generated_at']}")
    lines.append("")
    lines.append("## Thresholds")
    lines.append("")
    lines.append(
        f"- tight:      max_abs_diff ≤ {report['thresholds']['tight_f']} °F"
    )
    lines.append(
        f"- loose:      "
        f"{report['thresholds']['tight_f']} < max_abs_diff ≤ "
        f"{report['thresholds']['loose_f']} °F"
    )
    lines.append(
        f"- suspicious: max_abs_diff > {report['thresholds']['loose_f']} °F"
    )
    lines.append("")
    lines.append("## Per-model summary")
    lines.append("")
    lines.append(
        "| model | total | tight | loose | suspicious | "
        "no_live | no_hist |"
    )
    lines.append(
        "|-------|-------|-------|-------|------------|"
        "---------|---------|"
    )
    for model in sorted(report["per_model_summary"]):
        s = report["per_model_summary"][model]
        lines.append(
            f"| {model} | {s['total_pairs']} | {s['tight']} | "
            f"{s['loose']} | {s['suspicious']} | "
            f"{s['no_live_data']} | {s['no_historical_data']} |"
        )
    lines.append("")
    lines.append("## Pair-level results")
    lines.append("")
    lines.append(
        "| model | target_date | classification | paired_hours | "
        "max_abs_diff | mean_abs_diff |"
    )
    lines.append(
        "|-------|-------------|----------------|--------------|"
        "--------------|---------------|"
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
        lines.append(
            f"| {p['model']} | {p['target_date']} | "
            f"{p['classification']} | {p['paired_hours']} | "
            f"{max_d} | {mean_d} |"
        )
    lines.append("")
    lines.append("## How to read this")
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
        "contamination — historical-forecast may have been adjusted "
        "to match observed weather. Investigate before greenlighting "
        "3c-iii backfill."
    )
    lines.append(
        "  - **no_live_data** / **no_historical_data**: comparison not "
        "possible. Not necessarily a problem (just gaps), but if the "
        "no_historical count is high we may not be able to backfill "
        "long ranges anyway."
    )
    return "\n".join(lines) + "\n"


# ===== CLI =====


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--start-date", help="ISO start (inclusive). Default: full live-data range.",
    )
    parser.add_argument(
        "--end-date", help="ISO end (inclusive). Default: yesterday (UTC).",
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
    forecasts_db = forecast_db_path(data_dir=_DATA_DIR, env=cfg.env)
    if not forecasts_db.exists():
        log.error("forecasts DB not found: %s", forecasts_db)
        return 2

    log.info(
        "validate: env=%s forecasts_db=%s models=%s",
        cfg.env, forecasts_db, ",".join(DEFAULT_MODELS),
    )

    with HistoricalForecastClient() as hist_client:
        results = validate(
            forecasts_db=forecasts_db,
            models=DEFAULT_MODELS,
            start_date=start,
            end_date=end,
            log=log,
            hist_client=hist_client,
        )

    # Write report
    if args.report_out:
        out_dir = Path(args.report_out)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
        out_dir = _VALIDATION_DIR / f"forecast_validation_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    report = render_json(results)
    (out_dir / "validation.json").write_text(json.dumps(report, indent=2))
    (out_dir / "summary.md").write_text(render_markdown(report))

    log.info(
        "validate: wrote %d pair results to %s",
        len(results), out_dir,
    )
    # stdout headline summary
    counts = report["classification_counts"]
    print()
    print("=" * 64)
    print("  Historical-forecast validation summary")
    print("=" * 64)
    for classification in (
        "tight", "loose", "suspicious",
        "no_live_data", "no_historical_data",
    ):
        n = counts.get(classification, 0)
        print(f"  {classification:<22} {n}")
    print()
    print(f"  Full report: {out_dir}/summary.md")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
