"""Phase 3c-i extended-probe date selector.

Picks 15 additional probe dates deterministically from the
observations DB, ranked by diagnostic value:

  R1. Day-over-day temperature swings ≥15 °F (forecast-difficulty
      proxy). Pulls top swings from the 2026 backfill window.
  R2. CLINYC text mentions of notable weather (storms, sea-breezes,
      frontal passages, snow). Searches the ``raw_cli_text`` column.
  R3. Summer-2025 baseline dates: hottest day, coolest summer day,
      most-noted-storm day (so seasonal artifacts surface here, not
      in Phase 3d).

Excludes the 7 dates already probed in
``forecast_validation_3c-iii_probe`` (no point re-running them).
Outputs a CSV with the chosen dates plus selection rationale. The
operator (or downstream `validate_historical_forecast.py
--probe-dates ...` invocation) consumes the date list directly from
the CSV's ``date`` column.

Determinism: SQL queries are ordered by ``date`` ASC (or by
``swing`` DESC then ``date`` DESC for R1, ``date`` ASC for R2/R3),
so re-running on the same DB yields the same selection.
"""

from __future__ import annotations

import csv
import logging
import re
import sqlite3
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from kalshi_bot.config import ConfigError, load_config  # noqa: E402
from kalshi_bot.observations import observations_db_path  # noqa: E402


_DATA_DIR = _PROJECT_ROOT / "data"

# Exclude dates already probed in the original Phase 3c-i probe.
_ALREADY_PROBED: frozenset[str] = frozenset({
    "2018-01-15",
    "2026-01-30",
    "2026-02-15",
    "2026-04-23",
    "2026-04-25",
    "2026-04-26",
    "2026-04-27",
})

# Selection budget — tunable, but the user asked for 15.
_TOTAL_TARGET: int = 15
_R1_TARGET: int = 7   # day-over-day swings (most diagnostic of forecast-difficulty)
_R2_TARGET: int = 5   # notable-weather CLINYC text mentions
_R3_TARGET: int = 3   # summer-2025 seasonal canaries

# Day-over-day swing threshold (°F). Below this we don't accept a R1 date.
_R1_MIN_SWING_F: int = 15

# CLINYC notable-weather keywords. Case-insensitive search on raw_cli_text.
# Excludes generic "weather" / "rain" / "wind" — too common to be diagnostic.
_R2_KEYWORDS: tuple[str, ...] = (
    "thunderstorm",
    "tornado",
    "hurricane",
    "blizzard",
    "freezing rain",
    "ice storm",
    "winter storm",
    "snow squall",
    "heat advisory",
    "excessive heat",
    "sea breeze",
    "sea-breeze",
    "cold front",
    "warm front",
    "frontal passage",
    "wind shift",
    "nor'easter",
    "noreaster",
)

# 2026 backfill window for R1: full Jan-Apr range we have observations for.
_R1_START: str = "2026-01-01"
_R1_END: str = "2026-04-22"

# Summer 2025 window for R3.
_R3_START: str = "2025-06-01"
_R3_END: str = "2025-08-31"


@dataclass(frozen=True)
class Pick:
    date: str
    rule: str
    rationale: str


def _build_swing_index(rows: list[tuple[str, int]]) -> list[tuple[str, int, int]]:
    """Given (date, observed_high_f) rows ordered by date, return
    a list of (date, observed_high_f, swing_from_prior_day) tuples
    where swing is None for the first date or where the prior-day
    record is missing/invalid.

    Output skips entries where prior-day data is unavailable so the
    caller never has to special-case a None swing.
    """
    out: list[tuple[str, int, int]] = []
    prev_date: str | None = None
    prev_high: int | None = None
    for d, h in rows:
        if (
            prev_date is not None
            and prev_high is not None
            and h is not None
            and _is_consecutive(prev_date, d)
        ):
            out.append((d, h, abs(h - prev_high)))
        prev_date = d
        prev_high = h
    return out


def _is_consecutive(a: str, b: str) -> bool:
    """Check that b is the calendar day immediately after a. Avoids
    treating a multi-day gap as a swing (which would be meaningless
    for forecasting difficulty)."""
    from datetime import date as _date, timedelta
    try:
        return _date.fromisoformat(b) - _date.fromisoformat(a) == timedelta(days=1)
    except ValueError:
        return False


def select_r1_swings(
    conn: sqlite3.Connection, *, target: int, log: logging.Logger,
) -> list[Pick]:
    rows = conn.execute(
        "SELECT date, observed_high_f FROM observations "
        "WHERE date BETWEEN ? AND ? "
        "  AND observed_high_f IS NOT NULL "
        "ORDER BY date ASC",
        (_R1_START, _R1_END),
    ).fetchall()
    swings = _build_swing_index([(d, h) for d, h in rows])
    # Sort by swing magnitude descending; tie-break by date descending so
    # we prefer the more recent of two equally-large swings.
    swings.sort(key=lambda r: (-r[2], -_date_to_int(r[0])))
    picks: list[Pick] = []
    for d, h, swing in swings:
        if d in _ALREADY_PROBED:
            continue
        if swing < _R1_MIN_SWING_F:
            continue
        # Look up prior-day high for the rationale string
        prior = conn.execute(
            "SELECT observed_high_f FROM observations WHERE date = ?",
            (_iso_minus_one(d),),
        ).fetchone()
        prior_h = prior[0] if prior else None
        rationale = (
            f"day-over-day swing {swing}°F "
            f"(prev_day={prior_h}°F→{h}°F)"
        )
        picks.append(Pick(date=d, rule="R1_swing", rationale=rationale))
        log.info(
            "select_r1: date=%s swing=%d°F (%s°F→%d°F)",
            d, swing, prior_h, h,
        )
        if len(picks) >= target:
            break
    return picks


def select_r2_keywords(
    conn: sqlite3.Connection,
    *,
    target: int,
    exclude_dates: Iterable[str],
    log: logging.Logger,
) -> list[Pick]:
    excluded = set(exclude_dates) | _ALREADY_PROBED
    # We do the keyword search in Python rather than SQL because we
    # want case-insensitive substring matching on multiple terms with
    # logging of which keyword fired. Performance is not a concern at
    # ~200 rows.
    rows = conn.execute(
        "SELECT date, raw_cli_text FROM observations "
        "WHERE raw_cli_text IS NOT NULL "
        "ORDER BY date ASC",
    ).fetchall()
    picks: list[Pick] = []
    for d, raw in rows:
        if d in excluded:
            continue
        matched = _match_keyword(raw)
        if not matched:
            continue
        rationale = f"CLINYC text mentions: {matched}"
        picks.append(Pick(date=d, rule="R2_text", rationale=rationale))
        log.info("select_r2: date=%s keyword=%s", d, matched)
        if len(picks) >= target:
            break
    return picks


def _match_keyword(raw: str) -> str | None:
    if not raw:
        return None
    lower = raw.lower()
    for kw in _R2_KEYWORDS:
        # Word-boundary-ish: require non-alphanumeric on either side
        # (or string boundary) so 'snow' doesn't match 'snowfall' false
        # positives in CLINYC's verbose climate-summary tables.
        pattern = r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])"
        if re.search(pattern, lower):
            return kw
    return None


def select_r3_summer(
    conn: sqlite3.Connection,
    *,
    target: int,
    exclude_dates: Iterable[str],
    log: logging.Logger,
) -> list[Pick]:
    excluded = set(exclude_dates) | _ALREADY_PROBED
    rows = conn.execute(
        "SELECT date, observed_high_f, raw_cli_text FROM observations "
        "WHERE date BETWEEN ? AND ? "
        "  AND observed_high_f IS NOT NULL "
        "ORDER BY date ASC",
        (_R3_START, _R3_END),
    ).fetchall()
    if not rows:
        log.warning("select_r3: no summer-2025 observations available")
        return []
    by_date = {d: (h, raw) for d, h, raw in rows}
    candidates: dict[str, str] = {}  # date → rationale
    # Hottest day
    hottest = max(rows, key=lambda r: (r[1], r[0]))
    if hottest[0] not in excluded:
        candidates[hottest[0]] = (
            f"hottest summer-2025 day in observations corpus "
            f"({hottest[1]}°F)"
        )
    # Coolest day
    coolest = min(rows, key=lambda r: (r[1], r[0]))
    if coolest[0] not in excluded and coolest[0] not in candidates:
        candidates[coolest[0]] = (
            f"coolest summer-2025 day in observations corpus "
            f"({coolest[1]}°F)"
        )
    # First storm-keyword day
    for d, h, raw in rows:
        if d in excluded or d in candidates:
            continue
        matched = _match_keyword(raw)
        if matched:
            candidates[d] = (
                f"first summer-2025 day with CLINYC mention of "
                f"{matched} (high={h}°F)"
            )
            break
    picks = [
        Pick(date=d, rule="R3_summer", rationale=r)
        for d, r in sorted(candidates.items())
    ][:target]
    for p in picks:
        log.info("select_r3: date=%s rule=%s", p.date, p.rationale)
    return picks


def _iso_minus_one(iso: str) -> str:
    from datetime import date as _date, timedelta
    return (_date.fromisoformat(iso) - timedelta(days=1)).isoformat()


def _date_to_int(iso: str) -> int:
    return int(iso.replace("-", ""))


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    log = logging.getLogger("select_extended_probe_dates")

    try:
        cfg = load_config()
    except ConfigError as exc:
        log.error("config error: %s", exc)
        return 2
    obs_db = observations_db_path(data_dir=_DATA_DIR, env=cfg.env)
    if not obs_db.exists():
        log.error("observations DB not found: %s", obs_db)
        return 2

    out_dir = (
        _DATA_DIR / "validation" / "forecast_validation_3c-iii_extended"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "selection.csv"

    with sqlite3.connect(f"file:{obs_db}?mode=ro", uri=True) as conn:
        r1 = select_r1_swings(
            conn, target=_R1_TARGET, log=log,
        )
        r2 = select_r2_keywords(
            conn, target=_R2_TARGET,
            exclude_dates={p.date for p in r1}, log=log,
        )
        r3 = select_r3_summer(
            conn, target=_R3_TARGET,
            exclude_dates={p.date for p in r1 + r2}, log=log,
        )

    picks = list(r1) + list(r2) + list(r3)
    # Trim or pad to target
    if len(picks) > _TOTAL_TARGET:
        picks = picks[:_TOTAL_TARGET]
    elif len(picks) < _TOTAL_TARGET:
        log.warning(
            "select: only %d picks against target %d; consider "
            "broadening the observation backfill",
            len(picks), _TOTAL_TARGET,
        )

    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "rule", "rationale"])
        for p in picks:
            w.writerow([p.date, p.rule, p.rationale])

    log.info("select: wrote %d picks to %s", len(picks), out_csv)

    print()
    print("=" * 64)
    print(f"  Extended-probe date selection ({len(picks)} dates)")
    print("=" * 64)
    for p in picks:
        print(f"  {p.date}  {p.rule:<10}  {p.rationale}")
    print()
    print(f"  CSV: {out_csv}")
    print(
        "  Validator command:\n    python "
        "scripts/validate_historical_forecast.py --probe-dates "
        + ",".join(p.date for p in picks)
    )
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
