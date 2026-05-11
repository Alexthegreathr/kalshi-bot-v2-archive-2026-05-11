"""Calibration dataset loader: forecasts + observations → 70/19 split.

Reads two SQLite databases produced by Phase 3c (forecasts) and the
observations backfill, joins by ``target_date``, applies
``canonicalize_members`` to collapse the GFS equivalence class, and
returns a frozen ``CalibrationDataset`` partitioned by the date-bound
70/19 split documented in the Phase 3d brief.

Days that fall outside both windows are silently dropped — they are
neither training nor test data. Days inside a window but missing data
(no observation row, null observed_high, or fewer than 2 canonical
ensemble members) are excluded from the usable lists and recorded in
``excluded_dates`` so reports can surface "we trained on N usable days
out of K calendar days" without losing why specific days were dropped.

The lead-time discipline that ``EnsembleStrategy`` enforces at runtime
(6–24 h) does NOT apply here: the backfill data set is already pinned
at ``effective_lead_time_hours = 18`` (verified in Phase 3c-iii). The
calibration tool reads every backfill row at face value; if a future
backfill produces rows outside the [6, 24] window, the loader will
still ingest them, but the resulting dataset would not be a valid
calibration baseline for the 18 h-lead production strategy. We accept
this brittleness because the alternative (re-checking lead times here)
duplicates discipline that already lives in ``ensemble.py`` and would
diverge if the strategy's lead-time policy changes.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final, Literal, Mapping

from kalshi_bot.ensemble import canonicalize_members


_DAILY_HIGH_VARIABLE: Final[str] = "temperature_2m_max"

_MIN_CANONICAL_MEMBERS: Final[int] = 2
"""Threshold below which the day is unusable. With <2 members the
sample stdev for the ensemble spread is undefined."""


SplitName = Literal["training", "test"]
ExclusionReason = Literal[
    "missing_observation",
    "null_observation",
    "insufficient_members",
]


@dataclass(frozen=True)
class DayData:
    """One usable training/test day after pairing and canonicalisation.

    ``members`` keys are canonical names (``best_match_gfs`` and the
    three independent members), values are forecast highs in °F. The
    GFS equivalence class is already collapsed.
    """

    target_date: date
    members: Mapping[str, float]
    observed_high_f: int


@dataclass(frozen=True)
class ExclusionRecord:
    """One calendar day that fell inside a window but couldn't be used.

    Reports surface these so the verdict is interpretable: "we trained
    on 68 of 70 calendar days; the 2 missing days were excluded for
    null observations" is a meaningful annotation, "trained on 68
    days" alone is not.
    """

    target_date: date
    split: SplitName
    reason: ExclusionReason


@dataclass(frozen=True)
class CalibrationDataset:
    training: tuple[DayData, ...]
    test: tuple[DayData, ...]
    excluded_dates: tuple[ExclusionRecord, ...]


def load_calibration_dataset(
    *,
    forecasts_db_path: Path,
    observations_db_path: Path,
    train_start: date,
    train_end: date,
    test_start: date,
    test_end: date,
) -> CalibrationDataset:
    """Load and pair forecasts + observations, returning a split dataset.

    Both windows are inclusive on both ends. The training window must
    end strictly before the test window starts; an overlap is a brief-
    level error (the held-out test set has no meaning if it leaks
    into training).

    Forecasts are read from the ``forecasts`` table where ``target_hour
    IS NULL`` and ``variable = 'temperature_2m_max'`` — this is the
    daily-max bucket the strategy uses. We do not filter by ``source``;
    a calibration run on partly-live, partly-backfill data is
    legitimate, and the schema's enforced constraints (one row per
    fetch) keep things consistent.
    """
    if train_end >= test_start:
        raise ValueError(
            f"training window must end before test window starts: "
            f"train_end={train_end.isoformat()}, "
            f"test_start={test_start.isoformat()} (overlap or adjacency)"
        )

    forecast_rows = _read_forecasts(
        path=forecasts_db_path,
        date_lo=train_start,
        date_hi=test_end,
    )
    obs_rows = _read_observations(
        path=observations_db_path,
        date_lo=train_start,
        date_hi=test_end,
    )

    training: list[DayData] = []
    test: list[DayData] = []
    excluded: list[ExclusionRecord] = []

    # Calendar-day iteration so missing-row exclusions are surfaced.
    cur = train_start
    while cur <= test_end:
        split: SplitName | None
        if train_start <= cur <= train_end:
            split = "training"
        elif test_start <= cur <= test_end:
            split = "test"
        else:
            split = None
        if split is None:
            cur = _add_day(cur)
            continue

        raw_members = forecast_rows.get(cur, {})
        canonical = canonicalize_members(raw_members)
        if len(canonical) < _MIN_CANONICAL_MEMBERS:
            excluded.append(
                ExclusionRecord(
                    target_date=cur,
                    split=split,
                    reason="insufficient_members",
                )
            )
            cur = _add_day(cur)
            continue

        if cur not in obs_rows:
            excluded.append(
                ExclusionRecord(
                    target_date=cur,
                    split=split,
                    reason="missing_observation",
                )
            )
            cur = _add_day(cur)
            continue

        observed_high = obs_rows[cur]
        if observed_high is None:
            excluded.append(
                ExclusionRecord(
                    target_date=cur,
                    split=split,
                    reason="null_observation",
                )
            )
            cur = _add_day(cur)
            continue

        day = DayData(
            target_date=cur,
            members=canonical,
            observed_high_f=int(observed_high),
        )
        if split == "training":
            training.append(day)
        else:
            test.append(day)
        cur = _add_day(cur)

    return CalibrationDataset(
        training=tuple(training),
        test=tuple(test),
        excluded_dates=tuple(excluded),
    )


# ===== private helpers =====


def _add_day(d: date) -> date:
    from datetime import timedelta
    return d + timedelta(days=1)


def _read_forecasts(
    *, path: Path, date_lo: date, date_hi: date,
) -> dict[date, dict[str, float]]:
    """Return ``{target_date: {raw_model: value}}`` for daily-max rows.

    If a (model, target_date) appears more than once (e.g. multiple
    backfill attempts produced rows), the most recent fetch wins —
    matching what ``EnsembleStrategy`` does at runtime via the
    replay-layer "most recent fetch per key" rule. We use ``ORDER BY
    fetched_at`` so the dict-overwrite assignment ends with the last
    row for that (model, target_date).
    """
    out: dict[date, dict[str, float]] = {}
    with closing(sqlite3.connect(path)) as conn:
        rows = conn.execute(
            """
            SELECT target_date, model, value, fetched_at
            FROM forecasts
            WHERE target_hour IS NULL
              AND variable = ?
              AND target_date BETWEEN ? AND ?
            ORDER BY fetched_at ASC
            """,
            (
                _DAILY_HIGH_VARIABLE,
                date_lo.isoformat(),
                date_hi.isoformat(),
            ),
        ).fetchall()
    for target_date_iso, model, value, _fetched_at in rows:
        d = date.fromisoformat(target_date_iso)
        out.setdefault(d, {})[model] = float(value)
    return out


def _read_observations(
    *, path: Path, date_lo: date, date_hi: date,
) -> dict[date, int | None]:
    """Return ``{target_date: observed_high_f}`` for dates in the window.

    Days with no row are absent from the returned dict — the loader
    treats "no row" and "null value" as distinct exclusion reasons.
    Null ``observed_high_f`` is preserved as ``None`` rather than
    coerced.
    """
    out: dict[date, int | None] = {}
    with closing(sqlite3.connect(path)) as conn:
        rows = conn.execute(
            """
            SELECT date, observed_high_f
            FROM observations
            WHERE date BETWEEN ? AND ?
            """,
            (date_lo.isoformat(), date_hi.isoformat()),
        ).fetchall()
    for date_iso, observed in rows:
        d = date.fromisoformat(date_iso)
        out[d] = None if observed is None else int(observed)
    return out


__all__ = [
    "CalibrationDataset",
    "DayData",
    "ExclusionRecord",
    "load_calibration_dataset",
]
