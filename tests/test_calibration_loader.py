"""Tests for kalshi_bot.calibration.loader.

These tests build temporary SQLite databases that mirror the real
``forecasts_prod.db`` and ``observations_prod.db`` schemas, then exercise
the loader's pairing, canonicalisation, date-window split, and
exclusion-tracking behaviour. They never touch the real production
databases.
"""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import pytest

from kalshi_bot.calibration.loader import (
    CalibrationDataset,
    DayData,
    ExclusionRecord,
    load_calibration_dataset,
)


# ===== schema fixtures =====


_FORECAST_SCHEMA = """
CREATE TABLE forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fetched_at INTEGER NOT NULL,
    model TEXT NOT NULL,
    target_date TEXT NOT NULL,
    target_hour INTEGER,
    variable TEXT NOT NULL,
    value REAL NOT NULL,
    forecast_horizon_hours INTEGER NOT NULL,
    source TEXT NOT NULL DEFAULT 'live',
    effective_lead_time_hours INTEGER
);
"""

_OBSERVATION_SCHEMA = """
CREATE TABLE observations (
    date TEXT PRIMARY KEY,
    station_id TEXT NOT NULL,
    observed_high_f INTEGER,
    observed_low_f INTEGER,
    time_of_high TEXT,
    time_of_low TEXT,
    fetched_at_ms INTEGER NOT NULL,
    source TEXT NOT NULL,
    raw_cli_text TEXT NOT NULL
);
"""


def _make_forecast_db(path: Path, rows: list[tuple]) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(_FORECAST_SCHEMA)
        conn.executemany(
            "INSERT INTO forecasts "
            "(fetched_at, model, target_date, target_hour, variable, "
            "value, forecast_horizon_hours, source, "
            "effective_lead_time_hours) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()


def _make_observation_db(path: Path, rows: list[tuple]) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(_OBSERVATION_SCHEMA)
        conn.executemany(
            "INSERT INTO observations "
            "(date, station_id, observed_high_f, observed_low_f, "
            "time_of_high, time_of_low, fetched_at_ms, source, "
            "raw_cli_text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()


def _all_members_row(*, target_date: str, base_value: float) -> list[tuple]:
    """Return one row per raw model (5 rows) for one target_date.

    Used to build a fixture day where all four canonical members are
    available. ``best_match`` and ``gfs_seamless`` get the same value
    (matching the byte-equivalence we verified empirically).
    """
    return [
        (1_000_000, "best_match", target_date, None,
         "temperature_2m_max", base_value, 18, "backfill", 18),
        (1_000_000, "gfs_seamless", target_date, None,
         "temperature_2m_max", base_value, 18, "backfill", 18),
        (1_000_000, "ecmwf_ifs025", target_date, None,
         "temperature_2m_max", base_value - 1.0, 18, "backfill", 18),
        (1_000_000, "icon_seamless", target_date, None,
         "temperature_2m_max", base_value + 0.5, 18, "backfill", 18),
        (1_000_000, "gem_seamless", target_date, None,
         "temperature_2m_max", base_value + 1.5, 18, "backfill", 18),
    ]


def _obs_row(*, target_date: str, observed_high_f: int | None) -> tuple:
    return (
        target_date, "KNYC", observed_high_f, observed_high_f - 10
        if observed_high_f is not None else None,
        "300 PM", "600 AM", 1_000_000, "test", "stub",
    )


# ===== loader tests =====


class TestLoaderHappyPath:
    def test_pairs_forecasts_with_observations_for_simple_two_day_set(
        self, tmp_path: Path,
    ) -> None:
        f_path = tmp_path / "forecasts.db"
        o_path = tmp_path / "observations.db"
        forecasts: list[tuple] = []
        forecasts.extend(
            _all_members_row(target_date="2026-01-28", base_value=50.0)
        )
        forecasts.extend(
            _all_members_row(target_date="2026-04-26", base_value=70.0)
        )
        _make_forecast_db(f_path, forecasts)
        _make_observation_db(
            o_path,
            [
                _obs_row(target_date="2026-01-28", observed_high_f=51),
                _obs_row(target_date="2026-04-26", observed_high_f=72),
            ],
        )

        dataset = load_calibration_dataset(
            forecasts_db_path=f_path,
            observations_db_path=o_path,
            train_start=date(2026, 1, 28),
            train_end=date(2026, 1, 28),
            test_start=date(2026, 4, 26),
            test_end=date(2026, 4, 26),
        )

        assert isinstance(dataset, CalibrationDataset)
        assert len(dataset.training) == 1
        assert len(dataset.test) == 1
        train_day = dataset.training[0]
        assert isinstance(train_day, DayData)
        assert train_day.target_date == date(2026, 1, 28)
        assert train_day.observed_high_f == 51
        # canonical members: GFS (collapsed) + 3 independent
        assert set(train_day.members.keys()) == {
            "best_match_gfs", "ecmwf_ifs025", "icon_seamless",
            "gem_seamless",
        }
        # best_match wins the GFS collapse
        assert train_day.members["best_match_gfs"] == pytest.approx(50.0)

    def test_canonicalisation_falls_back_to_gfs_seamless_when_best_match_missing(
        self, tmp_path: Path,
    ) -> None:
        f_path = tmp_path / "forecasts.db"
        o_path = tmp_path / "observations.db"
        forecasts = _all_members_row(
            target_date="2026-01-28", base_value=50.0,
        )
        # Drop best_match — keep only gfs_seamless from the GFS pair.
        forecasts = [r for r in forecasts if r[1] != "best_match"]
        _make_forecast_db(f_path, forecasts)
        _make_observation_db(
            o_path,
            [_obs_row(target_date="2026-01-28", observed_high_f=51)],
        )

        dataset = load_calibration_dataset(
            forecasts_db_path=f_path,
            observations_db_path=o_path,
            train_start=date(2026, 1, 28),
            train_end=date(2026, 1, 28),
            test_start=date(2026, 1, 29),
            test_end=date(2026, 1, 29),
        )
        train_day = dataset.training[0]
        assert train_day.members["best_match_gfs"] == pytest.approx(50.0)


class TestLoaderSplitWindow:
    def test_70_19_split_is_date_bounded(self, tmp_path: Path) -> None:
        f_path = tmp_path / "forecasts.db"
        o_path = tmp_path / "observations.db"
        rows: list[tuple] = []
        obs: list[tuple] = []
        # Three days: training boundary, test boundary, in between.
        for d_str, base in [
            ("2026-04-07", 60.0),  # last training day
            ("2026-04-08", 61.0),  # first test day
            ("2026-04-26", 75.0),  # last test day
        ]:
            rows.extend(_all_members_row(target_date=d_str, base_value=base))
            obs.append(_obs_row(target_date=d_str, observed_high_f=int(base)))
        _make_forecast_db(f_path, rows)
        _make_observation_db(o_path, obs)

        dataset = load_calibration_dataset(
            forecasts_db_path=f_path,
            observations_db_path=o_path,
            train_start=date(2026, 1, 28),
            train_end=date(2026, 4, 7),
            test_start=date(2026, 4, 8),
            test_end=date(2026, 4, 26),
        )

        train_dates = [d.target_date for d in dataset.training]
        test_dates = [d.target_date for d in dataset.test]
        assert train_dates == [date(2026, 4, 7)]
        assert test_dates == [date(2026, 4, 8), date(2026, 4, 26)]

    def test_split_overlap_is_rejected(self, tmp_path: Path) -> None:
        f_path = tmp_path / "forecasts.db"
        o_path = tmp_path / "observations.db"
        _make_forecast_db(f_path, [])
        _make_observation_db(o_path, [])

        with pytest.raises(ValueError, match="overlap"):
            load_calibration_dataset(
                forecasts_db_path=f_path,
                observations_db_path=o_path,
                train_start=date(2026, 1, 28),
                train_end=date(2026, 4, 8),
                test_start=date(2026, 4, 8),
                test_end=date(2026, 4, 26),
            )


class TestLoaderExclusions:
    def test_day_with_null_observed_high_is_excluded_with_recorded_reason(
        self, tmp_path: Path,
    ) -> None:
        f_path = tmp_path / "forecasts.db"
        o_path = tmp_path / "observations.db"
        rows: list[tuple] = []
        rows.extend(_all_members_row(target_date="2026-01-28", base_value=50.0))
        rows.extend(_all_members_row(target_date="2026-01-29", base_value=51.0))
        _make_forecast_db(f_path, rows)
        _make_observation_db(
            o_path,
            [
                _obs_row(target_date="2026-01-28", observed_high_f=51),
                _obs_row(target_date="2026-01-29", observed_high_f=None),
            ],
        )

        dataset = load_calibration_dataset(
            forecasts_db_path=f_path,
            observations_db_path=o_path,
            train_start=date(2026, 1, 28),
            train_end=date(2026, 1, 29),
            test_start=date(2026, 1, 30),
            test_end=date(2026, 1, 30),
        )
        assert len(dataset.training) == 1
        assert dataset.training[0].target_date == date(2026, 1, 28)
        excluded = [e for e in dataset.excluded_dates if e.split == "training"]
        assert any(
            e.target_date == date(2026, 1, 29) and e.reason == "null_observation"
            for e in excluded
        )

    def test_day_with_no_observation_row_is_excluded(
        self, tmp_path: Path,
    ) -> None:
        f_path = tmp_path / "forecasts.db"
        o_path = tmp_path / "observations.db"
        rows = _all_members_row(target_date="2026-01-28", base_value=50.0)
        _make_forecast_db(f_path, rows)
        _make_observation_db(o_path, [])

        dataset = load_calibration_dataset(
            forecasts_db_path=f_path,
            observations_db_path=o_path,
            train_start=date(2026, 1, 28),
            train_end=date(2026, 1, 28),
            test_start=date(2026, 1, 29),
            test_end=date(2026, 1, 29),
        )
        assert dataset.training == ()
        assert any(
            e.target_date == date(2026, 1, 28)
            and e.reason == "missing_observation"
            for e in dataset.excluded_dates
        )

    def test_day_with_fewer_than_two_canonical_members_is_excluded(
        self, tmp_path: Path,
    ) -> None:
        f_path = tmp_path / "forecasts.db"
        o_path = tmp_path / "observations.db"
        # Only one raw model on this day → only one canonical member.
        rows = [
            (1_000_000, "ecmwf_ifs025", "2026-01-28", None,
             "temperature_2m_max", 50.0, 18, "backfill", 18),
        ]
        _make_forecast_db(f_path, rows)
        _make_observation_db(
            o_path,
            [_obs_row(target_date="2026-01-28", observed_high_f=51)],
        )

        dataset = load_calibration_dataset(
            forecasts_db_path=f_path,
            observations_db_path=o_path,
            train_start=date(2026, 1, 28),
            train_end=date(2026, 1, 28),
            test_start=date(2026, 1, 29),
            test_end=date(2026, 1, 29),
        )
        assert dataset.training == ()
        assert any(
            e.target_date == date(2026, 1, 28)
            and e.reason == "insufficient_members"
            for e in dataset.excluded_dates
        )

    def test_only_temperature_2m_max_rows_are_used(
        self, tmp_path: Path,
    ) -> None:
        # Daily-min rows for the same date should be ignored.
        f_path = tmp_path / "forecasts.db"
        o_path = tmp_path / "observations.db"
        rows = _all_members_row(target_date="2026-01-28", base_value=50.0)
        # Add daily-min noise for the same date with wildly different
        # values to ensure they don't bleed into the canonicalised set.
        rows.append(
            (1_000_000, "best_match", "2026-01-28", None,
             "temperature_2m_min", 999.0, 18, "backfill", 18),
        )
        _make_forecast_db(f_path, rows)
        _make_observation_db(
            o_path,
            [_obs_row(target_date="2026-01-28", observed_high_f=51)],
        )

        dataset = load_calibration_dataset(
            forecasts_db_path=f_path,
            observations_db_path=o_path,
            train_start=date(2026, 1, 28),
            train_end=date(2026, 1, 28),
            test_start=date(2026, 1, 29),
            test_end=date(2026, 1, 29),
        )
        train_day = dataset.training[0]
        assert train_day.members["best_match_gfs"] == pytest.approx(50.0)
        # The daily-min value should NOT have polluted any canonical slot.
        assert all(v < 100 for v in train_day.members.values())


# ===== Stage 1 base_sigma fitting =====


class TestFitBaseSigma:
    def test_base_sigma_is_stdev_of_residuals(self) -> None:
        from kalshi_bot.calibration.fit import fit_base_sigma

        # Three training days with known residuals.
        days = (
            DayData(
                target_date=date(2026, 1, 28),
                members={
                    "best_match_gfs": 50.0, "ecmwf_ifs025": 50.0,
                    "icon_seamless": 50.0, "gem_seamless": 50.0,
                },
                observed_high_f=52,
            ),
            DayData(
                target_date=date(2026, 1, 29),
                members={
                    "best_match_gfs": 60.0, "ecmwf_ifs025": 60.0,
                    "icon_seamless": 60.0, "gem_seamless": 60.0,
                },
                observed_high_f=58,
            ),
            DayData(
                target_date=date(2026, 1, 30),
                members={
                    "best_match_gfs": 70.0, "ecmwf_ifs025": 70.0,
                    "icon_seamless": 70.0, "gem_seamless": 70.0,
                },
                observed_high_f=70,
            ),
        )
        # Residuals: 50-52=-2, 60-58=2, 70-70=0; mean=0; stdev=2 (ddof=1)
        # Wait: stdev with ddof=1 of [-2, 2, 0] = sqrt(((-2)^2 + 2^2 + 0^2)/2) = 2
        result = fit_base_sigma(days)
        assert result == pytest.approx(2.0)

    def test_base_sigma_requires_at_least_two_days(self) -> None:
        from kalshi_bot.calibration.fit import fit_base_sigma

        days = (
            DayData(
                target_date=date(2026, 1, 28),
                members={
                    "best_match_gfs": 50.0, "ecmwf_ifs025": 50.0,
                    "icon_seamless": 50.0, "gem_seamless": 50.0,
                },
                observed_high_f=52,
            ),
        )
        with pytest.raises(ValueError, match=">= 2"):
            fit_base_sigma(days)
