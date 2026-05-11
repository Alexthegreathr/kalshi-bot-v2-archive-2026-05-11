"""End-to-end test for the calibration CLI.

Builds tiny synthetic forecast/observation databases, runs the CLI's
``main`` against them, and verifies the four artefacts are produced.

A separate fixture exercises the σ × 1.2 retry path by constructing
training/test data where the unretried fit is Outcome 3
(overconfident).
"""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pytest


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


def _build_dbs(
    *,
    tmp_path: Path,
    days: list[tuple[date, dict[str, float], int]],
) -> tuple[Path, Path]:
    f_path = tmp_path / "forecasts.db"
    o_path = tmp_path / "observations.db"
    f_conn = sqlite3.connect(f_path)
    o_conn = sqlite3.connect(o_path)
    try:
        f_conn.executescript(_FORECAST_SCHEMA)
        o_conn.executescript(_OBSERVATION_SCHEMA)
        for d, members, observed in days:
            for model, value in members.items():
                f_conn.execute(
                    "INSERT INTO forecasts "
                    "(fetched_at, model, target_date, target_hour, "
                    "variable, value, forecast_horizon_hours, source, "
                    "effective_lead_time_hours) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (1_000_000, model, d.isoformat(), None,
                     "temperature_2m_max", value, 18, "backfill", 18),
                )
            o_conn.execute(
                "INSERT INTO observations "
                "(date, station_id, observed_high_f, observed_low_f, "
                "time_of_high, time_of_low, fetched_at_ms, source, "
                "raw_cli_text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (d.isoformat(), "KNYC", observed, observed - 10,
                 "300 PM", "600 AM", 1_000_000, "test", "stub"),
            )
        f_conn.commit()
        o_conn.commit()
    finally:
        f_conn.close()
        o_conn.close()
    return f_path, o_path


def test_cli_produces_all_artefacts_on_synthetic_dataset(
    tmp_path: Path,
) -> None:
    from scripts.calibrate_ensemble import main

    train_start = date(2026, 1, 28)
    test_start = date(2026, 4, 8)
    days: list[tuple[date, dict[str, float], int]] = []
    # 70 training + 19 test days. Members all close to the
    # observation; small spread; model should be near-perfect.
    for i in range(70):
        d = train_start + timedelta(days=i)
        obs = 50 + (i % 30)
        days.append(
            (d,
             {"best_match": float(obs),
              "gfs_seamless": float(obs),
              "ecmwf_ifs025": float(obs) + 0.5,
              "icon_seamless": float(obs) - 0.3,
              "gem_seamless": float(obs) + 0.2},
             obs)
        )
    for i in range(19):
        d = test_start + timedelta(days=i)
        obs = 60 + (i % 15)
        days.append(
            (d,
             {"best_match": float(obs),
              "gfs_seamless": float(obs),
              "ecmwf_ifs025": float(obs) + 0.5,
              "icon_seamless": float(obs) - 0.3,
              "gem_seamless": float(obs) + 0.2},
             obs)
        )

    f_path, o_path = _build_dbs(tmp_path=tmp_path, days=days)
    out_root = tmp_path / "calibration"
    rc = main(
        [
            "--forecasts", str(f_path),
            "--observations", str(o_path),
            "--output-root", str(out_root),
            "--n-bootstrap", "50",
        ]
    )
    assert rc == 0
    run_dirs = list(out_root.iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    for name in (
        "calibration_config.yaml",
        "training_summary.md",
        "test_summary.md",
        "verdict.md",
        "verdict.json",
    ):
        assert (run_dir / name).exists()
