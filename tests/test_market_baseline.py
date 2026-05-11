"""Tests for kalshi_bot.calibration.market_baseline.

Builds tiny synthetic forecast / events / settlements databases, then
exercises the per-row pipeline end-to-end with hand-computed
expected values. The tests pin down:

  - Computation of ``model_p`` from the canonical ensemble at the
    13:00 ET evaluation moment.
  - Reconstruction of the order book at 13:00 ET to derive
    ``market_mid``.
  - Brier components for both model and market against the
    settlement outcome.
  - Edge cases the brief calls out:
      * Ticker with no market activity at 13:00 ET → excluded with
        an explicit ``ExcludedRow`` note.
      * Ticker in scope but settlement missing → ``ValueError``
        rather than silent exclusion.
"""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from kalshi_bot.calibration.market_baseline import (
    ExcludedRow,
    MarketBaselineResult,
    PerRowResult,
    analyze_settled_ticker,
    compute_market_baseline,
    ny_eval_moment_ms,
)


_NY_TZ = ZoneInfo("America/New_York")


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

_EVENTS_SCHEMA = """
CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    channel TEXT NOT NULL,
    ticker TEXT,
    payload_json TEXT NOT NULL,
    received_at INTEGER NOT NULL
);
"""

_SETTLEMENTS_SCHEMA = """
CREATE TABLE settlements (
    ticker TEXT PRIMARY KEY,
    series TEXT NOT NULL,
    settled_at_ms INTEGER NOT NULL,
    result TEXT NOT NULL,
    fetched_at_ms INTEGER NOT NULL,
    source TEXT NOT NULL
);
"""


def _ny_ms(*, year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    dt = datetime(year, month, day, hour, minute, tzinfo=_NY_TZ)
    return int(dt.timestamp() * 1000)


def _build_forecast_db(
    *, path: Path, target_date: str, fetched_at_ms: int,
    members: dict[str, float],
) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(_FORECAST_SCHEMA)
        for model, value in members.items():
            conn.execute(
                "INSERT INTO forecasts "
                "(fetched_at, model, target_date, target_hour, variable, "
                "value, forecast_horizon_hours, source, "
                "effective_lead_time_hours) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (fetched_at_ms, model, target_date, None,
                 "temperature_2m_max", value, 18, "live", 18),
            )
        conn.commit()
    finally:
        conn.close()


def _build_events_db(
    *, path: Path, ticker_updates: list[tuple[str, int, int | None, int | None]],
) -> None:
    """``ticker_updates`` is a list of ``(ticker, received_at_ms, bid_cents,
    ask_cents)``. ``None`` cents render as missing in the payload."""
    conn = sqlite3.connect(path)
    try:
        conn.executescript(_EVENTS_SCHEMA)
        for ticker, ts, bid, ask in ticker_updates:
            payload = {
                "msg": {
                    "yes_bid_dollars": (
                        f"{bid/100:.4f}" if bid is not None else None
                    ),
                    "yes_ask_dollars": (
                        f"{ask/100:.4f}" if ask is not None else None
                    ),
                }
            }
            conn.execute(
                "INSERT INTO events (channel, ticker, payload_json, received_at) "
                "VALUES (?, ?, ?, ?)",
                ("ticker", ticker, json.dumps(payload), ts),
            )
        conn.commit()
    finally:
        conn.close()


def _build_settlements_db(
    *, path: Path, settlements: list[tuple[str, int, str]],
) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(_SETTLEMENTS_SCHEMA)
        for ticker, settled_ms, result in settlements:
            conn.execute(
                "INSERT INTO settlements "
                "(ticker, series, settled_at_ms, result, fetched_at_ms, source) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (ticker, "KXHIGHNY", settled_ms, result, settled_ms, "test"),
            )
        conn.commit()
    finally:
        conn.close()


# ===== single-day hand-computed expectations =====


class TestSingleDayHandComputed:
    """Pin the model_p, market_mid, and Brier math against numbers
    computed by hand from the same inputs the pipeline sees.

    Setup:
      - target_date = 2026-04-26
      - 13:00 ET on that day = ``_ny_ms(2026, 4, 26, 13)``
      - canonical members: best_match_gfs=53.5, gem_seamless=57.6,
        icon_seamless=57.4. (ecmwf intentionally absent — matches
        the live data.)
      - ensemble_mean = (53.5 + 57.6 + 57.4) / 3 = 56.166...
      - σ = base_sigma_f (k=0)
    """

    def test_threshold_T58_model_p_matches_hand_computation(
        self, tmp_path: Path,
    ) -> None:
        target_iso = "2026-04-26"
        eval_ms = _ny_ms(year=2026, month=4, day=26, hour=13)
        # Forecast fetched 2 hours before the eval moment.
        f_path = tmp_path / "forecasts.db"
        _build_forecast_db(
            path=f_path,
            target_date=target_iso,
            fetched_at_ms=eval_ms - 2 * 3600 * 1000,
            members={
                "best_match": 53.5,
                "gfs_seamless": 53.5,
                "gem_seamless": 57.6,
                "icon_seamless": 57.4,
            },
        )
        # Single ticker update before eval moment with bid=18, ask=22.
        e_path = tmp_path / "events.db"
        _build_events_db(
            path=e_path,
            ticker_updates=[
                ("KXHIGHNY-26APR26-T58", eval_ms - 60_000, 18, 22),
            ],
        )
        s_path = tmp_path / "settlements.db"
        _build_settlements_db(
            path=s_path,
            settlements=[(
                "KXHIGHNY-26APR26-T58",
                _ny_ms(year=2026, month=4, day=27, hour=2),
                "no",
            )],
        )

        result = analyze_settled_ticker(
            ticker="KXHIGHNY-26APR26-T58",
            target_date=date(2026, 4, 26),
            base_sigma_f=1.8242,
            k=0.0,
            forecasts_db=f_path,
            events_db=e_path,
            settlements_db=s_path,
        )
        assert isinstance(result, PerRowResult)
        # μ = (53.5 + 57.6 + 57.4) / 3 = 56.16667 (best_match collapses with gfs)
        # σ = 1.8242 (k=0)
        # T58 = "≥ 59" per parser convention; threshold_f=59
        # P = 1 - Φ((59 - 0.5 - 56.16667) / 1.8242) = 1 - Φ(2.33333/1.8242)
        #   = 1 - Φ(1.27909)
        from kalshi_bot.ensemble import normal_cdf
        expected_p = 1.0 - normal_cdf((58.5 - 56.166666666666664) / 1.8242)
        assert result.model_p == pytest.approx(expected_p, abs=1e-9)
        # bid=18, ask=22 → mid_cents=20 → market_mid=0.20
        assert result.market_mid == pytest.approx(0.20)
        # settlement = NO → 0
        assert result.settlement == 0
        # model_brier = (model_p - 0)^2
        assert result.model_brier == pytest.approx(expected_p ** 2, abs=1e-9)
        # market_brier = (0.20 - 0)^2 = 0.04
        assert result.market_brier == pytest.approx(0.04)

    def test_range_B57_5_model_p_and_yes_settlement(
        self, tmp_path: Path,
    ) -> None:
        target_iso = "2026-04-26"
        eval_ms = _ny_ms(year=2026, month=4, day=26, hour=13)
        f_path = tmp_path / "forecasts.db"
        _build_forecast_db(
            path=f_path, target_date=target_iso,
            fetched_at_ms=eval_ms - 2 * 3600 * 1000,
            members={
                "best_match": 53.5, "gfs_seamless": 53.5,
                "gem_seamless": 57.6, "icon_seamless": 57.4,
            },
        )
        e_path = tmp_path / "events.db"
        _build_events_db(
            path=e_path,
            ticker_updates=[
                ("KXHIGHNY-26APR26-B57.5", eval_ms - 60_000, 30, 35),
            ],
        )
        s_path = tmp_path / "settlements.db"
        _build_settlements_db(
            path=s_path,
            settlements=[(
                "KXHIGHNY-26APR26-B57.5",
                _ny_ms(year=2026, month=4, day=27, hour=2),
                "yes",
            )],
        )

        result = analyze_settled_ticker(
            ticker="KXHIGHNY-26APR26-B57.5",
            target_date=date(2026, 4, 26),
            base_sigma_f=1.8242,
            k=0.0,
            forecasts_db=f_path,
            events_db=e_path,
            settlements_db=s_path,
        )
        assert isinstance(result, PerRowResult)
        from kalshi_bot.ensemble import normal_cdf
        mu = (53.5 + 57.6 + 57.4) / 3
        sigma = 1.8242
        # B57.5 = [57, 58]
        # P = Φ((58.5 - μ)/σ) - Φ((56.5 - μ)/σ)
        expected_p = (
            normal_cdf((58.5 - mu) / sigma)
            - normal_cdf((56.5 - mu) / sigma)
        )
        assert result.model_p == pytest.approx(expected_p, abs=1e-9)
        # mid = (30 + 35) // 2 = 32 cents → 0.32
        assert result.market_mid == pytest.approx(0.32)
        assert result.settlement == 1
        assert result.model_brier == pytest.approx((expected_p - 1) ** 2, abs=1e-9)
        assert result.market_brier == pytest.approx((0.32 - 1) ** 2)


# ===== edge cases =====


class TestEdgeCases:
    def test_missing_market_activity_yields_excluded_row(
        self, tmp_path: Path,
    ) -> None:
        target_iso = "2026-04-26"
        eval_ms = _ny_ms(year=2026, month=4, day=26, hour=13)
        f_path = tmp_path / "forecasts.db"
        _build_forecast_db(
            path=f_path, target_date=target_iso,
            fetched_at_ms=eval_ms - 3600_000,
            members={
                "best_match": 50.0, "gfs_seamless": 50.0,
                "gem_seamless": 51.0, "icon_seamless": 51.5,
            },
        )
        # Events DB has events but the ticker has no bid/ask before
        # the eval moment.
        e_path = tmp_path / "events.db"
        _build_events_db(
            path=e_path,
            ticker_updates=[
                ("KXHIGHNY-26APR26-T58", eval_ms + 60_000, 18, 22),
                # ↑ AFTER eval moment, should not count
            ],
        )
        s_path = tmp_path / "settlements.db"
        _build_settlements_db(
            path=s_path,
            settlements=[(
                "KXHIGHNY-26APR26-T58",
                _ny_ms(year=2026, month=4, day=27, hour=2),
                "no",
            )],
        )

        result = analyze_settled_ticker(
            ticker="KXHIGHNY-26APR26-T58",
            target_date=date(2026, 4, 26),
            base_sigma_f=1.8242, k=0.0,
            forecasts_db=f_path,
            events_db=e_path,
            settlements_db=s_path,
        )
        assert isinstance(result, ExcludedRow)
        assert result.reason in ("no_bid_at_eval", "no_ask_at_eval", "no_book_at_eval")

    def test_one_sided_book_yields_excluded_row(
        self, tmp_path: Path,
    ) -> None:
        target_iso = "2026-04-26"
        eval_ms = _ny_ms(year=2026, month=4, day=26, hour=13)
        f_path = tmp_path / "forecasts.db"
        _build_forecast_db(
            path=f_path, target_date=target_iso,
            fetched_at_ms=eval_ms - 3600_000,
            members={
                "best_match": 50.0, "gfs_seamless": 50.0,
                "gem_seamless": 51.0, "icon_seamless": 51.5,
            },
        )
        e_path = tmp_path / "events.db"
        # bid only — no ask in book.
        _build_events_db(
            path=e_path,
            ticker_updates=[
                ("KXHIGHNY-26APR26-T58", eval_ms - 60_000, 18, None),
            ],
        )
        s_path = tmp_path / "settlements.db"
        _build_settlements_db(
            path=s_path,
            settlements=[(
                "KXHIGHNY-26APR26-T58",
                _ny_ms(year=2026, month=4, day=27, hour=2),
                "no",
            )],
        )

        result = analyze_settled_ticker(
            ticker="KXHIGHNY-26APR26-T58",
            target_date=date(2026, 4, 26),
            base_sigma_f=1.8242, k=0.0,
            forecasts_db=f_path,
            events_db=e_path,
            settlements_db=s_path,
        )
        assert isinstance(result, ExcludedRow)

    def test_missing_settlement_raises_value_error(
        self, tmp_path: Path,
    ) -> None:
        target_iso = "2026-04-26"
        eval_ms = _ny_ms(year=2026, month=4, day=26, hour=13)
        f_path = tmp_path / "forecasts.db"
        _build_forecast_db(
            path=f_path, target_date=target_iso,
            fetched_at_ms=eval_ms - 3600_000,
            members={
                "best_match": 50.0, "gfs_seamless": 50.0,
                "gem_seamless": 51.0, "icon_seamless": 51.5,
            },
        )
        e_path = tmp_path / "events.db"
        _build_events_db(
            path=e_path,
            ticker_updates=[
                ("KXHIGHNY-26APR26-T58", eval_ms - 60_000, 18, 22),
            ],
        )
        s_path = tmp_path / "settlements.db"
        _build_settlements_db(path=s_path, settlements=[])  # empty

        with pytest.raises(ValueError, match="settlement"):
            analyze_settled_ticker(
                ticker="KXHIGHNY-26APR26-T58",
                target_date=date(2026, 4, 26),
                base_sigma_f=1.8242, k=0.0,
                forecasts_db=f_path,
                events_db=e_path,
                settlements_db=s_path,
            )

    def test_insufficient_canonical_members_yields_excluded_row(
        self, tmp_path: Path,
    ) -> None:
        target_iso = "2026-04-26"
        eval_ms = _ny_ms(year=2026, month=4, day=26, hour=13)
        f_path = tmp_path / "forecasts.db"
        # Only one canonical member.
        _build_forecast_db(
            path=f_path, target_date=target_iso,
            fetched_at_ms=eval_ms - 3600_000,
            members={"icon_seamless": 51.5},
        )
        e_path = tmp_path / "events.db"
        _build_events_db(
            path=e_path,
            ticker_updates=[
                ("KXHIGHNY-26APR26-T58", eval_ms - 60_000, 18, 22),
            ],
        )
        s_path = tmp_path / "settlements.db"
        _build_settlements_db(
            path=s_path,
            settlements=[(
                "KXHIGHNY-26APR26-T58",
                _ny_ms(year=2026, month=4, day=27, hour=2),
                "no",
            )],
        )

        result = analyze_settled_ticker(
            ticker="KXHIGHNY-26APR26-T58",
            target_date=date(2026, 4, 26),
            base_sigma_f=1.8242, k=0.0,
            forecasts_db=f_path,
            events_db=e_path,
            settlements_db=s_path,
        )
        assert isinstance(result, ExcludedRow)
        assert "members" in result.reason


# ===== aggregate pipeline =====


class TestComputeMarketBaseline:
    def test_aggregates_three_settled_tickers_into_one_result(
        self, tmp_path: Path,
    ) -> None:
        target_iso = "2026-04-26"
        eval_ms = _ny_ms(year=2026, month=4, day=26, hour=13)
        f_path = tmp_path / "forecasts.db"
        _build_forecast_db(
            path=f_path, target_date=target_iso,
            fetched_at_ms=eval_ms - 3600_000,
            members={
                "best_match": 53.5, "gfs_seamless": 53.5,
                "gem_seamless": 57.6, "icon_seamless": 57.4,
            },
        )
        e_path = tmp_path / "events.db"
        _build_events_db(
            path=e_path,
            ticker_updates=[
                ("KXHIGHNY-26APR26-T58", eval_ms - 60_000, 18, 22),
                ("KXHIGHNY-26APR26-B57.5", eval_ms - 60_000, 30, 35),
                ("KXHIGHNY-26APR26-B53.5", eval_ms - 60_000, 4, 8),
            ],
        )
        s_path = tmp_path / "settlements.db"
        settled_ms = _ny_ms(year=2026, month=4, day=27, hour=2)
        _build_settlements_db(
            path=s_path,
            settlements=[
                ("KXHIGHNY-26APR26-T58", settled_ms, "no"),
                ("KXHIGHNY-26APR26-B57.5", settled_ms, "yes"),
                ("KXHIGHNY-26APR26-B53.5", settled_ms, "no"),
            ],
        )

        result = compute_market_baseline(
            base_sigma_f=1.8242, k=0.0,
            forecasts_db=f_path,
            events_db=e_path,
            settlements_db=s_path,
            series="KXHIGHNY",
        )
        assert isinstance(result, MarketBaselineResult)
        assert len(result.rows) == 3
        assert len(result.excluded) == 0
        assert 0 < result.brier_model < 1
        assert 0 < result.brier_market < 1
        # BSS = 1 - model/market
        expected_bss = 1.0 - result.brier_model / result.brier_market
        assert result.bss_model_vs_market == pytest.approx(expected_bss)


# ===== eval moment helper =====


class TestEvalMomentHelper:
    def test_thirteen_et_april_26_2026_is_correct_unix_ms(self) -> None:
        ms = ny_eval_moment_ms(target_date=date(2026, 4, 26), hour=13)
        # Expect 1777222800000 (computed previously)
        assert ms == 1777222800000
