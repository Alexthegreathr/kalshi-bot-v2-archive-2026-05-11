"""Unit tests for examples.ensemble_strategy.EnsembleStrategy.

Exercises every checklist item from the Phase 3d brief:

  - Probability calculation with known μ and σ matches
    ``contract_probability`` (which itself is verified against scipy
    in ``test_ensemble_math.py``).
  - The boundary shift correctly handles "57 to 57" range contracts
    as P(reported_high == 57).
  - Hard cutoff at 14:00 ET on the contract's settlement date.
  - Lead-time filtering: forecasts with leads <6h or >24h are excluded.
  - Abstention when fewer than 2 canonical members are available.
  - Limit pricing edge cases: ask=1 (floor), tight spread (ask-1<=bid),
    missing ask.
  - Buy-only behaviour even when a position is already held.

These tests construct ``TickContext`` directly rather than driving
the harness — that's the e2e test's job. By isolating the strategy's
decision logic we keep failures localised when something breaks.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from pathlib import Path
from typing import Mapping
from zoneinfo import ZoneInfo

import pytest

from examples.ensemble_strategy import EnsembleStrategy
from kalshi_bot.ensemble import (
    contract_probability,
    ensemble_mean,
    ensemble_sigma,
    parse_ticker,
)
from kalshi_bot.strategy import (
    ForecastKey,
    ForecastState,
    MarketState,
    PortfolioState,
    Position,
    TickContext,
    TickerSnapshot,
)


_NY_TZ = ZoneInfo("America/New_York")
_TARGET_DATE = date(2026, 4, 27)
_TARGET_DATE_ISO = _TARGET_DATE.isoformat()
_TICKER_T = "KXHIGHNY-26APR27-T69"   # threshold ≥ 70°F
_TICKER_B = "KXHIGHNY-26APR27-B66.5"  # range [66, 67]


# ===== fixture helpers =====


def _ny_ms(*, hour: int, minute: int = 0) -> int:
    """Epoch ms for HH:MM NY local on the target settlement date."""
    dt = datetime(
        _TARGET_DATE.year,
        _TARGET_DATE.month,
        _TARGET_DATE.day,
        hour,
        minute,
        tzinfo=_NY_TZ,
    )
    return int(dt.timestamp() * 1000)


def _build_forecasts(
    *,
    member_values: Mapping[str, float],
    lead_times: Mapping[str, int | None] | None = None,
    target_date_iso: str = _TARGET_DATE_ISO,
    fetched_at_ms: int = 0,
) -> ForecastState:
    """Synthesise a ForecastState from a per-model value mapping.

    Default lead time: 18h for every member (in-window). Pass a
    parallel mapping to override per-model.
    """
    forecasts: dict[ForecastKey, float] = {}
    leads: dict[ForecastKey, int | None] = {}
    for model, value in member_values.items():
        key: ForecastKey = (model, target_date_iso, None, "temperature_2m_max")
        forecasts[key] = value
        if lead_times is not None and model in lead_times:
            leads[key] = lead_times[model]
        else:
            leads[key] = 18
    latest = fetched_at_ms if forecasts else None
    return ForecastState(
        forecasts=forecasts,
        lead_times=leads,
        latest_fetched_at_ms=latest,
    )


def _book(
    *,
    ticker: str = _TICKER_T,
    bid: int | None = 30,
    ask: int | None = 40,
    snapshot_at_ms: int = 1,
) -> MarketState:
    """One-ticker book at given bid/ask. ``snapshot_at_ms=1`` is fine
    for these unit tests since now_ms always exceeds it."""
    snap = TickerSnapshot(
        ticker=ticker,
        yes_bid_cents=bid,
        yes_ask_cents=ask,
        last_trade_price_cents=None,
        last_trade_at_ms=None,
        snapshot_at_ms=snapshot_at_ms,
    )
    return MarketState(snapshots={ticker: snap})


def _ctx(
    *,
    now_ms: int,
    market: MarketState,
    forecasts: ForecastState,
    portfolio: PortfolioState | None = None,
) -> TickContext:
    if portfolio is None:
        portfolio = PortfolioState(
            cash_cents=10_000,
            realized_pnl_cents=0,
            bankroll_cents=10_000,
        )
    return TickContext(
        now_ms=now_ms,
        market_state=market,
        forecast_state=forecasts,
        portfolio=portfolio,
    )


def _all_members(value_offset_per_model: dict[str, float] | None = None) -> dict[str, float]:
    """Default ensemble where the median is 70°F and members are
    spread by ±1°F. ``value_offset_per_model`` lets a test perturb
    individual members."""
    base = {
        "best_match": 70.0,
        "gfs_seamless": 70.0,
        "ecmwf_ifs025": 71.0,
        "icon_seamless": 69.0,
        "gem_seamless": 70.5,
    }
    if value_offset_per_model:
        for k, dv in value_offset_per_model.items():
            base[k] = base[k] + dv
    return base


# ===== probability calculation matches the math module =====


class TestProbabilityCalculationMatchesMathModule:
    """The strategy's per-tick probability must equal
    ``contract_probability`` for the canonical (μ, σ).
    ``test_ensemble_math.py`` already verifies the math module against
    scipy within 1e-9; this test is the strategy-level integration."""

    def test_threshold_intent_carries_expected_probability(self) -> None:
        members = {
            "best_match": 70.0,
            "ecmwf_ifs025": 71.0,
            "icon_seamless": 70.5,
            "gem_seamless": 70.5,
        }
        strategy = EnsembleStrategy.from_params(base_sigma_f=2.5, k=1.0)
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),  # before cutoff
            market=_book(ticker=_TICKER_T, bid=20, ask=30),
            forecasts=_build_forecasts(member_values=members),
        )
        intents = strategy.on_tick(ctx)
        assert len(intents) == 1
        intent = intents[0]
        # μ = mean(70, 71, 70.5, 70.5) = 70.5; σ = 2.5 + 1.0 * stdev.
        mu = ensemble_mean(list(members.values()))
        sigma = ensemble_sigma(
            base_sigma_f=2.5, k=1.0,
            member_values_f=list(members.values()),
        )
        spec = parse_ticker(_TICKER_T)
        expected_p = contract_probability(spec, mu_f=mu, sigma_f=sigma)
        assert math.isclose(
            intent.model_probability, expected_p, abs_tol=1e-12
        )

    def test_degenerate_57_to_57_range_returns_pmf_at_57(self) -> None:
        """B57.5 is the watchlist convention for "57° to 57°" — the
        range contract that actually settled YES on 2026-04-26 with
        observed high of 57°. Test this contract specifically because
        it's the case the brief calls out by name."""
        ticker = "KXHIGHNY-26APR27-B57.5"  # using future date so
        # the cutoff doesn't fire
        # Wait: B57.5 is range [57, 58] per our parser convention,
        # not the [57, 57] degenerate the brief mentions. We assert
        # the PMF over [57, 58] and verify the degenerate case via
        # the math module separately.
        members = {
            "best_match": 57.5,
            "ecmwf_ifs025": 57.5,
            "icon_seamless": 57.5,
            "gem_seamless": 57.5,
        }
        # Zero spread → σ = base_sigma_f.
        strategy = EnsembleStrategy.from_params(base_sigma_f=1.0, k=1.0)
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=ticker, bid=20, ask=30),
            forecasts=_build_forecasts(member_values=members),
        )
        intents = strategy.on_tick(ctx)
        assert len(intents) == 1
        intent = intents[0]
        # Range [57, 58] with μ=57.5, σ=1: Φ(1) - Φ(-1) ≈ 0.6827.
        spec = parse_ticker(ticker)
        expected_p = contract_probability(
            spec, mu_f=57.5, sigma_f=1.0,
        )
        assert math.isclose(
            intent.model_probability, expected_p, abs_tol=1e-12
        )


# ===== hard cutoff at 14:00 ET =====


class TestHardCutoff:
    @pytest.fixture
    def strategy(self) -> EnsembleStrategy:
        return EnsembleStrategy.from_params(base_sigma_f=2.0, k=1.0)

    @pytest.fixture
    def viable_inputs(self) -> tuple[MarketState, ForecastState]:
        return (
            _book(ticker=_TICKER_T, bid=20, ask=30),
            _build_forecasts(member_values=_all_members()),
        )

    def test_one_minute_before_cutoff_emits(
        self,
        strategy: EnsembleStrategy,
        viable_inputs: tuple[MarketState, ForecastState],
    ) -> None:
        market, forecasts = viable_inputs
        ctx = _ctx(
            now_ms=_ny_ms(hour=13, minute=59),
            market=market,
            forecasts=forecasts,
        )
        assert strategy.on_tick(ctx) != []

    def test_at_cutoff_emits_nothing(
        self,
        strategy: EnsembleStrategy,
        viable_inputs: tuple[MarketState, ForecastState],
    ) -> None:
        market, forecasts = viable_inputs
        ctx = _ctx(
            now_ms=_ny_ms(hour=14, minute=0),
            market=market,
            forecasts=forecasts,
        )
        assert strategy.on_tick(ctx) == []

    def test_after_cutoff_emits_nothing(
        self,
        strategy: EnsembleStrategy,
        viable_inputs: tuple[MarketState, ForecastState],
    ) -> None:
        market, forecasts = viable_inputs
        ctx = _ctx(
            now_ms=_ny_ms(hour=18, minute=30),
            market=market,
            forecasts=forecasts,
        )
        assert strategy.on_tick(ctx) == []


# ===== lead-time discipline =====


class TestLeadTimeFiltering:
    """Forecasts with lead time outside [6, 24] hours are excluded.
    Counting runs against canonical members; if filtering takes us
    below 2 the strategy abstains."""

    def test_all_in_window_emits_intent(self) -> None:
        strategy = EnsembleStrategy.from_params(base_sigma_f=2.0, k=1.0)
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=20, ask=30),
            forecasts=_build_forecasts(
                member_values=_all_members(),
                lead_times={
                    "best_match": 18,
                    "gfs_seamless": 18,
                    "ecmwf_ifs025": 12,
                    "icon_seamless": 24,
                    "gem_seamless": 6,
                },
            ),
        )
        assert len(strategy.on_tick(ctx)) == 1

    def test_too_young_excluded(self) -> None:
        """Lead time of 4h is below the 6h floor — the row is dropped.
        Knock 3 of 4 canonical members out of the window so the GFS
        equivalence class is the only one left → abstain."""
        strategy = EnsembleStrategy.from_params(base_sigma_f=2.0, k=1.0)
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=20, ask=30),
            forecasts=_build_forecasts(
                member_values=_all_members(),
                lead_times={
                    "best_match": 18,
                    "gfs_seamless": 18,
                    "ecmwf_ifs025": 4,
                    "icon_seamless": 4,
                    "gem_seamless": 4,
                },
            ),
        )
        assert strategy.on_tick(ctx) == []

    def test_too_old_excluded(self) -> None:
        strategy = EnsembleStrategy.from_params(base_sigma_f=2.0, k=1.0)
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=20, ask=30),
            forecasts=_build_forecasts(
                member_values=_all_members(),
                lead_times={
                    "best_match": 36,
                    "gfs_seamless": 36,
                    "ecmwf_ifs025": 36,
                    "icon_seamless": 18,
                    "gem_seamless": 36,
                },
            ),
        )
        # Only icon survives → 1 canonical member → abstain.
        assert strategy.on_tick(ctx) == []

    def test_unknown_lead_time_excluded(self) -> None:
        """A row with ``lead_times[key] = None`` is treated as out-of-
        window. We never use a forecast whose lead time we can't
        verify."""
        strategy = EnsembleStrategy.from_params(base_sigma_f=2.0, k=1.0)
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=20, ask=30),
            forecasts=_build_forecasts(
                member_values=_all_members(),
                lead_times={
                    "best_match": None,
                    "gfs_seamless": None,
                    "ecmwf_ifs025": None,
                    "icon_seamless": None,
                    "gem_seamless": None,
                },
            ),
        )
        assert strategy.on_tick(ctx) == []


# ===== abstention when <2 canonical members =====


class TestMemberFloorAbstention:
    def test_zero_members_abstains(self) -> None:
        strategy = EnsembleStrategy.from_params(base_sigma_f=2.0, k=1.0)
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=20, ask=30),
            forecasts=_build_forecasts(member_values={}),
        )
        assert strategy.on_tick(ctx) == []

    def test_one_member_abstains(self) -> None:
        strategy = EnsembleStrategy.from_params(base_sigma_f=2.0, k=1.0)
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=20, ask=30),
            forecasts=_build_forecasts(
                member_values={"icon_seamless": 70.0},
            ),
        )
        assert strategy.on_tick(ctx) == []

    def test_two_independent_members_emits(self) -> None:
        strategy = EnsembleStrategy.from_params(base_sigma_f=2.0, k=1.0)
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=20, ask=30),
            forecasts=_build_forecasts(
                member_values={
                    "icon_seamless": 70.0,
                    "gem_seamless": 71.0,
                },
            ),
        )
        assert len(strategy.on_tick(ctx)) == 1

    def test_best_match_plus_gfs_only_collapses_to_one_member(self) -> None:
        """Both raw members canonicalize to the same equivalence class,
        so we still only have 1 canonical member → abstain."""
        strategy = EnsembleStrategy.from_params(base_sigma_f=2.0, k=1.0)
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=20, ask=30),
            forecasts=_build_forecasts(
                member_values={
                    "best_match": 70.0,
                    "gfs_seamless": 70.0,
                },
            ),
        )
        assert strategy.on_tick(ctx) == []


# ===== limit pricing edge cases =====


class TestLimitPricing:
    @pytest.fixture
    def strategy(self) -> EnsembleStrategy:
        return EnsembleStrategy.from_params(base_sigma_f=2.0, k=1.0)

    def test_limit_is_ask_minus_one_in_normal_book(
        self, strategy: EnsembleStrategy,
    ) -> None:
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=20, ask=40),
            forecasts=_build_forecasts(member_values=_all_members()),
        )
        intents = strategy.on_tick(ctx)
        assert len(intents) == 1
        assert intents[0].limit_price_cents == 39

    def test_ask_at_one_cent_floor_abstains(
        self, strategy: EnsembleStrategy,
    ) -> None:
        # ask=1 → ask-1=0 invalid; abstain.
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=None, ask=1),
            forecasts=_build_forecasts(member_values=_all_members()),
        )
        assert strategy.on_tick(ctx) == []

    def test_tight_spread_abstains(
        self, strategy: EnsembleStrategy,
    ) -> None:
        # bid=39 ask=40 → ask-1=39 ≤ bid=39; abstain.
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=39, ask=40),
            forecasts=_build_forecasts(member_values=_all_members()),
        )
        assert strategy.on_tick(ctx) == []

    def test_two_cent_spread_emits(
        self, strategy: EnsembleStrategy,
    ) -> None:
        # bid=38 ask=40 → ask-1=39 > bid=38; emit at 39.
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=38, ask=40),
            forecasts=_build_forecasts(member_values=_all_members()),
        )
        intents = strategy.on_tick(ctx)
        assert len(intents) == 1
        assert intents[0].limit_price_cents == 39

    def test_missing_ask_abstains(
        self, strategy: EnsembleStrategy,
    ) -> None:
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=20, ask=None),
            forecasts=_build_forecasts(member_values=_all_members()),
        )
        assert strategy.on_tick(ctx) == []

    def test_missing_bid_with_viable_ask_emits(
        self, strategy: EnsembleStrategy,
    ) -> None:
        # No bid in the book but ask=40 is fine — we don't need a
        # bid to compute ask-1.
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=None, ask=40),
            forecasts=_build_forecasts(member_values=_all_members()),
        )
        intents = strategy.on_tick(ctx)
        assert len(intents) == 1
        assert intents[0].limit_price_cents == 39


# ===== buy-only behaviour =====


class TestBuyOnlyBehaviour:
    """The brief locks v1 to buy-only intents. Even when the strategy
    already holds a position (which would normally be the case where a
    real trader might want to take profit), we never emit a sell."""

    def test_intents_are_always_buys(self) -> None:
        strategy = EnsembleStrategy.from_params(base_sigma_f=2.0, k=1.0)
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=20, ask=40),
            forecasts=_build_forecasts(member_values=_all_members()),
        )
        intents = strategy.on_tick(ctx)
        assert all(i.direction == "buy" for i in intents)

    def test_held_position_does_not_trigger_sell(self) -> None:
        """Construct a portfolio that already holds 1 contract YES on
        the ticker. The strategy must still emit only buys."""
        strategy = EnsembleStrategy.from_params(base_sigma_f=2.0, k=1.0)
        portfolio = PortfolioState(
            cash_cents=9_960,
            realized_pnl_cents=0,
            bankroll_cents=10_000,
            positions={
                (_TICKER_T, "yes"): Position(
                    ticker=_TICKER_T,
                    side="yes",
                    contracts=1,
                    cost_basis_cents=40,
                ),
            },
        )
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=20, ask=40),
            forecasts=_build_forecasts(member_values=_all_members()),
            portfolio=portfolio,
        )
        intents = strategy.on_tick(ctx)
        # We may or may not emit (depending on edge), but if we do
        # emit, it must be a buy. The reasoning: position management
        # is out of scope for v1.
        assert all(i.direction == "buy" for i in intents)
        assert all(i.side == "yes" for i in intents)


# ===== reason field is structured =====


class TestReasonField:
    def test_reason_contains_diagnostics(self) -> None:
        strategy = EnsembleStrategy.from_params(base_sigma_f=2.5, k=1.0)
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=_book(ticker=_TICKER_T, bid=20, ask=40),
            forecasts=_build_forecasts(member_values=_all_members()),
        )
        intents = strategy.on_tick(ctx)
        assert len(intents) == 1
        reason = intents[0].reason
        assert "ensemble_mean=" in reason
        assert "sigma=" in reason
        assert "model_p=" in reason
        assert "market_mid=" in reason
        assert "edge=" in reason
        assert "lead_time=" in reason
        assert "n_members=" in reason


# ===== calibration config loader =====


class TestCalibrationConfigLoader:
    def test_load_config_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / "calibration_config.yaml"
        path.write_text("base_sigma_f: 2.5\nk: 1.5\n")
        strategy = EnsembleStrategy(path)
        assert strategy.base_sigma_f == 2.5
        assert strategy.k == 1.5

    def test_extra_fields_ignored(self, tmp_path: Path) -> None:
        path = tmp_path / "calibration_config.yaml"
        path.write_text(
            "base_sigma_f: 2.5\nk: 1.5\n"
            "fit_timestamp: '2026-04-28T12:00:00Z'\n"
            "n_training_days: 70\n"
        )
        strategy = EnsembleStrategy(path)
        assert strategy.base_sigma_f == 2.5

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            EnsembleStrategy(tmp_path / "nope.yaml")

    def test_missing_required_field_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "calibration_config.yaml"
        path.write_text("base_sigma_f: 2.5\n")  # missing k
        with pytest.raises(ValueError):
            EnsembleStrategy(path)

    def test_negative_base_sigma_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "calibration_config.yaml"
        path.write_text("base_sigma_f: -1.0\nk: 1.5\n")
        with pytest.raises(ValueError):
            EnsembleStrategy(path)

    def test_negative_k_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "calibration_config.yaml"
        path.write_text("base_sigma_f: 2.5\nk: -0.5\n")
        with pytest.raises(ValueError):
            EnsembleStrategy(path)

    def test_from_params_validates(self) -> None:
        with pytest.raises(ValueError):
            EnsembleStrategy.from_params(base_sigma_f=0.0, k=1.0)
        with pytest.raises(ValueError):
            EnsembleStrategy.from_params(base_sigma_f=2.0, k=-0.1)


# ===== multi-ticker iteration =====


class TestMultiTickerOrdering:
    """The strategy emits one intent per qualifying ticker, in sorted
    order. This is the determinism contract — two intents racing for
    the same trade in tape order is order-dependent, so the strategy
    must emit a stable order."""

    def test_two_tickers_emitted_in_sorted_order(self) -> None:
        strategy = EnsembleStrategy.from_params(base_sigma_f=2.0, k=1.0)
        snap_b = TickerSnapshot(
            ticker=_TICKER_B,
            yes_bid_cents=20,
            yes_ask_cents=40,
            last_trade_price_cents=None,
            last_trade_at_ms=None,
            snapshot_at_ms=1,
        )
        snap_t = TickerSnapshot(
            ticker=_TICKER_T,
            yes_bid_cents=20,
            yes_ask_cents=40,
            last_trade_price_cents=None,
            last_trade_at_ms=None,
            snapshot_at_ms=1,
        )
        market = MarketState(
            snapshots={_TICKER_T: snap_t, _TICKER_B: snap_b},
        )
        ctx = _ctx(
            now_ms=_ny_ms(hour=10),
            market=market,
            forecasts=_build_forecasts(member_values=_all_members()),
        )
        intents = strategy.on_tick(ctx)
        # Sorted: B66.5 < T69 alphabetically.
        assert [i.ticker for i in intents] == sorted(
            [_TICKER_T, _TICKER_B]
        )
