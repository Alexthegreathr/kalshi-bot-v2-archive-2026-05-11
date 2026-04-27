"""Tests for kalshi_bot.strategy value types.

Covers the public contract surface used by every strategy and the
harness alike:

  - TradeIntent input validation (price range, size sign, prob range,
    type checks, bool rejection)
  - TickerSnapshot field invariants
  - MarketState.latest_event_at_ms bookkeeping
  - ForecastState construction
  - Position invariants
  - PortfolioState invariants
  - TickContext lookahead-bias invariant (test shape (a) per Q6 in the
    Phase 3a brief — the harness reconstruction test, shape (b), lives
    in the dedicated lookahead test file in step 16)
  - Strategy Protocol satisfaction by a trivial implementation
  - Frozen-dataclass enforcement (so determinism doesn't get silently
    broken by an in-place mutation)
"""

from __future__ import annotations

import dataclasses

import pytest

from kalshi_bot.strategy import (
    ForecastState,
    MarketState,
    Position,
    PortfolioState,
    Strategy,
    TickContext,
    TickerSnapshot,
    TradeIntent,
)


# ===== TradeIntent =====


def _ok_intent(**overrides: object) -> TradeIntent:
    base: dict[str, object] = {
        "ticker": "KXHIGHNY-26APR27-B66.5",
        "side": "yes",
        "direction": "buy",
        "size_contracts": 5,
        "limit_price_cents": 42,
        "model_probability": 0.45,
        "reason": "smoke test",
    }
    base.update(overrides)
    return TradeIntent(**base)  # type: ignore[arg-type]


def test_trade_intent_constructs_with_valid_inputs() -> None:
    t = _ok_intent()
    assert t.ticker == "KXHIGHNY-26APR27-B66.5"
    assert t.side == "yes"
    assert t.size_contracts == 5


def test_trade_intent_rejects_empty_ticker() -> None:
    with pytest.raises(ValueError, match="ticker"):
        _ok_intent(ticker="")


@pytest.mark.parametrize("bad", ["long", "", "YES", "Yes", "y"])
def test_trade_intent_rejects_invalid_side(bad: str) -> None:
    with pytest.raises(ValueError, match="side"):
        _ok_intent(side=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["open", "close", "", "BUY", "Sell", "yes"])
def test_trade_intent_rejects_invalid_direction(bad: str) -> None:
    with pytest.raises(ValueError, match="direction"):
        _ok_intent(direction=bad)  # type: ignore[arg-type]


def test_trade_intent_accepts_buy_and_sell() -> None:
    _ok_intent(direction="buy")
    _ok_intent(direction="sell")


def test_trade_intent_rejects_zero_size() -> None:
    with pytest.raises(ValueError, match="size_contracts"):
        _ok_intent(size_contracts=0)


def test_trade_intent_rejects_negative_size() -> None:
    with pytest.raises(ValueError, match="size_contracts"):
        _ok_intent(size_contracts=-1)


def test_trade_intent_rejects_float_size() -> None:
    with pytest.raises(TypeError, match="size_contracts"):
        _ok_intent(size_contracts=1.0)


def test_trade_intent_rejects_bool_size() -> None:
    with pytest.raises(TypeError, match="size_contracts"):
        _ok_intent(size_contracts=True)


def test_trade_intent_rejects_price_below_one() -> None:
    with pytest.raises(ValueError, match="limit_price_cents"):
        _ok_intent(limit_price_cents=0)


def test_trade_intent_rejects_price_above_99() -> None:
    with pytest.raises(ValueError, match="limit_price_cents"):
        _ok_intent(limit_price_cents=100)


def test_trade_intent_rejects_prob_below_zero() -> None:
    with pytest.raises(ValueError, match="model_probability"):
        _ok_intent(model_probability=-0.01)


def test_trade_intent_rejects_prob_above_one() -> None:
    with pytest.raises(ValueError, match="model_probability"):
        _ok_intent(model_probability=1.01)


def test_trade_intent_accepts_prob_at_boundaries() -> None:
    _ok_intent(model_probability=0.0)
    _ok_intent(model_probability=1.0)


def test_trade_intent_is_frozen() -> None:
    t = _ok_intent()
    with pytest.raises(dataclasses.FrozenInstanceError):
        t.size_contracts = 99  # type: ignore[misc]


# ===== TickerSnapshot =====


def _ok_snapshot(**overrides: object) -> TickerSnapshot:
    base: dict[str, object] = {
        "ticker": "KXHIGHNY-26APR27-B66.5",
        "yes_bid_cents": 41,
        "yes_ask_cents": 43,
        "last_trade_price_cents": 42,
        "last_trade_at_ms": 1_000_000,
        "snapshot_at_ms": 1_000_500,
    }
    base.update(overrides)
    return TickerSnapshot(**base)  # type: ignore[arg-type]


def test_snapshot_constructs_with_valid_inputs() -> None:
    s = _ok_snapshot()
    assert s.mid_price_cents == 42
    assert s.spread_cents == 2


def test_snapshot_allows_none_book_sides() -> None:
    s = _ok_snapshot(yes_bid_cents=None, yes_ask_cents=None)
    assert s.mid_price_cents is None
    assert s.spread_cents is None


def test_snapshot_rejects_bid_outside_range() -> None:
    with pytest.raises(ValueError, match="yes_bid_cents"):
        _ok_snapshot(yes_bid_cents=0)


def test_snapshot_rejects_last_trade_after_snapshot_ts() -> None:
    """last_trade_at_ms must be ≤ snapshot_at_ms — a later trade ts means
    the replay layer leaked a future event into the snapshot."""
    with pytest.raises(ValueError, match="last_trade_at_ms"):
        _ok_snapshot(last_trade_at_ms=2_000_000, snapshot_at_ms=1_000_000)


def test_snapshot_rejects_negative_snapshot_ts() -> None:
    with pytest.raises(ValueError, match="snapshot_at_ms"):
        _ok_snapshot(snapshot_at_ms=-1)


# ===== MarketState =====


def test_market_state_empty_returns_none_for_latest() -> None:
    ms = MarketState()
    assert ms.latest_event_at_ms() is None


def test_market_state_with_snapshots_returns_max_ts() -> None:
    ms = MarketState(snapshots={
        "T1": _ok_snapshot(
            ticker="T1", snapshot_at_ms=1_000_000, last_trade_at_ms=900_000
        ),
        "T2": _ok_snapshot(
            ticker="T2", snapshot_at_ms=1_500_000, last_trade_at_ms=1_400_000
        ),
        "T3": _ok_snapshot(
            ticker="T3", snapshot_at_ms=950_000, last_trade_at_ms=900_000
        ),
    })
    assert ms.latest_event_at_ms() == 1_500_000


# ===== ForecastState =====


def test_forecast_state_default_empty() -> None:
    fs = ForecastState()
    assert fs.forecasts == {}
    assert fs.latest_fetched_at_ms is None


def test_forecast_state_holds_keyed_values() -> None:
    fs = ForecastState(
        forecasts={
            ("ecmwf_ifs025", "2026-04-27", None, "temperature_2m_max"): 66.1,
            ("gfs_seamless", "2026-04-27", None, "temperature_2m_max"): 66.3,
        },
        latest_fetched_at_ms=1_777_300_092_000,
    )
    assert (
        fs.forecasts[("ecmwf_ifs025", "2026-04-27", None, "temperature_2m_max")]
        == 66.1
    )


def test_forecast_state_rejects_negative_fetched_at_ms() -> None:
    with pytest.raises(ValueError, match="latest_fetched_at_ms"):
        ForecastState(latest_fetched_at_ms=-1)


# ===== Position =====


def test_position_constructs_yes_side() -> None:
    p = Position(
        ticker="KXHIGHNY-26APR27-B66.5",
        side="yes",
        contracts=10,
        cost_basis_cents=420,  # 10 contracts @ 42¢ avg
    )
    assert p.contracts == 10
    assert p.implied_avg_entry_price_cents == 42


def test_position_rejects_zero_contracts() -> None:
    with pytest.raises(ValueError, match="contracts"):
        Position(ticker="X", side="yes", contracts=0, cost_basis_cents=50)


def test_position_rejects_invalid_side() -> None:
    with pytest.raises(ValueError, match="side"):
        Position(
            ticker="X",
            side="long",  # type: ignore[arg-type]
            contracts=1,
            cost_basis_cents=50,
        )


def test_position_rejects_cost_basis_below_one_cent_per_contract() -> None:
    """Each contract on Kalshi costs at least 1¢. cost_basis_cents must
    be >= contracts."""
    with pytest.raises(ValueError, match="cost_basis_cents"):
        Position(ticker="X", side="yes", contracts=10, cost_basis_cents=5)


def test_position_rejects_cost_basis_implying_price_above_99() -> None:
    """Each contract costs at most 99¢. cost_basis_cents must be
    <= 99 * contracts."""
    with pytest.raises(ValueError, match="avg > 99"):
        Position(ticker="X", side="yes", contracts=1, cost_basis_cents=100)


def test_position_implied_avg_floors_division() -> None:
    """The reporting helper floors — proves that the harness must use
    cost_basis_cents directly for math, not this property."""
    # Buy 3 @ 47, buy 5 @ 49 → cost_basis = 386, avg = 386 // 8 = 48.
    p = Position(ticker="X", side="yes", contracts=8, cost_basis_cents=386)
    assert p.implied_avg_entry_price_cents == 48
    # The actual unbiased basis is 386, not 48 * 8 = 384.


# ===== PortfolioState =====


def test_portfolio_constructs_empty() -> None:
    p = PortfolioState(
        cash_cents=12500,
        realized_pnl_cents=0,
        bankroll_cents=12500,
    )
    assert p.cash_cents == 12500
    assert p.positions == {}


def test_portfolio_allows_negative_pnl() -> None:
    """Cash and realized PnL can legitimately be negative — strategy
    drew down or lost money."""
    p = PortfolioState(
        cash_cents=11000,
        realized_pnl_cents=-1500,
        bankroll_cents=12500,
    )
    assert p.realized_pnl_cents == -1500


def test_portfolio_rejects_zero_bankroll() -> None:
    with pytest.raises(ValueError, match="bankroll_cents"):
        PortfolioState(cash_cents=0, realized_pnl_cents=0, bankroll_cents=0)


# ===== TickContext lookahead invariant =====


def _ok_ctx(**overrides: object) -> TickContext:
    base: dict[str, object] = {
        "now_ms": 2_000_000,
        "market_state": MarketState(),
        "forecast_state": ForecastState(),
        "portfolio": PortfolioState(
            cash_cents=12500, realized_pnl_cents=0, bankroll_cents=12500
        ),
    }
    base.update(overrides)
    return TickContext(**base)  # type: ignore[arg-type]


def test_tick_context_constructs_with_empty_state() -> None:
    ctx = _ok_ctx()
    assert ctx.now_ms == 2_000_000


def test_tick_context_accepts_market_data_strictly_before_now() -> None:
    ms = MarketState(snapshots={
        "T1": _ok_snapshot(ticker="T1", snapshot_at_ms=1_999_999),
    })
    ctx = _ok_ctx(market_state=ms)
    assert ctx.market_state.latest_event_at_ms() == 1_999_999


def test_tick_context_rejects_market_data_at_now_ms() -> None:
    """now_ms is exclusive — data with ts == now_ms is a leak."""
    ms = MarketState(snapshots={
        "T1": _ok_snapshot(ticker="T1", snapshot_at_ms=2_000_000),
    })
    with pytest.raises(ValueError, match="lookahead-bias"):
        _ok_ctx(market_state=ms)


def test_tick_context_rejects_market_data_after_now_ms() -> None:
    ms = MarketState(snapshots={
        "T1": _ok_snapshot(ticker="T1", snapshot_at_ms=2_000_001),
    })
    with pytest.raises(ValueError, match="lookahead-bias"):
        _ok_ctx(market_state=ms)


def test_tick_context_rejects_forecast_at_now_ms() -> None:
    fs = ForecastState(latest_fetched_at_ms=2_000_000)
    with pytest.raises(ValueError, match="lookahead-bias"):
        _ok_ctx(forecast_state=fs)


def test_tick_context_rejects_forecast_after_now_ms() -> None:
    fs = ForecastState(latest_fetched_at_ms=2_000_001)
    with pytest.raises(ValueError, match="lookahead-bias"):
        _ok_ctx(forecast_state=fs)


def test_tick_context_accepts_forecast_strictly_before_now() -> None:
    fs = ForecastState(latest_fetched_at_ms=1_999_999)
    ctx = _ok_ctx(forecast_state=fs)
    assert ctx.forecast_state.latest_fetched_at_ms == 1_999_999


def test_tick_context_rejects_zero_now_ms() -> None:
    with pytest.raises(ValueError, match="now_ms"):
        _ok_ctx(now_ms=0)


def test_tick_context_is_frozen() -> None:
    ctx = _ok_ctx()
    with pytest.raises(dataclasses.FrozenInstanceError):
        ctx.now_ms = 99  # type: ignore[misc]


# ===== Strategy Protocol =====


class _NoopStrategy:
    def name(self) -> str:
        return "noop"

    def on_tick(self, ctx: TickContext) -> list[TradeIntent]:
        return []


def test_runtime_checkable_protocol_recognises_implementation() -> None:
    s = _NoopStrategy()
    assert isinstance(s, Strategy)
    assert s.name() == "noop"
    assert s.on_tick(_ok_ctx()) == []


class _MissingOnTick:
    def name(self) -> str:
        return "broken"


def test_runtime_checkable_protocol_rejects_missing_method() -> None:
    s = _MissingOnTick()
    assert not isinstance(s, Strategy)
