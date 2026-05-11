"""EnsembleStrategy — the Phase 3d ensemble-vs-market probability strategy.

This is the first strategy in the project that has an actual edge
thesis. The trust layer (harness, fee math, fill simulator, threshold
classifier, settlements, lookahead enforcement, metrics) was built in
Phase 3a; this strategy plugs into that surface and produces
``TradeIntent``s based on a Gaussian forecast distribution constructed
from the 4-member open-meteo ensemble.

## Edge thesis

For each watchlist ticker on the strategy's settlement date, we compute
a probability distribution over the observed daily high using the
ensemble forecast. We then convert that distribution into a contract
probability via the boundary-shift formulas in
``kalshi_bot.ensemble``. If our model probability beats the market
mid by enough to clear the harness's threshold filter, we emit a
buy intent at one cent inside the spread on our side
(``limit_price = market_ask - 1``).

## v1 scope (locked)

  - **Buy-only.** The strategy never emits sells. Held positions exit
    only at settlement; that's a deliberate v1 design (per the brief).
    Position management — cutting losses, taking profit — is a v2
    concern that requires a coherent exit-rule design we have not yet
    written.
  - **Hard cutoff at 14:00 ET.** No intents on or after the wall-clock
    14:00 in NY local on the contract's settlement date. We do not
    compete in the live-observation regime that dominates the final
    hours; observation blending was rejected as out-of-scope (Decision
    4a in the Phase 3d brief).
  - **Lead-time discipline 6–24 h.** Forecasts younger than 6 h are
    essentially current observations (regime above); forecasts older
    than 24 h come from earlier model cycles whose skill we have not
    calibrated. The strategy uses only the most recent forecast in
    that window per ensemble member; if the most recent fetch falls
    outside it, we abstain rather than reach for an older fetch (that
    would defeat the discipline).
  - **Members are canonicalized.** ``best_match`` and ``gfs_seamless``
    are byte-equivalent in our archive (see
    ``TECHDEBT.md`` "best_match and gfs_seamless are byte-equivalent
    in Open-Meteo"). We collapse them into a single equivalence-class
    member at read time and re-validate per the TECHDEBT review
    trigger (2026-10-28 or earlier if Open-Meteo announces a change
    to ``best_match``'s model-selection algorithm). When fewer than 2
    members have valid forecasts, the strategy abstains for that
    contract.

## What's NOT here (and why)

  - No threshold reasoning. The harness applies live/shadow thresholds
    to our ``TradeIntent``s; the strategy returns its full set of
    intents based on its model and lets the harness decide which pass.
    This is the brief's separation of concerns and matches every other
    strategy in the project.
  - No position sizing beyond ``size_contracts=1``. Sizing is the
    harness's exposure-cap concern. v1 keeps intents minimal so the
    cap never bites; v2 may add edge-proportional sizing.
  - No model-probability adjustments (per-model offsets, seasonal
    bias). Phase 3d locked us to two parameters: ``base_sigma_f`` and
    ``k``. Anything richer is a future-phase decision informed by what
    the calibration analysis surfaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml

from kalshi_bot.ensemble import (
    canonicalize_members,
    contract_probability,
    ensemble_mean,
    ensemble_sigma,
    is_after_hard_cutoff,
    lead_time_in_window,
    parse_ticker,
    TickerParseError,
)
from kalshi_bot.strategy import (
    ForecastState,
    MarketState,
    TickContext,
    TickerSnapshot,
    TradeIntent,
)


_DAILY_HIGH_VARIABLE: Final[str] = "temperature_2m_max"
"""Open-Meteo variable name for daily-max temperature in NY local time.
The collector pulls this for every model on every cycle (see
``src/kalshi_bot/forecast.py:DAILY_VARS``)."""

_MIN_MEMBERS: Final[int] = 2
"""Minimum canonical members required to compute a sample stdev. With
fewer, the strategy abstains for that contract."""


@dataclass(frozen=True)
class _CalibrationParams:
    """Parameters loaded from the calibration config YAML.

    Kept as a tiny private dataclass so the strategy never reaches
    into raw YAML at on-tick time.
    """

    base_sigma_f: float
    k: float


def _load_calibration_config(path: Path) -> _CalibrationParams:
    """Load and validate a calibration config YAML.

    The YAML format is documented by the calibration tool (Phase 3d
    step 6). The minimum required keys are ``base_sigma_f`` and ``k``,
    both numeric. Anything else in the file is ignored — the calibration
    tool may add diagnostic fields (fit timestamp, sample size, etc.)
    but the strategy doesn't need them.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"calibration config not found: {path}"
        )
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"calibration config must be a YAML mapping, got "
            f"{type(raw).__name__}"
        )
    try:
        base_sigma_f = float(raw["base_sigma_f"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"calibration config missing or invalid 'base_sigma_f': "
            f"{exc}"
        ) from exc
    try:
        k = float(raw["k"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"calibration config missing or invalid 'k': {exc}"
        ) from exc
    if base_sigma_f <= 0.0:
        raise ValueError(
            f"calibration base_sigma_f must be > 0, got {base_sigma_f}"
        )
    if k < 0.0:
        raise ValueError(f"calibration k must be >= 0, got {k}")
    return _CalibrationParams(base_sigma_f=base_sigma_f, k=k)


class EnsembleStrategy:
    """The Phase 3d ensemble-vs-market probability strategy.

    Construct from a calibration config YAML produced by
    ``scripts/calibrate_ensemble.py``::

        EnsembleStrategy(Path("data/calibration/.../calibration_config.yaml"))

    Or, for unit tests and one-off probes, inject parameters directly::

        EnsembleStrategy.from_params(base_sigma_f=2.5, k=1.5)
    """

    def __init__(self, calibration_config_path: Path) -> None:
        self._params = _load_calibration_config(calibration_config_path)

    @classmethod
    def from_params(
        cls, *, base_sigma_f: float, k: float
    ) -> "EnsembleStrategy":
        """Construct directly from (base_sigma_f, k) without a YAML file.

        The brief specifies the production constructor takes a
        ``calibration_config_path``. This classmethod is for tests and
        ad-hoc parameter sweeps; it bypasses the YAML loader and
        validates parameters in place.
        """
        if base_sigma_f <= 0.0:
            raise ValueError(
                f"base_sigma_f must be > 0, got {base_sigma_f}"
            )
        if k < 0.0:
            raise ValueError(f"k must be >= 0, got {k}")
        instance = cls.__new__(cls)
        instance._params = _CalibrationParams(
            base_sigma_f=base_sigma_f, k=k,
        )
        return instance

    def name(self) -> str:
        return "EnsembleStrategy"

    @property
    def base_sigma_f(self) -> float:
        return self._params.base_sigma_f

    @property
    def k(self) -> float:
        return self._params.k

    def on_tick(self, ctx: TickContext) -> list[TradeIntent]:
        intents: list[TradeIntent] = []
        # Iterate in sorted ticker order for deterministic intent
        # ordering; the harness preserves order when routing and
        # simulating fills. Two intents racing for the same trade in
        # tape order is order-dependent, so we make ordering explicit.
        for ticker in sorted(ctx.market_state.snapshots.keys()):
            intent = self._maybe_emit_intent(
                ticker=ticker,
                ctx=ctx,
            )
            if intent is not None:
                intents.append(intent)
        return intents

    # ===== per-ticker decision =====

    def _maybe_emit_intent(
        self, *, ticker: str, ctx: TickContext,
    ) -> TradeIntent | None:
        """Decide whether to emit one intent for one ticker; return
        ``None`` to abstain.

        Order of checks is deliberate:
          1. Parse ticker — failure is fatal (raises).
          2. Hard cutoff on settlement_date.
          3. Pull canonical ensemble members for the target.
          4. Member count.
          5. Compute (μ, σ, model_p).
          6. Limit-price viability vs. market book.

        Abstention reasons aren't surfaced anywhere — they're not
        intents, so the harness has no record of them. That's a known
        gap; the calibration analysis tool will probe directly into
        the strategy's decisions rather than relying on the backtest
        result. This keeps the runtime path simple and lookahead-safe.
        """
        spec = parse_ticker(ticker)
        # 1. Hard cutoff: 14:00 ET on the contract's settlement date.
        if is_after_hard_cutoff(
            now_ms=ctx.now_ms,
            settlement_date=spec.settlement_date,
        ):
            return None
        # 2. Canonical members at the chosen lead-time window.
        members = _collect_members(
            forecast_state=ctx.forecast_state,
            target_date_iso=spec.settlement_date.isoformat(),
        )
        if len(members) < _MIN_MEMBERS:
            return None
        # 3. Probability model.
        member_values = list(members.values())
        mu = ensemble_mean(member_values)
        sigma = ensemble_sigma(
            base_sigma_f=self._params.base_sigma_f,
            k=self._params.k,
            member_values_f=member_values,
        )
        model_p = contract_probability(
            spec, mu_f=mu, sigma_f=sigma,
        )
        # 4. Limit-price selection from the market book.
        snap = ctx.market_state.snapshots[ticker]
        limit_price = _resolve_limit_price(snap)
        if limit_price is None:
            return None
        # 5. Construct the intent. Threshold filtering happens in the
        # harness — we never short-circuit on edge here.
        market_mid = snap.mid_price_cents
        market_mid_pct = (market_mid / 100.0) if market_mid is not None else 0.0
        edge_pp = model_p * 100.0 - limit_price
        # Lead time of the winning forecast, for the reason string.
        lead_str = _lead_time_summary(
            forecast_state=ctx.forecast_state,
            target_date_iso=spec.settlement_date.isoformat(),
            members=members,
        )
        reason = (
            f"ensemble_mean={mu:.2f} sigma={sigma:.2f} "
            f"model_p={model_p:.3f} market_mid={market_mid_pct:.3f} "
            f"edge={edge_pp:.1f}pp lead_time={lead_str} "
            f"n_members={len(members)}"
        )
        return TradeIntent(
            ticker=ticker,
            side="yes",
            direction="buy",
            size_contracts=1,
            limit_price_cents=limit_price,
            model_probability=model_p,
            reason=reason,
        )


# ===== helpers (module-level so they're trivially testable) =====


def _collect_members(
    *,
    forecast_state: ForecastState,
    target_date_iso: str,
) -> dict[str, float]:
    """Return canonical ensemble members for ``target_date_iso``,
    filtered by the lead-time window.

    Reads ``forecast_state.forecasts`` keyed on
    ``(model, target_date, target_hour, variable)`` and the parallel
    ``forecast_state.lead_times``. The replay layer keeps only the
    most recent fetch per key, so we don't need to do recency
    selection ourselves.

    Lead times in ``[6, 24]`` are kept; everything else (including
    ``None``) is dropped. We use the daily-max variable
    (``temperature_2m_max``) and ``target_hour=None`` for daily rows.

    Returns a dict in canonical-member order; the empty case is the
    "no usable forecasts" abstention path.
    """
    raw: dict[str, float] = {}
    for key, value in forecast_state.forecasts.items():
        model, target_date, target_hour, variable = key
        if target_date != target_date_iso:
            continue
        if target_hour is not None:
            continue
        if variable != _DAILY_HIGH_VARIABLE:
            continue
        if not lead_time_in_window(forecast_state.lead_times.get(key)):
            continue
        raw[model] = value
    return canonicalize_members(raw)


def _lead_time_summary(
    *,
    forecast_state: ForecastState,
    target_date_iso: str,
    members: dict[str, float],
) -> str:
    """Render a compact lead-time string for the intent's reason field.

    If all surviving canonical members share a single lead-time hour
    bucket, returns ``"18h"``. If they differ, returns the range
    ``"15-22h"``. Used for debug introspection only — the strategy's
    decision is already lookahead-safe by virtue of the
    ``lead_time_in_window`` filter above.
    """
    leads: list[int] = []
    for key, _value in forecast_state.forecasts.items():
        model, target_date, target_hour, variable = key
        if target_date != target_date_iso:
            continue
        if target_hour is not None:
            continue
        if variable != _DAILY_HIGH_VARIABLE:
            continue
        # We summarise lead times for every raw row that contributed
        # to a surviving canonical member. Both best_match and
        # gfs_seamless contribute when present even though they
        # collapse to a single canonical slot.
        if model not in {"best_match", "gfs_seamless", *members.keys()}:
            continue
        lt = forecast_state.lead_times.get(key)
        if lt is None:
            continue
        if not lead_time_in_window(lt):
            continue
        leads.append(lt)
    if not leads:
        return "?"
    lo, hi = min(leads), max(leads)
    return f"{lo}h" if lo == hi else f"{lo}-{hi}h"


def _resolve_limit_price(snap: TickerSnapshot) -> int | None:
    """Limit-price selection for buys: ``market_yes_ask_cents - 1``,
    subject to the brief's three abstention rules.

    Returns ``None`` when the strategy must abstain:
      - ``market_yes_ask`` unavailable (no resting ask in the book)
      - ``market_yes_ask`` is 1¢ → ``ask - 1 = 0`` is invalid (the
        contract is already at the floor and there's no room for our
        maker-pricing scheme)
      - ``market_yes_ask - 1`` is at or below ``market_yes_bid`` → the
        spread is too tight for one-cent-inside-on-our-side to apply
    """
    ask = snap.yes_ask_cents
    if ask is None:
        return None
    if ask <= 1:
        return None
    candidate = ask - 1
    bid = snap.yes_bid_cents
    if bid is not None and candidate <= bid:
        return None
    # 1 ≤ candidate ≤ 98 (since ask ∈ [2, 99] and we subtract 1).
    return candidate


__all__ = ["EnsembleStrategy"]
