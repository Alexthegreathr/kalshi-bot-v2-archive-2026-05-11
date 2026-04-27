"""Backtest metrics — the analysis layer over BacktestResult.

Every metric here takes a ``BacktestResult`` (or its constituent
record lists) and returns a structured result object. Metrics are
deterministic, integer-cent in the money path, and float-everywhere-
else. The "how it lies" docstring on each metric is non-optional —
small samples and base-rate effects can make any of these read
misleadingly, and the operator who skims the report needs the
caveat surfaced inline.

## Trade attribution for prediction metrics

Calibration, Brier, and hit-rate-by-edge are computed on BUY fills
whose ticker ultimately settled. For each such buy, the trade's
"outcome" is computed against the settlement *as if the buy were
held to settlement*, regardless of whether the strategy actually
sold before settlement. This isolates the model's predictive accuracy
at intent time from the strategy's exit-timing skill — the latter is
captured separately in net P&L.

VOID settlements are excluded from these prediction metrics: the
market was voided and the model was neither right nor wrong.

## Sells

Sells (close trades) participate in net P&L, fee drag, and the
drawdown curve. They are NOT in calibration, Brier, or
hit-rate-by-edge — those measure the model's predictive accuracy on
new exposure, not exit-timing decisions.

## Float boundary (mirrors fees.py rule)

Net/gross/fee numbers are integer cents. Ratios (fee drag, win rate,
Wilson CIs, Brier scores) are float. Float numbers in the metrics
module NEVER round back into the money path. ``to_json`` in
``backtest/result.py`` normalises floats to 12 decimal places so the
determinism test catches any platform-dependent repr drift.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Final

from kalshi_bot.backtest.result import (
    BacktestResult,
    FillRecord,
    SettlementRecord,
)
from kalshi_bot.strategy import Side


# ===== shared helpers =====


_Z_95: Final[float] = 1.96
"""Standard normal quantile for 95% Wilson CI."""

_DEFAULT_EDGE_BUCKETS: Final[tuple[tuple[float, float], ...]] = (
    (0.5, 1.0),
    (1.0, 2.0),
    (2.0, 3.0),
    (3.0, 5.0),
    (5.0, 10.0),
    (10.0, 100.0),
)


def _wilson_ci(successes: int, n: int, *, z: float = _Z_95) -> tuple[
    float | None, float | None
]:
    """95% Wilson score interval for a binomial proportion.

    Returns ``(None, None)`` if ``n == 0``. Wilson is preferred over
    normal-approximation because backtest bin counts are often small;
    the normal-approximation interval can produce nonsense (negative
    lower bound, upper bound > 1) at low n.
    """
    if n == 0:
        return (None, None)
    p_hat = successes / n
    denom = 1 + z * z / n
    center = (p_hat + z * z / (2 * n)) / denom
    margin = z * math.sqrt((p_hat * (1 - p_hat) + z * z / (4 * n)) / n) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def _settlement_index(
    settlements: tuple[SettlementRecord, ...],
) -> dict[str, str]:
    """Map ticker → settlement_result for outcome lookup."""
    out: dict[str, str] = {}
    for s in settlements:
        # Both YES and NO sides settle to the same ticker result.
        # Take the first one we see; if multiple sides exist they'll
        # have the same settlement_result.
        if s.ticker not in out:
            out[s.ticker] = s.settlement_result
    return out


def _did_buy_pay_off(
    side: Side, settlement_result: str
) -> bool | None:
    """Return True/False if the buy paid off; None for void."""
    if settlement_result == "void":
        return None
    if side == "yes":
        return settlement_result == "yes"
    return settlement_result == "no"


def _settled_buy_fills(
    fills: tuple[FillRecord, ...],
    settlement_by_ticker: dict[str, str],
) -> list[FillRecord]:
    """Filter fills to BUY fills on tickers that settled (excluding
    void). The prediction metrics restrict to this set."""
    out: list[FillRecord] = []
    for f in fills:
        if f.intent.direction != "buy":
            continue
        result = settlement_by_ticker.get(f.intent.ticker)
        if result is None or result == "void":
            continue
        out.append(f)
    return out


# ===== 1. compute_pnl =====


@dataclass(frozen=True)
class PnLResult:
    """Realised P&L decomposition.

    ``gross_pnl_cents`` = Σ over closes (settlements + sell-fills) of
    (proceeds − cost_basis_closed). Pre-fees.

    ``fees_paid_cents`` = Σ over ALL filled trades (buy + sell) of
    fee_cents. This is what we paid; it shows up as a drag on cash
    immediately when the fill happens.

    ``net_pnl_cents`` = gross − fees.

    ``open_position_cost_basis_cents`` is the cost basis of unsettled
    positions at backtest end. NOT included in P&L — those positions
    haven't been realized yet. The operator can MTM them externally
    if they want a paper P&L estimate.

    ## How this lies

      - Realized P&L hides the strategy's exposure path: a strategy
        that net-zero'd by exit timing looks identical to one that
        held conviction through to settlement, even though the latter
        is more capital-efficient. Look at the drawdown curve to see
        the journey, not just the destination.
      - Fees are netted at the trade level, but a strategy that opens
        and closes a lot of small marginal positions will show heavy
        ``fees_paid_cents`` even if ``net_pnl_cents`` looks fine.
        ``compute_fee_drag`` decomposes this.
      - On short backtests (single-digit days), even +200% net_pnl
        can be 3 lucky settlements. Always look at calibration and
        Brier alongside this number.
    """

    gross_pnl_cents: int
    fees_paid_cents: int
    net_pnl_cents: int
    open_position_count: int
    open_position_cost_basis_cents: int


def compute_pnl(result: BacktestResult) -> PnLResult:
    """Realised P&L. See PnLResult docstring."""
    # Gross from settlements: each SettlementRecord already has
    # realized_pnl_cents = payout - cost_basis (no fees).
    gross_from_settlements = sum(
        s.realized_pnl_cents for s in result.settlements
    )

    # Gross from sell fills: replay sell mechanics with running
    # cost-basis-per-(ticker,side). For each sell, gross delta =
    # proceeds - portion_of_basis_closed.
    gross_from_sells, _ = _walk_realized_pnl_per_event(result)

    # Replace the fill-side gross with our walk's "sells only" portion;
    # _walk_realized_pnl_per_event sums across all events so we extract
    # just the sells. Easier: do a separate sells-only pass.
    gross_sells = 0
    cb_open: dict[tuple[str, Side], tuple[int, int]] = {}  # → (contracts, cost_basis)
    sorted_fills = sorted(
        result.fills,
        key=lambda f: (f.fill.fill_at_ms, f.fill.fill_event_id),
    )
    for f in sorted_fills:
        key = (f.intent.ticker, f.intent.side)
        if f.intent.direction == "buy":
            existing = cb_open.get(key, (0, 0))
            cb_open[key] = (
                existing[0] + f.fill.filled_contracts,
                existing[1]
                + f.fill.fill_price_cents * f.fill.filled_contracts,
            )
        else:  # sell
            existing_contracts, existing_basis = cb_open.get(key, (0, 0))
            if existing_contracts == 0:
                continue
            portion = (
                existing_basis * f.fill.filled_contracts // existing_contracts
            )
            proceeds = f.fill.fill_price_cents * f.fill.filled_contracts
            gross_sells += proceeds - portion
            cb_open[key] = (
                existing_contracts - f.fill.filled_contracts,
                existing_basis - portion,
            )

    fees = sum(f.fee_cents for f in result.fills)
    gross = gross_from_settlements + gross_sells

    # Open positions at end of backtest (those not settled and not
    # closed by sells). Pull from final_portfolio for authoritative truth.
    open_count = len(result.final_portfolio.positions)
    open_basis = sum(
        p.cost_basis_cents for p in result.final_portfolio.positions.values()
    )

    # Suppress unused-result warning from the helper call above.
    _ = gross_from_sells

    return PnLResult(
        gross_pnl_cents=gross,
        fees_paid_cents=fees,
        net_pnl_cents=gross - fees,
        open_position_count=open_count,
        open_position_cost_basis_cents=open_basis,
    )


# ===== 2. compute_fee_drag =====


@dataclass(frozen=True)
class FeeDragResult:
    """Fees as a fraction of capital deployed.

    ``total_capital_deployed_cents`` = Σ over filled trades of
    (limit_price_cents × size_contracts). Counts both buy outlay and
    sell proceeds (notional turnover).

    ## How this lies

      - On short backtests, ``drag_pct_per_month`` is unreliable.
        Annualizing 1 day of fees to 30 days assumes the fill rate
        and average fee scale linearly, which they don't.
      - High notional turnover with thin edge looks worse than a few
        large conviction trades, even if the latter has lower
        absolute fee exposure relative to bankroll.
    """

    total_fees_cents: int
    total_capital_deployed_cents: int
    drag_pct: float
    drag_pct_per_month: float
    backtest_duration_days: float


def compute_fee_drag(result: BacktestResult) -> FeeDragResult:
    """Fees over capital deployed. See FeeDragResult docstring."""
    total_fees = sum(f.fee_cents for f in result.fills)
    total_deployed = sum(
        f.fill.fill_price_cents * f.fill.filled_contracts
        for f in result.fills
    )
    drag = total_fees / total_deployed if total_deployed > 0 else 0.0
    duration_ms = max(0, result.end_ms - result.start_ms)
    duration_days = duration_ms / (24 * 3600 * 1000)
    if duration_days > 0:
        drag_per_month = drag * (30.0 / duration_days)
    else:
        drag_per_month = 0.0
    return FeeDragResult(
        total_fees_cents=total_fees,
        total_capital_deployed_cents=total_deployed,
        drag_pct=drag,
        drag_pct_per_month=drag_per_month,
        backtest_duration_days=duration_days,
    )


# ===== 3. compute_calibration =====


@dataclass(frozen=True)
class CalibrationBin:
    """One bin in a reliability diagram.

    ``avg_predicted`` = mean of model_probability across trades in bin.
    ``avg_observed`` = mean of YES outcome (1/0) across trades in bin.
    Both are ``None`` if the bin had zero trades.

    Wilson 95% CIs are on ``avg_observed`` (the empirical YES rate).
    Bounds are ``None`` for empty bins.
    """

    bin_lo: float
    bin_hi: float
    n_trades: int
    avg_predicted: float | None
    avg_observed: float | None
    wilson_95_ci_lower: float | None
    wilson_95_ci_upper: float | None


@dataclass(frozen=True)
class CalibrationResult:
    """Reliability-diagram bins for live and (shadow + live) cohorts.

    ## How this lies

      - Small bin counts make point estimates noisy. ALWAYS read
        the Wilson CI alongside ``avg_observed`` — a single bin with
        n=2 and observed=1.0 will show as "perfect calibration"
        with a CI like [0.16, 1.0]. The CI is the honest summary,
        not the point estimate.
      - The bin-edges convention is half-open ``[lo, hi)`` for all
        bins except the last, which is ``[lo, hi]`` closed (so a
        prediction of exactly 1.0 lands somewhere). A trade with
        model_probability == 0.5 lands in bin index 5
        (``[0.5, 0.6)``).
      - Calibration measures *the model*, not the strategy. A
        well-calibrated model with bad threshold choices loses money
        anyway. Calibration high + net_pnl low = strategy issue,
        not model issue.
    """

    live: list[CalibrationBin]
    shadow_or_live: list[CalibrationBin]


def compute_calibration(
    result: BacktestResult, *, n_bins: int = 10
) -> CalibrationResult:
    """Reliability-diagram bins. See CalibrationResult docstring."""
    if n_bins <= 0:
        raise ValueError(f"n_bins must be > 0, got {n_bins}")
    settlement_by_ticker = _settlement_index(result.settlements)
    settled_buys = _settled_buy_fills(result.fills, settlement_by_ticker)

    def _bin_index(prob: float) -> int:
        # Half-open [lo, hi); last bin closed.
        if prob >= 1.0:
            return n_bins - 1
        idx = int(prob * n_bins)
        return max(0, min(n_bins - 1, idx))

    def _build_bins(fills: list[FillRecord]) -> list[CalibrationBin]:
        # bin → (sum_predicted, sum_observed, count)
        agg: list[tuple[float, int, int]] = [(0.0, 0, 0)] * n_bins
        # Mutable list of triples — replaced each fold below.
        accum: list[list[float | int]] = [[0.0, 0, 0] for _ in range(n_bins)]
        for f in fills:
            outcome = settlement_by_ticker[f.intent.ticker]
            yes_observed = 1 if outcome == "yes" else 0
            idx = _bin_index(f.intent.model_probability)
            accum[idx][0] = float(accum[idx][0]) + f.intent.model_probability
            accum[idx][1] = int(accum[idx][1]) + yes_observed
            accum[idx][2] = int(accum[idx][2]) + 1

        out: list[CalibrationBin] = []
        for i in range(n_bins):
            sum_pred, sum_obs, n = accum[i]
            sum_pred_f = float(sum_pred)
            sum_obs_i = int(sum_obs)
            n_i = int(n)
            lo = i / n_bins
            hi = (i + 1) / n_bins
            if n_i == 0:
                out.append(CalibrationBin(
                    bin_lo=lo, bin_hi=hi, n_trades=0,
                    avg_predicted=None, avg_observed=None,
                    wilson_95_ci_lower=None, wilson_95_ci_upper=None,
                ))
                continue
            ci_lo, ci_hi = _wilson_ci(sum_obs_i, n_i)
            out.append(CalibrationBin(
                bin_lo=lo, bin_hi=hi, n_trades=n_i,
                avg_predicted=sum_pred_f / n_i,
                avg_observed=sum_obs_i / n_i,
                wilson_95_ci_lower=ci_lo,
                wilson_95_ci_upper=ci_hi,
            ))
        # Suppress unused-variable hint on agg.
        _ = agg
        return out

    live_fills = [
        f for f in settled_buys
        if f.classification is not None and f.classification.category == "live"
    ]
    all_fills = [
        f for f in settled_buys
        if f.classification is not None
        and f.classification.category in ("live", "shadow_only")
    ]
    return CalibrationResult(
        live=_build_bins(live_fills),
        shadow_or_live=_build_bins(all_fills),
    )


# ===== 4. compute_brier =====


@dataclass(frozen=True)
class BrierResult:
    """Brier score = mean((prob_of_payoff − did_payoff)²).

    Where ``prob_of_payoff`` is the model_probability for YES bets and
    1 − model_probability for NO bets — i.e. the model's stated
    probability that THIS particular contract pays off.

    ``naive_baseline`` = Brier of predicting the empirical payoff
    rate for every trade. The model "wins" if its Brier < naive's.

    ``brier_skill_score`` = 1 − (model_brier / naive_brier). Positive
    means model beats baseline. Range theoretically (−inf, 1].

    ``live_*`` and ``shadow_or_live_*`` parallels per the brief.
    Numbers ``None`` when the cohort is empty.

    ## How this lies

      - Brier is uninformative when all trades cluster at one
        probability — a model that always predicts 50% has Brier
        ≈ 0.25 regardless of accuracy.
      - Naive baseline is the trade-set's own empirical rate. On a
        small sample where the strategy got lucky, the naive
        baseline is also "lucky" — both numbers shift together and
        the skill score can look flat.
      - Brier on n < 30 trades is dominated by sampling noise. Don't
        compare two strategies on Brier without bootstrap CIs.
    """

    live_brier_score: float | None
    live_naive_baseline: float | None
    live_brier_skill_score: float | None
    live_n: int
    shadow_or_live_brier_score: float | None
    shadow_or_live_naive_baseline: float | None
    shadow_or_live_brier_skill_score: float | None
    shadow_or_live_n: int


def compute_brier(result: BacktestResult) -> BrierResult:
    """Brier score + skill score for live and (shadow+live) cohorts."""
    settlement_by_ticker = _settlement_index(result.settlements)
    settled_buys = _settled_buy_fills(result.fills, settlement_by_ticker)

    def _cohort_brier(fills: list[FillRecord]) -> tuple[
        float | None, float | None, float | None
    ]:
        if not fills:
            return (None, None, None)
        # prob_of_payoff per fill, did_payoff (1/0)
        p_payoff: list[float] = []
        did_payoff: list[int] = []
        for f in fills:
            outcome = settlement_by_ticker[f.intent.ticker]
            paid_off = _did_buy_pay_off(f.intent.side, outcome)
            if paid_off is None:
                continue  # void — should already be filtered, defensive
            if f.intent.side == "yes":
                p_payoff.append(f.intent.model_probability)
            else:
                p_payoff.append(1.0 - f.intent.model_probability)
            did_payoff.append(1 if paid_off else 0)
        if not did_payoff:
            return (None, None, None)
        n = len(did_payoff)
        # Model Brier
        brier = sum(
            (p - d) ** 2 for p, d in zip(p_payoff, did_payoff)
        ) / n
        # Naive baseline: predict empirical payoff rate for every trade
        rate = sum(did_payoff) / n
        naive = sum((rate - d) ** 2 for d in did_payoff) / n
        if naive == 0:
            # All trades had the same outcome — degenerate naive.
            skill = 0.0 if brier == 0 else float("-inf")
        else:
            skill = 1.0 - brier / naive
        return (brier, naive, skill)

    live_fills = [
        f for f in settled_buys
        if f.classification is not None and f.classification.category == "live"
    ]
    all_fills = [
        f for f in settled_buys
        if f.classification is not None
        and f.classification.category in ("live", "shadow_only")
    ]
    live_b, live_naive, live_skill = _cohort_brier(live_fills)
    all_b, all_naive, all_skill = _cohort_brier(all_fills)
    return BrierResult(
        live_brier_score=live_b,
        live_naive_baseline=live_naive,
        live_brier_skill_score=live_skill,
        live_n=len(live_fills),
        shadow_or_live_brier_score=all_b,
        shadow_or_live_naive_baseline=all_naive,
        shadow_or_live_brier_skill_score=all_skill,
        shadow_or_live_n=len(all_fills),
    )


# ===== 5. compute_hit_rate_by_edge =====


@dataclass(frozen=True)
class HitRateBucket:
    """Bucketed hit-rate for trades in an edge_pp range.

    ``win_rate`` = fraction of trades that paid off in this bucket.
    ``avg_realized_pnl_cents`` = mean per-trade realized P&L
    (settlement payout − cost basis − fee). Note the fee is included
    here, unlike the gross-only field on PnLResult — the per-trade
    summary is most useful net.

    ## How this lies

      - Tiny buckets (n=2) with win_rate=1.0 look thrilling. The
        Wilson 95% CI on n=2 successes is ~[0.34, 1.0]. Read the CI.
      - Edge is measured at intent time, not at fill time. A trade
        whose price drifts away between intent and fill records the
        intent-time edge, not the fill-time edge. For our pessimistic
        fill model this is fine (fill price = limit price = intent
        price), but a future optimistic model could create a
        discrepancy worth flagging.
    """

    edge_pp_lo: float
    edge_pp_hi: float
    n_trades: int
    win_rate: float | None
    avg_realized_pnl_cents: float | None
    wilson_95_ci_lower: float | None
    wilson_95_ci_upper: float | None


@dataclass(frozen=True)
class HitRateResult:
    """Edge buckets for live and (shadow + live) cohorts.

    Empty buckets are emitted with ``n_trades=0`` and CI fields
    ``None`` — a missing bucket is more honest than a silently
    omitted one.
    """

    live: list[HitRateBucket]
    shadow_or_live: list[HitRateBucket]


def compute_hit_rate_by_edge(result: BacktestResult) -> HitRateResult:
    """Edge-bucketed hit rate. See HitRateResult docstring."""
    settlement_by_ticker = _settlement_index(result.settlements)
    settled_buys = _settled_buy_fills(result.fills, settlement_by_ticker)

    def _bucket_idx(edge_pp: float) -> int | None:
        for i, (lo, hi) in enumerate(_DEFAULT_EDGE_BUCKETS):
            # Last bucket closed on right; others half-open.
            if i == len(_DEFAULT_EDGE_BUCKETS) - 1:
                if lo <= edge_pp <= hi:
                    return i
            else:
                if lo <= edge_pp < hi:
                    return i
        return None  # Negative edge or above max — not bucketed

    def _build_buckets(fills: list[FillRecord]) -> list[HitRateBucket]:
        # bucket index → list of (paid_off, realized_pnl_cents)
        per_bucket: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for f in fills:
            if f.classification is None:
                continue
            edge = f.classification.edge_pp
            idx = _bucket_idx(edge)
            if idx is None:
                continue
            outcome = settlement_by_ticker[f.intent.ticker]
            paid = _did_buy_pay_off(f.intent.side, outcome)
            if paid is None:
                continue
            # Realized P&L for this individual buy fill, assuming held
            # to settlement (see module docstring for attribution rule).
            settlement_value = (
                100 if paid else 0
            )
            cost = (
                f.fill.fill_price_cents * f.fill.filled_contracts
            )
            payout = settlement_value * f.fill.filled_contracts
            realized = payout - cost - f.fee_cents
            per_bucket[idx].append((1 if paid else 0, realized))

        out: list[HitRateBucket] = []
        for i, (lo, hi) in enumerate(_DEFAULT_EDGE_BUCKETS):
            entries = per_bucket.get(i, [])
            n = len(entries)
            if n == 0:
                out.append(HitRateBucket(
                    edge_pp_lo=lo, edge_pp_hi=hi, n_trades=0,
                    win_rate=None, avg_realized_pnl_cents=None,
                    wilson_95_ci_lower=None, wilson_95_ci_upper=None,
                ))
                continue
            wins = sum(p for p, _ in entries)
            avg_pnl = sum(r for _, r in entries) / n
            ci_lo, ci_hi = _wilson_ci(wins, n)
            out.append(HitRateBucket(
                edge_pp_lo=lo, edge_pp_hi=hi, n_trades=n,
                win_rate=wins / n,
                avg_realized_pnl_cents=avg_pnl,
                wilson_95_ci_lower=ci_lo,
                wilson_95_ci_upper=ci_hi,
            ))
        return out

    live_fills = [
        f for f in settled_buys
        if f.classification is not None and f.classification.category == "live"
    ]
    all_fills = [
        f for f in settled_buys
        if f.classification is not None
        and f.classification.category in ("live", "shadow_only")
    ]
    return HitRateResult(
        live=_build_buckets(live_fills),
        shadow_or_live=_build_buckets(all_fills),
    )


# ===== 6. compute_max_drawdown =====


@dataclass(frozen=True)
class DrawdownPoint:
    """One sample on the cumulative net realized P&L curve."""

    timestamp_ms: int
    net_realized_pnl_cents: int


@dataclass(frozen=True)
class DrawdownResult:
    """Peak-to-trough drawdown analysis on the realized-P&L curve.

    ``curve``: chronologically ordered samples; one per fill or
    settlement event.

    ``max_drawdown_cents``: the largest peak-to-trough drop. Always
    non-negative.

    ``max_drawdown_pct_of_peak``: ``max_drawdown_cents / peak_cents``.
    ``None`` when ``peak_cents <= 0`` (a strategy that never made it
    above water has no meaningful "% of peak").

    ## How this lies

      - On a backtest with no fills, the curve is empty and the
        drawdown is 0 with peak=0. That's mathematically correct
        but uninformative — interpret only when ``len(curve) > 0``.
      - The curve is realized-only: open positions at end of
        backtest are NOT marked-to-market into the curve. A strategy
        with a single conviction position carried to settlement
        looks flat at zero until the very last point, then jumps
        — the apparent "no drawdown" is hiding embedded MTM risk
        through the run.
      - Fees are applied to the curve at fill time (not at close
        time). That's why ``net_realized_pnl_cents`` typically dips
        slightly negative on every buy and recovers on settlement.
    """

    curve: list[DrawdownPoint]
    max_drawdown_cents: int
    max_drawdown_pct_of_peak: float | None
    peak_cents: int
    trough_cents: int


def compute_max_drawdown(result: BacktestResult) -> DrawdownResult:
    """Cumulative net realized P&L curve + max drawdown.

    Uses the (cash + sum_open_cost_basis − bankroll_initial)
    formulation: realized P&L is the difference between current
    "money + cost we've laid out" and starting bankroll. Fees show
    up as immediate negative deltas at fill time; settlements show
    up as the unwind of cost basis combined with the payout.
    """
    bankroll_initial = result.config.bankroll_cents
    cash = bankroll_initial
    cb_state: dict[tuple[str, Side], tuple[int, int]] = {}
    # Build event list with stable secondary keys for determinism.
    events: list[tuple[int, str, int, object]] = []
    for f in result.fills:
        events.append((
            f.fill.fill_at_ms, "fill", f.fill.fill_event_id, f
        ))
    for s in result.settlements:
        # Settlements use a synthetic event_id of 0 since they don't
        # carry one — they're tied to a moment, not a tape entry.
        events.append((s.settled_at_ms, "settlement", 0, s))
    # Sort: timestamp, then "fill" before "settlement" alphabetically
    # (so fills landing at exactly the settlement instant get applied
    # before the settlement closes their position), then secondary id.
    events.sort(key=lambda e: (e[0], e[1], e[2]))

    curve: list[DrawdownPoint] = []
    for ts, kind, _eid, rec in events:
        if kind == "fill":
            f_rec: FillRecord = rec  # type: ignore[assignment]
            key = (f_rec.intent.ticker, f_rec.intent.side)
            if f_rec.intent.direction == "buy":
                buy_outlay = (
                    f_rec.fill.fill_price_cents
                    * f_rec.fill.filled_contracts
                )
                cash -= buy_outlay + f_rec.fee_cents
                existing = cb_state.get(key, (0, 0))
                cb_state[key] = (
                    existing[0] + f_rec.fill.filled_contracts,
                    existing[1] + buy_outlay,
                )
            else:  # sell
                proceeds = (
                    f_rec.fill.fill_price_cents
                    * f_rec.fill.filled_contracts
                )
                cash += proceeds - f_rec.fee_cents
                existing_c, existing_b = cb_state.get(key, (0, 0))
                if existing_c > 0:
                    portion = (
                        existing_b * f_rec.fill.filled_contracts
                        // existing_c
                    )
                    cb_state[key] = (
                        existing_c - f_rec.fill.filled_contracts,
                        existing_b - portion,
                    )
        else:  # settlement
            s_rec: SettlementRecord = rec  # type: ignore[assignment]
            key = (s_rec.ticker, s_rec.side)
            payout = (
                s_rec.cost_basis_cents
                if s_rec.settlement_result == "void"
                else s_rec.contracts * s_rec.settlement_value_cents
            )
            cash += payout
            cb_state.pop(key, None)
        cb_open = sum(b for _, b in cb_state.values())
        net_realized = (cash + cb_open) - bankroll_initial
        curve.append(DrawdownPoint(
            timestamp_ms=ts,
            net_realized_pnl_cents=net_realized,
        ))

    if not curve:
        return DrawdownResult(
            curve=[],
            max_drawdown_cents=0,
            max_drawdown_pct_of_peak=None,
            peak_cents=0,
            trough_cents=0,
        )

    peak = max(p.net_realized_pnl_cents for p in curve)
    trough = min(p.net_realized_pnl_cents for p in curve)
    max_dd = 0
    running_peak = curve[0].net_realized_pnl_cents
    for p in curve:
        if p.net_realized_pnl_cents > running_peak:
            running_peak = p.net_realized_pnl_cents
        dd = running_peak - p.net_realized_pnl_cents
        if dd > max_dd:
            max_dd = dd
    pct = max_dd / peak if peak > 0 else None
    return DrawdownResult(
        curve=curve,
        max_drawdown_cents=max_dd,
        max_drawdown_pct_of_peak=pct,
        peak_cents=peak,
        trough_cents=trough,
    )


# ===== helpers used internally =====


def _walk_realized_pnl_per_event(
    result: BacktestResult,
) -> tuple[int, list[tuple[int, str, int, int]]]:
    """Replay events to produce (final_realized_pnl, per-event deltas).

    Returns (final_pnl, [(timestamp_ms, kind, event_id, delta_cents)]).
    Currently only used for an internal cross-check in compute_pnl;
    exposed here for reuse if needed.
    """
    bankroll_initial = result.config.bankroll_cents
    cash = bankroll_initial
    cb_state: dict[tuple[str, Side], tuple[int, int]] = {}
    deltas: list[tuple[int, str, int, int]] = []
    events: list[tuple[int, str, int, object]] = []
    for f in result.fills:
        events.append((
            f.fill.fill_at_ms, "fill", f.fill.fill_event_id, f
        ))
    for s in result.settlements:
        events.append((s.settled_at_ms, "settlement", 0, s))
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    last_realized = 0
    for ts, kind, eid, rec in events:
        if kind == "fill":
            f_rec: FillRecord = rec  # type: ignore[assignment]
            key = (f_rec.intent.ticker, f_rec.intent.side)
            if f_rec.intent.direction == "buy":
                buy_outlay = (
                    f_rec.fill.fill_price_cents
                    * f_rec.fill.filled_contracts
                )
                cash -= buy_outlay + f_rec.fee_cents
                existing = cb_state.get(key, (0, 0))
                cb_state[key] = (
                    existing[0] + f_rec.fill.filled_contracts,
                    existing[1] + buy_outlay,
                )
            else:
                proceeds = (
                    f_rec.fill.fill_price_cents
                    * f_rec.fill.filled_contracts
                )
                cash += proceeds - f_rec.fee_cents
                existing_c, existing_b = cb_state.get(key, (0, 0))
                if existing_c > 0:
                    portion = (
                        existing_b * f_rec.fill.filled_contracts
                        // existing_c
                    )
                    cb_state[key] = (
                        existing_c - f_rec.fill.filled_contracts,
                        existing_b - portion,
                    )
        else:
            s_rec: SettlementRecord = rec  # type: ignore[assignment]
            key = (s_rec.ticker, s_rec.side)
            payout = (
                s_rec.cost_basis_cents
                if s_rec.settlement_result == "void"
                else s_rec.contracts * s_rec.settlement_value_cents
            )
            cash += payout
            cb_state.pop(key, None)
        cb_open = sum(b for _, b in cb_state.values())
        net_realized = (cash + cb_open) - bankroll_initial
        deltas.append((ts, kind, eid, net_realized - last_realized))
        last_realized = net_realized
    return last_realized, deltas
