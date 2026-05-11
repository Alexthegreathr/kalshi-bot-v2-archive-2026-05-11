"""Market-price-baseline analysis for the Phase 3d ensemble strategy.

The Phase 3d climate-baseline calibration produced an Outcome 1
verdict against a synthetic ±15°F contract universe. That measures
forecast-vs-observation skill, not whether the model has edge over
Kalshi market prices. This module fills that gap: for each
``(date, ticker)`` where we have

  - forecast data at the canonical 13:00 ET evaluation moment,
  - reconstructable market book at 13:00 ET, and
  - a settlement record,

we compute the model's YES probability and the market's mid-price,
score both against the actual settlement, and surface a per-row
table plus aggregate Brier numbers.

We deliberately do **not** bootstrap CIs: the available sample is a
handful of (date, ticker) pairs, far below the threshold where
bootstrap CIs would be informative. Reporting CIs at this N would
be false rigour. The output is descriptive — interpretation is
manual.

The 13:00 ET moment is the canonical evaluation timestamp locked in
the Phase 3d Q&A round (Q5): after the latest morning forecast
fetches have landed, an hour before the strategy's hard cutoff at
14:00 ET. Forecast and market state are both reconstructed with
strictly-less-than ``< 13:00:00 ET`` to preserve the lookahead
discipline.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Final, Literal, Sequence
from zoneinfo import ZoneInfo

from kalshi_bot.backtest.replay import (
    load_market_data,
    market_state_at,
)
from kalshi_bot.calibration.contracts import (
    range_yes,
    threshold_yes,
)
from kalshi_bot.ensemble import (
    canonicalize_members,
    contract_probability,
    ensemble_mean,
    ensemble_sigma,
    parse_ticker,
)


_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
_DAILY_HIGH_VARIABLE: Final[str] = "temperature_2m_max"
_MIN_CANONICAL_MEMBERS: Final[int] = 2


ExclusionReason = Literal[
    "no_book_at_eval",
    "no_bid_at_eval",
    "no_ask_at_eval",
    "insufficient_members",
    "no_forecasts_at_eval",
]


@dataclass(frozen=True)
class PerRowResult:
    """One settled (date, ticker) data point.

    ``model_p`` and ``market_mid`` are both probabilities in [0, 1];
    ``settlement`` is 0 (NO) or 1 (YES). ``model_brier`` is
    ``(model_p - settlement) ** 2``; ``market_brier`` likewise.
    ``model_minus_market`` is the directional gap in probability
    space, useful for the qualitative summary.
    """

    target_date: date
    ticker: str
    contract_lo: int | None
    contract_hi: int | None
    model_p: float
    market_mid: float
    settlement: int
    model_brier: float
    market_brier: float
    model_minus_market: float


@dataclass(frozen=True)
class ExcludedRow:
    """A settled (date, ticker) we couldn't score.

    Reports surface these so the operator sees why specific rows
    didn't make it into the aggregate metrics — silently dropping
    them would understate the data we don't have.
    """

    target_date: date
    ticker: str
    reason: ExclusionReason


@dataclass(frozen=True)
class MarketBaselineResult:
    """Aggregate output for the report.

    ``rows`` is the per-row table; ``excluded`` is the list of
    ``ExcludedRow``s. Aggregate Brier numbers are computed over
    ``rows`` only — excluded entries don't bias either side.
    """

    rows: tuple[PerRowResult, ...]
    excluded: tuple[ExcludedRow, ...]
    brier_model: float
    brier_market: float
    bss_model_vs_market: float
    n_rows: int
    n_excluded: int


# ===== eval moment =====


def ny_eval_moment_ms(
    *, target_date: date, hour: int = 13, minute: int = 0,
) -> int:
    """Return the unix-ms epoch for ``hour:minute`` America/New_York
    on ``target_date``.

    The default 13:00 ET matches Q5's locked evaluation moment.
    DST is handled by ``zoneinfo``; April 26 2026 is in EDT so the
    UTC offset is -04:00.
    """
    dt = datetime(
        target_date.year, target_date.month, target_date.day,
        hour, minute, tzinfo=_NY_TZ,
    )
    return int(dt.timestamp() * 1000)


# ===== single-row pipeline =====


def analyze_settled_ticker(
    *,
    ticker: str,
    target_date: date,
    base_sigma_f: float,
    k: float,
    forecasts_db: Path,
    events_db: Path,
    settlements_db: Path,
    eval_hour_ny: int = 13,
) -> PerRowResult | ExcludedRow:
    """Score one settled ticker against forecast and market at 13 ET.

    Returns:
      - ``PerRowResult`` if forecast, book, and settlement are all
        available and the canonical ensemble has >= 2 members.
      - ``ExcludedRow`` if forecast is missing, the market book has
        no bid or no ask at the eval moment, or fewer than 2
        canonical members are available.

    Raises:
      - ``ValueError`` if the settlement record is missing for an
        in-scope (date, ticker). Per the brief: "settlement record
        missing → fail loudly, not silently exclude". Callers that
        want to filter by settlement availability should query
        ``settlements_db`` first.
    """
    settlement = _lookup_settlement(
        ticker=ticker, settlements_db=settlements_db,
    )
    if settlement is None:
        raise ValueError(
            f"settlement record missing for {ticker!r} on "
            f"{target_date.isoformat()} — refusing to silently exclude"
        )
    eval_ms = ny_eval_moment_ms(
        target_date=target_date, hour=eval_hour_ny,
    )
    raw_members = _read_forecast_members(
        forecasts_db=forecasts_db,
        target_date=target_date,
        before_ms=eval_ms,
    )
    canonical = canonicalize_members(raw_members)
    if len(canonical) < _MIN_CANONICAL_MEMBERS:
        return ExcludedRow(
            target_date=target_date, ticker=ticker,
            reason=(
                "no_forecasts_at_eval"
                if not canonical else "insufficient_members"
            ),
        )

    spec = parse_ticker(ticker)
    member_values = list(canonical.values())
    mu = ensemble_mean(member_values)
    sigma = ensemble_sigma(
        base_sigma_f=base_sigma_f, k=k,
        member_values_f=member_values,
    )
    model_p = contract_probability(spec, mu_f=mu, sigma_f=sigma)

    bid_cents, ask_cents = _book_at(
        events_db=events_db, ticker=ticker, eval_ms=eval_ms,
    )
    if bid_cents is None and ask_cents is None:
        return ExcludedRow(
            target_date=target_date, ticker=ticker,
            reason="no_book_at_eval",
        )
    if bid_cents is None:
        return ExcludedRow(
            target_date=target_date, ticker=ticker,
            reason="no_bid_at_eval",
        )
    if ask_cents is None:
        return ExcludedRow(
            target_date=target_date, ticker=ticker,
            reason="no_ask_at_eval",
        )

    market_mid_cents = (bid_cents + ask_cents) // 2
    market_mid = market_mid_cents / 100.0
    settlement_int = 1 if settlement == "yes" else 0
    model_brier = (model_p - settlement_int) ** 2
    market_brier = (market_mid - settlement_int) ** 2
    return PerRowResult(
        target_date=target_date,
        ticker=ticker,
        contract_lo=spec.lo_f if spec.kind == "range" else None,
        contract_hi=spec.hi_f if spec.kind == "range" else (
            spec.threshold_f if spec.kind == "threshold" else None
        ),
        model_p=model_p,
        market_mid=market_mid,
        settlement=settlement_int,
        model_brier=model_brier,
        market_brier=market_brier,
        model_minus_market=model_p - market_mid,
    )


# ===== aggregate pipeline =====


def compute_market_baseline(
    *,
    base_sigma_f: float,
    k: float,
    forecasts_db: Path,
    events_db: Path,
    settlements_db: Path,
    series: str = "KXHIGHNY",
    eval_hour_ny: int = 13,
) -> MarketBaselineResult:
    """Iterate over all settled tickers in ``series``, score each
    against forecast + market at 13 ET, aggregate.

    Settled-but-out-of-scope tickers (those without forecast or
    market data) appear in ``excluded`` with the appropriate reason.
    """
    candidates = _list_settled_tickers(
        settlements_db=settlements_db, series=series,
    )
    rows: list[PerRowResult] = []
    excluded: list[ExcludedRow] = []
    for ticker, _result in candidates:
        target_date = parse_ticker(ticker).settlement_date
        outcome = analyze_settled_ticker(
            ticker=ticker,
            target_date=target_date,
            base_sigma_f=base_sigma_f,
            k=k,
            forecasts_db=forecasts_db,
            events_db=events_db,
            settlements_db=settlements_db,
            eval_hour_ny=eval_hour_ny,
        )
        if isinstance(outcome, PerRowResult):
            rows.append(outcome)
        else:
            excluded.append(outcome)
    rows_sorted = sorted(rows, key=lambda r: (r.target_date, r.ticker))
    excluded_sorted = sorted(excluded, key=lambda r: (r.target_date, r.ticker))
    if not rows_sorted:
        return MarketBaselineResult(
            rows=(),
            excluded=tuple(excluded_sorted),
            brier_model=0.0,
            brier_market=0.0,
            bss_model_vs_market=0.0,
            n_rows=0,
            n_excluded=len(excluded_sorted),
        )
    brier_model = sum(r.model_brier for r in rows_sorted) / len(rows_sorted)
    brier_market = sum(r.market_brier for r in rows_sorted) / len(rows_sorted)
    if brier_market <= 0.0:
        bss = 0.0
    else:
        bss = 1.0 - brier_model / brier_market
    return MarketBaselineResult(
        rows=tuple(rows_sorted),
        excluded=tuple(excluded_sorted),
        brier_model=brier_model,
        brier_market=brier_market,
        bss_model_vs_market=bss,
        n_rows=len(rows_sorted),
        n_excluded=len(excluded_sorted),
    )


# ===== private helpers =====


def _lookup_settlement(
    *, ticker: str, settlements_db: Path,
) -> str | None:
    if not settlements_db.exists():
        raise FileNotFoundError(
            f"settlements DB not found: {settlements_db}"
        )
    uri = f"file:{settlements_db}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        row = conn.execute(
            "SELECT result FROM settlements WHERE ticker = ?",
            (ticker,),
        ).fetchone()
    if row is None:
        return None
    return str(row[0])


def _list_settled_tickers(
    *, settlements_db: Path, series: str,
) -> list[tuple[str, str]]:
    if not settlements_db.exists():
        raise FileNotFoundError(
            f"settlements DB not found: {settlements_db}"
        )
    uri = f"file:{settlements_db}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        rows = conn.execute(
            "SELECT ticker, result FROM settlements "
            "WHERE series = ? ORDER BY ticker",
            (series,),
        ).fetchall()
    return [(str(t), str(r)) for t, r in rows]


def _read_forecast_members(
    *,
    forecasts_db: Path,
    target_date: date,
    before_ms: int,
) -> dict[str, float]:
    """Return ``{model: most_recent_value}`` for daily-max forecasts
    on ``target_date`` whose ``fetched_at < before_ms``.

    Uses the strict-less-than rule the replay layer enforces, so
    forecasts fetched at exactly ``before_ms`` are excluded — same
    lookahead discipline as the strategy runtime.
    """
    if not forecasts_db.exists():
        raise FileNotFoundError(f"forecasts DB not found: {forecasts_db}")
    uri = f"file:{forecasts_db}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        rows = conn.execute(
            """
            SELECT model, value, fetched_at
            FROM forecasts
            WHERE target_date = ?
              AND target_hour IS NULL
              AND variable = ?
              AND fetched_at < ?
            ORDER BY fetched_at ASC, id ASC
            """,
            (target_date.isoformat(), _DAILY_HIGH_VARIABLE, before_ms),
        ).fetchall()
    out: dict[str, float] = {}
    # Last-write wins per model, matching the strategy runtime's
    # "most recent fetch per key" rule.
    for model, value, _fetched_at in rows:
        out[str(model)] = float(value)
    return out


def _book_at(
    *,
    events_db: Path,
    ticker: str,
    eval_ms: int,
) -> tuple[int | None, int | None]:
    """Reconstruct top-of-book ``(bid_cents, ask_cents)`` at strictly-
    less-than ``eval_ms`` for one ticker.

    Returns ``(None, None)`` if no ticker-channel update has landed
    yet. Returns one ``None`` if the latest update has only one
    side of the book (Kalshi sometimes signals "no resting order"
    by omitting the side).
    """
    ticker_updates, _trades = load_market_data(
        events_db=events_db,
        watchlist=[ticker],
        start_ms=0,
        end_ms=eval_ms,
    )
    state = market_state_at(
        ticker_updates,
        [],  # trades not used for mid-price
        watchlist=[ticker],
        now_ms=eval_ms,
    )
    snap = state.snapshots.get(ticker)
    if snap is None:
        return (None, None)
    return (snap.yes_bid_cents, snap.yes_ask_cents)


__all__ = [
    "ExcludedRow",
    "MarketBaselineResult",
    "PerRowResult",
    "analyze_settled_ticker",
    "compute_market_baseline",
    "ny_eval_moment_ms",
]
