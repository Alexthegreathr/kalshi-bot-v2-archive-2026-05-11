"""Replay layer: reconstruct MarketState and ForecastState from the
historical SQLite databases.

## Scope (Phase 3a, per design Q4)

Top-of-book + last trade per watchlist ticker. Full L2 reconstruction
from ``orderbook_delta`` events is deferred to a future phase — see
TECHDEBT.md "MarketState in backtest harness is top-of-book only".

Sources used:
  - ``ticker`` channel: ``msg.yes_bid_dollars``, ``msg.yes_ask_dollars``
                        (and a derived last-trade hint, but we trust
                        the ``trade`` channel for fills).
  - ``trade`` channel:  ``msg.yes_price_dollars``, ``msg.count_fp``,
                        ``msg.taker_side`` — used by the fill simulator
                        in step 6.
  - ``orderbook_delta`` and ``orderbook_snapshot`` payloads: ignored
                        (we'd reconstruct full L2 from these).

## Determinism

Two events with the same ``received_at`` are tie-broken by ``id``
(events.id is a monotonically increasing autoincrement primary key).
This sort is stable and deterministic across runs. The same applies
to forecasts (forecasts.id).

Strict-less-than: ``market_state_at`` and ``forecast_state_at`` apply
events with ``ts < now_ms``. Equal-to-now is excluded — that's the
lookahead invariant the harness checks downstream.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

from kalshi_bot.strategy import (
    ForecastKey,
    ForecastState,
    MarketState,
    TickerSnapshot,
)


# ===== row-shaped dataclasses =====


@dataclass(frozen=True)
class TickerUpdate:
    """One ``ticker`` channel event, parsed."""

    received_at_ms: int
    event_id: int
    ticker: str
    yes_bid_cents: int | None
    yes_ask_cents: int | None


@dataclass(frozen=True)
class TradeEvent:
    """One ``trade`` channel event, parsed.

    ``contracts_fp`` is kept as ``Decimal`` because Kalshi reports
    fractional sizes (count_fp). Fill quantities downstream are
    rounded to ``int`` only when crossing into the integer-cent
    money path.
    """

    received_at_ms: int
    event_id: int
    ticker: str
    yes_price_cents: int
    contracts_fp: Decimal
    taker_side: str  # "yes" or "no"


@dataclass(frozen=True)
class ForecastRow:
    fetched_at_ms: int
    row_id: int
    model: str
    target_date: str
    target_hour: int | None
    variable: str
    value: float
    effective_lead_time_hours: int | None = None


# ===== loaders =====


def load_market_data(
    *,
    events_db: Path,
    watchlist: list[str],
    start_ms: int,
    end_ms: int,
) -> tuple[list[TickerUpdate], list[TradeEvent]]:
    """Read ticker + trade events for ``watchlist`` tickers in
    ``[start_ms, end_ms]`` (both inclusive).

    Returns two parallel lists, each pre-sorted by
    ``(received_at_ms, event_id)`` for deterministic replay.

    Channels other than ``ticker`` and ``trade`` are not loaded —
    Phase 3a doesn't need orderbook_delta or orderbook_snapshot for
    state reconstruction.
    """
    if not watchlist:
        return [], []
    if not events_db.exists():
        raise FileNotFoundError(f"events DB not found: {events_db}")
    placeholders = ",".join("?" * len(watchlist))
    ticker_updates: list[TickerUpdate] = []
    trade_events: list[TradeEvent] = []
    uri = f"file:{events_db}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        rows = conn.execute(
            f"""
            SELECT id, channel, ticker, payload_json, received_at
            FROM events
            WHERE channel IN ('ticker', 'trade')
              AND ticker IN ({placeholders})
              AND received_at BETWEEN ? AND ?
            ORDER BY received_at, id
            """,
            (*watchlist, start_ms, end_ms),
        )
        for ev_id, channel, ticker, payload_json, received_at in rows:
            try:
                payload = json.loads(payload_json)
            except (TypeError, ValueError):
                continue
            msg = (payload or {}).get("msg") or {}
            if channel == "ticker":
                yb = _dollars_str_to_cents(msg.get("yes_bid_dollars"))
                ya = _dollars_str_to_cents(msg.get("yes_ask_dollars"))
                ticker_updates.append(
                    TickerUpdate(
                        received_at_ms=int(received_at),
                        event_id=int(ev_id),
                        ticker=ticker,
                        yes_bid_cents=yb,
                        yes_ask_cents=ya,
                    )
                )
            elif channel == "trade":
                price = _dollars_str_to_cents(msg.get("yes_price_dollars"))
                if price is None:
                    continue
                count_str = msg.get("count_fp")
                try:
                    contracts_fp = Decimal(str(count_str))
                except Exception:  # noqa: BLE001
                    continue
                taker_side = msg.get("taker_side") or ""
                if taker_side not in ("yes", "no"):
                    continue
                trade_events.append(
                    TradeEvent(
                        received_at_ms=int(received_at),
                        event_id=int(ev_id),
                        ticker=ticker,
                        yes_price_cents=price,
                        contracts_fp=contracts_fp,
                        taker_side=taker_side,
                    )
                )
    return ticker_updates, trade_events


def load_forecast_rows(
    *,
    forecasts_db: Path,
    start_ms: int,
    end_ms: int,
) -> list[ForecastRow]:
    """Read all forecast rows with ``fetched_at`` in ``[start_ms, end_ms]``.

    Returned in ``(fetched_at_ms, row_id)`` order.
    """
    if not forecasts_db.exists():
        raise FileNotFoundError(f"forecasts DB not found: {forecasts_db}")
    out: list[ForecastRow] = []
    uri = f"file:{forecasts_db}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        # Defence in depth: detect whether the schema includes
        # effective_lead_time_hours so this loader keeps working
        # against pre-Phase-3c-iii fixtures (where the column does
        # not exist). When absent, we set the field to None on every
        # row — the harness still works, it just doesn't have lead
        # times to surface.
        cols = {row[1] for row in conn.execute("PRAGMA table_info(forecasts)")}
        has_lead = "effective_lead_time_hours" in cols
        sql = (
            """
            SELECT id, fetched_at, model, target_date, target_hour,
                   variable, value, effective_lead_time_hours
            FROM forecasts
            WHERE fetched_at BETWEEN ? AND ?
            ORDER BY fetched_at, id
            """
            if has_lead else
            """
            SELECT id, fetched_at, model, target_date, target_hour,
                   variable, value
            FROM forecasts
            WHERE fetched_at BETWEEN ? AND ?
            ORDER BY fetched_at, id
            """
        )
        rows = conn.execute(sql, (start_ms, end_ms))
        for r in rows:
            lead: int | None = None
            if has_lead and r[7] is not None:
                lead = int(r[7])
            out.append(
                ForecastRow(
                    row_id=int(r[0]),
                    fetched_at_ms=int(r[1]),
                    model=str(r[2]),
                    target_date=str(r[3]),
                    target_hour=None if r[4] is None else int(r[4]),
                    variable=str(r[5]),
                    value=float(r[6]),
                    effective_lead_time_hours=lead,
                )
            )
    return out


# ===== state reducers =====


def market_state_at(
    ticker_updates: Iterable[TickerUpdate],
    trade_events: Iterable[TradeEvent],
    *,
    watchlist: list[str],
    now_ms: int,
) -> MarketState:
    """Build a ``MarketState`` representing top-of-book + last trade
    for each watchlist ticker, applying every event with
    ``received_at_ms < now_ms`` (strict).

    Events at exactly ``now_ms`` are excluded — that's the lookahead
    invariant. ``TickContext.__post_init__`` enforces it again as
    defence in depth.
    """
    # Per-ticker accumulators
    bid: dict[str, int | None] = {t: None for t in watchlist}
    ask: dict[str, int | None] = {t: None for t in watchlist}
    last_price: dict[str, int | None] = {t: None for t in watchlist}
    last_trade_at: dict[str, int | None] = {t: None for t in watchlist}
    snapshot_at: dict[str, int] = {t: 0 for t in watchlist}

    for u in sorted(ticker_updates, key=_sort_ticker):
        if u.received_at_ms >= now_ms:
            break
        if u.ticker not in bid:
            continue
        bid[u.ticker] = u.yes_bid_cents
        ask[u.ticker] = u.yes_ask_cents
        snapshot_at[u.ticker] = u.received_at_ms

    for t in sorted(trade_events, key=_sort_trade):
        if t.received_at_ms >= now_ms:
            break
        if t.ticker not in last_price:
            continue
        last_price[t.ticker] = t.yes_price_cents
        last_trade_at[t.ticker] = t.received_at_ms
        if t.received_at_ms > snapshot_at[t.ticker]:
            snapshot_at[t.ticker] = t.received_at_ms

    snapshots: dict[str, TickerSnapshot] = {}
    for t in watchlist:
        if snapshot_at[t] == 0:
            # No data observed for this ticker yet — omit from MarketState.
            continue
        snapshots[t] = TickerSnapshot(
            ticker=t,
            yes_bid_cents=bid[t],
            yes_ask_cents=ask[t],
            last_trade_price_cents=last_price[t],
            last_trade_at_ms=last_trade_at[t],
            snapshot_at_ms=snapshot_at[t],
        )
    return MarketState(snapshots=snapshots)


def forecast_state_at(
    rows: Iterable[ForecastRow],
    *,
    now_ms: int,
) -> ForecastState:
    """Build a ``ForecastState`` keeping the most recent value per
    ``(model, target_date, target_hour, variable)`` key, restricted
    to rows with ``fetched_at_ms < now_ms`` (strict).

    Lead time is carried in ``ForecastState.lead_times`` from the
    same row that wins the (fetched_at, row_id) tiebreak — i.e. the
    lead time of the most-recent fetch for each key.
    """
    # Tuple stores (fetched_at_ms, row_id, value, lead) so ties are
    # broken by id and the winning row's lead travels with its value.
    keep: dict[
        ForecastKey, tuple[int, int, float, int | None]
    ] = {}
    for r in rows:
        if r.fetched_at_ms >= now_ms:
            continue
        key: ForecastKey = (r.model, r.target_date, r.target_hour, r.variable)
        existing = keep.get(key)
        candidate = (
            r.fetched_at_ms, r.row_id, r.value, r.effective_lead_time_hours,
        )
        # Compare on (fetched_at, row_id) only so the value/lead don't
        # affect which row wins.
        if existing is None or candidate[:2] > existing[:2]:
            keep[key] = candidate
    forecasts: dict[ForecastKey, float] = {k: v[2] for k, v in keep.items()}
    lead_times: dict[ForecastKey, int | None] = {
        k: v[3] for k, v in keep.items()
    }
    latest = max((v[0] for v in keep.values()), default=None)
    return ForecastState(
        forecasts=forecasts,
        lead_times=lead_times,
        latest_fetched_at_ms=latest,
    )


# ===== helpers =====


def _dollars_str_to_cents(value: Any) -> int | None:
    """Convert Kalshi's dollar-string format ("0.4100") to integer cents.

    Returns ``None`` for missing values, malformed strings, or "no
    resting order" sentinels (0¢ on bid, 100¢ on ask, anything outside
    [1, 99]).
    """
    if value is None or value == "":
        return None
    try:
        cents = int((Decimal(str(value)) * Decimal(100)).quantize(Decimal("1")))
    except Exception:  # noqa: BLE001 — bad payload, drop quietly
        return None
    if not (1 <= cents <= 99):
        return None
    return cents


def _sort_ticker(u: TickerUpdate) -> tuple[int, int]:
    return u.received_at_ms, u.event_id


def _sort_trade(t: TradeEvent) -> tuple[int, int]:
    return t.received_at_ms, t.event_id
