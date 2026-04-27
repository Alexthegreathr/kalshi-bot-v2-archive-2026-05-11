"""Settlement cache: ground-truth settlement results for backtest tickers.

The backtest needs to know how each ticker resolved (YES / NO / VOID).
Live tape doesn't push the result over WS, so we pull it via REST as a
pre-flight step and cache it locally in
``data/settlements_<env>.db``. The harness refuses to backtest a
window that contains a settled ticker with no cached record — silent
exclusion would let an inconvenient ticker disappear from a backtest
without anyone noticing.

## Why pre-flight, not on-demand

  - Backtests stay reproducible: the cache is stable input, no live
    network at backtest time.
  - The operator must consciously claim "I have settlement truth on
    these tickers" by running ``scripts/fetch_settlements.py`` before
    the backtest. Forgetting fails loud.
  - Re-runs are fast — no Kalshi API roundtrip per ticker per run.

## settled_at_ms

Kalshi's API doesn't expose the exact instant a market was settled;
it does expose ``close_time`` and ``settlement_timer_seconds``. We
use ``close_time + settlement_timer_seconds * 1000`` as a reasonable
proxy and document this in the cache (the ``source`` field carries
"kalshi_rest_v2_close+timer" so a future audit knows where the
timestamp came from).

## Schema

::

  CREATE TABLE settlements (
      ticker          TEXT PRIMARY KEY,
      series          TEXT NOT NULL,
      settled_at_ms   INTEGER NOT NULL,
      result          TEXT NOT NULL,    -- 'yes' / 'no' / 'void'
      fetched_at_ms   INTEGER NOT NULL,
      source          TEXT NOT NULL
  );
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

SettlementResult = Literal["yes", "no", "void"]
_VALID_RESULTS: Final[frozenset[str]] = frozenset({"yes", "no", "void"})

_VALID_ENVS: Final[frozenset[str]] = frozenset({"prod", "demo"})


class SettlementMissingError(LookupError):
    """Raised when one or more requested tickers are absent from the
    settlements cache. The harness fails loud on this rather than
    silently excluding the affected fills from metrics."""


@dataclass(frozen=True)
class Settlement:
    """One ticker's authoritative settlement record."""

    ticker: str
    series: str
    settled_at_ms: int
    result: SettlementResult
    fetched_at_ms: int
    source: str

    def __post_init__(self) -> None:
        if not self.ticker:
            raise ValueError("ticker must be non-empty")
        if not self.series:
            raise ValueError("series must be non-empty")
        if self.result not in _VALID_RESULTS:
            raise ValueError(
                f"result must be one of {sorted(_VALID_RESULTS)}, "
                f"got {self.result!r}"
            )
        if self.settled_at_ms < 0:
            raise ValueError(
                f"settled_at_ms must be >= 0, got {self.settled_at_ms}"
            )
        if self.fetched_at_ms < 0:
            raise ValueError(
                f"fetched_at_ms must be >= 0, got {self.fetched_at_ms}"
            )

    @property
    def settlement_value_cents(self) -> int:
        """Per-contract settlement payout for a YES holder, in cents.

        - YES result → 100 cents (YES contracts pay $1)
        - NO result  → 0 cents
        - VOID       → entry price returned (caller handles); we surface
                       0 here and the harness must check ``result``
                       before trusting the value.
        """
        if self.result == "yes":
            return 100
        if self.result == "no":
            return 0
        return 0  # void — caller branches on .result == 'void'


def settlements_db_path(*, data_dir: Path, env: str) -> Path:
    if env not in _VALID_ENVS:
        raise ValueError(f"invalid env: {env!r}")
    return data_dir / f"settlements_{env}.db"


_CREATE_TABLE_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS settlements (
    ticker          TEXT PRIMARY KEY,
    series          TEXT NOT NULL,
    settled_at_ms   INTEGER NOT NULL,
    result          TEXT NOT NULL,
    fetched_at_ms   INTEGER NOT NULL,
    source          TEXT NOT NULL
);
"""


class SettlementsStore:
    """SQLite-backed settlements cache.

    Single-writer, multiple-reader. The fetcher script holds an open
    store while it pulls results; the backtest harness opens a
    read-only handle and closes after pre-flight verification.
    """

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute(_CREATE_TABLE_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "SettlementsStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def upsert(self, s: Settlement) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO settlements"
            "(ticker, series, settled_at_ms, result, fetched_at_ms, source) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                s.ticker,
                s.series,
                s.settled_at_ms,
                s.result,
                s.fetched_at_ms,
                s.source,
            ),
        )
        self._conn.commit()

    def get(self, ticker: str) -> Settlement | None:
        row = self._conn.execute(
            "SELECT ticker, series, settled_at_ms, result, fetched_at_ms, "
            "source FROM settlements WHERE ticker = ?",
            (ticker,),
        ).fetchone()
        if row is None:
            return None
        return Settlement(
            ticker=str(row[0]),
            series=str(row[1]),
            settled_at_ms=int(row[2]),
            result=str(row[3]),  # type: ignore[arg-type]
            fetched_at_ms=int(row[4]),
            source=str(row[5]),
        )

    def get_all(self, tickers: list[str]) -> dict[str, Settlement]:
        if not tickers:
            return {}
        placeholders = ",".join("?" * len(tickers))
        rows = self._conn.execute(
            f"SELECT ticker, series, settled_at_ms, result, fetched_at_ms, "
            f"source FROM settlements WHERE ticker IN ({placeholders})",
            tuple(tickers),
        ).fetchall()
        return {
            str(r[0]): Settlement(
                ticker=str(r[0]),
                series=str(r[1]),
                settled_at_ms=int(r[2]),
                result=str(r[3]),  # type: ignore[arg-type]
                fetched_at_ms=int(r[4]),
                source=str(r[5]),
            )
            for r in rows
        }


def assert_all_settled(
    store: SettlementsStore, tickers: list[str]
) -> dict[str, Settlement]:
    """Pre-flight check: raise ``SettlementMissingError`` naming the
    missing tickers if any are absent from the cache.

    On success, returns a dict of settlements keyed by ticker — same
    shape as ``store.get_all``.
    """
    found = store.get_all(tickers)
    missing = [t for t in tickers if t not in found]
    if missing:
        raise SettlementMissingError(
            f"missing settlement records for {len(missing)} ticker(s): "
            f"{', '.join(missing)}. Run scripts/fetch_settlements.py "
            f"--ticker <each> to populate before re-running backtest."
        )
    return found


# ----- helpers used by the fetcher script -----


def settled_at_from_market(market: dict) -> int | None:
    """Compute settled_at_ms from a Kalshi market dict.

    Uses ``close_time + settlement_timer_seconds * 1000``. Returns
    ``None`` if ``close_time`` is missing or unparseable.
    """
    close_time = market.get("close_time")
    if not close_time:
        return None
    try:
        from datetime import datetime
        # Kalshi format: "2026-04-27T04:59:00Z"
        dt = datetime.fromisoformat(close_time.replace("Z", "+00:00"))
        close_ms = int(dt.timestamp() * 1000)
    except (TypeError, ValueError):
        return None
    timer_s = market.get("settlement_timer_seconds")
    if not isinstance(timer_s, int):
        timer_s = 0
    return close_ms + timer_s * 1000


def result_from_market(market: dict) -> SettlementResult | None:
    """Map a Kalshi market dict's ``result`` field to our SettlementResult.

    Returns ``None`` for unsettled markets (empty result string or
    status != 'finalized'). The fetcher script treats ``None`` as
    'not yet settled' and skips writing.
    """
    status = market.get("status")
    if status != "finalized":
        return None
    raw = market.get("result")
    if not raw:
        return None
    if raw in _VALID_RESULTS:
        return raw  # type: ignore[return-value]
    # Kalshi sometimes uses 'void' for cancelled markets.
    return None
