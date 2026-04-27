"""Series fee config cache.

The harness's ``fee_for_fill`` dispatch is driven by per-series
``SeriesFeeConfig`` (defined in ``kalshi_bot.fees``). We pre-pull the
config from Kalshi's ``/series/{ticker}`` endpoint and cache it in
``data/series_fees_<env>.db``, mirroring the settlements-cache
pattern. The harness refuses to backtest a series with no cached
config.

## Why pre-flight, not on-demand

Same logic as settlements:
  - Reproducible inputs: backtest stays offline.
  - The operator must consciously claim "I have fee truth on this
    series" by running ``scripts/fetch_series_fees.py`` first.
  - Caches survive across runs.

Series fee configs change rarely; a 6-month review-by date in
TECHDEBT.md (the "Fee model is conservative approximation" entry)
covers the case where Kalshi changes a multiplier under us.

## Schema

::

  CREATE TABLE series_fees (
      series_ticker  TEXT PRIMARY KEY,
      fee_type       TEXT NOT NULL,
      fee_multiplier REAL NOT NULL,
      base_rate      REAL NOT NULL,
      fetched_at_ms  INTEGER NOT NULL,
      source         TEXT NOT NULL
  );
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Final

from kalshi_bot.fees import DEFAULT_BASE_RATE, SeriesFeeConfig


_VALID_ENVS: Final[frozenset[str]] = frozenset({"prod", "demo"})

_CREATE_TABLE_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS series_fees (
    series_ticker  TEXT PRIMARY KEY,
    fee_type       TEXT NOT NULL,
    fee_multiplier REAL NOT NULL,
    base_rate      REAL NOT NULL,
    fetched_at_ms  INTEGER NOT NULL,
    source         TEXT NOT NULL
);
"""


class SeriesFeeMissingError(LookupError):
    """Raised when one or more series are absent from the fee cache."""


def series_fees_db_path(*, data_dir: Path, env: str) -> Path:
    if env not in _VALID_ENVS:
        raise ValueError(f"invalid env: {env!r}")
    return data_dir / f"series_fees_{env}.db"


class SeriesFeeStore:
    """SQLite-backed cache of per-series fee configs."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute(_CREATE_TABLE_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "SeriesFeeStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def upsert(self, cfg: SeriesFeeConfig) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO series_fees"
            "(series_ticker, fee_type, fee_multiplier, base_rate, "
            " fetched_at_ms, source) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                cfg.series_ticker,
                cfg.fee_type,
                float(cfg.fee_multiplier),
                float(cfg.base_rate),
                cfg.fetched_at_ms,
                cfg.source,
            ),
        )
        self._conn.commit()

    def get(self, series_ticker: str) -> SeriesFeeConfig | None:
        row = self._conn.execute(
            "SELECT series_ticker, fee_type, fee_multiplier, base_rate, "
            "fetched_at_ms, source FROM series_fees WHERE series_ticker = ?",
            (series_ticker,),
        ).fetchone()
        if row is None:
            return None
        return SeriesFeeConfig(
            series_ticker=str(row[0]),
            fee_type=str(row[1]),  # type: ignore[arg-type]
            fee_multiplier=float(row[2]),
            base_rate=float(row[3]),
            fetched_at_ms=int(row[4]),
            source=str(row[5]),
        )

    def get_all(self, series_tickers: list[str]) -> dict[str, SeriesFeeConfig]:
        if not series_tickers:
            return {}
        placeholders = ",".join("?" * len(series_tickers))
        rows = self._conn.execute(
            f"SELECT series_ticker, fee_type, fee_multiplier, base_rate, "
            f"fetched_at_ms, source FROM series_fees "
            f"WHERE series_ticker IN ({placeholders})",
            tuple(series_tickers),
        ).fetchall()
        return {
            str(r[0]): SeriesFeeConfig(
                series_ticker=str(r[0]),
                fee_type=str(r[1]),  # type: ignore[arg-type]
                fee_multiplier=float(r[2]),
                base_rate=float(r[3]),
                fetched_at_ms=int(r[4]),
                source=str(r[5]),
            )
            for r in rows
        }


def assert_all_cached(
    store: SeriesFeeStore, series_tickers: list[str]
) -> dict[str, SeriesFeeConfig]:
    """Pre-flight check: raise if any requested series is absent."""
    found = store.get_all(series_tickers)
    missing = [s for s in series_tickers if s not in found]
    if missing:
        raise SeriesFeeMissingError(
            f"missing series fee config for {len(missing)} series: "
            f"{', '.join(missing)}. Run scripts/fetch_series_fees.py "
            f"--series <each> to populate before re-running backtest."
        )
    return found


def from_kalshi_series_payload(
    payload: dict[str, Any],
    *,
    fetched_at_ms: int,
    source: str = "kalshi_rest_v2",
    base_rate: float | None = None,
) -> SeriesFeeConfig:
    """Build a ``SeriesFeeConfig`` from Kalshi's ``/series/{ticker}``
    response body.

    The ``payload`` argument is the response body's ``"series"`` sub-dict
    (i.e., ``response["series"]``). Required fields:

      - ``ticker``     → series_ticker
      - ``fee_type``   → fee_type
      - ``fee_multiplier`` → fee_multiplier

    ``base_rate`` defaults to ``DEFAULT_BASE_RATE`` (0.07) — the
    long-standing Kalshi rate. Override only when empirical
    verification has shown the actual rate differs.
    """
    if base_rate is None:
        base_rate = float(DEFAULT_BASE_RATE)
    return SeriesFeeConfig(
        series_ticker=str(payload["ticker"]),
        fee_type=str(payload["fee_type"]),  # type: ignore[arg-type]
        fee_multiplier=float(payload["fee_multiplier"]),
        base_rate=base_rate,
        fetched_at_ms=fetched_at_ms,
        source=source,
    )
