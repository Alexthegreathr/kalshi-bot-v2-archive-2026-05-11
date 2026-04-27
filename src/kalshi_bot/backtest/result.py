"""BacktestResult value types + deterministic JSON serialization.

Everything observable about a backtest run lives in these frozen
records. The replay-determinism test (step 16) compares two runs
byte-for-byte after ``to_json`` to catch any silent non-determinism
that would otherwise let a backtest produce different results from
the same inputs.

## Float precision

The brief's determinism rule: serialize with ``sort_keys=True`` and
round floats to 12 decimal places before stringifying. This is enough
precision to preserve every float we ever emit (probabilities,
calibration averages, Brier scores) while protecting against
Python-runtime / platform differences in repr-of-float. ``Decimal``
values that survive to serialization are stringified directly
(no float coercion).

## Record ordering

All record lists are emitted in chronological order:

  - ``intents``    by (tick_now_ms, source position in strategy output)
  - ``fills``      by (fill_at_ms, fill_event_id) — same secondary key
                   as the fill simulator
  - ``settlements`` by settled_at_ms

Ties are broken deterministically. The harness must build these lists
in this order; ``to_json`` does NOT re-sort.

## What we emit

  - strategy_name           — Strategy.name() at the start of the run
  - start_ms, end_ms        — backtest window
  - config_snapshot         — full BacktestConfig dict, copied at
                              run start so a future replay can detect
                              that it received the same config
  - watchlist               — sorted ticker list
  - intents, fills, settlements  — see records above
  - final_portfolio         — positions + cash + realized P&L at end
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal
from typing import Any, Mapping

from kalshi_bot.backtest.config import BacktestConfig
from kalshi_bot.backtest.fills import FillResult
from kalshi_bot.backtest.thresholds import ClassificationResult
from kalshi_bot.strategy import (
    PortfolioState,
    Side,
    TradeIntent,
)


# ===== records =====


@dataclass(frozen=True)
class IntentRecord:
    """Every TradeIntent the strategy produced, plus how it was routed.

    For BUY intents: ``classification`` is set; ``rejection_reason``
    is populated only if the harness rejected the intent for a
    structural reason BEFORE threshold classification (e.g.,
    position-cap-exceeded). When a buy fails threshold but is
    structurally fine, ``classification.category`` is "rejected" and
    the reasons are inside the classification.

    For SELL intents: ``classification`` is ``None`` (sells skip
    threshold logic). ``rejection_reason`` is set if the harness
    rejected the sell (e.g., "no_position_to_close").
    """

    tick_now_ms: int
    intent: TradeIntent
    classification: ClassificationResult | None
    rejection_reason: str | None


@dataclass(frozen=True)
class FillRecord:
    """One executed fill in the simulated tape."""

    tick_now_ms: int
    intent: TradeIntent
    classification: ClassificationResult | None
    fill: FillResult
    fee_cents: int
    is_live: bool  # True if classification.category == 'live'; False for shadow


@dataclass(frozen=True)
class SettlementRecord:
    """A settlement applied to one (ticker, side) position, closing it.

    ``realized_pnl_cents`` is computed at apply time as:
      ``payout_cents - cost_basis_cents``

    Where ``payout_cents`` = ``contracts * settlement_value_cents`` for
    YES/NO results, or ``cost_basis_cents`` itself (refund) for void.
    No ``avg_entry_price_cents`` is stored — that introduces an
    integer-cent floor whose residue would bias closing P&L. Cost
    basis is the source of truth; the implied per-contract average
    is reporting-derivable as ``cost_basis_cents // contracts``.

    Fees on the opening fills are recorded in their FillRecords and
    are NOT subtracted from this settlement's realized_pnl_cents.
    Settlement P&L here = settlement-side gain only.
    """

    settled_at_ms: int
    ticker: str
    side: Side
    contracts: int
    cost_basis_cents: int
    settlement_result: str  # 'yes' / 'no' / 'void'
    settlement_value_cents: int
    realized_pnl_cents: int
    is_live: bool


@dataclass(frozen=True)
class BacktestResult:
    """The full output of a backtest run."""

    strategy_name: str
    start_ms: int
    end_ms: int
    config: BacktestConfig
    watchlist: tuple[str, ...]
    intents: tuple[IntentRecord, ...]
    fills: tuple[FillRecord, ...]
    settlements: tuple[SettlementRecord, ...]
    final_portfolio: PortfolioState


# ===== JSON serialization =====


_FLOAT_PRECISION: int = 12


def to_json(result: BacktestResult, *, indent: int | None = None) -> str:
    """Serialize a BacktestResult to canonical JSON.

    Determinism:
      - ``sort_keys=True`` on the outer dump
      - floats rounded to 12 decimal places (then re-stringified)
      - Decimal converted to string (no float coercion)
      - Dataclass fields recursively converted via ``_to_canonical``

    Determinism is verified by the test in step 16 that runs the same
    backtest twice and asserts ``to_json(result) == to_json(result2)``.
    """
    canonical = _to_canonical(result)
    return json.dumps(
        canonical,
        sort_keys=True,
        indent=indent,
        ensure_ascii=False,
        separators=(",", ":") if indent is None else (",", ": "),
    )


def _to_canonical(obj: Any) -> Any:
    """Recursively convert ``obj`` to JSON-serializable primitives,
    rounding floats and stringifying Decimals."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return _round_float(obj)
    if isinstance(obj, Decimal):
        # Stringify so we don't hide precision in float coercion.
        return f"{obj.normalize()}"
    if is_dataclass(obj) and not isinstance(obj, type):
        out: dict[str, Any] = {}
        for f in fields(obj):
            out[f.name] = _to_canonical(getattr(obj, f.name))
        return out
    if isinstance(obj, Mapping):
        # Sort by stringified key for deterministic ordering.
        items = sorted(obj.items(), key=lambda kv: _key_to_str(kv[0]))
        return {_key_to_str(k): _to_canonical(v) for k, v in items}
    if isinstance(obj, (list, tuple)):
        return [_to_canonical(x) for x in obj]
    if isinstance(obj, set | frozenset):
        # Sets shouldn't appear in canonical results, but be defensive.
        return [_to_canonical(x) for x in sorted(obj, key=repr)]
    # Fallback: stringify whatever it is. Catches sentinel objects.
    return repr(obj)


def _round_float(x: float) -> float:
    """Round to ``_FLOAT_PRECISION`` decimal places.

    NaN and +/-inf are returned as their string form for JSON
    compliance — JSON doesn't have a native NaN representation, and
    silently emitting ``Infinity`` would create a parser-dependent
    artifact across platforms.
    """
    if x != x:  # NaN
        return "NaN"  # type: ignore[return-value]
    if x == float("inf"):
        return "Infinity"  # type: ignore[return-value]
    if x == float("-inf"):
        return "-Infinity"  # type: ignore[return-value]
    return round(x, _FLOAT_PRECISION)


def _key_to_str(k: Any) -> str:
    """Mapping keys may be tuples (e.g., (ticker, side)); stringify
    deterministically."""
    if isinstance(k, str):
        return k
    if isinstance(k, tuple):
        return "|".join(str(x) for x in k)
    return str(k)
