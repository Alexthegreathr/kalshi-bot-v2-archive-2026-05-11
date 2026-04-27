"""Backtest configuration loader.

Reads ``config/backtest.yaml`` into a frozen ``BacktestConfig`` plus two
``ThresholdSet`` instances. Fails loud at startup on any out-of-range
value, missing field, or incoherent shadow/live relationship.

Determinism note: this loader is the only source of strategy-facing
config inside a backtest run. ``BacktestConfig`` is frozen so a
strategy can't accidentally mutate it. Determinism in the rest of the
harness depends on this never changing mid-run.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import yaml


FillModel = Literal["pessimistic"]
"""The Phase 3a fill model. ``optimistic`` is reserved for future use."""

_VALID_FILL_MODELS: Final[frozenset[str]] = frozenset({"pessimistic"})


class BacktestConfigError(ValueError):
    """Raised when ``config/backtest.yaml`` fails validation. Includes the
    failing key path so an operator can find it without grep."""


@dataclass(frozen=True)
class ThresholdSet:
    """One side of the live/shadow classification.

    The harness applies a threshold by checking, for each TradeIntent:
      - intent's edge in pp ≥ ``min_edge_pp``
      - intent's edge in multiples of fees ≥ ``min_edge_multiple_of_fees``
      - intent's limit_price_cents ∈ [``price_min_cents``, ``price_max_cents``]
    """

    min_edge_multiple_of_fees: float
    min_edge_pp: float
    price_min_cents: int
    price_max_cents: int

    def __post_init__(self) -> None:
        if self.min_edge_multiple_of_fees < 0:
            raise BacktestConfigError(
                f"min_edge_multiple_of_fees must be >= 0, got "
                f"{self.min_edge_multiple_of_fees}"
            )
        if self.min_edge_pp < 0:
            raise BacktestConfigError(
                f"min_edge_pp must be >= 0, got {self.min_edge_pp}"
            )
        if not (1 <= self.price_min_cents <= 99):
            raise BacktestConfigError(
                f"price_min_cents must be in [1, 99], got "
                f"{self.price_min_cents}"
            )
        if not (1 <= self.price_max_cents <= 99):
            raise BacktestConfigError(
                f"price_max_cents must be in [1, 99], got "
                f"{self.price_max_cents}"
            )
        if self.price_min_cents > self.price_max_cents:
            raise BacktestConfigError(
                f"price_min_cents ({self.price_min_cents}) must be <= "
                f"price_max_cents ({self.price_max_cents})"
            )


@dataclass(frozen=True)
class BacktestConfig:
    """Top-level backtest configuration loaded from YAML.

    Both ``max_position_pct_bankroll`` and ``max_total_exposure_pct``
    use a FIXED denominator: ``bankroll_cents`` at run start. Neither
    floats with realized P&L. See PHASE_3A_BRIEF.md for the
    Phase-1-derived rationale.
    """

    cadence_seconds: int
    fill_model: FillModel
    bankroll_cents: int
    max_position_pct_bankroll: float
    max_total_exposure_pct: float
    live_threshold: ThresholdSet
    shadow_threshold: ThresholdSet
    market_data_warmup_seconds: int = 86400

    def __post_init__(self) -> None:
        if self.cadence_seconds <= 0:
            raise BacktestConfigError(
                f"cadence_seconds must be > 0, got {self.cadence_seconds}"
            )
        if self.market_data_warmup_seconds < 0:
            raise BacktestConfigError(
                f"market_data_warmup_seconds must be >= 0, got "
                f"{self.market_data_warmup_seconds}"
            )
        if self.fill_model not in _VALID_FILL_MODELS:
            raise BacktestConfigError(
                f"fill_model must be one of {sorted(_VALID_FILL_MODELS)}, "
                f"got {self.fill_model!r}"
            )
        if self.bankroll_cents <= 0:
            raise BacktestConfigError(
                f"bankroll_cents must be > 0, got {self.bankroll_cents}"
            )
        if not (0.0 < self.max_position_pct_bankroll <= 1.0):
            raise BacktestConfigError(
                f"max_position_pct_bankroll must be in (0.0, 1.0], got "
                f"{self.max_position_pct_bankroll}"
            )
        if not (0.0 < self.max_total_exposure_pct <= 1.0):
            raise BacktestConfigError(
                f"max_total_exposure_pct must be in (0.0, 1.0], got "
                f"{self.max_total_exposure_pct}"
            )
        if self.max_total_exposure_pct < self.max_position_pct_bankroll:
            raise BacktestConfigError(
                "max_total_exposure_pct must be >= "
                "max_position_pct_bankroll (otherwise the per-position "
                "cap would never be the binding constraint, and the "
                "config is incoherent)"
            )
        # Shadow must be no stricter than live on every dimension.
        if (
            self.shadow_threshold.min_edge_pp
            > self.live_threshold.min_edge_pp
        ):
            raise BacktestConfigError(
                "shadow_threshold.min_edge_pp must be <= "
                "live_threshold.min_edge_pp (shadow is the broader gate)"
            )
        if (
            self.shadow_threshold.min_edge_multiple_of_fees
            > self.live_threshold.min_edge_multiple_of_fees
        ):
            raise BacktestConfigError(
                "shadow_threshold.min_edge_multiple_of_fees must be <= "
                "live_threshold.min_edge_multiple_of_fees"
            )
        if (
            self.shadow_threshold.price_min_cents
            > self.live_threshold.price_min_cents
        ):
            raise BacktestConfigError(
                "shadow_threshold.price_min_cents must be <= "
                "live_threshold.price_min_cents"
            )
        if (
            self.shadow_threshold.price_max_cents
            < self.live_threshold.price_max_cents
        ):
            raise BacktestConfigError(
                "shadow_threshold.price_max_cents must be >= "
                "live_threshold.price_max_cents"
            )


# ----- loader -----


_REQUIRED_TOP_LEVEL_KEYS: Final[tuple[str, ...]] = (
    "cadence_seconds",
    "fill_model",
    "bankroll_cents",
    "max_position_pct_bankroll",
    "max_total_exposure_pct",
    "live_threshold",
    "shadow_threshold",
)
# market_data_warmup_seconds is OPTIONAL — defaults to 86400 if absent.
# Older config files predating this field still load.
_REQUIRED_THRESHOLD_KEYS: Final[tuple[str, ...]] = (
    "min_edge_multiple_of_fees",
    "min_edge_pp",
    "price_min_cents",
    "price_max_cents",
)


def load_backtest_config(path: Path) -> BacktestConfig:
    """Load and validate a backtest config YAML file."""
    if not path.exists():
        raise BacktestConfigError(f"backtest config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise BacktestConfigError(
            f"backtest config root must be a mapping, got {type(raw).__name__}"
        )
    for key in _REQUIRED_TOP_LEVEL_KEYS:
        if key not in raw:
            raise BacktestConfigError(f"missing required key: {key}")

    live = _parse_threshold(raw["live_threshold"], context="live_threshold")
    shadow = _parse_threshold(
        raw["shadow_threshold"], context="shadow_threshold"
    )
    warmup = (
        _int(raw, "market_data_warmup_seconds")
        if "market_data_warmup_seconds" in raw
        else 86400
    )
    return BacktestConfig(
        cadence_seconds=_int(raw, "cadence_seconds"),
        fill_model=_str(raw, "fill_model"),  # type: ignore[arg-type]
        bankroll_cents=_int(raw, "bankroll_cents"),
        max_position_pct_bankroll=_float(raw, "max_position_pct_bankroll"),
        max_total_exposure_pct=_float(raw, "max_total_exposure_pct"),
        live_threshold=live,
        shadow_threshold=shadow,
        market_data_warmup_seconds=warmup,
    )


def _parse_threshold(blob: Any, *, context: str) -> ThresholdSet:
    if not isinstance(blob, dict):
        raise BacktestConfigError(
            f"{context} must be a mapping, got {type(blob).__name__}"
        )
    for key in _REQUIRED_THRESHOLD_KEYS:
        if key not in blob:
            raise BacktestConfigError(f"missing {context}.{key}")
    return ThresholdSet(
        min_edge_multiple_of_fees=_float(
            blob, "min_edge_multiple_of_fees", prefix=f"{context}."
        ),
        min_edge_pp=_float(blob, "min_edge_pp", prefix=f"{context}."),
        price_min_cents=_int(blob, "price_min_cents", prefix=f"{context}."),
        price_max_cents=_int(blob, "price_max_cents", prefix=f"{context}."),
    )


def _int(blob: dict[str, Any], key: str, *, prefix: str = "") -> int:
    v = blob[key]
    if isinstance(v, bool) or not isinstance(v, int):
        raise BacktestConfigError(
            f"{prefix}{key} must be int, got {type(v).__name__}"
        )
    return v


def _float(blob: dict[str, Any], key: str, *, prefix: str = "") -> float:
    v = blob[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise BacktestConfigError(
            f"{prefix}{key} must be number, got {type(v).__name__}"
        )
    return float(v)


def _str(blob: dict[str, Any], key: str, *, prefix: str = "") -> str:
    v = blob[key]
    if not isinstance(v, str):
        raise BacktestConfigError(
            f"{prefix}{key} must be str, got {type(v).__name__}"
        )
    return v
