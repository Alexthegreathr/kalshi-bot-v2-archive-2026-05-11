"""Tests for kalshi_bot.backtest.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from kalshi_bot.backtest.config import (
    BacktestConfig,
    BacktestConfigError,
    ThresholdSet,
    load_backtest_config,
)


_VALID_YAML = """
cadence_seconds: 60
fill_model: pessimistic
bankroll_cents: 12500
max_position_pct_bankroll: 0.10
max_total_exposure_pct: 0.20
market_data_warmup_seconds: 86400
live_threshold:
  min_edge_multiple_of_fees: 2.0
  min_edge_pp: 5.0
  price_min_cents: 5
  price_max_cents: 95
shadow_threshold:
  min_edge_multiple_of_fees: 1.2
  min_edge_pp: 2.0
  price_min_cents: 3
  price_max_cents: 97
"""


def _write(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "backtest.yaml"
    p.write_text(body)
    return p


# ===== happy path =====


def test_loads_valid_config(tmp_path: Path) -> None:
    cfg = load_backtest_config(_write(tmp_path, _VALID_YAML))
    assert cfg.cadence_seconds == 60
    assert cfg.fill_model == "pessimistic"
    assert cfg.bankroll_cents == 12500
    assert cfg.max_position_pct_bankroll == 0.10
    assert cfg.live_threshold.min_edge_pp == 5.0
    assert cfg.shadow_threshold.min_edge_pp == 2.0


def test_shipped_default_config_loads() -> None:
    """The actual shipping config/backtest.yaml must always be loadable —
    a CI tripwire so an editor mistake doesn't ship broken defaults."""
    project_root = Path(__file__).resolve().parent.parent
    cfg = load_backtest_config(project_root / "config" / "backtest.yaml")
    assert cfg.fill_model == "pessimistic"


# ===== file-level errors =====


def test_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(BacktestConfigError, match="not found"):
        load_backtest_config(tmp_path / "absent.yaml")


def test_rejects_non_mapping_root(tmp_path: Path) -> None:
    with pytest.raises(BacktestConfigError, match="must be a mapping"):
        load_backtest_config(_write(tmp_path, "[1, 2, 3]\n"))


# ===== missing required keys =====


@pytest.mark.parametrize(
    "drop_key",
    [
        "cadence_seconds",
        "fill_model",
        "bankroll_cents",
        "max_position_pct_bankroll",
        "max_total_exposure_pct",
        "live_threshold",
        "shadow_threshold",
    ],
)
def test_rejects_missing_top_level_key(tmp_path: Path, drop_key: str) -> None:
    body = _drop_top_level_key(_VALID_YAML, drop_key)
    with pytest.raises(BacktestConfigError, match=drop_key):
        load_backtest_config(_write(tmp_path, body))


def test_rejects_aggregate_cap_below_per_position_cap(tmp_path: Path) -> None:
    """If max_total_exposure_pct < max_position_pct_bankroll the
    per-position cap could never be the binding constraint, which is
    incoherent."""
    body = _VALID_YAML.replace(
        "max_total_exposure_pct: 0.20",
        "max_total_exposure_pct: 0.05",
    )
    with pytest.raises(BacktestConfigError, match="max_total_exposure_pct"):
        load_backtest_config(_write(tmp_path, body))


def test_warmup_seconds_optional_with_default(tmp_path: Path) -> None:
    """Older config files predating the warmup field still load —
    market_data_warmup_seconds defaults to 86400 (24h)."""
    body = _drop_top_level_key(_VALID_YAML, "market_data_warmup_seconds")
    cfg = load_backtest_config(_write(tmp_path, body))
    assert cfg.market_data_warmup_seconds == 86400


def test_warmup_seconds_can_be_zero(tmp_path: Path) -> None:
    """Setting to 0 disables warmup entirely (replay starts at start_ms)."""
    body = _VALID_YAML.replace(
        "market_data_warmup_seconds: 86400",
        "market_data_warmup_seconds: 0",
    )
    cfg = load_backtest_config(_write(tmp_path, body))
    assert cfg.market_data_warmup_seconds == 0


def test_rejects_negative_warmup_seconds(tmp_path: Path) -> None:
    body = _VALID_YAML.replace(
        "market_data_warmup_seconds: 86400",
        "market_data_warmup_seconds: -1",
    )
    with pytest.raises(BacktestConfigError, match="market_data_warmup_seconds"):
        load_backtest_config(_write(tmp_path, body))


def test_rejects_aggregate_cap_above_one(tmp_path: Path) -> None:
    body = _VALID_YAML.replace(
        "max_total_exposure_pct: 0.20",
        "max_total_exposure_pct: 1.5",
    )
    with pytest.raises(BacktestConfigError, match="max_total_exposure_pct"):
        load_backtest_config(_write(tmp_path, body))


def _drop_top_level_key(yaml_body: str, key: str) -> str:
    """Remove a top-level key (and its nested block, if any) from a YAML body."""
    lines = yaml_body.strip().splitlines()
    out: list[str] = []
    skipping = False
    for line in lines:
        if line.startswith(f"{key}:"):
            skipping = True
            continue
        if skipping and line.startswith(" "):
            continue
        skipping = False
        out.append(line)
    return "\n".join(out) + "\n"


@pytest.mark.parametrize(
    "drop_key",
    [
        "min_edge_multiple_of_fees",
        "min_edge_pp",
        "price_min_cents",
        "price_max_cents",
    ],
)
def test_rejects_missing_threshold_key(
    tmp_path: Path, drop_key: str
) -> None:
    body = "\n".join(
        line for line in _VALID_YAML.strip().splitlines()
        if drop_key not in line
    ) + "\n"
    with pytest.raises(BacktestConfigError, match=drop_key):
        load_backtest_config(_write(tmp_path, body))


# ===== type / range errors =====


def test_rejects_unknown_fill_model(tmp_path: Path) -> None:
    body = _VALID_YAML.replace("pessimistic", "optimistic")
    with pytest.raises(BacktestConfigError, match="fill_model"):
        load_backtest_config(_write(tmp_path, body))


def test_rejects_zero_cadence(tmp_path: Path) -> None:
    body = _VALID_YAML.replace("cadence_seconds: 60", "cadence_seconds: 0")
    with pytest.raises(BacktestConfigError, match="cadence_seconds"):
        load_backtest_config(_write(tmp_path, body))


def test_rejects_negative_bankroll(tmp_path: Path) -> None:
    body = _VALID_YAML.replace(
        "bankroll_cents: 12500", "bankroll_cents: -1"
    )
    with pytest.raises(BacktestConfigError, match="bankroll_cents"):
        load_backtest_config(_write(tmp_path, body))


def test_rejects_position_cap_above_one(tmp_path: Path) -> None:
    body = _VALID_YAML.replace(
        "max_position_pct_bankroll: 0.10",
        "max_position_pct_bankroll: 1.5",
    )
    with pytest.raises(BacktestConfigError, match="max_position_pct"):
        load_backtest_config(_write(tmp_path, body))


def test_rejects_position_cap_zero(tmp_path: Path) -> None:
    body = _VALID_YAML.replace(
        "max_position_pct_bankroll: 0.10",
        "max_position_pct_bankroll: 0.0",
    )
    with pytest.raises(BacktestConfigError, match="max_position_pct"):
        load_backtest_config(_write(tmp_path, body))


# ===== shadow/live coherence =====


def test_rejects_shadow_stricter_than_live_on_edge_pp(tmp_path: Path) -> None:
    body = _VALID_YAML.replace(
        "min_edge_pp: 2.0", "min_edge_pp: 6.0"
    )  # shadow now demands 6pp, live demands 5pp
    with pytest.raises(BacktestConfigError, match="min_edge_pp"):
        load_backtest_config(_write(tmp_path, body))


def test_rejects_shadow_stricter_on_edge_multiple(tmp_path: Path) -> None:
    body = _VALID_YAML.replace(
        "min_edge_multiple_of_fees: 1.2",
        "min_edge_multiple_of_fees: 3.0",
    )
    with pytest.raises(BacktestConfigError, match="min_edge_multiple_of_fees"):
        load_backtest_config(_write(tmp_path, body))


def test_rejects_shadow_price_window_narrower_than_live(
    tmp_path: Path,
) -> None:
    """If shadow's price window is narrower than live's, a trade could
    pass live but not shadow — incoherent."""
    body = _VALID_YAML.replace(
        "  price_min_cents: 3", "  price_min_cents: 10"
    )
    with pytest.raises(BacktestConfigError, match="price_min_cents"):
        load_backtest_config(_write(tmp_path, body))


# ===== ThresholdSet direct construction =====


def test_threshold_set_rejects_inverted_price_range() -> None:
    with pytest.raises(BacktestConfigError, match="price_min_cents"):
        ThresholdSet(
            min_edge_multiple_of_fees=1.0,
            min_edge_pp=1.0,
            price_min_cents=80,
            price_max_cents=20,
        )


def test_threshold_set_rejects_negative_min_edge_pp() -> None:
    with pytest.raises(BacktestConfigError, match="min_edge_pp"):
        ThresholdSet(
            min_edge_multiple_of_fees=1.0,
            min_edge_pp=-1.0,
            price_min_cents=5,
            price_max_cents=95,
        )


# ===== frozen =====


def test_backtest_config_is_frozen(tmp_path: Path) -> None:
    import dataclasses

    cfg = load_backtest_config(_write(tmp_path, _VALID_YAML))
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.bankroll_cents = 1  # type: ignore[misc]
