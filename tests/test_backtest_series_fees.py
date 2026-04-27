"""Tests for kalshi_bot.backtest.series_fees."""

from __future__ import annotations

from pathlib import Path

import pytest

from kalshi_bot.backtest.series_fees import (
    SeriesFeeMissingError,
    SeriesFeeStore,
    assert_all_cached,
    from_kalshi_series_payload,
    series_fees_db_path,
)
from kalshi_bot.fees import DEFAULT_BASE_RATE, SeriesFeeConfig


# ===== series_fees_db_path =====


def test_db_path_env_separation(tmp_path: Path) -> None:
    p_prod = series_fees_db_path(data_dir=tmp_path, env="prod")
    p_demo = series_fees_db_path(data_dir=tmp_path, env="demo")
    assert p_prod != p_demo
    assert p_prod.name == "series_fees_prod.db"
    assert p_demo.name == "series_fees_demo.db"


def test_db_path_rejects_invalid_env(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="env"):
        series_fees_db_path(data_dir=tmp_path, env="staging")


# ===== SeriesFeeStore =====


def _kxhighny_cfg(**overrides: object) -> SeriesFeeConfig:
    base: dict[str, object] = {
        "series_ticker": "KXHIGHNY",
        "fee_type": "quadratic",
        "fee_multiplier": 1.0,
        "base_rate": float(DEFAULT_BASE_RATE),
        "fetched_at_ms": 1_777_303_000_000,
        "source": "test",
    }
    base.update(overrides)
    return SeriesFeeConfig(**base)  # type: ignore[arg-type]


def test_store_upsert_and_get_roundtrip(tmp_path: Path) -> None:
    db = tmp_path / "fees.db"
    with SeriesFeeStore(db) as store:
        store.upsert(_kxhighny_cfg())
        retrieved = store.get("KXHIGHNY")
    assert retrieved is not None
    assert retrieved.fee_type == "quadratic"
    assert retrieved.fee_multiplier == 1.0


def test_store_upsert_overwrites_existing(tmp_path: Path) -> None:
    db = tmp_path / "fees.db"
    with SeriesFeeStore(db) as store:
        store.upsert(_kxhighny_cfg(fee_multiplier=1.0))
        # Hypothetical Kalshi multiplier change (worth a TECHDEBT review).
        store.upsert(_kxhighny_cfg(fee_multiplier=2.0))
        retrieved = store.get("KXHIGHNY")
    assert retrieved is not None
    assert retrieved.fee_multiplier == 2.0


def test_store_get_missing_returns_none(tmp_path: Path) -> None:
    db = tmp_path / "fees.db"
    with SeriesFeeStore(db) as store:
        assert store.get("MYSTERY") is None


def test_store_get_all(tmp_path: Path) -> None:
    db = tmp_path / "fees.db"
    with SeriesFeeStore(db) as store:
        store.upsert(_kxhighny_cfg())
        store.upsert(
            _kxhighny_cfg(
                series_ticker="KXBTC",
                fee_type="quadratic_with_maker_fees",
                fee_multiplier=1.0,
            )
        )
        result = store.get_all(["KXHIGHNY", "KXBTC", "MISSING"])
    assert set(result.keys()) == {"KXHIGHNY", "KXBTC"}
    assert result["KXBTC"].fee_type == "quadratic_with_maker_fees"


def test_store_idempotent_create_table(tmp_path: Path) -> None:
    db = tmp_path / "fees.db"
    SeriesFeeStore(db).close()
    with SeriesFeeStore(db) as store:
        store.upsert(_kxhighny_cfg())
        assert store.get("KXHIGHNY") is not None


# ===== assert_all_cached =====


def test_assert_all_cached_returns_dict(tmp_path: Path) -> None:
    db = tmp_path / "fees.db"
    with SeriesFeeStore(db) as store:
        store.upsert(_kxhighny_cfg())
        result = assert_all_cached(store, ["KXHIGHNY"])
    assert "KXHIGHNY" in result


def test_assert_all_cached_raises_on_missing(tmp_path: Path) -> None:
    db = tmp_path / "fees.db"
    with SeriesFeeStore(db) as store:
        store.upsert(_kxhighny_cfg())
        with pytest.raises(SeriesFeeMissingError) as exc_info:
            assert_all_cached(store, ["KXHIGHNY", "KXBTC"])
    assert "KXBTC" in str(exc_info.value)


# ===== from_kalshi_series_payload =====


def test_from_payload_kxhighny_shape() -> None:
    """Mirror of an actual /series/KXHIGHNY response captured 2026-04-27."""
    payload = {
        "ticker": "KXHIGHNY",
        "fee_type": "quadratic",
        "fee_multiplier": 1,
        "category": "Climate and Weather",  # extra fields ignored
    }
    cfg = from_kalshi_series_payload(payload, fetched_at_ms=1_777_303_000_000)
    assert cfg.series_ticker == "KXHIGHNY"
    assert cfg.fee_type == "quadratic"
    assert cfg.fee_multiplier == 1.0
    assert cfg.base_rate == float(DEFAULT_BASE_RATE)
    assert cfg.source == "kalshi_rest_v2"


def test_from_payload_with_explicit_base_rate_override() -> None:
    """Empirical-verification path: if a real fee receipt shows the
    multiplier=1 maps to a non-7% rate, we can stamp the corrected
    base_rate without changing fees.py code."""
    payload = {
        "ticker": "KXHIGHNY",
        "fee_type": "quadratic",
        "fee_multiplier": 1,
    }
    cfg = from_kalshi_series_payload(
        payload,
        fetched_at_ms=1_777_303_000_000,
        base_rate=0.05,
    )
    assert cfg.base_rate == 0.05


def test_from_payload_raises_on_missing_required_field() -> None:
    payload = {"ticker": "KXHIGHNY"}  # no fee_type / fee_multiplier
    with pytest.raises(KeyError):
        from_kalshi_series_payload(payload, fetched_at_ms=0)
