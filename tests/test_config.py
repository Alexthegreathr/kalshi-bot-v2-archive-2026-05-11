"""Tests for kalshi_bot.config — the env-guard truth table.

These tests are the contract: any change that loosens a guard
must update or replace one of these tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest

from kalshi_bot.config import (
    DEMO_REST_BASE_URL,
    PROD_REST_BASE_URL,
    ConfigError,
    KalshiConfig,
    load_config,
    load_risk_config,
    load_watchlist,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Strip Kalshi env vars and disable dotenv auto-load.

    Without the load_dotenv stub, `find_dotenv()` walks up from
    `config.py`'s location and silently re-populates the env vars
    from the project's real .env (used by the live smoke test),
    defeating these guard tests.
    """
    for var in (
        "KALSHI_ENV",
        "LIVE_TRADING_ALLOWED",
        "KALSHI_DEMO_API_KEY_ID",
        "KALSHI_DEMO_PRIVATE_KEY_PATH",
        "KALSHI_PROD_API_KEY_ID",
        "KALSHI_PROD_PRIVATE_KEY_PATH",
    ):
        monkeypatch.delenv(var, raising=False)
    # Replace load_dotenv with a no-op for the duration of each test.
    monkeypatch.setattr(
        "kalshi_bot.config.load_dotenv",
        lambda *args, **kwargs: True,
    )
    yield


def _set_demo_env(
    monkeypatch: pytest.MonkeyPatch,
    pem_path: Path,
    *,
    live_flag: str | None = None,
) -> None:
    monkeypatch.setenv("KALSHI_ENV", "demo")
    monkeypatch.setenv("KALSHI_DEMO_API_KEY_ID", "demo-key-id")
    monkeypatch.setenv("KALSHI_DEMO_PRIVATE_KEY_PATH", str(pem_path))
    if live_flag is not None:
        monkeypatch.setenv("LIVE_TRADING_ALLOWED", live_flag)


def _set_prod_env(
    monkeypatch: pytest.MonkeyPatch,
    pem_path: Path,
    *,
    live_flag: str | None = None,
) -> None:
    monkeypatch.setenv("KALSHI_ENV", "prod")
    monkeypatch.setenv("KALSHI_PROD_API_KEY_ID", "prod-key-id")
    monkeypatch.setenv("KALSHI_PROD_PRIVATE_KEY_PATH", str(pem_path))
    if live_flag is not None:
        monkeypatch.setenv("LIVE_TRADING_ALLOWED", live_flag)


def test_demo_loads_with_no_live_flag(
    monkeypatch: pytest.MonkeyPatch,
    rsa_keypair: tuple[object, Path],
) -> None:
    _, pem_path = rsa_keypair
    _set_demo_env(monkeypatch, pem_path)
    cfg = load_config()
    assert cfg.env == "demo"
    assert cfg.base_url == DEMO_REST_BASE_URL
    assert cfg.live_trading_allowed is False


def test_demo_rejects_live_flag(
    monkeypatch: pytest.MonkeyPatch,
    rsa_keypair: tuple[object, Path],
) -> None:
    _, pem_path = rsa_keypair
    _set_demo_env(monkeypatch, pem_path, live_flag="true")
    with pytest.raises(ConfigError, match="incompatible with KALSHI_ENV=demo"):
        load_config()


def test_prod_without_live_flag_fails(
    monkeypatch: pytest.MonkeyPatch,
    rsa_keypair: tuple[object, Path],
) -> None:
    _, pem_path = rsa_keypair
    _set_prod_env(monkeypatch, pem_path)
    with pytest.raises(ConfigError, match="LIVE_TRADING_ALLOWED=true"):
        load_config()


def test_prod_with_live_flag_loads(
    monkeypatch: pytest.MonkeyPatch,
    rsa_keypair: tuple[object, Path],
) -> None:
    _, pem_path = rsa_keypair
    _set_prod_env(monkeypatch, pem_path, live_flag="true")
    cfg: KalshiConfig = load_config()
    assert cfg.env == "prod"
    assert cfg.base_url == PROD_REST_BASE_URL
    assert cfg.live_trading_allowed is True


def test_unset_env_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ConfigError, match="KALSHI_ENV"):
        load_config()


def test_garbage_env_value_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KALSHI_ENV", "staging")
    with pytest.raises(ConfigError, match="exactly 'demo' or 'prod'"):
        load_config()


def test_missing_key_id_fails(
    monkeypatch: pytest.MonkeyPatch,
    rsa_keypair: tuple[object, Path],
) -> None:
    _, pem_path = rsa_keypair
    monkeypatch.setenv("KALSHI_ENV", "demo")
    monkeypatch.setenv("KALSHI_DEMO_PRIVATE_KEY_PATH", str(pem_path))
    # KALSHI_DEMO_API_KEY_ID is not set
    with pytest.raises(ConfigError, match="API_KEY_ID"):
        load_config()


def test_missing_pem_file_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("KALSHI_ENV", "demo")
    monkeypatch.setenv("KALSHI_DEMO_API_KEY_ID", "x")
    monkeypatch.setenv(
        "KALSHI_DEMO_PRIVATE_KEY_PATH", str(tmp_path / "nope.pem")
    )
    with pytest.raises(ConfigError, match="Private key not found"):
        load_config()


_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_load_risk_config_happy_path() -> None:
    cfg = load_risk_config(_PROJECT_ROOT / "config" / "risk.yaml")
    assert cfg.bankroll_cents == 12500
    assert cfg.max_position_pct_bankroll == 5
    assert cfg.daily_loss_limit_pct == 10


def test_load_risk_config_rejects_negative_bankroll(tmp_path: Path) -> None:
    bad = tmp_path / "risk.yaml"
    bad.write_text(
        "bankroll_cents: -1\n"
        "max_position_pct_bankroll: 5\n"
        "max_total_exposure_pct: 20\n"
        "daily_loss_limit_pct: 10\n"
        "min_edge_multiple_of_fees: 2\n"
        "min_market_volume_24h_usd: 10000\n"
    )
    with pytest.raises(ConfigError, match="bankroll_cents"):
        load_risk_config(bad)


def test_load_watchlist_happy_path() -> None:
    tickers = load_watchlist(_PROJECT_ROOT / "config" / "watchlist.yaml")
    assert len(tickers) >= 1
    assert all(t.startswith("KXHIGHNY-") for t in tickers)


def test_load_watchlist_rejects_empty_list(tmp_path: Path) -> None:
    bad = tmp_path / "watchlist.yaml"
    bad.write_text("tickers: []\n")
    with pytest.raises(ConfigError, match="non-empty list"):
        load_watchlist(bad)
