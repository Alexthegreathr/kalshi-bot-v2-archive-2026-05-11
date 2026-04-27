"""Configuration loading.

Two-key environment layout with explicit guards. No defaults that could
silently send traffic to the wrong host or with the wrong credentials.

Reading any of the loader functions in this module never performs I/O
beyond reading the .env file and the on-disk YAML files; no network.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml
from dotenv import load_dotenv


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or inconsistent.

    Always surfaces with a message that names the specific guard that
    failed so the operator can fix the .env without guessing.
    """


# Public constants — single source of truth for base URLs.
DEMO_REST_BASE_URL: Final[str] = "https://demo-api.kalshi.co/trade-api/v2"
PROD_REST_BASE_URL: Final[str] = "https://api.elections.kalshi.com/trade-api/v2"


@dataclass(frozen=True)
class KalshiConfig:
    """Resolved runtime configuration.

    `env` is the literal string "demo" or "prod" — never None and never
    any other value (validated at construction time by `load_config`).
    """

    env: str
    base_url: str
    api_key_id: str
    private_key_path: Path
    live_trading_allowed: bool


@dataclass(frozen=True)
class RiskConfig:
    """Risk limits loaded from config/risk.yaml.

    Phase 4 enforces these. Phase 1 only validates that the file parses
    and required keys are present with sane types.
    """

    bankroll_cents: int
    max_position_pct_bankroll: float
    max_total_exposure_pct: float
    daily_loss_limit_pct: float
    min_edge_multiple_of_fees: float
    min_market_volume_24h_usd: float


def load_config(*, dotenv_path: Path | None = None) -> KalshiConfig:
    """Load and validate Kalshi credentials from .env.

    Fails loudly with `ConfigError` if any required value is missing or
    if the prod / live-trading guards are not satisfied. Never logs or
    returns the private key contents — only its filesystem path.
    """
    if dotenv_path is not None:
        load_dotenv(dotenv_path=dotenv_path, override=False)
    else:
        load_dotenv(override=False)

    env = os.environ.get("KALSHI_ENV", "").strip()
    if env not in {"demo", "prod"}:
        raise ConfigError(
            "KALSHI_ENV must be set to exactly 'demo' or 'prod'. "
            f"Got: {env!r}. Refusing to start."
        )

    live_flag_raw = os.environ.get("LIVE_TRADING_ALLOWED", "").strip().lower()
    live_trading_allowed = live_flag_raw == "true"

    if env == "prod" and not live_trading_allowed:
        raise ConfigError(
            "KALSHI_ENV=prod requires LIVE_TRADING_ALLOWED=true. "
            "Set both flags explicitly or switch to KALSHI_ENV=demo. "
            "Refusing to start to prevent unauthorized live trading."
        )

    if env == "demo" and live_trading_allowed:
        raise ConfigError(
            "LIVE_TRADING_ALLOWED=true is incompatible with KALSHI_ENV=demo. "
            "Either set KALSHI_ENV=prod (and you really mean live trading), "
            "or set LIVE_TRADING_ALLOWED=false."
        )

    if env == "demo":
        api_key_id = os.environ.get("KALSHI_DEMO_API_KEY_ID", "").strip()
        private_key_path_raw = os.environ.get(
            "KALSHI_DEMO_PRIVATE_KEY_PATH", ""
        ).strip()
        base_url = DEMO_REST_BASE_URL
        env_label = "DEMO"
    else:
        api_key_id = os.environ.get("KALSHI_PROD_API_KEY_ID", "").strip()
        private_key_path_raw = os.environ.get(
            "KALSHI_PROD_PRIVATE_KEY_PATH", ""
        ).strip()
        base_url = PROD_REST_BASE_URL
        env_label = "PROD"

    if not api_key_id:
        raise ConfigError(
            f"KALSHI_{env_label}_API_KEY_ID is empty in environment. "
            "Did you fill in your .env from .env.example?"
        )

    if not private_key_path_raw:
        raise ConfigError(
            f"KALSHI_{env_label}_PRIVATE_KEY_PATH is empty in environment."
        )

    private_key_path = Path(private_key_path_raw)
    if not private_key_path.is_file():
        raise ConfigError(
            f"Private key not found at {private_key_path}. "
            f"Set KALSHI_{env_label}_PRIVATE_KEY_PATH to the correct PEM path."
        )

    return KalshiConfig(
        env=env,
        base_url=base_url,
        api_key_id=api_key_id,
        private_key_path=private_key_path,
        live_trading_allowed=live_trading_allowed,
    )


def load_risk_config(path: Path) -> RiskConfig:
    """Parse risk.yaml into a typed dataclass.

    Phase 1 only verifies the schema parses. No business validation
    (e.g. percentages in 0–100) is enforced here yet — that lives in
    the risk engine in Phase 4.
    """
    with path.open("r", encoding="utf-8") as fh:
        raw: object = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must be a YAML mapping at the top level.")

    required: tuple[str, ...] = (
        "bankroll_cents",
        "max_position_pct_bankroll",
        "max_total_exposure_pct",
        "daily_loss_limit_pct",
        "min_edge_multiple_of_fees",
        "min_market_volume_24h_usd",
    )
    missing = [k for k in required if k not in raw]
    if missing:
        raise ConfigError(
            f"{path} is missing required keys: {', '.join(missing)}"
        )

    bankroll = raw["bankroll_cents"]
    if not isinstance(bankroll, int) or bankroll <= 0:
        raise ConfigError(
            f"bankroll_cents must be a positive integer, got {bankroll!r}"
        )

    return RiskConfig(
        bankroll_cents=bankroll,
        max_position_pct_bankroll=float(raw["max_position_pct_bankroll"]),
        max_total_exposure_pct=float(raw["max_total_exposure_pct"]),
        daily_loss_limit_pct=float(raw["daily_loss_limit_pct"]),
        min_edge_multiple_of_fees=float(raw["min_edge_multiple_of_fees"]),
        min_market_volume_24h_usd=float(raw["min_market_volume_24h_usd"]),
    )


def load_watchlist(path: Path) -> list[str]:
    """Parse watchlist.yaml into a list of ticker strings."""
    with path.open("r", encoding="utf-8") as fh:
        raw: object = yaml.safe_load(fh)

    if not isinstance(raw, dict) or "tickers" not in raw:
        raise ConfigError(f"{path} must contain a top-level 'tickers' list.")

    tickers = raw["tickers"]
    if not isinstance(tickers, list) or not tickers:
        raise ConfigError(f"{path}: 'tickers' must be a non-empty list.")

    cleaned: list[str] = []
    for item in tickers:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(
                f"{path}: every ticker entry must be a non-empty string, "
                f"got {item!r}"
            )
        cleaned.append(item.strip())

    return cleaned
