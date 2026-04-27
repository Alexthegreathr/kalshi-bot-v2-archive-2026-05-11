"""Phase 2.5 entrypoint: forecast collector.

Polls Open-Meteo for NYC weather forecasts every 6 hours UTC ±5 min
jitter and writes results to `data/forecasts_<env>.db`. Independent of
the market collector — different process, different database, different
shutdown signal.

Usage:
    python scripts/collect_forecasts.py

Banner at startup shows which env, which models, which DB. Stop with
SIGINT or SIGTERM — graceful shutdown finalises the run row.
"""

from __future__ import annotations

import logging
import signal
import sys
import threading
from pathlib import Path
from types import FrameType

# Make src/ importable without `pip install -e .`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from kalshi_bot.config import (  # noqa: E402
    ConfigError,
    load_config,
)
from kalshi_bot.forecast import (  # noqa: E402
    CENTRAL_PARK_LAT,
    CENTRAL_PARK_LON,
    DEFAULT_MODELS,
    DAILY_VARS,
    FORECAST_DAYS,
    HOURLY_VARS,
    SCHEDULE_HOURS_UTC,
    TIMEZONE,
    forecast_db_path,
    run_collector,
)
from kalshi_bot.signals import signal_stop_reason  # noqa: E402


_LOGS_DIR = _PROJECT_ROOT / "logs"
_DATA_DIR = _PROJECT_ROOT / "data"


def _configure_logging() -> None:
    """Plain text logging to stdout + logs/collect_forecasts.log."""
    _LOGS_DIR.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s %(levelname)-7s %(name)s %(message)s"
    formatter = logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S")

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    root.addHandler(sh)

    fh = logging.FileHandler(
        _LOGS_DIR / "collect_forecasts.log", encoding="utf-8",
    )
    fh.setFormatter(formatter)
    root.addHandler(fh)


def _banner(*, db_path: Path, kalshi_env: str) -> None:
    line = "=" * 72
    schedule = ", ".join(f"{h:02d}:00" for h in SCHEDULE_HOURS_UTC)
    print(line)
    print("  KALSHI FORECAST COLLECTOR")
    print(line)
    print(f"  KALSHI_ENV              : {kalshi_env.upper()}")
    print(f"  Source                  : Open-Meteo (https://open-meteo.com)")
    print(f"  Location                : Central Park, NYC")
    print(f"                            ({CENTRAL_PARK_LAT}°N, "
          f"{CENTRAL_PARK_LON}°W)")
    print(f"  Timezone                : {TIMEZONE}")
    hourly = ", ".join(HOURLY_VARS)
    daily = ", ".join(DAILY_VARS)
    print(f"  Hourly variables        : {hourly}")
    print(f"  Daily  variables        : {daily}")
    print(f"  Forecast horizon        : {FORECAST_DAYS} days")
    print(f"  Models ({len(DEFAULT_MODELS)})              : "
          f"{', '.join(DEFAULT_MODELS)}")
    print(f"  Cadence                 : every 6h at "
          f"{schedule} UTC ±5 min jitter")
    print(f"  Database                : {db_path}")
    print(line)
    print()


def main() -> int:
    _configure_logging()
    log = logging.getLogger("kalshi_bot.collect_forecasts")

    # Reuse the existing env-loader so this collector enforces the same
    # KALSHI_ENV / LIVE_TRADING_ALLOWED guards as the market collector.
    # Open-Meteo doesn't need credentials, but stamping the run row
    # with kalshi_env keeps the demo/prod separation pattern intact.
    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2

    db_path = forecast_db_path(data_dir=_DATA_DIR, env=cfg.env)
    _banner(db_path=db_path, kalshi_env=cfg.env)

    stop = threading.Event()
    stop_reason_holder: list[str] = []

    def _on_signal(signum: int, frame: FrameType | None) -> None:
        signame = signal.Signals(signum).name
        log.info(
            "collect_forecasts: %s received; requesting graceful shutdown",
            signame,
        )
        if not stop_reason_holder:
            stop_reason_holder.append(signal_stop_reason(signum))
        stop.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        run_collector(
            db_path=db_path, kalshi_env=cfg.env, stop=stop,
            stop_reason_holder=stop_reason_holder,
        )
        return 0
    except Exception:  # noqa: BLE001 — top-level guard
        log.exception("collect_forecasts: collector crashed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
