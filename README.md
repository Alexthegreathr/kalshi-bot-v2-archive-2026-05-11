# kalshi-bot

Boring, well-tested Kalshi prediction-market trading bot.
Beginner-grade capital ($125), correctness over cleverness.

## Status

**Phase 1 — Auth and HTTP client.** Only signed REST access to Kalshi is
implemented. There is no strategy, no execution, no WebSocket feed yet.
See the project brief for the full six-phase plan.

## Setup

```
cd /root/kalshi-bot-v2
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# fill in KALSHI_DEMO_API_KEY_ID and confirm KALSHI_DEMO_PRIVATE_KEY_PATH
```

## Phase 1 verification

Run the test suite:
```
pytest -q
mypy --strict src tests scripts
```

Run the live demo smoke test:
```
python scripts/smoke_test.py
```

The smoke test prints a banner showing which environment is active
before any HTTP request fires, then exercises every supported endpoint.

## Two-key environment layout

- `KALSHI_ENV=demo` → loads `KALSHI_DEMO_API_KEY_ID` and
  `KALSHI_DEMO_PRIVATE_KEY_PATH`. No second flag required.
- `KALSHI_ENV=prod` → requires **both** `KALSHI_ENV=prod` AND
  `LIVE_TRADING_ALLOWED=true`. Either alone fails loudly with a clear
  `ConfigError`.

## Money handling

All money values internally are integer cents. Floats and money do not
mix. Conversions to/from Kalshi's decimal-string format happen at the
boundary in `models.py`.
