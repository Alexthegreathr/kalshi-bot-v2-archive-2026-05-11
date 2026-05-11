"""Reset deployment state — explicit operator action.

Usage:
    python scripts/reset_deployment.py --reason "starting fresh trial after halt"

What this does:
  1. Loads KalshiConfig from the .env / KALSHI_ENV environment.
  2. Verifies Kalshi has no open positions and no resting orders for
     the account. Refuses if either is non-zero.
  3. Reads the existing deployment_state row from the execution DB
     (if it exists) so the audit log captures what was reset.
  4. Prompts for the exact phrase 'I CONFIRM RESET DEPLOYMENT'
     (case-sensitive). Anything else aborts with no changes.
  5. Archives data/execution_<env>.db (and its WAL/SHM siblings, if
     present) to data/execution_<env>.db.archived_<UTC_TIMESTAMP>.
     Files are RENAMED, not deleted. Nothing is ever lost.
  6. Appends a JSONL record to data/reset_audit.log capturing
     timestamp, operator, reason, previous deployment state, and
     Kalshi balance at the moment of reset.

The execution DB is archived intact so you can re-attach via SQLite
read-only mode if you ever need to forensically reconstruct prior
trial activity.

Refusal cases (each returns non-zero with a clear message):
  - --reason missing or empty
  - KALSHI_ENV / LIVE_TRADING_ALLOWED not set
  - DB does not exist (nothing to reset)
  - Kalshi reports open positions or resting orders
  - Confirmation phrase did not match exactly

This script does NOT require a fresh deployment token. Preflight
authorises new trading; reset is the inverse operation. The
interactive confirmation phrase IS the gate.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from kalshi_bot.client import KalshiClient
from kalshi_bot.config import load_config
from kalshi_bot.execution.reset import (
    CONFIRMATION_PHRASE,
    DEFAULT_AUDIT_LOG_PATH,
    reset_deployment,
)
from kalshi_bot.execution.schema import execution_db_path


_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reset deployment state. Archives the execution DB and "
            "clears deployment_state so the next executor run starts "
            "a fresh trial."
        ),
    )
    parser.add_argument(
        "--reason",
        required=True,
        help=(
            "Required. Why is the deployment being reset? Logged to "
            "data/reset_audit.log permanently."
        ),
    )
    return parser.parse_args()


def _confirmation_prompt() -> str:
    """Read the confirmation phrase from stdin.

    Print a banner with what's about to happen so the operator has full
    context at the moment of confirmation, then read one line. Returned
    string is matched verbatim against CONFIRMATION_PHRASE — no
    case-folding, no whitespace stripping beyond a single trailing
    newline (which input() removes).
    """
    print()
    print("=" * 72)
    print("  DEPLOYMENT RESET — explicit operator action")
    print("=" * 72)
    print()
    print(
        "The execution DB will be archived (NOT deleted) and the next "
        "executor run will be a fresh cold-start. The deployment_state "
        "row, including the locked commitment-doc and threshold "
        "hashes, will be replaced."
    )
    print()
    print(f"To confirm, type the exact phrase (case-sensitive):")
    print(f"  {CONFIRMATION_PHRASE}")
    print()
    return input("> ")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args()
    reason = args.reason.strip()
    if not reason:
        print("--reason must be a non-empty string.", file=sys.stderr)
        return 2

    try:
        config = load_config()
    except Exception as exc:  # noqa: BLE001 — surface any config error
        print(f"Failed to load config: {exc}", file=sys.stderr)
        return 2

    db_path = _PROJECT_ROOT / execution_db_path(config.env)
    audit_log_path = _PROJECT_ROOT / DEFAULT_AUDIT_LOG_PATH

    client = KalshiClient(config)
    try:
        result = reset_deployment(
            db_path=db_path,
            client=client,
            reason=reason,
            confirmation_input=_confirmation_prompt,
            audit_log_path=audit_log_path,
        )
    finally:
        client.close()

    print()
    print(result.reason)
    return 0 if result.succeeded else 1


if __name__ == "__main__":
    sys.exit(main())
