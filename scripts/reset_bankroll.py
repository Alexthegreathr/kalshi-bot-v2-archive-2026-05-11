"""Manually update bankroll_cents in config/risk.yaml.

Usage:
    python scripts/reset_bankroll.py --reason "deposited additional $50"

The script:
  1. Requires --reason; rejects empty strings.
  2. Reads the current bankroll from config/risk.yaml.
  3. Prompts for a new value and a y/N confirmation.
  4. Writes the updated YAML preserving structure.
  5. Appends a JSONL audit line to config/bankroll_history.log.

The audit file is .gitignored. Treat it as authoritative when
investigating any bankroll discrepancy.
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_RISK_YAML = _PROJECT_ROOT / "config" / "risk.yaml"
_HISTORY_LOG = _PROJECT_ROOT / "config" / "bankroll_history.log"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Update the fixed bankroll value in config/risk.yaml.",
    )
    parser.add_argument(
        "--reason",
        required=True,
        help="Required. Why is the bankroll changing? Logged to audit file.",
    )
    parser.add_argument(
        "--new-cents",
        type=int,
        default=None,
        help="New bankroll in integer cents. If omitted, you'll be prompted.",
    )
    return parser.parse_args()


def _read_yaml(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as fh:
        data: object = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise SystemExit(f"{path} is not a YAML mapping at top level.")
    return data


def _write_yaml(path: Path, data: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False)


def _append_audit(
    *,
    old_cents: int,
    new_cents: int,
    reason: str,
    actor: str,
) -> None:
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "actor": actor,
        "old_cents": old_cents,
        "new_cents": new_cents,
        "delta_cents": new_cents - old_cents,
        "reason": reason,
    }
    _HISTORY_LOG.parent.mkdir(parents=True, exist_ok=True)
    with _HISTORY_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def main() -> int:
    args = _parse_args()
    reason = args.reason.strip()
    if not reason:
        print("--reason must be a non-empty string.", file=sys.stderr)
        return 2

    if not _RISK_YAML.is_file():
        print(f"{_RISK_YAML} not found.", file=sys.stderr)
        return 2

    data = _read_yaml(_RISK_YAML)
    old_value = data.get("bankroll_cents")
    if not isinstance(old_value, int):
        print(
            f"bankroll_cents in {_RISK_YAML} is not an integer "
            f"(got {type(old_value).__name__}). Refusing to update.",
            file=sys.stderr,
        )
        return 2

    if args.new_cents is not None:
        new_value = args.new_cents
    else:
        raw = input(f"Current bankroll: {old_value} cents. New value (cents): ")
        try:
            new_value = int(raw.strip())
        except ValueError:
            print("Not an integer. Aborting.", file=sys.stderr)
            return 2

    if new_value <= 0:
        print("New bankroll must be a positive integer. Aborting.", file=sys.stderr)
        return 2

    if new_value == old_value:
        print("New value equals current value. Nothing to do.")
        return 0

    print()
    print(f"  CHANGE: {old_value} cents  →  {new_value} cents")
    print(f"  REASON: {reason}")
    print()
    confirm = input("Confirm? [y/N]: ").strip().lower()
    if confirm != "y":
        print("Cancelled. No changes written.")
        return 1

    data["bankroll_cents"] = new_value
    _write_yaml(_RISK_YAML, data)

    try:
        actor = getpass.getuser()
    except Exception:
        actor = "unknown"

    _append_audit(
        old_cents=old_value,
        new_cents=new_value,
        reason=reason,
        actor=actor,
    )

    print(f"Updated {_RISK_YAML}.")
    print(f"Audit appended to {_HISTORY_LOG}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
