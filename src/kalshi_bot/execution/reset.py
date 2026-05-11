"""Deployment reset — explicit operator action to start a fresh trial.

The executor refuses to overwrite an existing ``deployment_state`` row
(see ``ExecutionStore.init_deployment_state``). This module is the only
sanctioned path to clear that state, and it has four binding behaviours:

  1. Interactive confirmation: operator must type the exact phrase
     ``I CONFIRM RESET DEPLOYMENT`` (case-sensitive).
  2. Archive, don't delete: the existing
     ``data/execution_<env>.db`` (and its WAL/SHM siblings if present)
     are renamed to ``...db.archived_<UTC_TIMESTAMP>`` rather than
     removed. Nothing is ever lost.
  3. Refuse mid-trial: Kalshi must report zero open positions and zero
     resting orders for the account before the reset proceeds. A
     deployment with live exposure cannot be reset — the operator must
     either let positions settle or cancel orders manually first.
  4. Persistent audit: every reset (and every refused attempt) appends
     a JSONL record to ``data/reset_audit.log``. The execution DB is
     archived but the audit log persists across resets.

The module's ``reset_deployment`` function takes injected dependencies
(input prompt, timestamp provider, archive-time-suffix) so it can be
tested without touching real stdin or wall-clock time. The CLI wrapper
in ``scripts/reset_deployment.py`` provides production wiring.
"""

from __future__ import annotations

import getpass
import json
import logging
import shutil
import socket
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from kalshi_bot.client import KalshiClient


_LOG = logging.getLogger("kalshi_bot.execution.reset")


# Confirmation phrase — case-sensitive. Long enough that an accidental
# carriage return or paste cannot match it. Short enough that an
# operator who genuinely intends to reset can type it without copying.
CONFIRMATION_PHRASE = "I CONFIRM RESET DEPLOYMENT"


# Default audit log path — outside the execution DB so it survives
# every reset.
DEFAULT_AUDIT_LOG_PATH = Path("data/reset_audit.log")


@dataclass(frozen=True)
class ResetResult:
    """Outcome of a single reset attempt."""

    succeeded: bool
    reason: str                              # operator-facing message
    archive_path: Path | None                # set only on success
    refusal_code: str | None                 # set only on failure


def _utc_timestamp_iso() -> str:
    """Default timestamp provider for archive suffixes and audit log.

    Format ``YYYY-MM-DDTHH-MM-SSZ`` — filesystem-safe (no colons),
    sortable, matches the convention used by existing calibration runs.
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")


def _operator_host() -> str:
    """Stable identifier for who/where ran the reset."""
    try:
        user = getpass.getuser()
    except Exception:
        user = "unknown"
    try:
        host = socket.gethostname()
    except Exception:
        host = "unknown"
    return f"{user}@{host}"


def _read_deployment_state_summary(
    db_path: Path,
) -> dict[str, object] | None:
    """Read the deployment_state row directly via SQLite (no executor
    instantiation needed). Returns None if the DB or the row is absent.

    Read-only — opens the DB with ``mode=ro`` URI to avoid touching
    WAL/SHM state that's about to be archived.
    """
    if not db_path.is_file():
        return None
    uri = f"file:{db_path}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
    except sqlite3.OperationalError:
        return None
    try:
        with closing(conn.execute(
            "SELECT deployment_started_at_ms, "
            "deployment_starting_balance_cents, commitment_doc_sha256, "
            "backtest_config_sha256, calibration_config_sha256 "
            "FROM deployment_state WHERE id = 1"
        )) as cur:
            row = cur.fetchone()
    except sqlite3.OperationalError:
        # Schema may not exist yet (DB created but never initialised).
        return None
    finally:
        conn.close()
    if row is None:
        return None
    return {
        "deployment_started_at_ms": row[0],
        "deployment_starting_balance_cents": row[1],
        "commitment_doc_sha256": row[2],
        "backtest_config_sha256": row[3],
        "calibration_config_sha256": row[4],
    }


def _archive_db_files(db_path: Path, *, suffix: str) -> Path:
    """Rename db + WAL + SHM siblings to the archive suffix.

    Returns the archive path of the main DB file. WAL/SHM files are
    archived alongside (same suffix) but their paths aren't returned —
    callers don't need them; the audit log records the main path.
    """
    archive_main = db_path.with_name(f"{db_path.name}.archived_{suffix}")
    shutil.move(str(db_path), str(archive_main))
    for sibling_suffix in ("-wal", "-shm"):
        sibling = db_path.with_name(f"{db_path.name}{sibling_suffix}")
        if sibling.is_file():
            archive_sibling = db_path.with_name(
                f"{db_path.name}{sibling_suffix}.archived_{suffix}"
            )
            shutil.move(str(sibling), str(archive_sibling))
    return archive_main


def _append_audit(
    audit_log_path: Path,
    record: dict[str, object],
) -> None:
    """Append one JSONL record to the audit log.

    File mode 0600 — may contain account balance and SHA-256s.
    Created with that mode on first write; existing files keep
    whatever mode they have (operator's discretion).
    """
    audit_log_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not audit_log_path.exists()
    with audit_log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
    if is_new:
        try:
            audit_log_path.chmod(0o600)
        except OSError:
            _LOG.warning(
                "reset: failed to chmod 0600 on new audit log %s",
                audit_log_path,
            )


def reset_deployment(
    *,
    db_path: Path,
    client: KalshiClient,
    reason: str,
    confirmation_input: Callable[[], str],
    audit_log_path: Path = DEFAULT_AUDIT_LOG_PATH,
    timestamp_provider: Callable[[], str] = _utc_timestamp_iso,
    operator_host_provider: Callable[[], str] = _operator_host,
) -> ResetResult:
    """Reset a deployment. See module docstring for full semantics.

    All arguments are explicit so this is testable without mocking
    builtins. The CLI wrapper in scripts/reset_deployment.py supplies
    the real input/timestamp/host providers.

    The function never raises on operational failure — every refusal
    is reported via ``ResetResult`` so the caller (CLI or test) can
    surface a clean non-zero exit. It does raise on programming
    errors (e.g., invalid arguments) and on unexpected I/O failures
    that suggest a deeper problem.
    """
    if not reason or not reason.strip():
        raise ValueError("reset reason must be a non-empty string")

    ts_now = timestamp_provider()
    operator = operator_host_provider()

    # --- Step 1: nothing to reset? ---
    if not db_path.is_file():
        record = {
            "ts": ts_now,
            "operator": operator,
            "db_path": str(db_path),
            "reason": reason,
            "outcome": "no_db_to_reset",
        }
        _append_audit(audit_log_path, record)
        return ResetResult(
            succeeded=False,
            reason=(
                f"No execution DB found at {db_path}. Nothing to reset. "
                "If you expected an active deployment, check KALSHI_ENV."
            ),
            archive_path=None,
            refusal_code="no_db_to_reset",
        )

    # --- Step 2: refuse if Kalshi has live exposure ---
    positions = client.get_positions()
    open_positions = [p for p in positions if p.position != 0]

    open_orders: list[object] = []
    cursor: str | None = None
    while True:
        page, next_cursor = client.get_orders(
            status="resting", limit=100, cursor=cursor,
        )
        open_orders.extend(page)
        if not next_cursor:
            break
        cursor = next_cursor

    if open_positions or open_orders:
        record = {
            "ts": ts_now,
            "operator": operator,
            "db_path": str(db_path),
            "reason": reason,
            "outcome": "refused_live_exposure",
            "open_positions_count": len(open_positions),
            "open_orders_count": len(open_orders),
            "open_position_tickers": sorted({
                p.ticker for p in open_positions
            }),
        }
        _append_audit(audit_log_path, record)
        return ResetResult(
            succeeded=False,
            reason=(
                f"Refusing to reset: Kalshi reports "
                f"{len(open_positions)} open position(s) and "
                f"{len(open_orders)} resting order(s). "
                "Let positions settle or cancel orders manually before "
                "resetting deployment state."
            ),
            archive_path=None,
            refusal_code="refused_live_exposure",
        )

    # --- Step 3: snapshot the existing deployment state for the audit log ---
    prev_state = _read_deployment_state_summary(db_path)
    balance = client.get_balance()

    # --- Step 4: interactive confirmation ---
    typed = confirmation_input()
    if typed != CONFIRMATION_PHRASE:
        record = {
            "ts": ts_now,
            "operator": operator,
            "db_path": str(db_path),
            "reason": reason,
            "outcome": "refused_no_confirmation",
            "received_phrase_len": len(typed),
        }
        _append_audit(audit_log_path, record)
        return ResetResult(
            succeeded=False,
            reason=(
                f"Confirmation phrase did not match. "
                f"Expected exactly: {CONFIRMATION_PHRASE!r} "
                "(case-sensitive). No changes made."
            ),
            archive_path=None,
            refusal_code="refused_no_confirmation",
        )

    # --- Step 5: write the attempt audit record BEFORE archiving ---
    # If _archive_db_files raises mid-flight (disk full, permission
    # denied, partial WAL/SHM rename), we must already have a durable
    # record of the attempt so a forensic operator can reconstruct
    # what was tried. The expected_archive_path is computed
    # deterministically from the same suffix _archive_db_files uses.
    expected_archive_path = db_path.with_name(
        f"{db_path.name}.archived_{ts_now}"
    )
    attempt_record = {
        "ts": ts_now,
        "operator": operator,
        "db_path": str(db_path),
        "archive_path": str(expected_archive_path),
        "reason": reason,
        "outcome": "reset_archive_attempting",
        "kalshi_balance_cents_at_reset": balance.balance_cents,
        "previous_deployment_state": prev_state,
    }
    _append_audit(audit_log_path, attempt_record)

    # --- Step 6: archive ---
    archive_path = _archive_db_files(db_path, suffix=ts_now)

    # --- Step 7: write the completion audit record AFTER archive succeeds ---
    completion_record = {
        "ts": ts_now,
        "operator": operator,
        "db_path": str(db_path),
        "archive_path": str(archive_path),
        "reason": reason,
        "outcome": "reset_completed",
        "kalshi_balance_cents_at_reset": balance.balance_cents,
        "previous_deployment_state": prev_state,
    }
    _append_audit(audit_log_path, completion_record)
    return ResetResult(
        succeeded=True,
        reason=(
            f"Deployment reset complete. Archived to {archive_path}. "
            f"Audit appended to {audit_log_path}. "
            "Next executor instantiation will be a fresh cold-start."
        ),
        archive_path=archive_path,
        refusal_code=None,
    )


__all__ = [
    "CONFIRMATION_PHRASE",
    "DEFAULT_AUDIT_LOG_PATH",
    "ResetResult",
    "reset_deployment",
]
