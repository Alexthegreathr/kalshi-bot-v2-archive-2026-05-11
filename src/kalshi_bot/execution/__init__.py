"""Phase 5 execution package — live order placement and audit logging.

Public surface:
  - Executor                 — top-level orchestrator (executor.py)
  - ExecutionStore           — single-writer SQLite store (store.py)
  - HaltChecker (Protocol)   — pluggable halt-criterion contract (executor.py)
  - AlwaysOkHaltChecker      — explicit no-op stub used in step 2 only
  - PositionMismatchError    — startup reconciliation failure
  - PendingLostStatus        — sentinel for orphaned pre-placement rows

Step 2 builds the executor and wires it to KalshiClient + ExecutionStore +
UserStreamCollector. The four real halt criteria land in step 3.

Single-writer invariant: ExecutionStore is the sole writer to
``data/execution_<env>.db``. UserStreamCollector receives WS events via
callbacks and forwards them through the executor — never opens its own
connection to the execution DB. See module docstrings on
``ExecutionStore`` and ``UserStreamCollector`` for the full statement.
"""

from kalshi_bot.execution.executor import (
    AlwaysOkHaltChecker,
    Executor,
    ExecutorGateError,
    HaltCheckContext,
    HaltChecker,
    HaltCheckResult,
    PositionMismatchError,
)
from kalshi_bot.execution.halt_checks import (
    CHECK_NAME_CAPITAL_FLOOR,
    CHECK_NAME_CAPITAL_UNCHANGED,
    CHECK_NAME_EDGE_EVIDENCE_AGE,
    CHECK_NAME_THRESHOLD_UNMODIFIED,
    CapitalFloorChecker,
    CapitalUnchangedChecker,
    EdgeEvidenceAgeChecker,
    ThresholdUnmodifiedChecker,
    check_capital_floor,
    check_capital_unchanged,
    check_edge_evidence_age,
    check_threshold_unmodified,
    sha256_of_file,
)
from kalshi_bot.execution.store import ExecutionStore

__all__ = [
    "AlwaysOkHaltChecker",
    "CapitalFloorChecker",
    "CapitalUnchangedChecker",
    "CHECK_NAME_CAPITAL_FLOOR",
    "CHECK_NAME_CAPITAL_UNCHANGED",
    "CHECK_NAME_EDGE_EVIDENCE_AGE",
    "CHECK_NAME_THRESHOLD_UNMODIFIED",
    "check_capital_floor",
    "check_capital_unchanged",
    "check_edge_evidence_age",
    "check_threshold_unmodified",
    "EdgeEvidenceAgeChecker",
    "Executor",
    "ExecutorGateError",
    "ExecutionStore",
    "HaltCheckContext",
    "HaltChecker",
    "HaltCheckResult",
    "PositionMismatchError",
    "sha256_of_file",
    "ThresholdUnmodifiedChecker",
]
