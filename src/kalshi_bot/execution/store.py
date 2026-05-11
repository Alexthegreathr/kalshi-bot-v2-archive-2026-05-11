"""ExecutionStore — single-writer SQLite store for the execution audit DB.

============================================================================
SINGLE-WRITER INVARIANT — read this before adding any new write path.
============================================================================
The Executor is the sole writer to ``data/execution_<env>.db``.
UserStreamCollector receives WebSocket events via callbacks and forwards
them through the executor — it never opens its own DB connection. Other
modules (preflight, status reports, reconciliation scripts) MAY open
read-only connections; they MUST NOT open a writeable one. WAL mode lets
read-only consumers query the same file without blocking writes.

If a future caller needs to write, route the write through the existing
executor or create a new owning process — do NOT add a second writer.
A second writer breaks the audit guarantee that every state mutation has
a single, ordered sequence of writes from a known module.
============================================================================

Public API surface (each method is a single transaction):
  - record_intent              — write one intents row
  - prepersist_order           — write a 'pending' orders row, returns row id
  - mark_order_placed          — UPDATE row to 'resting' with response body
  - mark_order_rejected        — UPDATE row to 'rejected' with reason
  - mark_order_pending_lost    — UPDATE row to 'pending_lost' (recon only)
  - apply_order_status_update  — UPDATE row from a user_orders WS message
  - record_fill                — INSERT fills row (idempotent on trade_id)
  - record_halt_event          — INSERT halt_events row
  - record_lifecycle           — INSERT lifecycle row
  - get_or_init_deployment_state — singleton getter+initializer
  - list_open_orders           — for reconciliation
  - get_order_by_client_id     — for reconciliation
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kalshi_bot.execution.schema import SCHEMA
from kalshi_bot.storage import now_ms


# Order status constants — single source of truth.
ORDER_STATUS_PENDING = "pending"
ORDER_STATUS_RESTING = "resting"
ORDER_STATUS_PARTIALLY_FILLED = "partially_filled"
ORDER_STATUS_EXECUTED = "executed"
ORDER_STATUS_CANCELED = "canceled"
ORDER_STATUS_REJECTED = "rejected"
ORDER_STATUS_PENDING_LOST = "pending_lost"

_TERMINAL_STATUSES: frozenset[str] = frozenset({
    ORDER_STATUS_EXECUTED,
    ORDER_STATUS_CANCELED,
    ORDER_STATUS_REJECTED,
    ORDER_STATUS_PENDING_LOST,
})


@dataclass(frozen=True)
class DeploymentState:
    """Snapshot of the deployment_state singleton row.

    ``backtest_config_sha256`` and ``calibration_config_sha256`` are
    captured at first cold-start. Empty strings mean they were never
    populated (legacy DBs or test fixtures); the threshold-unmodified
    halt check refuses to run with an empty locked hash.
    """

    deployment_started_at_ms: int
    deployment_starting_balance_cents: int
    commitment_doc_sha256: str
    backtest_config_sha256: str = ""
    calibration_config_sha256: str = ""


@dataclass(frozen=True)
class StoredOrder:
    """In-memory view of an orders row, for reconciliation logic."""

    id: int
    client_order_id: str
    intent_id: int | None
    created_at_ms: int
    placed_at_ms: int | None
    order_id: str | None
    ticker: str
    side: str
    count: int
    limit_price_cents: int
    expiration_ts: int
    status: str
    rejection_reason: str | None


class ExecutionStore:
    """Synchronous single-writer wrapper around the execution audit DB.

    See module docstring for the single-writer invariant. Not thread-safe.
    """

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._conn = sqlite3.connect(
            str(path), isolation_level=None, check_same_thread=False
        )
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.executescript(SCHEMA)

    @property
    def path(self) -> Path:
        return self._path

    def close(self) -> None:
        self._conn.close()

    # ----- intents -----

    def record_intent(
        self,
        *,
        tick_at_ms: int,
        ticker: str,
        side: str,
        direction: str,
        size_contracts: int,
        limit_price_cents: int,
        model_probability: float,
        reason: str,
        status: str,
        rejection_reason: str | None = None,
    ) -> int:
        """Insert one intents row. Returns the new row id."""
        if status not in {"accepted", "rejected_pre_placement"}:
            raise ValueError(
                f"intent status must be 'accepted' or "
                f"'rejected_pre_placement', got {status!r}"
            )
        cur = self._conn.execute(
            "INSERT INTO intents (tick_at_ms, ticker, side, direction, "
            "size_contracts, limit_price_cents, model_probability, reason, "
            "status, rejection_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                tick_at_ms, ticker, side, direction, size_contracts,
                limit_price_cents, model_probability, reason, status,
                rejection_reason,
            ),
        )
        row_id = cur.lastrowid
        if row_id is None:
            raise RuntimeError("sqlite did not return a lastrowid for intents insert")
        return row_id

    # ----- orders -----

    def prepersist_order(
        self,
        *,
        client_order_id: str,
        intent_id: int | None,
        ticker: str,
        side: str,
        count: int,
        limit_price_cents: int,
        expiration_ts: int,
        request_body_json: str,
    ) -> int:
        """Pre-persist an orders row in 'pending' state.

        Per brief Q2: this row is durably committed BEFORE the HTTP send,
        so a crash between this call and the response is reconcilable on
        restart by querying Kalshi for client_order_id.
        """
        ts = now_ms()
        cur = self._conn.execute(
            "INSERT INTO orders (client_order_id, intent_id, created_at_ms, "
            "ticker, side, count, limit_price_cents, expiration_ts, status, "
            "request_body_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                client_order_id, intent_id, ts, ticker, side, count,
                limit_price_cents, expiration_ts, ORDER_STATUS_PENDING,
                request_body_json,
            ),
        )
        row_id = cur.lastrowid
        if row_id is None:
            raise RuntimeError("sqlite did not return a lastrowid for orders insert")
        return row_id

    def mark_order_placed(
        self,
        *,
        order_row_id: int,
        order_id: str,
        status: str,
        response_body_json: str,
    ) -> None:
        """Update a pre-persisted order row with Kalshi's response.

        Only transitions from 'pending'. Refuses to overwrite a row that
        a fill or order-update WS message has already advanced past
        'pending' — that path uses ``apply_order_status_update``.
        """
        ts = now_ms()
        self._conn.execute(
            "UPDATE orders SET placed_at_ms = ?, order_id = ?, status = ?, "
            "response_body_json = ? "
            "WHERE id = ? AND status = ?",
            (ts, order_id, status, response_body_json, order_row_id,
             ORDER_STATUS_PENDING),
        )

    def mark_order_rejected(
        self,
        *,
        order_row_id: int,
        rejection_reason: str,
        response_body_json: str | None = None,
    ) -> None:
        """Mark a pending order row as rejected — Kalshi returned non-2xx
        OR our request never made it across the wire."""
        self._conn.execute(
            "UPDATE orders SET status = ?, rejection_reason = ?, "
            "response_body_json = ? WHERE id = ? AND status = ?",
            (ORDER_STATUS_REJECTED, rejection_reason, response_body_json,
             order_row_id, ORDER_STATUS_PENDING),
        )

    def mark_order_pending_lost(
        self,
        *,
        order_row_id: int,
        reason: str,
    ) -> None:
        """Reconciliation discovered Kalshi has no record of this row.

        Audit-trail status: we know we tried, we know Kalshi doesn't
        have it. Do NOT retry; surface in startup log as known anomaly.
        """
        self._conn.execute(
            "UPDATE orders SET status = ?, rejection_reason = ? "
            "WHERE id = ? AND status = ?",
            (ORDER_STATUS_PENDING_LOST, reason, order_row_id,
             ORDER_STATUS_PENDING),
        )

    def apply_order_status_update(
        self,
        *,
        order_id: str,
        new_status: str,
    ) -> bool:
        """Update an orders row's status from a user_orders WS message
        OR from reconciliation against Kalshi's listing.

        Lookup is by Kalshi's ``order_id`` (not our row id). Returns True
        if a row was actually updated. Refuses to back-track past a
        terminal status.

        Note: a False return is ambiguous between "no such order_id" and
        "row exists but is terminal". Callers needing to distinguish
        (e.g., to audit-log unknown orders) should query
        ``has_order_with_id`` first.
        """
        # Single guard: never overwrite a terminal status.
        cur = self._conn.execute(
            "UPDATE orders SET status = ? "
            "WHERE order_id = ? AND status NOT IN "
            "(?, ?, ?, ?)",
            (new_status, order_id,
             ORDER_STATUS_EXECUTED, ORDER_STATUS_CANCELED,
             ORDER_STATUS_REJECTED, ORDER_STATUS_PENDING_LOST),
        )
        return cur.rowcount > 0

    def has_order_with_id(self, order_id: str) -> bool:
        """Return True if any orders row carries this Kalshi order_id."""
        with closing(self._conn.execute(
            "SELECT 1 FROM orders WHERE order_id = ? LIMIT 1",
            (order_id,),
        )) as cur:
            return cur.fetchone() is not None

    def get_order_by_client_id(self, client_order_id: str) -> StoredOrder | None:
        with closing(self._conn.execute(
            "SELECT id, client_order_id, intent_id, created_at_ms, "
            "placed_at_ms, order_id, ticker, side, count, "
            "limit_price_cents, expiration_ts, status, rejection_reason "
            "FROM orders WHERE client_order_id = ?",
            (client_order_id,),
        )) as cur:
            row = cur.fetchone()
        if row is None:
            return None
        return _row_to_stored_order(row)

    def list_pending_orders(self) -> list[StoredOrder]:
        """All rows still in 'pending' state — used by startup reconciliation."""
        with closing(self._conn.execute(
            "SELECT id, client_order_id, intent_id, created_at_ms, "
            "placed_at_ms, order_id, ticker, side, count, "
            "limit_price_cents, expiration_ts, status, rejection_reason "
            "FROM orders WHERE status = ?",
            (ORDER_STATUS_PENDING,),
        )) as cur:
            rows = cur.fetchall()
        return [_row_to_stored_order(r) for r in rows]

    def list_orders_with_position(self) -> list[StoredOrder]:
        """Orders in non-terminal states that imply a live position.

        Used by reconciliation to compute "what positions does our local
        DB believe we hold." A more accurate computation would project
        fills against orders, but for first-cut reconciliation the set of
        non-terminal orders is the right Kalshi-side comparison surface.
        """
        with closing(self._conn.execute(
            "SELECT id, client_order_id, intent_id, created_at_ms, "
            "placed_at_ms, order_id, ticker, side, count, "
            "limit_price_cents, expiration_ts, status, rejection_reason "
            "FROM orders WHERE status NOT IN (?, ?, ?, ?)",
            (ORDER_STATUS_EXECUTED, ORDER_STATUS_CANCELED,
             ORDER_STATUS_REJECTED, ORDER_STATUS_PENDING_LOST),
        )) as cur:
            rows = cur.fetchall()
        return [_row_to_stored_order(r) for r in rows]

    # ----- fills -----

    def record_fill(
        self,
        *,
        trade_id: str,
        order_id: str,
        client_order_id: str | None,
        ticker: str,
        side: str,
        action: str,
        count: int,
        yes_price_cents: int | None,
        no_price_cents: int | None,
        is_taker: bool,
        fee_cost_cents: int,
        ts_ms: int,
        post_position: int | None,
        raw_payload_json: str,
    ) -> bool:
        """Insert a fill row.

        Returns True if inserted, False if a row with this trade_id
        already existed (idempotent — the same fill arriving twice is a
        Kalshi-side replay, not new information).
        """
        try:
            self._conn.execute(
                "INSERT INTO fills (trade_id, order_id, client_order_id, "
                "ticker, side, action, count, yes_price_cents, no_price_cents, "
                "is_taker, fee_cost_cents, ts_ms, post_position, "
                "raw_payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    trade_id, order_id, client_order_id, ticker, side, action,
                    count, yes_price_cents, no_price_cents,
                    1 if is_taker else 0, fee_cost_cents, ts_ms, post_position,
                    raw_payload_json,
                ),
            )
            return True
        except sqlite3.IntegrityError:
            return False

    # ----- halt events -----

    def record_halt_event(
        self,
        *,
        check_name: str,
        should_halt: bool,
        reason: str | None,
        ts_ms: int | None = None,
    ) -> None:
        """Insert one halt_events row.

        Called for EVERY check evaluation, including those that return OK,
        per Q-S2-3. The audit trail proves the checks ran on every tick.
        """
        ts = now_ms() if ts_ms is None else ts_ms
        self._conn.execute(
            "INSERT INTO halt_events (ts_ms, check_name, should_halt, reason) "
            "VALUES (?, ?, ?, ?)",
            (ts, check_name, 1 if should_halt else 0, reason),
        )

    # ----- lifecycle -----

    def record_lifecycle(
        self,
        *,
        kind: str,
        payload: dict[str, Any],
        ts_ms: int | None = None,
    ) -> None:
        """Insert one lifecycle row — opaque event log.

        Used for control messages from UserStreamCollector, startup /
        shutdown markers, and reconciliation snapshots.
        """
        if kind not in {"control", "reconciliation", "startup", "shutdown"}:
            raise ValueError(
                f"lifecycle kind must be one of "
                f"control/reconciliation/startup/shutdown, got {kind!r}"
            )
        ts = now_ms() if ts_ms is None else ts_ms
        self._conn.execute(
            "INSERT INTO lifecycle (ts_ms, kind, payload_json) VALUES (?, ?, ?)",
            (ts, kind, json.dumps(payload, sort_keys=True)),
        )

    # ----- deployment state -----

    def get_deployment_state(self) -> DeploymentState | None:
        """Return the singleton row, or None if not yet initialised."""
        with closing(self._conn.execute(
            "SELECT deployment_started_at_ms, "
            "deployment_starting_balance_cents, commitment_doc_sha256, "
            "backtest_config_sha256, calibration_config_sha256 "
            "FROM deployment_state WHERE id = 1"
        )) as cur:
            row = cur.fetchone()
        if row is None:
            return None
        return DeploymentState(
            deployment_started_at_ms=row[0],
            deployment_starting_balance_cents=row[1],
            commitment_doc_sha256=row[2],
            backtest_config_sha256=row[3],
            calibration_config_sha256=row[4],
        )

    def init_deployment_state(
        self,
        *,
        starting_balance_cents: int,
        commitment_doc_sha256: str,
        backtest_config_sha256: str = "",
        calibration_config_sha256: str = "",
    ) -> DeploymentState:
        """Insert the singleton row. Refuses to overwrite an existing row.

        Per brief step 4: subsequent starts must read the existing row;
        overwriting requires explicit operator action via
        ``scripts/reset_deployment.py`` (not this method).

        ``backtest_config_sha256`` and ``calibration_config_sha256``
        default to empty string for legacy callers; production paths in
        step 3+ pass real hashes computed from the on-disk files at
        first cold-start.
        """
        existing = self.get_deployment_state()
        if existing is not None:
            raise RuntimeError(
                "deployment_state row already exists; refusing to overwrite. "
                "Use scripts/reset_deployment.py for explicit re-initialisation."
            )
        ts = now_ms()
        self._conn.execute(
            "INSERT INTO deployment_state (id, deployment_started_at_ms, "
            "deployment_starting_balance_cents, commitment_doc_sha256, "
            "backtest_config_sha256, calibration_config_sha256) "
            "VALUES (1, ?, ?, ?, ?, ?)",
            (ts, starting_balance_cents, commitment_doc_sha256,
             backtest_config_sha256, calibration_config_sha256),
        )
        return DeploymentState(
            deployment_started_at_ms=ts,
            deployment_starting_balance_cents=starting_balance_cents,
            commitment_doc_sha256=commitment_doc_sha256,
            backtest_config_sha256=backtest_config_sha256,
            calibration_config_sha256=calibration_config_sha256,
        )

    # ----- fee aggregation (used by check_capital_unchanged) -----

    def sum_fees_paid_cents(self) -> int:
        """Sum ``fee_cost_cents`` across all fills.

        Used by check_capital_unchanged. Returns 0 if no fills yet.
        """
        with closing(self._conn.execute(
            "SELECT COALESCE(SUM(fee_cost_cents), 0) FROM fills"
        )) as cur:
            row = cur.fetchone()
        return int(row[0]) if row else 0

    # ----- settlements (Phase 5b) -----

    def record_settlement(
        self,
        *,
        ticker: str,
        event_ticker: str,
        market_result: str,
        settled_at_ms: int,
        yes_count: int,
        no_count: int,
        cost_basis_cents: int,
        revenue_cents: int,
        fee_cost_cents: int,
        realized_pnl_cents: int,
        raw_payload_json: str,
    ) -> bool:
        """Insert one settlements row.

        Returns True if inserted, False if a row with the composite key
        ``(ticker, event_ticker, settled_at_ms)`` already exists.
        Idempotent — running detect twice yields the same table.

        ``realized_pnl_cents`` is computed by the caller from the
        Kalshi-authoritative ``revenue_cents`` minus
        ``cost_basis_cents`` minus ``fee_cost_cents``. Stored for audit
        and never recomputed on read.
        """
        try:
            self._conn.execute(
                "INSERT INTO settlements (ticker, event_ticker, market_result, "
                "settled_at_ms, yes_count, no_count, cost_basis_cents, "
                "revenue_cents, fee_cost_cents, realized_pnl_cents, "
                "raw_payload_json, detected_at_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ticker, event_ticker, market_result, settled_at_ms,
                    yes_count, no_count, cost_basis_cents, revenue_cents,
                    fee_cost_cents, realized_pnl_cents, raw_payload_json,
                    now_ms(),
                ),
            )
            return True
        except sqlite3.IntegrityError:
            return False

    def latest_settled_at_ms(self) -> int | None:
        """Watermark for incremental settlement polling.

        Returns the maximum ``settled_at_ms`` across recorded
        settlements, or None if the table is empty (cold start).
        Callers convert to Unix seconds when constructing the
        Kalshi ``min_ts`` query parameter.
        """
        with closing(self._conn.execute(
            "SELECT MAX(settled_at_ms) FROM settlements"
        )) as cur:
            row = cur.fetchone()
        if row is None or row[0] is None:
            return None
        return int(row[0])

    def sum_realized_pnl_cents(self) -> int:
        """Sum ``realized_pnl_cents`` across all recorded settlements.

        Used by check_capital_unchanged. Returns 0 if no settlements
        yet (which is the cold-start case for a fresh deployment).
        """
        with closing(self._conn.execute(
            "SELECT COALESCE(SUM(realized_pnl_cents), 0) FROM settlements"
        )) as cur:
            row = cur.fetchone()
        return int(row[0]) if row else 0

    def aggregate_position_data(
        self,
    ) -> dict[tuple[str, str], dict[str, int]]:
        """Aggregate fills (buys only) and settlements per (ticker, side).

        Used by ``kalshi_bot.execution.positions.compute_position_states``
        to produce the fills-derived position view. Returns a flat
        mapping keyed by (ticker, side) — including (ticker, 'no')
        even though Phase 5 v1 only buys yes, because settlements
        can carry no_count > 0 for the same ticker if a strategy
        ever held NO.

        Per-key fields:
          - ``filled_count``: Σ count from fills where action='buy'
            and side matches the key's side
          - ``fill_total_cost``: Σ (count × price) for those fills,
            using yes_price_cents or no_price_cents based on side
          - ``settled_count``: Σ yes_count or Σ no_count from
            settlements (matching the key's side)

        Only (ticker, side) keys with at least one fill OR one
        settlement appear in the result. (ticker, side) with no
        activity is omitted to keep the consumer's iteration tight.
        """
        out: dict[tuple[str, str], dict[str, int]] = {}

        # Fills aggregation per (ticker, side) for action='buy'.
        # We use yes_price_cents for side='yes' rows and no_price_cents
        # for side='no' rows; SQLite's CASE handles the per-row choice.
        with closing(self._conn.execute(
            """
            SELECT ticker, side,
                   COALESCE(SUM(count), 0) AS filled_count,
                   COALESCE(SUM(
                       count * CASE
                           WHEN side = 'yes' THEN COALESCE(yes_price_cents, 0)
                           ELSE COALESCE(no_price_cents, 0)
                       END
                   ), 0) AS fill_total_cost
            FROM fills
            WHERE action = 'buy'
            GROUP BY ticker, side
            """
        )) as cur:
            for ticker, side, filled, fill_cost in cur.fetchall():
                key = (str(ticker), str(side))
                out[key] = {
                    "filled_count": int(filled),
                    "fill_total_cost": int(fill_cost),
                    "settled_count": 0,
                }

        # Settlements aggregation per ticker, split by side.
        # A single settlement row carries both yes_count and no_count;
        # we contribute each non-zero side to its respective (ticker, side)
        # key.
        with closing(self._conn.execute(
            """
            SELECT ticker,
                   COALESCE(SUM(yes_count), 0) AS settled_yes,
                   COALESCE(SUM(no_count), 0) AS settled_no
            FROM settlements
            GROUP BY ticker
            """
        )) as cur:
            for ticker, settled_yes, settled_no in cur.fetchall():
                ticker_str = str(ticker)
                if settled_yes:
                    key = (ticker_str, "yes")
                    if key not in out:
                        out[key] = {
                            "filled_count": 0,
                            "fill_total_cost": 0,
                            "settled_count": 0,
                        }
                    out[key]["settled_count"] = int(settled_yes)
                if settled_no:
                    key = (ticker_str, "no")
                    if key not in out:
                        out[key] = {
                            "filled_count": 0,
                            "fill_total_cost": 0,
                            "settled_count": 0,
                        }
                    out[key]["settled_count"] = int(settled_no)

        return out

    def list_settlements_for_ticker(
        self, ticker: str,
    ) -> list[dict[str, Any]]:
        """All settlements for a single ticker, oldest first.

        Used by status reports and forensic queries. Returns a list of
        dicts (not a frozen dataclass) since the caller is typically
        building a report; column-by-column dataclass binding adds
        no value here.
        """
        with closing(self._conn.execute(
            "SELECT id, ticker, event_ticker, market_result, settled_at_ms, "
            "yes_count, no_count, cost_basis_cents, revenue_cents, "
            "fee_cost_cents, realized_pnl_cents, detected_at_ms "
            "FROM settlements WHERE ticker = ? ORDER BY settled_at_ms",
            (ticker,),
        )) as cur:
            rows = cur.fetchall()
        return [
            {
                "id": r[0], "ticker": r[1], "event_ticker": r[2],
                "market_result": r[3], "settled_at_ms": r[4],
                "yes_count": r[5], "no_count": r[6],
                "cost_basis_cents": r[7], "revenue_cents": r[8],
                "fee_cost_cents": r[9], "realized_pnl_cents": r[10],
                "detected_at_ms": r[11],
            }
            for r in rows
        ]


def _row_to_stored_order(row: tuple[Any, ...]) -> StoredOrder:
    return StoredOrder(
        id=row[0],
        client_order_id=row[1],
        intent_id=row[2],
        created_at_ms=row[3],
        placed_at_ms=row[4],
        order_id=row[5],
        ticker=row[6],
        side=row[7],
        count=row[8],
        limit_price_cents=row[9],
        expiration_ts=row[10],
        status=row[11],
        rejection_reason=row[12],
    )
