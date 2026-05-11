"""ExecutionStore tests — schema integrity, single-writer transitions,
idempotency, and the no-overwrite guarantee on deployment_state.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from kalshi_bot.execution.schema import execution_db_path
from kalshi_bot.execution.store import (
    ORDER_STATUS_CANCELED,
    ORDER_STATUS_EXECUTED,
    ORDER_STATUS_PENDING,
    ORDER_STATUS_PENDING_LOST,
    ORDER_STATUS_REJECTED,
    ORDER_STATUS_RESTING,
    ExecutionStore,
)


# ----- schema / lifecycle -----


def test_schema_creates_seven_tables(tmp_path: Path) -> None:
    """The settlements table joined the schema in 5b. Pin all seven names
    so a future schema change without an explicit decision fails loudly."""
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    finally:
        store.close()
    names = {r[0] for r in rows}
    assert names == {
        "deployment_state", "fills", "halt_events",
        "intents", "lifecycle", "orders", "settlements",
    }


def test_execution_db_path_demo_and_prod() -> None:
    assert execution_db_path("demo") == "data/execution_demo.db"
    assert execution_db_path("prod") == "data/execution_prod.db"
    with pytest.raises(ValueError):
        execution_db_path("staging")


def test_wal_mode_enabled(tmp_path: Path) -> None:
    """WAL mode is required so read-only consumers (status report,
    preflight) don't block the executor's writes."""
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]  # noqa: SLF001
    finally:
        store.close()
    assert mode == "wal"


# ----- intents -----


def test_record_intent_writes_and_returns_id(tmp_path: Path) -> None:
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        rid = store.record_intent(
            tick_at_ms=1761860000000,
            ticker="T",
            side="yes",
            direction="buy",
            size_contracts=5,
            limit_price_cents=54,
            model_probability=0.62,
            reason="ensemble_mean=58.1 sigma=1.8 model_p=0.62 ...",
            status="accepted",
        )
        assert rid >= 1
        row = store._conn.execute(  # noqa: SLF001
            "SELECT ticker, status, rejection_reason FROM intents WHERE id = ?",
            (rid,),
        ).fetchone()
        assert row == ("T", "accepted", None)
    finally:
        store.close()


def test_record_intent_rejects_unknown_status(tmp_path: Path) -> None:
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        with pytest.raises(ValueError, match="intent status"):
            store.record_intent(
                tick_at_ms=0, ticker="T", side="yes", direction="buy",
                size_contracts=1, limit_price_cents=50,
                model_probability=0.5, reason="x", status="weird",
            )
    finally:
        store.close()


# ----- order lifecycle -----


def _prepersist(store: ExecutionStore, *, client_order_id: str = "cli-1") -> int:
    return store.prepersist_order(
        client_order_id=client_order_id,
        intent_id=None,
        ticker="T",
        side="yes",
        count=5,
        limit_price_cents=54,
        expiration_ts=1777593771,
        request_body_json=json.dumps({"x": 1}),
    )


def test_prepersist_order_creates_pending_row(tmp_path: Path) -> None:
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        rid = _prepersist(store)
        order = store.get_order_by_client_id("cli-1")
        assert order is not None
        assert order.id == rid
        assert order.status == ORDER_STATUS_PENDING
        assert order.placed_at_ms is None
        assert order.order_id is None
    finally:
        store.close()


def test_client_order_id_is_unique(tmp_path: Path) -> None:
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        _prepersist(store, client_order_id="cli-1")
        with pytest.raises(sqlite3.IntegrityError):
            _prepersist(store, client_order_id="cli-1")
    finally:
        store.close()


def test_mark_order_placed_advances_status(tmp_path: Path) -> None:
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        rid = _prepersist(store)
        store.mark_order_placed(
            order_row_id=rid,
            order_id="ORD-1",
            status=ORDER_STATUS_RESTING,
            response_body_json='{"order":{"order_id":"ORD-1"}}',
        )
        order = store.get_order_by_client_id("cli-1")
        assert order is not None
        assert order.status == ORDER_STATUS_RESTING
        assert order.order_id == "ORD-1"
        assert order.placed_at_ms is not None
    finally:
        store.close()


def test_mark_order_placed_no_op_on_terminal_row(tmp_path: Path) -> None:
    """If a status update already moved the row to executed, the
    place-ack arriving late must NOT clobber it."""
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        rid = _prepersist(store)
        # Pretend a status update already advanced this past pending.
        store._conn.execute(  # noqa: SLF001
            "UPDATE orders SET status = ?, order_id = ? WHERE id = ?",
            (ORDER_STATUS_EXECUTED, "ORD-1", rid),
        )
        # Late-arriving place-ack
        store.mark_order_placed(
            order_row_id=rid,
            order_id="ORD-1",
            status=ORDER_STATUS_RESTING,
            response_body_json="{}",
        )
        order = store.get_order_by_client_id("cli-1")
        assert order is not None
        assert order.status == ORDER_STATUS_EXECUTED  # unchanged
    finally:
        store.close()


def test_mark_order_rejected_records_reason(tmp_path: Path) -> None:
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        rid = _prepersist(store)
        store.mark_order_rejected(
            order_row_id=rid,
            rejection_reason="HTTP 400: insufficient_balance",
        )
        order = store.get_order_by_client_id("cli-1")
        assert order is not None
        assert order.status == ORDER_STATUS_REJECTED
        assert order.rejection_reason and "insufficient_balance" in order.rejection_reason
    finally:
        store.close()


def test_mark_order_pending_lost(tmp_path: Path) -> None:
    """Reconciliation: Kalshi has no record of our pre-persisted order."""
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        rid = _prepersist(store)
        store.mark_order_pending_lost(
            order_row_id=rid,
            reason="restart_reconciliation_no_kalshi_record",
        )
        order = store.get_order_by_client_id("cli-1")
        assert order is not None
        assert order.status == ORDER_STATUS_PENDING_LOST
    finally:
        store.close()


def test_apply_order_status_update_does_not_back_track_terminal(
    tmp_path: Path,
) -> None:
    """A late-arriving WS update arriving after the order already
    executed (or got rejected, or got marked pending_lost) must not
    revert the row."""
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        rid = _prepersist(store)
        store.mark_order_placed(
            order_row_id=rid, order_id="ORD-1",
            status=ORDER_STATUS_EXECUTED, response_body_json="{}",
        )
        # Now pretend a stale 'resting' message arrives.
        updated = store.apply_order_status_update(
            order_id="ORD-1", new_status=ORDER_STATUS_RESTING,
        )
        assert updated is False
        order = store.get_order_by_client_id("cli-1")
        assert order is not None
        assert order.status == ORDER_STATUS_EXECUTED
    finally:
        store.close()


def test_apply_order_status_update_advances_non_terminal(
    tmp_path: Path,
) -> None:
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        rid = _prepersist(store)
        store.mark_order_placed(
            order_row_id=rid, order_id="ORD-1",
            status=ORDER_STATUS_RESTING, response_body_json="{}",
        )
        updated = store.apply_order_status_update(
            order_id="ORD-1", new_status=ORDER_STATUS_CANCELED,
        )
        assert updated is True
        order = store.get_order_by_client_id("cli-1")
        assert order is not None
        assert order.status == ORDER_STATUS_CANCELED
    finally:
        store.close()


def test_list_pending_orders_excludes_terminal(tmp_path: Path) -> None:
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        rid_pending = _prepersist(store, client_order_id="pending-1")
        rid_resting = _prepersist(store, client_order_id="resting-1")
        rid_done = _prepersist(store, client_order_id="done-1")
        store.mark_order_placed(
            order_row_id=rid_resting, order_id="O-R",
            status=ORDER_STATUS_RESTING, response_body_json="{}",
        )
        store.mark_order_placed(
            order_row_id=rid_done, order_id="O-D",
            status=ORDER_STATUS_EXECUTED, response_body_json="{}",
        )
        pending = store.list_pending_orders()
        assert {o.client_order_id for o in pending} == {"pending-1"}
        live = store.list_orders_with_position()
        assert {o.client_order_id for o in live} == {"pending-1", "resting-1"}
    finally:
        store.close()


# ----- fills -----


def test_record_fill_idempotent_on_trade_id(tmp_path: Path) -> None:
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        kwargs = dict(
            trade_id="trade-1",
            order_id="ORD-1",
            client_order_id="cli-1",
            ticker="T",
            side="yes",
            action="buy",
            count=5,
            yes_price_cents=54,
            no_price_cents=None,
            is_taker=False,
            fee_cost_cents=2,
            ts_ms=1761860000000,
            post_position=5,
            raw_payload_json='{"trade_id":"trade-1"}',
        )
        first = store.record_fill(**kwargs)  # type: ignore[arg-type]
        second = store.record_fill(**kwargs)  # type: ignore[arg-type]
        assert first is True
        assert second is False
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT COUNT(*) FROM fills"
        ).fetchone()
        assert rows[0] == 1
    finally:
        store.close()


# ----- halt events -----


def test_halt_events_recorded_even_when_ok(tmp_path: Path) -> None:
    """Per Q-S2-3: every check evaluation lands a row, including OKs.
    The audit trail proves the checks ran each tick."""
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        store.record_halt_event(
            check_name="capital_floor", should_halt=False, reason=None,
        )
        store.record_halt_event(
            check_name="edge_evidence_age", should_halt=False, reason=None,
        )
        store.record_halt_event(
            check_name="capital_floor", should_halt=True,
            reason="balance_cents=7900 below floor=8000",
        )
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT check_name, should_halt, reason FROM halt_events "
            "ORDER BY id"
        ).fetchall()
        assert rows == [
            ("capital_floor", 0, None),
            ("edge_evidence_age", 0, None),
            ("capital_floor", 1, "balance_cents=7900 below floor=8000"),
        ]
    finally:
        store.close()


# ----- lifecycle -----


def test_record_lifecycle_kinds(tmp_path: Path) -> None:
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        store.record_lifecycle(kind="startup", payload={"version": "1.0"})
        store.record_lifecycle(kind="reconciliation", payload={"verdict": "match"})
        store.record_lifecycle(kind="control", payload={"type": "subscribed"})
        store.record_lifecycle(kind="shutdown", payload={"signal": "SIGTERM"})
        with pytest.raises(ValueError, match="lifecycle kind"):
            store.record_lifecycle(kind="other", payload={})
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT kind FROM lifecycle ORDER BY id"
        ).fetchall()
        assert [r[0] for r in rows] == [
            "startup", "reconciliation", "control", "shutdown",
        ]
    finally:
        store.close()


# ----- deployment state singleton -----


def test_init_deployment_state_creates_row(tmp_path: Path) -> None:
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        assert store.get_deployment_state() is None
        state = store.init_deployment_state(
            starting_balance_cents=15000,
            commitment_doc_sha256="abc123",
        )
        assert state.deployment_starting_balance_cents == 15000
        assert state.commitment_doc_sha256 == "abc123"
        assert state.deployment_started_at_ms > 0
        # Singleton: row 1 only.
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT id FROM deployment_state"
        ).fetchall()
        assert rows == [(1,)]
    finally:
        store.close()


def test_init_deployment_state_refuses_overwrite(tmp_path: Path) -> None:
    """Per brief step 4: subsequent starts must read existing, not
    silently overwrite. Re-init is a separate operator script."""
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        store.init_deployment_state(
            starting_balance_cents=15000,
            commitment_doc_sha256="abc123",
        )
        with pytest.raises(RuntimeError, match="refusing to overwrite"):
            store.init_deployment_state(
                starting_balance_cents=99999,
                commitment_doc_sha256="bad",
            )
        # Original values intact.
        state = store.get_deployment_state()
        assert state is not None
        assert state.deployment_starting_balance_cents == 15000
        assert state.commitment_doc_sha256 == "abc123"
    finally:
        store.close()


def test_deployment_state_singleton_constraint_at_db_layer(
    tmp_path: Path,
) -> None:
    """Even a direct INSERT bypassing the helper must fail — the schema's
    CHECK(id=1) constraint is the last line of defence."""
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        store.init_deployment_state(
            starting_balance_cents=15000,
            commitment_doc_sha256="abc",
        )
        with pytest.raises(sqlite3.IntegrityError):
            store._conn.execute(  # noqa: SLF001
                "INSERT INTO deployment_state (id, "
                "deployment_started_at_ms, "
                "deployment_starting_balance_cents, commitment_doc_sha256) "
                "VALUES (2, 1, 1, 'x')"
            )
    finally:
        store.close()
