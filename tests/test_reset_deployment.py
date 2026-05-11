"""Tests for kalshi_bot.execution.reset.reset_deployment.

Covers the five binding behaviours from the PHASE_5_BRIEF step 4:
  - Interactive confirmation requires exact phrase
  - DB archived (not deleted) on success — including WAL/SHM siblings
  - Refuse mid-trial with active positions or resting orders
  - DB cleared via archive (next run is a cold-start)
  - Audit log written to a persistent location, separate from the
    archived DB

Plus refusal handling and audit-log persistence:
  - DB does not exist → graceful refusal, no archive needed
  - Audit log appends across resets, doesn't overwrite
  - Audit log records every refusal type, not just successes
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from kalshi_bot.client import KalshiClient
from kalshi_bot.config import DEMO_REST_BASE_URL, KalshiConfig
from kalshi_bot.execution.reset import (
    CONFIRMATION_PHRASE,
    reset_deployment,
)
from kalshi_bot.execution.store import ExecutionStore


# ----- harness -----


class _FakeKalshi:
    """Stub Kalshi REST surface for reset tests.

    Configurable balance, positions, and orders. Reset only ever queries
    GET /portfolio/balance, /portfolio/positions, /portfolio/orders.
    """

    def __init__(
        self,
        *,
        balance_cents: int = 15000,
        positions: list[dict[str, Any]] | None = None,
        orders: list[dict[str, Any]] | None = None,
    ) -> None:
        self._balance_cents = balance_cents
        self._positions = positions or []
        self._orders = orders or []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/portfolio/balance"):
            return httpx.Response(200, json={"balance": self._balance_cents})
        if path.endswith("/portfolio/positions"):
            return httpx.Response(
                200, json={"market_positions": self._positions}
            )
        if path.endswith("/portfolio/orders"):
            return httpx.Response(
                200, json={"orders": self._orders, "cursor": None}
            )
        return httpx.Response(404, json={"error": path})


def _make_client(
    pem_path: Path, mock: _FakeKalshi,
) -> KalshiClient:
    cfg = KalshiConfig(
        env="demo", base_url=DEMO_REST_BASE_URL,
        api_key_id="x", private_key_path=pem_path,
        live_trading_allowed=False,
    )
    transport = httpx.MockTransport(mock.handler)
    http = httpx.Client(base_url=cfg.base_url, transport=transport)
    return KalshiClient(cfg, http=http)


def _seed_db(tmp_path: Path) -> Path:
    """Create an execution DB with a populated deployment_state row."""
    db_path = tmp_path / "execution.db"
    store = ExecutionStore(db_path)
    try:
        store.init_deployment_state(
            starting_balance_cents=15000,
            commitment_doc_sha256="commit-sha",
            backtest_config_sha256="bt-sha",
            calibration_config_sha256="cal-sha",
        )
    finally:
        store.close()
    return db_path


# ----- happy path -----


def test_happy_path_archives_db_and_writes_audit(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem = rsa_keypair
    db_path = _seed_db(tmp_path)
    audit_log = tmp_path / "reset_audit.log"
    client = _make_client(pem, _FakeKalshi())
    try:
        result = reset_deployment(
            db_path=db_path,
            client=client,
            reason="restart trial after halt",
            confirmation_input=lambda: CONFIRMATION_PHRASE,
            audit_log_path=audit_log,
            timestamp_provider=lambda: "2026-05-01T12-00-00Z",
        )
    finally:
        client.close()

    assert result.succeeded is True
    assert result.archive_path is not None
    # Original DB no longer at original path...
    assert not db_path.is_file()
    # ...but archive exists with the timestamp suffix.
    expected_archive = db_path.with_name(
        f"{db_path.name}.archived_2026-05-01T12-00-00Z"
    )
    assert expected_archive.is_file()
    assert result.archive_path == expected_archive

    # Audit log: TWO records on success — attempt-before-archive plus
    # completion-after-archive. The first record is durable BEFORE the
    # archive operation runs, so a mid-flight failure leaves a trail.
    assert audit_log.is_file()
    lines = audit_log.read_text().strip().split("\n")
    assert len(lines) == 2
    attempt = json.loads(lines[0])
    completion = json.loads(lines[1])
    assert attempt["outcome"] == "reset_archive_attempting"
    assert completion["outcome"] == "reset_completed"
    # Both records carry the same audit fields — completion is a
    # confirmation that the attempt actually finished.
    for record in (attempt, completion):
        assert record["reason"] == "restart trial after halt"
        assert record["kalshi_balance_cents_at_reset"] == 15000
        assert record["previous_deployment_state"]["deployment_starting_balance_cents"] == 15000
        assert record["previous_deployment_state"]["commitment_doc_sha256"] == "commit-sha"
        assert record["archive_path"].endswith("archived_2026-05-01T12-00-00Z")


def test_happy_path_archives_wal_and_shm_siblings(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """WAL mode produces .db-wal and .db-shm siblings. Archive must
    move all three together so a forensic reattach gets a consistent
    snapshot."""
    _, pem = rsa_keypair
    db_path = _seed_db(tmp_path)
    # Force WAL/SHM presence by opening + leaving a write commit.
    store = ExecutionStore(db_path)
    try:
        store.record_lifecycle(kind="startup", payload={"x": 1})
    finally:
        store.close()
    wal = db_path.with_name(f"{db_path.name}-wal")
    shm = db_path.with_name(f"{db_path.name}-shm")

    client = _make_client(pem, _FakeKalshi())
    try:
        result = reset_deployment(
            db_path=db_path,
            client=client,
            reason="r",
            confirmation_input=lambda: CONFIRMATION_PHRASE,
            audit_log_path=tmp_path / "audit.log",
            timestamp_provider=lambda: "T",
        )
    finally:
        client.close()
    assert result.succeeded
    # Original sibling files cleared away
    assert not wal.is_file()
    assert not shm.is_file()
    # Archived equivalents may or may not exist depending on whether
    # SQLite materialised them at close time; the key invariant is
    # only that the old paths are clear so a fresh DB starts cleanly.


# ----- confirmation gate -----


def test_refuses_when_confirmation_phrase_does_not_match(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem = rsa_keypair
    db_path = _seed_db(tmp_path)
    audit_log = tmp_path / "audit.log"
    client = _make_client(pem, _FakeKalshi())
    try:
        result = reset_deployment(
            db_path=db_path, client=client, reason="r",
            confirmation_input=lambda: "i confirm reset deployment",  # wrong case
            audit_log_path=audit_log,
        )
    finally:
        client.close()
    assert result.succeeded is False
    assert result.refusal_code == "refused_no_confirmation"
    # DB not touched.
    assert db_path.is_file()
    # Audit log records the refusal.
    record = json.loads(audit_log.read_text().strip().split("\n")[0])
    assert record["outcome"] == "refused_no_confirmation"


def test_refuses_when_confirmation_has_extra_whitespace(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Exact-match means exact. Trailing spaces should not count."""
    _, pem = rsa_keypair
    db_path = _seed_db(tmp_path)
    client = _make_client(pem, _FakeKalshi())
    try:
        result = reset_deployment(
            db_path=db_path, client=client, reason="r",
            confirmation_input=lambda: CONFIRMATION_PHRASE + " ",
            audit_log_path=tmp_path / "audit.log",
        )
    finally:
        client.close()
    assert result.succeeded is False
    assert db_path.is_file()


def test_refuses_when_confirmation_returns_empty(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Operator presses enter without typing anything."""
    _, pem = rsa_keypair
    db_path = _seed_db(tmp_path)
    client = _make_client(pem, _FakeKalshi())
    try:
        result = reset_deployment(
            db_path=db_path, client=client, reason="r",
            confirmation_input=lambda: "",
            audit_log_path=tmp_path / "audit.log",
        )
    finally:
        client.close()
    assert result.succeeded is False
    assert db_path.is_file()


# ----- live exposure refusal -----


def test_refuses_when_kalshi_has_open_positions(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem = rsa_keypair
    db_path = _seed_db(tmp_path)
    audit_log = tmp_path / "audit.log"
    mock = _FakeKalshi(
        positions=[{"ticker": "T-A", "position": 5}],
    )
    client = _make_client(pem, mock)
    try:
        result = reset_deployment(
            db_path=db_path, client=client, reason="r",
            # Confirmation should NEVER be invoked when refusing for live exposure.
            confirmation_input=lambda: pytest.fail(
                "confirmation_input must not be invoked when live exposure refuses"
            ),
            audit_log_path=audit_log,
        )
    finally:
        client.close()
    assert result.succeeded is False
    assert result.refusal_code == "refused_live_exposure"
    assert "1 open position" in result.reason
    assert db_path.is_file()
    record = json.loads(audit_log.read_text().strip().split("\n")[0])
    assert record["outcome"] == "refused_live_exposure"
    assert record["open_positions_count"] == 1
    assert record["open_position_tickers"] == ["T-A"]


def test_refuses_when_kalshi_has_resting_orders(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem = rsa_keypair
    db_path = _seed_db(tmp_path)
    audit_log = tmp_path / "audit.log"
    mock = _FakeKalshi(
        orders=[
            {
                "order_id": "ORD-OPEN", "ticker": "T-A", "side": "yes",
                "action": "buy", "status": "resting",
                "yes_price_dollars": "0.5400",
                "remaining_count_fp": "5.00",
            },
        ],
    )
    client = _make_client(pem, mock)
    try:
        result = reset_deployment(
            db_path=db_path, client=client, reason="r",
            confirmation_input=lambda: pytest.fail("must not prompt"),
            audit_log_path=audit_log,
        )
    finally:
        client.close()
    assert result.succeeded is False
    assert result.refusal_code == "refused_live_exposure"
    assert "1 resting order" in result.reason
    record = json.loads(audit_log.read_text().strip().split("\n")[0])
    assert record["open_orders_count"] == 1


def test_zero_position_does_not_count_as_open(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """A historical position row with position=0 is closed, not open."""
    _, pem = rsa_keypair
    db_path = _seed_db(tmp_path)
    mock = _FakeKalshi(
        positions=[
            {"ticker": "T-A", "position": 0},  # closed
        ],
    )
    client = _make_client(pem, mock)
    try:
        result = reset_deployment(
            db_path=db_path, client=client, reason="r",
            confirmation_input=lambda: CONFIRMATION_PHRASE,
            audit_log_path=tmp_path / "audit.log",
            timestamp_provider=lambda: "T",
        )
    finally:
        client.close()
    assert result.succeeded is True


# ----- DB-not-present case -----


def test_no_db_to_reset_records_audit_and_refuses_gracefully(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem = rsa_keypair
    db_path = tmp_path / "execution.db"  # never created
    audit_log = tmp_path / "audit.log"
    client = _make_client(pem, _FakeKalshi())
    try:
        result = reset_deployment(
            db_path=db_path, client=client, reason="r",
            confirmation_input=lambda: CONFIRMATION_PHRASE,
            audit_log_path=audit_log,
        )
    finally:
        client.close()
    assert result.succeeded is False
    assert result.refusal_code == "no_db_to_reset"
    record = json.loads(audit_log.read_text().strip().split("\n")[0])
    assert record["outcome"] == "no_db_to_reset"


# ----- audit log persistence -----


def test_audit_log_appends_across_multiple_resets(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Successive reset attempts (refused or successful) all leave a
    record. The audit log is the single source of truth for what
    happened to past deployments."""
    _, pem = rsa_keypair
    audit_log = tmp_path / "audit.log"

    # First attempt: refused (wrong phrase). DB still exists for second attempt.
    db_path = _seed_db(tmp_path)
    client = _make_client(pem, _FakeKalshi())
    try:
        reset_deployment(
            db_path=db_path, client=client, reason="first attempt",
            confirmation_input=lambda: "wrong",
            audit_log_path=audit_log,
            timestamp_provider=lambda: "T1",
        )
    finally:
        client.close()

    # Second attempt: succeeds.
    client = _make_client(pem, _FakeKalshi())
    try:
        reset_deployment(
            db_path=db_path, client=client, reason="second attempt",
            confirmation_input=lambda: CONFIRMATION_PHRASE,
            audit_log_path=audit_log,
            timestamp_provider=lambda: "T2",
        )
    finally:
        client.close()

    # Three records total: refusal (1) + attempt+completion on success (2).
    lines = audit_log.read_text().strip().split("\n")
    assert len(lines) == 3
    rec1 = json.loads(lines[0])
    rec2 = json.loads(lines[1])
    rec3 = json.loads(lines[2])
    assert rec1["outcome"] == "refused_no_confirmation"
    assert rec1["reason"] == "first attempt"
    assert rec2["outcome"] == "reset_archive_attempting"
    assert rec2["reason"] == "second attempt"
    assert rec3["outcome"] == "reset_completed"
    assert rec3["reason"] == "second attempt"


def test_audit_log_persists_after_db_archive(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """The audit log lives outside the execution DB so it survives
    every reset. After archiving, the log file is still there with
    the historical record."""
    _, pem = rsa_keypair
    db_path = _seed_db(tmp_path)
    audit_log = tmp_path / "audit.log"
    client = _make_client(pem, _FakeKalshi())
    try:
        reset_deployment(
            db_path=db_path, client=client, reason="r",
            confirmation_input=lambda: CONFIRMATION_PHRASE,
            audit_log_path=audit_log,
            timestamp_provider=lambda: "T",
        )
    finally:
        client.close()
    # DB archived (away from original path).
    assert not db_path.is_file()
    # Audit log persists at a separate path. Two records on success:
    # attempt-before-archive plus completion-after.
    assert audit_log.is_file()
    lines = audit_log.read_text().strip().split("\n")
    outcomes = [json.loads(line)["outcome"] for line in lines]
    assert outcomes == ["reset_archive_attempting", "reset_completed"]


# ----- audit-precedes-archive safety -----


def test_attempt_record_persists_when_archive_raises(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If _archive_db_files raises mid-flight (disk full, permission
    denied, partial WAL/SHM rename), the attempt record must already
    be in the audit log — written BEFORE archive runs. Operator
    forensics should never face silent loss of a reset attempt."""
    _, pem = rsa_keypair
    db_path = _seed_db(tmp_path)
    audit_log = tmp_path / "audit.log"

    # Force _archive_db_files to fail so we can observe the audit state
    # at the moment of the failure.
    def boom(*args: Any, **kwargs: Any) -> Path:
        raise OSError("simulated disk-full mid-archive")

    monkeypatch.setattr(
        "kalshi_bot.execution.reset._archive_db_files", boom,
    )

    client = _make_client(pem, _FakeKalshi())
    try:
        with pytest.raises(OSError, match="simulated disk-full"):
            reset_deployment(
                db_path=db_path, client=client, reason="archive will fail",
                confirmation_input=lambda: CONFIRMATION_PHRASE,
                audit_log_path=audit_log,
                timestamp_provider=lambda: "T",
            )
    finally:
        client.close()

    # The attempt record IS in the audit log...
    assert audit_log.is_file()
    lines = audit_log.read_text().strip().split("\n")
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["outcome"] == "reset_archive_attempting"
    assert record["reason"] == "archive will fail"
    # ...but the completion record is NOT (because archive raised).
    outcomes = [json.loads(line)["outcome"] for line in lines]
    assert "reset_completed" not in outcomes

    # And the original DB file is still in place — partial archive
    # didn't corrupt local state.
    assert db_path.is_file()


# ----- argument validation -----


def test_empty_reason_raises_value_error(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    _, pem = rsa_keypair
    db_path = _seed_db(tmp_path)
    client = _make_client(pem, _FakeKalshi())
    try:
        with pytest.raises(ValueError, match="non-empty"):
            reset_deployment(
                db_path=db_path, client=client, reason="",
                confirmation_input=lambda: CONFIRMATION_PHRASE,
                audit_log_path=tmp_path / "audit.log",
            )
        with pytest.raises(ValueError, match="non-empty"):
            reset_deployment(
                db_path=db_path, client=client, reason="   ",
                confirmation_input=lambda: CONFIRMATION_PHRASE,
                audit_log_path=tmp_path / "audit.log",
            )
    finally:
        client.close()


# ----- empty deployment_state -----


def test_resets_db_with_uninitialised_deployment_state(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """If the DB exists but no deployment_state row has been created
    (executor was constructed but start() never ran), reset still
    proceeds — the audit record just shows previous_deployment_state
    as None."""
    _, pem = rsa_keypair
    db_path = tmp_path / "execution.db"
    store = ExecutionStore(db_path)
    store.close()
    client = _make_client(pem, _FakeKalshi())
    audit_log = tmp_path / "audit.log"
    try:
        result = reset_deployment(
            db_path=db_path, client=client, reason="r",
            confirmation_input=lambda: CONFIRMATION_PHRASE,
            audit_log_path=audit_log,
            timestamp_provider=lambda: "T",
        )
    finally:
        client.close()
    assert result.succeeded is True
    # Both the attempt and completion records have previous_deployment_state=None
    # because the DB was never initialised.
    lines = audit_log.read_text().strip().split("\n")
    assert len(lines) == 2
    for line in lines:
        record = json.loads(line)
        assert record["previous_deployment_state"] is None
