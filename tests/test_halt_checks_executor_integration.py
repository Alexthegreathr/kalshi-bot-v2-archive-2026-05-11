"""Integration tests for the four real halt checks running through the
Executor's halt-check loop.

Confirms:
  - Executor populates HaltCheckContext correctly from Kalshi balance,
    Kalshi positions, and the local fills table.
  - All four real checks run on every tick and produce halt_events rows.
  - First cold-start captures the locked threshold hashes in
    deployment_state and ThresholdUnmodifiedChecker uses those values
    on subsequent halt-check evaluations.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from kalshi_bot.client import KalshiClient
from kalshi_bot.config import DEMO_REST_BASE_URL, KalshiConfig
from kalshi_bot.execution.executor import Executor, write_deployment_token
from kalshi_bot.execution.halt_checks import (
    CHECK_NAME_CAPITAL_FLOOR,
    CHECK_NAME_CAPITAL_UNCHANGED,
    CHECK_NAME_EDGE_EVIDENCE_AGE,
    CHECK_NAME_THRESHOLD_UNMODIFIED,
    CapitalFloorChecker,
    CapitalUnchangedChecker,
    EdgeEvidenceAgeChecker,
    ThresholdUnmodifiedChecker,
    sha256_of_file,
)
from kalshi_bot.execution.store import ExecutionStore
from kalshi_bot.strategy import TradeIntent


class _FullKalshi:
    """Stub Kalshi REST surface for the halt-check integration tests.

    Returns a configurable balance and positions list. POST /portfolio/orders
    is unreachable in these tests because the halt-check path runs first
    (and most tests force a halt anyway).

    ``settlements`` is a configurable list of records returned by
    GET /portfolio/settlements — the 5d wiring polls this endpoint on
    every halt-check evaluation. ``settlements_should_fail`` simulates
    Kalshi returning a 5xx so option-(b) cached-sum behavior can be
    exercised.
    """

    def __init__(
        self,
        *,
        balance_cents: int = 15000,
        positions: list[dict[str, Any]] | None = None,
        settlements: list[dict[str, Any]] | None = None,
        settlements_should_fail: bool = False,
    ) -> None:
        self._balance_cents = balance_cents
        self._positions = positions or []
        self._settlements = settlements or []
        self._settlements_should_fail = settlements_should_fail

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/portfolio/balance"):
            return httpx.Response(200, json={"balance": self._balance_cents})
        if path.endswith("/portfolio/positions"):
            return httpx.Response(
                200, json={"market_positions": self._positions},
            )
        if path.endswith("/portfolio/orders") and request.method == "GET":
            return httpx.Response(200, json={"orders": [], "cursor": None})
        if path.endswith("/portfolio/settlements"):
            if self._settlements_should_fail:
                return httpx.Response(503, json={"error": "synthetic outage"})
            return httpx.Response(
                200,
                json={"settlements": self._settlements, "cursor": None},
            )
        return httpx.Response(404, json={"error": path})


def _make_executor_with_real_halt_checks(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
    *,
    mock: _FullKalshi,
    backtest_yaml: str = "threshold: 5\n",
    calibration_yaml: str = "base_sigma_f: 1.8\nk: 0.0\n",
) -> tuple[Executor, ExecutionStore, Path, Path]:
    _, pem = rsa_keypair
    cfg = KalshiConfig(
        env="demo", base_url=DEMO_REST_BASE_URL,
        api_key_id="x", private_key_path=pem, live_trading_allowed=False,
    )
    commitment = tmp_path / "DEPLOYMENT_COMMITMENT.md"
    commitment.write_text("commitment v1\n", encoding="utf-8")
    bt_path = tmp_path / "backtest.yaml"
    cal_path = tmp_path / "calibration_config.yaml"
    bt_path.write_text(backtest_yaml)
    cal_path.write_text(calibration_yaml)
    token_path = tmp_path / "token"
    write_deployment_token(path=token_path, commitment_path=commitment)

    transport = httpx.MockTransport(mock.handler)
    http = httpx.Client(base_url=cfg.base_url, transport=transport)
    client = KalshiClient(cfg, http=http)
    store = ExecutionStore(tmp_path / "execution.db")

    halt_checkers = [
        CapitalFloorChecker(),
        EdgeEvidenceAgeChecker(),
        ThresholdUnmodifiedChecker(
            backtest_config_path=bt_path,
            calibration_config_path=cal_path,
        ),
        CapitalUnchangedChecker(),
    ]

    executor = Executor(
        config=cfg,
        store=store,
        client=client,
        halt_checkers=halt_checkers,
        commitment_doc_path=commitment,
        backtest_config_path=bt_path,
        calibration_config_path=cal_path,
        token_path=token_path,
        env_overrides={"KALSHI_ENV": "demo", "LIVE_TRADING_ALLOWED": "true"},
        consume_token=False,
    )
    executor.start()
    return executor, store, bt_path, cal_path


def _intent() -> TradeIntent:
    return TradeIntent(
        ticker="T", side="yes", direction="buy",
        size_contracts=5, limit_price_cents=54,
        model_probability=0.62, reason="r",
    )


def _halt_rows(store: ExecutionStore) -> list[tuple[str, int, str | None]]:
    return store._conn.execute(  # noqa: SLF001
        "SELECT check_name, should_halt, reason FROM halt_events ORDER BY id"
    ).fetchall()


# ----- cold-start populates locked threshold hashes -----


def test_cold_start_captures_locked_threshold_hashes(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    mock = _FullKalshi(balance_cents=15000, positions=[])
    ex, store, bt, cal = _make_executor_with_real_halt_checks(
        tmp_path, rsa_keypair, mock=mock,
    )
    try:
        state = store.get_deployment_state()
        assert state is not None
        assert state.backtest_config_sha256 == sha256_of_file(bt)
        assert state.calibration_config_sha256 == sha256_of_file(cal)
    finally:
        store.close()


# ----- halt_events recorded for every check on every tick -----


def test_every_tick_records_one_row_per_check(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Even when no intents and no halt fires, every check logs a row.
    This is the audit trail proving the checks ran."""
    mock = _FullKalshi(
        balance_cents=15000,
        positions=[],
    )
    ex, store, _, _ = _make_executor_with_real_halt_checks(
        tmp_path, rsa_keypair, mock=mock,
    )
    try:
        ex.process_intents([])
        rows = _halt_rows(store)
        names = [r[0] for r in rows]
        # Each of the four real checks fires once per tick.
        assert names.count(CHECK_NAME_CAPITAL_FLOOR) == 1
        assert names.count(CHECK_NAME_EDGE_EVIDENCE_AGE) == 1
        assert names.count(CHECK_NAME_THRESHOLD_UNMODIFIED) == 1
        assert names.count(CHECK_NAME_CAPITAL_UNCHANGED) == 1
    finally:
        store.close()


# ----- capital floor fires through the executor -----


def test_capital_floor_halt_blocks_intent_placement(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Account drops below $80 → CapitalFloorChecker halts → intents
    recorded as rejected_pre_placement."""
    mock = _FullKalshi(balance_cents=5000, positions=[])
    ex, store, _, _ = _make_executor_with_real_halt_checks(
        tmp_path, rsa_keypair, mock=mock,
    )
    try:
        ex.process_intents([_intent()])
        # Intent rejected pre-placement
        intents = store._conn.execute(  # noqa: SLF001
            "SELECT status, rejection_reason FROM intents"
        ).fetchall()
        assert len(intents) == 1
        assert intents[0][0] == "rejected_pre_placement"
        assert "capital_floor" in intents[0][1]
        # No order placed
        order_count = store._conn.execute(  # noqa: SLF001
            "SELECT COUNT(*) FROM orders"
        ).fetchone()[0]
        assert order_count == 0
    finally:
        store.close()


# ----- threshold modification fires through the executor -----


def test_threshold_modification_after_deployment_halts(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Operator edits config/backtest.yaml after deployment go-live.
    Next tick: ThresholdUnmodifiedChecker halts."""
    mock = _FullKalshi(balance_cents=15000, positions=[])
    ex, store, bt, _ = _make_executor_with_real_halt_checks(
        tmp_path, rsa_keypair, mock=mock,
    )
    try:
        # Operator loosens the threshold mid-trial
        bt.write_text("threshold: 1\n")  # type: ignore[union-attr]
        ex.process_intents([_intent()])
        rows = _halt_rows(store)
        threshold_rows = [r for r in rows if r[0] == CHECK_NAME_THRESHOLD_UNMODIFIED]
        assert len(threshold_rows) == 1
        assert threshold_rows[0][1] == 1  # should_halt=True
        assert "config/backtest.yaml has changed" in threshold_rows[0][2]
        # Intent rejected
        intents = store._conn.execute(  # noqa: SLF001
            "SELECT status FROM intents"
        ).fetchall()
        assert intents == [("rejected_pre_placement",)]
    finally:
        store.close()


# ----- 30-day deadline fires through the executor -----


def test_thirty_day_deadline_fires_via_edge_evidence_age(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Mock-clock the deployment_state to 35 days ago → halt fires."""
    mock = _FullKalshi(balance_cents=15000, positions=[])
    ex, store, _, _ = _make_executor_with_real_halt_checks(
        tmp_path, rsa_keypair, mock=mock,
    )
    try:
        # Backdate deployment_started_at_ms to simulate 35 days elapsed.
        backdate_ms = int(time.time() * 1000) - (35 * 86400 * 1000)
        store._conn.execute(  # noqa: SLF001
            "UPDATE deployment_state SET deployment_started_at_ms = ? WHERE id = 1",
            (backdate_ms,),
        )
        # Force the executor to re-read deployment_state from disk.
        ex._deployment_state = store.get_deployment_state()  # noqa: SLF001
        ex.process_intents([_intent()])
        rows = _halt_rows(store)
        age_rows = [r for r in rows if r[0] == CHECK_NAME_EDGE_EVIDENCE_AGE]
        assert age_rows[0][1] == 1
        assert "exceeds limit" in age_rows[0][2]
    finally:
        store.close()


# ----- capital_unchanged with settlement detection failure (5d option b) ---


def test_settlement_detection_failure_logs_lifecycle_and_halts_continue(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Per the 5d option-(b) failure-handling decision: when
    /portfolio/settlements raises (Kalshi outage, 5xx, rate-limit),
    the executor logs a 'settlement_detection_failed' lifecycle row
    and continues with the cached realized_pnl sum from the local
    settlements table. All four halt checks still evaluate.

    This is the symmetric opposite of pre-5d behavior: capital_unchanged
    used to fail-closed because the executor hardcoded
    sum_realized_pnl_cents=None. After 5d, the executor reads from
    the local table — which is 0 on a cold start, or the
    last-successful value during an outage. A real deposit during
    the outage WILL eventually trip capital_unchanged because the
    cash balance grows beyond expected.
    """
    import json
    mock = _FullKalshi(
        balance_cents=15000, positions=[], settlements_should_fail=True,
    )
    ex, store, _, _ = _make_executor_with_real_halt_checks(
        tmp_path, rsa_keypair, mock=mock,
    )
    try:
        ex.process_intents([])

        # Halt checks all ran (audit invariant preserved).
        rows = _halt_rows(store)
        names = {r[0] for r in rows}
        assert names == {
            CHECK_NAME_CAPITAL_FLOOR, CHECK_NAME_EDGE_EVIDENCE_AGE,
            CHECK_NAME_THRESHOLD_UNMODIFIED, CHECK_NAME_CAPITAL_UNCHANGED,
        }
        # capital_unchanged does NOT halt — sum_realized_pnl=0 (empty
        # local settlements), starting=15000, fees=0, expected=15000,
        # actual=15000, identity holds.
        cap_rows = [r for r in rows if r[0] == CHECK_NAME_CAPITAL_UNCHANGED]
        assert cap_rows[0][1] == 0  # should_halt=False

        # A 'settlement_detection_failed' lifecycle row was written —
        # twice (once at executor.start(), once at the halt-check tick).
        lifecycle_rows = store._conn.execute(  # noqa: SLF001
            "SELECT payload_json FROM lifecycle WHERE kind = 'control'"
        ).fetchall()
        sdf_payloads = [
            json.loads(r[0]) for r in lifecycle_rows
            if json.loads(r[0]).get("type") == "settlement_detection_failed"
        ]
        assert len(sdf_payloads) == 2
        for p in sdf_payloads:
            assert p["status_code"] == 503
            assert p["error_class"] == "KalshiAPIError"
    finally:
        store.close()


# ----- happy-path control: all four checks pass on healthy state ---------


def test_all_four_checks_pass_when_state_is_healthy(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """After 5d, capital_unchanged is fully functional. With no fills
    and no settlements, expected = starting + 0 - 0 = starting, and
    actual = starting. Identity holds, no halt."""
    mock = _FullKalshi(balance_cents=15000, positions=[])
    ex, store, _, _ = _make_executor_with_real_halt_checks(
        tmp_path, rsa_keypair, mock=mock,
    )
    try:
        ex.process_intents([])
        rows = _halt_rows(store)
        by_name = {r[0]: (r[1], r[2]) for r in rows}
        assert by_name[CHECK_NAME_CAPITAL_FLOOR] == (0, None)
        assert by_name[CHECK_NAME_EDGE_EVIDENCE_AGE] == (0, None)
        assert by_name[CHECK_NAME_THRESHOLD_UNMODIFIED] == (0, None)
        assert by_name[CHECK_NAME_CAPITAL_UNCHANGED] == (0, None)
    finally:
        store.close()


# ----- positions value contributes to floor check -----


def test_positions_value_keeps_account_above_floor(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Cash alone is below floor, but cost-basis of open positions
    pushes total above floor. Floor check passes.

    The test pre-seeds a matching local order so startup reconciliation
    sees ``local==kalshi`` rather than tripping PositionMismatchError."""
    _, pem = rsa_keypair
    cfg = KalshiConfig(
        env="demo", base_url=DEMO_REST_BASE_URL,
        api_key_id="x", private_key_path=pem, live_trading_allowed=False,
    )
    commitment = tmp_path / "DEPLOYMENT_COMMITMENT.md"
    commitment.write_text("c\n")
    bt_path = tmp_path / "backtest.yaml"
    cal_path = tmp_path / "calibration_config.yaml"
    bt_path.write_text("threshold: 5\n")
    cal_path.write_text("base_sigma_f: 1.8\n")
    token_path = tmp_path / "token"
    write_deployment_token(path=token_path, commitment_path=commitment)

    mock = _FullKalshi(
        balance_cents=5000,
        positions=[
            {"ticker": "T-A", "position": 5, "market_exposure": 5000},
        ],
    )
    transport = httpx.MockTransport(mock.handler)
    http = httpx.Client(base_url=cfg.base_url, transport=transport)
    client = KalshiClient(cfg, http=http)
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        # Seed a local order AND a matching fill so the fills-derived
        # position computation (5c) reports T-A=5, matching Kalshi.
        from kalshi_bot.execution.store import ORDER_STATUS_RESTING
        rid = store.prepersist_order(
            client_order_id="cli-seed", intent_id=None, ticker="T-A",
            side="yes", count=5, limit_price_cents=54,
            expiration_ts=1, request_body_json="{}",
        )
        store.mark_order_placed(
            order_row_id=rid, order_id="ORD-seed",
            status=ORDER_STATUS_RESTING, response_body_json="{}",
        )
        store.record_fill(
            trade_id="trade-seed", order_id="ORD-seed",
            client_order_id="cli-seed", ticker="T-A", side="yes",
            action="buy", count=5, yes_price_cents=54, no_price_cents=None,
            is_taker=False, fee_cost_cents=0, ts_ms=1700000000000,
            post_position=5, raw_payload_json="{}",
        )
        executor = Executor(
            config=cfg, store=store, client=client,
            halt_checkers=[
                CapitalFloorChecker(),
                EdgeEvidenceAgeChecker(),
                ThresholdUnmodifiedChecker(
                    backtest_config_path=bt_path,
                    calibration_config_path=cal_path,
                ),
                CapitalUnchangedChecker(),
            ],
            commitment_doc_path=commitment,
            backtest_config_path=bt_path,
            calibration_config_path=cal_path,
            token_path=token_path,
            env_overrides={"KALSHI_ENV": "demo", "LIVE_TRADING_ALLOWED": "true"},
            consume_token=False,
        )
        executor.start()
        executor.process_intents([])
        rows = _halt_rows(store)
        floor_rows = [r for r in rows if r[0] == CHECK_NAME_CAPITAL_FLOOR]
        assert floor_rows[0][1] == 0  # should_halt=False
    finally:
        store.close()
