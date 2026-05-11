"""5d integration tests — settlement detection wired into the executor.

Three pinned scenarios per the 5d sign-off:

  1. ORDERING INVARIANT: a settlement arriving at Kalshi between tick
     N-1 and tick N is reflected in tick N's halt-check context (not
     N+1's). Proves detect_and_record_settlements runs BEFORE
     sum_realized_pnl_cents() is read.

  2. FAILURE HANDLING (option b): when /portfolio/settlements raises
     KalshiAPIError mid-loop, a 'settlement_detection_failed'
     lifecycle row is written, halt checks still evaluate using the
     cached realized_pnl sum, and the executor does NOT skip the
     tick. Covered also in test_halt_checks_executor_integration.py;
     this file adds the cached-sum-persistence focus.

  3. END-TO-END: capital_unchanged transitions from passing-with-zero
     (no settlements yet) to passing-with-positive (after a settlement
     is ingested), to halting (after a synthetic deposit makes
     actual > expected by more than tolerance). Proves the
     halt-check context is wired through settlement → realized_pnl →
     check_capital_unchanged correctly.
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
from kalshi_bot.execution.executor import (
    Executor,
    write_deployment_token,
)
from kalshi_bot.execution.halt_checks import (
    CHECK_NAME_CAPITAL_UNCHANGED,
    CapitalFloorChecker,
    CapitalUnchangedChecker,
    EdgeEvidenceAgeChecker,
    ThresholdUnmodifiedChecker,
)
from kalshi_bot.execution.store import ExecutionStore


# ----- mutable mock that lets tests change settlements between ticks -----


class _MutableKalshi:
    """Kalshi REST stub whose settlements list and balance can be
    mutated between ticks.

    Used for the ordering-invariant and end-to-end tests where the
    test orchestrates the sequence:
      tick N-1 → no settlement
      mutate state →
      tick N → settlement present
    """

    def __init__(
        self,
        *,
        balance_cents: int = 15000,
        positions: list[dict[str, Any]] | None = None,
        settlements: list[dict[str, Any]] | None = None,
    ) -> None:
        self.balance_cents = balance_cents
        self.positions = positions or []
        self.settlements = settlements or []
        self.settlements_should_fail = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/portfolio/balance"):
            return httpx.Response(200, json={"balance": self.balance_cents})
        if path.endswith("/portfolio/positions"):
            return httpx.Response(
                200, json={"market_positions": self.positions},
            )
        if path.endswith("/portfolio/orders") and request.method == "GET":
            return httpx.Response(200, json={"orders": [], "cursor": None})
        if path.endswith("/portfolio/settlements"):
            if self.settlements_should_fail:
                return httpx.Response(503, json={"error": "synthetic"})
            return httpx.Response(
                200,
                json={"settlements": self.settlements, "cursor": None},
            )
        return httpx.Response(404, json={"error": path})


def _make_executor(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
    *,
    mock: _MutableKalshi,
) -> tuple[Executor, ExecutionStore]:
    _, pem = rsa_keypair
    cfg = KalshiConfig(
        env="demo", base_url=DEMO_REST_BASE_URL,
        api_key_id="x", private_key_path=pem, live_trading_allowed=False,
    )
    commitment = tmp_path / "DEPLOYMENT_COMMITMENT.md"
    commitment.write_text("c\n")
    bt = tmp_path / "backtest.yaml"
    cal = tmp_path / "calibration.yaml"
    bt.write_text("threshold: 5\n")
    cal.write_text("base_sigma_f: 1.8\n")
    token = tmp_path / "token"
    write_deployment_token(path=token, commitment_path=commitment)

    transport = httpx.MockTransport(mock.handler)
    http = httpx.Client(base_url=cfg.base_url, transport=transport)
    client = KalshiClient(cfg, http=http)
    store = ExecutionStore(tmp_path / "execution.db")
    ex = Executor(
        config=cfg, store=store, client=client,
        halt_checkers=[
            CapitalFloorChecker(),
            EdgeEvidenceAgeChecker(),
            ThresholdUnmodifiedChecker(
                backtest_config_path=bt, calibration_config_path=cal,
            ),
            CapitalUnchangedChecker(),
        ],
        commitment_doc_path=commitment,
        backtest_config_path=bt, calibration_config_path=cal,
        token_path=token,
        env_overrides={
            "KALSHI_ENV": "demo", "LIVE_TRADING_ALLOWED": "true",
        },
        consume_token=False,
    )
    ex.start()
    return ex, store


def _kalshi_settlement(
    *,
    ticker: str = "KXHIGHNY-26MAY01-B57.5",
    event_ticker: str = "KXHIGHNY-26MAY01",
    settled_time: str = "2026-05-01T20:00:00Z",
    revenue: int = 500,
    yes_cost_dollars: str = "3.0000",
    fee_cost: str = "0.0200",
    market_result: str = "yes",
    yes_count_fp: str = "5.00",
) -> dict[str, Any]:
    return {
        "ticker": ticker,
        "event_ticker": event_ticker,
        "market_result": market_result,
        "yes_count_fp": yes_count_fp,
        "yes_total_cost_dollars": yes_cost_dollars,
        "no_count_fp": "0.00",
        "no_total_cost_dollars": "0.0000",
        "revenue": revenue,
        "settled_time": settled_time,
        "fee_cost": fee_cost,
        "value": 100,
    }


def _capital_unchanged_row(
    store: ExecutionStore,
) -> tuple[int, str | None] | None:
    """Return the latest (should_halt, reason) for capital_unchanged."""
    row = store._conn.execute(  # noqa: SLF001
        "SELECT should_halt, reason FROM halt_events "
        "WHERE check_name = ? ORDER BY id DESC LIMIT 1",
        (CHECK_NAME_CAPITAL_UNCHANGED,),
    ).fetchone()
    return row if row else None


# ----- ORDERING INVARIANT -----


def test_settlement_between_ticks_reflected_in_same_tick_halt_check(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Settlement arrives at Kalshi between tick N-1 and tick N.
    The halt-check ctx at tick N must reflect the new realized_pnl —
    proving detect_and_record_settlements runs BEFORE
    sum_realized_pnl_cents() is read."""
    mock = _MutableKalshi(balance_cents=15000, settlements=[])
    ex, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        # Tick N-1: no settlements at Kalshi.
        ex.process_intents([])
        assert store.sum_realized_pnl_cents() == 0

        # Between ticks: Kalshi reports a new settlement
        # (yes won, revenue=500, cost=300, fees=2 → realized_pnl=198).
        mock.settlements = [_kalshi_settlement()]
        # Kalshi balance reflects the settlement payout (+500c, -300c
        # already deducted at fill time, -2c fees already deducted).
        # For this test what matters is sum_realized_pnl on next tick.

        # Tick N: must ingest the settlement BEFORE evaluating
        # capital_unchanged, so the halt_events row reflects the new
        # realized_pnl.
        ex.process_intents([])
        # Local table reflects the new settlement.
        assert store.sum_realized_pnl_cents() == 198

        # The halt_events row from tick N saw the new value — it ran
        # AFTER the ingestion. capital_unchanged passes because
        # expected = 15000 + 198 - 0 = 15198, actual = 15000 (we did
        # not move balance in this synthetic test), actual < expected,
        # no halt.
        row = _capital_unchanged_row(store)
        assert row is not None
        assert row[0] == 0  # should_halt=False
    finally:
        store.close()


# ----- FAILURE HANDLING (option b) -----


def test_settlement_detection_failure_preserves_cached_realized_pnl(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """When the API fails mid-trial, the cached sum from the last
    successful poll continues to feed the halt-check ctx. Halt checks
    still run; the bot does not skip ticks.

    Fixture: 5 fills exist locally (representing a fully-filled order)
    AND Kalshi reports the matching settlement of 5 yes contracts —
    the 5c invariant requires settled_count ≤ filled_count for any
    (ticker, side).
    """
    mock = _MutableKalshi(
        balance_cents=15000,
        settlements=[_kalshi_settlement(revenue=500)],
    )
    # Build the executor harness manually so we can seed fills BEFORE
    # start() runs the position invariant check.
    _, pem = rsa_keypair
    cfg = KalshiConfig(
        env="demo", base_url=DEMO_REST_BASE_URL,
        api_key_id="x", private_key_path=pem, live_trading_allowed=False,
    )
    commitment = tmp_path / "DEPLOYMENT_COMMITMENT.md"
    commitment.write_text("c\n")
    bt = tmp_path / "backtest.yaml"
    cal = tmp_path / "calibration.yaml"
    bt.write_text("threshold: 5\n")
    cal.write_text("base_sigma_f: 1.8\n")
    token = tmp_path / "token"
    write_deployment_token(path=token, commitment_path=commitment)
    transport = httpx.MockTransport(mock.handler)
    http = httpx.Client(base_url=cfg.base_url, transport=transport)
    client = KalshiClient(cfg, http=http)
    store = ExecutionStore(tmp_path / "execution.db")
    # Seed 5 yes-side fills matching the settlement's yes_count_fp=5.00.
    store.record_fill(
        trade_id="t-pre", order_id="ord-pre",
        client_order_id="cli-pre",
        ticker="KXHIGHNY-26MAY01-B57.5", side="yes", action="buy",
        count=5, yes_price_cents=60, no_price_cents=None,
        is_taker=False, fee_cost_cents=0,
        ts_ms=1700000000000, post_position=5,
        raw_payload_json="{}",
    )
    ex = Executor(
        config=cfg, store=store, client=client,
        halt_checkers=[
            CapitalFloorChecker(),
            EdgeEvidenceAgeChecker(),
            ThresholdUnmodifiedChecker(
                backtest_config_path=bt, calibration_config_path=cal,
            ),
            CapitalUnchangedChecker(),
        ],
        commitment_doc_path=commitment,
        backtest_config_path=bt, calibration_config_path=cal,
        token_path=token,
        env_overrides={
            "KALSHI_ENV": "demo", "LIVE_TRADING_ALLOWED": "true",
        },
        consume_token=False,
    )
    ex.start()
    try:
        # Cold start ingested the settlement at executor.start().
        # sum_realized_pnl = 500 - 300 - 2 = 198.
        cached_value_before_outage = store.sum_realized_pnl_cents()
        assert cached_value_before_outage == 198

        # Simulate an API outage starting now.
        mock.settlements_should_fail = True

        # Tick N: settlement detection fails → cached sum used.
        ex.process_intents([])
        # Cached value is unchanged; nothing new was added to the
        # local settlements table.
        assert store.sum_realized_pnl_cents() == 198

        # The halt-check audit row exists for capital_unchanged with
        # the cached value (not None, not 0).
        row = _capital_unchanged_row(store)
        assert row is not None
        # expected = 15000 + 198 - 0 = 15198, actual = 15000,
        # actual < expected, no halt.
        assert row[0] == 0

        # The failure was logged.
        lifecycle = store._conn.execute(  # noqa: SLF001
            "SELECT payload_json FROM lifecycle WHERE kind = 'control'"
        ).fetchall()
        sdf = [
            json.loads(r[0]) for r in lifecycle
            if json.loads(r[0]).get("type") == "settlement_detection_failed"
        ]
        assert len(sdf) >= 1  # at least one (tick N's failure)
    finally:
        store.close()


# ----- END-TO-END transition -----


def test_capital_unchanged_transitions_through_settlement_lifecycle(
    tmp_path: Path, rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """End-to-end transition through the three states of
    capital_unchanged after 5d:

      State 1: cold start, no settlements → pass (sum_realized_pnl=0)
      State 2: settlement ingested → pass (sum_realized_pnl=+198,
               actual ≤ expected)
      State 3: synthetic deposit makes actual > expected + tolerance → halt

    Proves settlement → realized_pnl → check_capital_unchanged is
    correctly wired end-to-end through the executor's halt-check
    loop. This is the consequential test for 5d sign-off.
    """
    mock = _MutableKalshi(balance_cents=15000, settlements=[])
    ex, store = _make_executor(tmp_path, rsa_keypair, mock=mock)
    try:
        # ---- State 1: cold start, no settlements ----
        ex.process_intents([])
        assert store.sum_realized_pnl_cents() == 0
        row = _capital_unchanged_row(store)
        assert row is not None
        assert row[0] == 0  # no halt
        # expected = 15000 + 0 - 0 = 15000, actual = 15000 → identity

        # ---- State 2: settlement arrives ----
        mock.settlements = [_kalshi_settlement(revenue=500)]
        # Balance unchanged at 15000 in this synthetic — we're testing
        # the realized_pnl path, not the deposit path. actual < expected
        # is the expected state during normal operation (we hold cash
        # paid out plus realized_pnl, minus the next unsettled position).
        ex.process_intents([])
        assert store.sum_realized_pnl_cents() == 198
        row = _capital_unchanged_row(store)
        assert row is not None
        # expected = 15000 + 198 - 0 = 15198, actual = 15000,
        # actual < expected, no halt.
        assert row[0] == 0

        # ---- State 3: synthetic deposit pushes actual above expected ----
        # Operator deposits $5 → balance jumps to 15500.
        # expected = 15198, actual = 15500, delta = +302, tolerance = 10.
        # capital_unchanged MUST halt — this is the entire reason the
        # check exists.
        mock.balance_cents = 15500
        ex.process_intents([])
        row = _capital_unchanged_row(store)
        assert row is not None
        assert row[0] == 1  # should_halt=True
        assert "additional deposits forbidden" in row[1]
        assert "CRITERION 4" in row[1]
    finally:
        store.close()
