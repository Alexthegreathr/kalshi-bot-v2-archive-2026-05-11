"""Tests for the HaltChecker Protocol and the AlwaysOkHaltChecker stub.

Step 3 will replace AlwaysOkHaltChecker with the four real checks. The
contract this file pins:

  1. HaltCheckResult enforces "if should_halt then reason is non-empty"
  2. AlwaysOkHaltChecker returns OK with no reason for any context
  3. AlwaysOkHaltChecker has an explicit name ("always_ok_stub") that
     stands out in audit logs — there is no silent-fallback default.
  4. Executor's empty-halt_checkers refusal makes it impossible to
     instantiate without explicitly choosing AlwaysOkHaltChecker (or the
     real ones in step 3). The stub never appears as a free default.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from kalshi_bot.execution.executor import (
    AlwaysOkHaltChecker,
    DeploymentToken,
    Executor,
    ExecutorGateError,
    HaltCheckContext,
    HaltCheckResult,
    HaltChecker,
)
from kalshi_bot.execution.store import DeploymentState


def _ctx() -> HaltCheckContext:
    return HaltCheckContext(
        now_ms=1_700_000_000_000,
        deployment_state=DeploymentState(
            deployment_started_at_ms=1_699_999_000_000,
            deployment_starting_balance_cents=15000,
            commitment_doc_sha256="abc",
        ),
    )


# ----- HaltCheckResult invariant -----


def test_halt_check_result_requires_reason_when_halting() -> None:
    with pytest.raises(ValueError, match="requires a reason"):
        HaltCheckResult(check_name="x", should_halt=True, reason=None)
    with pytest.raises(ValueError, match="requires a reason"):
        HaltCheckResult(check_name="x", should_halt=True, reason="")


def test_halt_check_result_ok_can_omit_reason() -> None:
    r = HaltCheckResult(check_name="x", should_halt=False, reason=None)
    assert r.should_halt is False
    assert r.reason is None


def test_halt_check_result_is_frozen() -> None:
    r = HaltCheckResult(check_name="x", should_halt=False, reason=None)
    with pytest.raises(Exception):
        r.should_halt = True  # type: ignore[misc]


# ----- AlwaysOkHaltChecker -----


def test_always_ok_returns_ok() -> None:
    checker = AlwaysOkHaltChecker()
    result = checker.evaluate(_ctx())
    assert isinstance(result, HaltCheckResult)
    assert result.should_halt is False
    assert result.reason is None


def test_always_ok_has_distinguishable_name() -> None:
    """The stub's name is ``always_ok_stub`` — distinct from any real
    check name, so audit logs make it obvious the stub was used."""
    checker = AlwaysOkHaltChecker()
    name = checker.name()
    assert name == "always_ok_stub"
    # Disambiguates from the four real check names landing in step 3.
    real_check_names = {
        "capital_floor",
        "edge_evidence_age",
        "threshold_unmodified",
        "capital_unchanged",
    }
    assert name not in real_check_names


def test_always_ok_satisfies_haltchecker_protocol() -> None:
    """Runtime-checkable Protocol — confirm the stub is recognised as a
    HaltChecker without explicit inheritance."""
    checker = AlwaysOkHaltChecker()
    assert isinstance(checker, HaltChecker)


# ----- Executor refuses empty halt_checkers list -----


def _write_token(
    tmp_path: Path, *, commitment_path: Path,
) -> tuple[Path, DeploymentToken]:
    """Helper: write a fresh deployment token + a commitment file."""
    from kalshi_bot.execution.executor import write_deployment_token
    token_path = tmp_path / "token"
    token = write_deployment_token(
        path=token_path, commitment_path=commitment_path,
    )
    return token_path, token


def _make_commitment(tmp_path: Path) -> Path:
    p = tmp_path / "DEPLOYMENT_COMMITMENT.md"
    p.write_text("test commitment content\n", encoding="utf-8")
    return p


def test_executor_refuses_empty_halt_checkers(
    tmp_path: Path,
    rsa_keypair: tuple[object, Path],
) -> None:
    """Per Q-S2-2: the stub is never a silent fallback. Executor without
    any halt checkers refuses to start with a clear message."""
    from kalshi_bot.client import KalshiClient
    from kalshi_bot.config import KalshiConfig
    from kalshi_bot.execution.store import ExecutionStore

    _, pem = rsa_keypair
    cfg = KalshiConfig(
        env="demo",
        base_url="https://demo-api.kalshi.co/trade-api/v2",
        api_key_id="x",
        private_key_path=pem,
        live_trading_allowed=True,
    )
    commitment = _make_commitment(tmp_path)
    token_path, _ = _write_token(tmp_path, commitment_path=commitment)
    store = ExecutionStore(tmp_path / "execution.db")
    try:
        with pytest.raises(ExecutorGateError, match="halt_checkers list is empty"):
            Executor(
                config=cfg,
                store=store,
                client=KalshiClient(cfg),  # never actually called
                halt_checkers=[],  # the offence
                commitment_doc_path=commitment,
                token_path=token_path,
                env_overrides={
                    "KALSHI_ENV": "demo",
                    "LIVE_TRADING_ALLOWED": "true",
                },
                consume_token=False,
            )
    finally:
        store.close()
