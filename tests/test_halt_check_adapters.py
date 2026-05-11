"""Class-adapter tests for the four halt checks.

Confirms each adapter:
  - has the right ``name()`` (matches CHECK_NAME_* constants)
  - pulls its required fields from ``HaltCheckContext``
  - delegates to the pure function with the right arguments
  - fails closed when its required ctx fields are missing
  - reads locked hashes from ``deployment_state``, not from a mutable
    parameter — so a malicious caller can't bypass the lock
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kalshi_bot.execution.executor import HaltCheckContext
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
from kalshi_bot.execution.store import DeploymentState


def _state(
    *,
    started_at_ms: int = 1_700_000_000_000,
    starting_balance: int = 15000,
    backtest_sha: str = "",
    calibration_sha: str = "",
) -> DeploymentState:
    return DeploymentState(
        deployment_started_at_ms=started_at_ms,
        deployment_starting_balance_cents=starting_balance,
        commitment_doc_sha256="ccc",
        backtest_config_sha256=backtest_sha,
        calibration_config_sha256=calibration_sha,
    )


# ----- CapitalFloorChecker -----


def test_capital_floor_adapter_name() -> None:
    assert CapitalFloorChecker().name() == CHECK_NAME_CAPITAL_FLOOR


def test_capital_floor_adapter_passes() -> None:
    ctx = HaltCheckContext(
        now_ms=1, deployment_state=_state(),
        cash_cents=10000, positions_value_cents=2000,
    )
    r = CapitalFloorChecker().evaluate(ctx)
    assert r.should_halt is False


def test_capital_floor_adapter_halts_below_floor() -> None:
    ctx = HaltCheckContext(
        now_ms=1, deployment_state=_state(),
        cash_cents=2000, positions_value_cents=4000,
    )
    r = CapitalFloorChecker().evaluate(ctx)
    assert r.should_halt is True


def test_capital_floor_adapter_fails_closed_on_missing_ctx_fields() -> None:
    """No cash_cents / positions_value_cents → executor failed to
    populate. Fail closed."""
    ctx = HaltCheckContext(now_ms=1, deployment_state=_state())
    r = CapitalFloorChecker().evaluate(ctx)
    assert r.should_halt is True
    assert "cash_cents" in r.reason  # type: ignore[union-attr]


def test_capital_floor_adapter_custom_floor() -> None:
    ctx = HaltCheckContext(
        now_ms=1, deployment_state=_state(),
        cash_cents=4000, positions_value_cents=0,
    )
    r = CapitalFloorChecker(floor_cents=3000).evaluate(ctx)
    assert r.should_halt is False
    r2 = CapitalFloorChecker(floor_cents=5000).evaluate(ctx)
    assert r2.should_halt is True


def test_capital_floor_adapter_rejects_zero_floor() -> None:
    with pytest.raises(ValueError):
        CapitalFloorChecker(floor_cents=0)


# ----- EdgeEvidenceAgeChecker -----


def test_edge_evidence_age_adapter_name() -> None:
    assert EdgeEvidenceAgeChecker().name() == CHECK_NAME_EDGE_EVIDENCE_AGE


def test_edge_evidence_age_adapter_uses_deployment_state_started_at() -> None:
    """The adapter must read the start time from deployment_state,
    not from a mutable parameter — so a malicious caller can't bypass
    the 30-day clock by passing a fresh start time each tick."""
    state = _state(started_at_ms=1_700_000_000_000)
    ctx = HaltCheckContext(
        now_ms=1_700_000_000_000 + 31 * 86400 * 1000,
        deployment_state=state,
    )
    r = EdgeEvidenceAgeChecker().evaluate(ctx)
    assert r.should_halt is True


def test_edge_evidence_age_adapter_passes_within_window() -> None:
    state = _state(started_at_ms=1_700_000_000_000)
    ctx = HaltCheckContext(
        now_ms=1_700_000_000_000 + 5 * 86400 * 1000,
        deployment_state=state,
    )
    r = EdgeEvidenceAgeChecker().evaluate(ctx)
    assert r.should_halt is False


def test_edge_evidence_age_adapter_rejects_zero_max_days() -> None:
    with pytest.raises(ValueError):
        EdgeEvidenceAgeChecker(max_days=0)


# ----- ThresholdUnmodifiedChecker -----


def _write_yaml(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def test_threshold_unmodified_adapter_name(tmp_path: Path) -> None:
    bt = tmp_path / "backtest.yaml"
    cal = tmp_path / "cal.yaml"
    bt.write_text("a: 1\n")
    cal.write_text("base_sigma_f: 1.8\nk: 0.0\n")
    checker = ThresholdUnmodifiedChecker(
        backtest_config_path=bt, calibration_config_path=cal,
    )
    assert checker.name() == CHECK_NAME_THRESHOLD_UNMODIFIED


def test_threshold_unmodified_adapter_passes_when_files_match_locked(
    tmp_path: Path,
) -> None:
    bt = tmp_path / "backtest.yaml"
    cal = tmp_path / "cal.yaml"
    bt.write_text("threshold: 5\n")
    cal.write_text("base_sigma_f: 1.8\n")
    state = _state(
        backtest_sha=sha256_of_file(bt),
        calibration_sha=sha256_of_file(cal),
    )
    ctx = HaltCheckContext(now_ms=1, deployment_state=state)
    r = ThresholdUnmodifiedChecker(
        backtest_config_path=bt, calibration_config_path=cal,
    ).evaluate(ctx)
    assert r.should_halt is False


def test_threshold_unmodified_adapter_halts_after_backtest_yaml_edited(
    tmp_path: Path,
) -> None:
    bt = tmp_path / "backtest.yaml"
    cal = tmp_path / "cal.yaml"
    bt.write_text("threshold: 5\n")
    cal.write_text("base_sigma_f: 1.8\n")
    state = _state(
        backtest_sha=sha256_of_file(bt),
        calibration_sha=sha256_of_file(cal),
    )
    # Operator loosens the threshold...
    bt.write_text("threshold: 1\n")
    ctx = HaltCheckContext(now_ms=1, deployment_state=state)
    r = ThresholdUnmodifiedChecker(
        backtest_config_path=bt, calibration_config_path=cal,
    ).evaluate(ctx)
    assert r.should_halt is True
    assert "config/backtest.yaml has changed" in r.reason  # type: ignore[union-attr]


def test_threshold_unmodified_adapter_halts_after_calibration_yaml_edited(
    tmp_path: Path,
) -> None:
    bt = tmp_path / "backtest.yaml"
    cal = tmp_path / "cal.yaml"
    bt.write_text("threshold: 5\n")
    cal.write_text("base_sigma_f: 1.8\n")
    state = _state(
        backtest_sha=sha256_of_file(bt),
        calibration_sha=sha256_of_file(cal),
    )
    cal.write_text("base_sigma_f: 0.5\n")
    ctx = HaltCheckContext(now_ms=1, deployment_state=state)
    r = ThresholdUnmodifiedChecker(
        backtest_config_path=bt, calibration_config_path=cal,
    ).evaluate(ctx)
    assert r.should_halt is True
    assert "calibration_config.yaml has changed" in r.reason  # type: ignore[union-attr]


def test_threshold_unmodified_adapter_halts_when_locked_hashes_unset(
    tmp_path: Path,
) -> None:
    """Empty locked hashes mean deployment_state never captured them.
    Refuse to run rather than silently passing."""
    bt = tmp_path / "backtest.yaml"
    cal = tmp_path / "cal.yaml"
    bt.write_text("threshold: 5\n")
    cal.write_text("base_sigma_f: 1.8\n")
    state = _state(backtest_sha="", calibration_sha="")
    ctx = HaltCheckContext(now_ms=1, deployment_state=state)
    r = ThresholdUnmodifiedChecker(
        backtest_config_path=bt, calibration_config_path=cal,
    ).evaluate(ctx)
    assert r.should_halt is True
    assert "locked threshold hashes not populated" in r.reason  # type: ignore[union-attr]


def test_threshold_unmodified_adapter_halts_on_missing_file(
    tmp_path: Path,
) -> None:
    bt = tmp_path / "backtest.yaml"
    cal = tmp_path / "cal.yaml"
    bt.write_text("a: 1\n")
    # cal not written — file missing
    state = _state(backtest_sha=sha256_of_file(bt), calibration_sha="abc")
    ctx = HaltCheckContext(now_ms=1, deployment_state=state)
    r = ThresholdUnmodifiedChecker(
        backtest_config_path=bt, calibration_config_path=cal,
    ).evaluate(ctx)
    assert r.should_halt is True
    assert "calibration file missing" in r.reason  # type: ignore[union-attr]


# ----- CapitalUnchangedChecker -----


def test_capital_unchanged_adapter_name() -> None:
    assert CapitalUnchangedChecker().name() == CHECK_NAME_CAPITAL_UNCHANGED


def test_capital_unchanged_adapter_passes_during_normal_trading() -> None:
    state = _state(starting_balance=15000)
    ctx = HaltCheckContext(
        now_ms=1, deployment_state=state,
        actual_balance_cents=14730,
        sum_realized_pnl_cents=0,
        sum_fees_paid_cents=20,
    )
    r = CapitalUnchangedChecker().evaluate(ctx)
    assert r.should_halt is False


def test_capital_unchanged_adapter_halts_on_unexpected_deposit() -> None:
    state = _state(starting_balance=15000)
    ctx = HaltCheckContext(
        now_ms=1, deployment_state=state,
        actual_balance_cents=20000,
        sum_realized_pnl_cents=0,
        sum_fees_paid_cents=0,
    )
    r = CapitalUnchangedChecker().evaluate(ctx)
    assert r.should_halt is True


def test_capital_unchanged_adapter_fails_closed_when_pnl_unknown() -> None:
    """The executor passes sum_realized_pnl_cents=None until settlement
    tracking is wired. Fail closed."""
    state = _state(starting_balance=15000)
    ctx = HaltCheckContext(
        now_ms=1, deployment_state=state,
        actual_balance_cents=15000,
        sum_realized_pnl_cents=None,
        sum_fees_paid_cents=0,
    )
    r = CapitalUnchangedChecker().evaluate(ctx)
    assert r.should_halt is True


def test_capital_unchanged_adapter_fails_closed_on_missing_ctx_fields() -> None:
    state = _state()
    ctx = HaltCheckContext(now_ms=1, deployment_state=state)
    r = CapitalUnchangedChecker().evaluate(ctx)
    assert r.should_halt is True


def test_capital_unchanged_adapter_rejects_negative_tolerance() -> None:
    with pytest.raises(ValueError):
        CapitalUnchangedChecker(tolerance_cents=-1)
