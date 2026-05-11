"""The four binding halt criteria from DEPLOYMENT_COMMITMENT.md.

Each criterion is implemented as a pair: a pure function with explicit
inputs and a class adapter that conforms to ``HaltChecker`` (pulls from
``HaltCheckContext``, calls the pure function, returns the result).

Pure functions are the testable contract. The adapters are the
ergonomic glue used by the executor's halt-check loop.

Direct mapping to DEPLOYMENT_COMMITMENT.md clauses:

  HALT CRITERION 1 (Capital floor)         → check_capital_floor
  HALT CRITERION 2 (Edge evidence age)     → check_edge_evidence_age
  HALT CRITERION 3 (No threshold loosening)→ check_threshold_unmodified
  HALT CRITERION 4 (No additional capital) → check_capital_unchanged

These four are the only halt criteria. Adding a fifth requires editing
DEPLOYMENT_COMMITMENT.md AND a deliberate code change AND code review.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from kalshi_bot.execution.executor import HaltCheckContext, HaltCheckResult


# ----- check names — single source of truth -----
# Stored verbatim in halt_events.check_name. Tests reference these
# constants so a rename here propagates everywhere.

CHECK_NAME_CAPITAL_FLOOR = "capital_floor"
CHECK_NAME_EDGE_EVIDENCE_AGE = "edge_evidence_age"
CHECK_NAME_THRESHOLD_UNMODIFIED = "threshold_unmodified"
CHECK_NAME_CAPITAL_UNCHANGED = "capital_unchanged"


# ----- defaults derived from DEPLOYMENT_COMMITMENT.md -----

DEFAULT_CAPITAL_FLOOR_CENTS = 8000           # $80, per CRITERION 1
DEFAULT_MAX_TRIAL_DAYS = 30                  # 30 calendar days, per CRITERION 2
DEFAULT_CAPITAL_UNCHANGED_TOLERANCE_CENTS = 10  # 10 cents, per CRITERION 4


# ============================================================================
# Pure functions — these are the testable contract.
# ============================================================================


def check_capital_floor(
    *,
    cash_cents: int,
    positions_value_cents: int,
    floor_cents: int = DEFAULT_CAPITAL_FLOOR_CENTS,
) -> HaltCheckResult:
    """HALT CRITERION 1 — Capital floor.

    Per DEPLOYMENT_COMMITMENT.md:
      "If the account balance drops below $80 at any point, trading
      stops immediately."

    Total account value is approximated as ``cash_cents +
    positions_value_cents``. ``positions_value_cents`` should be the
    cost basis of currently-held open positions (sum of
    ``Position.market_exposure`` from Kalshi). Cost basis is more
    conservative than mark-to-market for the floor check — if cost
    basis already drops the floor, mark-to-market would too.
    """
    total = cash_cents + positions_value_cents
    if total < floor_cents:
        return HaltCheckResult(
            check_name=CHECK_NAME_CAPITAL_FLOOR,
            should_halt=True,
            reason=(
                f"total account value {total/100:.2f} below floor "
                f"{floor_cents/100:.2f} (cash={cash_cents/100:.2f}, "
                f"positions_value={positions_value_cents/100:.2f}); "
                "halt new orders, hold existing positions to settlement"
            ),
        )
    return HaltCheckResult(
        check_name=CHECK_NAME_CAPITAL_FLOOR,
        should_halt=False,
        reason=None,
    )


def check_edge_evidence_age(
    *,
    deployment_started_at_ms: int,
    now_ms: int,
    max_days: int = DEFAULT_MAX_TRIAL_DAYS,
) -> HaltCheckResult:
    """HALT CRITERION 2 — Edge evidence age.

    Per DEPLOYMENT_COMMITMENT.md:
      "After 30 calendar days of live operation, run the
      market-baseline analysis on accumulated live data. If the
      Brier skill score (model vs market mid-price) is not
      statistically distinguishable from zero (90% CI includes zero),
      trading stops..."

    The bot's enforcement: at 30 calendar days, halt new orders. The
    operator runs the market-baseline analysis manually and decides
    whether to redeploy via a new commitment + preflight cycle. The
    bot does NOT make the edge call itself — it just enforces the
    "stop after 30 days" deadline.
    """
    if now_ms < deployment_started_at_ms:
        return HaltCheckResult(
            check_name=CHECK_NAME_EDGE_EVIDENCE_AGE,
            should_halt=True,
            reason=(
                f"now_ms {now_ms} is before deployment_started_at_ms "
                f"{deployment_started_at_ms}; clock skew or corruption — "
                "refuse to keep placing orders until investigated"
            ),
        )
    elapsed_ms = now_ms - deployment_started_at_ms
    max_ms = max_days * 86_400 * 1000
    if elapsed_ms > max_ms:
        elapsed_days = elapsed_ms / (86_400 * 1000)
        return HaltCheckResult(
            check_name=CHECK_NAME_EDGE_EVIDENCE_AGE,
            should_halt=True,
            reason=(
                f"trial age {elapsed_days:.2f} days exceeds limit "
                f"{max_days} days; run market-baseline analysis on "
                "accumulated live data and re-confirm commitment before "
                "any further trading"
            ),
        )
    return HaltCheckResult(
        check_name=CHECK_NAME_EDGE_EVIDENCE_AGE,
        should_halt=False,
        reason=None,
    )


def check_threshold_unmodified(
    *,
    active_backtest_sha256: str,
    locked_backtest_sha256: str,
    active_calibration_sha256: str,
    locked_calibration_sha256: str,
) -> HaltCheckResult:
    """HALT CRITERION 3 — No threshold loosening.

    Per DEPLOYMENT_COMMITMENT.md:
      "The live threshold of max(2× fee, 5pp) is fixed for the
      duration of the trial. Lowering it in response to losses or
      low trade volume is not permitted."

    The threshold lives in ``config/backtest.yaml`` (the live and
    shadow threshold blocks) and the strategy's calibration constants
    live in the calibration config YAML. Any modification to either
    file changes its sha256 — halt on mismatch.

    Empty locked hashes mean the deployment_state row never captured
    them (legacy DB or test fixture). Refuse to run rather than
    silently passing — this is a configuration error, not a halt
    condition per se, but failing closed is the right default.
    """
    if not locked_backtest_sha256 or not locked_calibration_sha256:
        return HaltCheckResult(
            check_name=CHECK_NAME_THRESHOLD_UNMODIFIED,
            should_halt=True,
            reason=(
                "locked threshold hashes not populated in deployment_state — "
                "the executor was constructed without backtest_config_path or "
                "calibration_config_path. Re-run preflight with both paths "
                "configured before live trading"
            ),
        )
    if active_backtest_sha256 != locked_backtest_sha256:
        return HaltCheckResult(
            check_name=CHECK_NAME_THRESHOLD_UNMODIFIED,
            should_halt=True,
            reason=(
                "config/backtest.yaml has changed since deployment go-live "
                f"(locked sha256={locked_backtest_sha256[:12]}…, "
                f"active sha256={active_backtest_sha256[:12]}…); "
                "threshold loosening is forbidden by CRITERION 3 — revert "
                "the file or run scripts/reset_deployment.py to redeploy"
            ),
        )
    if active_calibration_sha256 != locked_calibration_sha256:
        return HaltCheckResult(
            check_name=CHECK_NAME_THRESHOLD_UNMODIFIED,
            should_halt=True,
            reason=(
                "calibration_config.yaml has changed since deployment go-live "
                f"(locked sha256={locked_calibration_sha256[:12]}…, "
                f"active sha256={active_calibration_sha256[:12]}…); "
                "calibration parameters (base_sigma_f, k) are part of the "
                "locked surface — revert or run scripts/reset_deployment.py"
            ),
        )
    return HaltCheckResult(
        check_name=CHECK_NAME_THRESHOLD_UNMODIFIED,
        should_halt=False,
        reason=None,
    )


def check_capital_unchanged(
    *,
    deployment_starting_balance_cents: int,
    actual_balance_cents: int,
    sum_realized_pnl_cents: int | None,
    sum_fees_paid_cents: int,
    tolerance_cents: int = DEFAULT_CAPITAL_UNCHANGED_TOLERANCE_CENTS,
) -> HaltCheckResult:
    """HALT CRITERION 4 — No additional capital.

    Per DEPLOYMENT_COMMITMENT.md:
      "The $150 first tranche is the entire risk budget for the
      trial period. Adding more capital to 'give the strategy room
      to recover' or because 'the next trade will be the winner' is
      not permitted."

    Accounting check:
      expected = starting + sum(realized_pnl) - sum(fees)
      halt if actual > expected + tolerance

    The asymmetry is intentional: losses are expected, deposits are
    not. ``actual > expected`` means cash appeared from somewhere —
    typically a manual deposit, possibly an exchange-side credit.

    ``sum_realized_pnl_cents=None`` means the executor does not yet
    have settlement tracking wired (per step-3-only scope). In that
    case the check fails closed — settlement P&L is needed to
    interpret post-settlement balance moves correctly, and we'd
    rather halt than silently miss a deposit detection.
    """
    if sum_realized_pnl_cents is None:
        return HaltCheckResult(
            check_name=CHECK_NAME_CAPITAL_UNCHANGED,
            should_halt=True,
            reason=(
                "sum_realized_pnl_cents not populated — settlement P&L "
                "tracking is required to evaluate this check correctly. "
                "Until settlement ingestion is wired (see TECHDEBT entry), "
                "this check fails closed by design"
            ),
        )
    expected = (
        deployment_starting_balance_cents
        + sum_realized_pnl_cents
        - sum_fees_paid_cents
    )
    if actual_balance_cents > expected + tolerance_cents:
        delta_cents = actual_balance_cents - expected
        return HaltCheckResult(
            check_name=CHECK_NAME_CAPITAL_UNCHANGED,
            should_halt=True,
            reason=(
                f"actual balance {actual_balance_cents/100:.2f} exceeds "
                f"expected {expected/100:.2f} by "
                f"{delta_cents/100:.2f} (tolerance "
                f"{tolerance_cents/100:.2f}); unexplained capital "
                "increase — additional deposits forbidden by CRITERION 4. "
                f"Components: starting={deployment_starting_balance_cents/100:.2f}, "
                f"realized_pnl={sum_realized_pnl_cents/100:+.2f}, "
                f"fees=-{sum_fees_paid_cents/100:.2f}"
            ),
        )
    return HaltCheckResult(
        check_name=CHECK_NAME_CAPITAL_UNCHANGED,
        should_halt=False,
        reason=None,
    )


# ----- file-hash helper -----


def sha256_of_file(path: Path) -> str:
    """SHA-256 hex digest of a file's bytes. Used to lock and verify
    config/backtest.yaml and calibration_config.yaml across runs."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ============================================================================
# HaltChecker class adapters — slot into the executor's halt-check loop.
# ============================================================================


class CapitalFloorChecker:
    """Adapter for check_capital_floor.

    Pulls ``cash_cents`` and ``positions_value_cents`` from the context.
    If either is missing, fails closed (returns should_halt=True with a
    "ctx field missing" reason) — the executor must populate these
    fields from Kalshi before evaluation.
    """

    def __init__(self, *, floor_cents: int = DEFAULT_CAPITAL_FLOOR_CENTS) -> None:
        if floor_cents <= 0:
            raise ValueError(f"floor_cents must be > 0, got {floor_cents}")
        self._floor_cents = floor_cents

    def name(self) -> str:
        return CHECK_NAME_CAPITAL_FLOOR

    def evaluate(self, ctx: HaltCheckContext) -> HaltCheckResult:
        if ctx.cash_cents is None or ctx.positions_value_cents is None:
            return HaltCheckResult(
                check_name=CHECK_NAME_CAPITAL_FLOOR,
                should_halt=True,
                reason=(
                    "cash_cents and/or positions_value_cents missing from "
                    "HaltCheckContext — executor failed to populate them "
                    "before evaluation. Failing closed"
                ),
            )
        return check_capital_floor(
            cash_cents=ctx.cash_cents,
            positions_value_cents=ctx.positions_value_cents,
            floor_cents=self._floor_cents,
        )


class EdgeEvidenceAgeChecker:
    """Adapter for check_edge_evidence_age.

    Reads ``deployment_started_at_ms`` from
    ``ctx.deployment_state`` and ``now_ms`` from ``ctx.now_ms``.
    """

    def __init__(self, *, max_days: int = DEFAULT_MAX_TRIAL_DAYS) -> None:
        if max_days <= 0:
            raise ValueError(f"max_days must be > 0, got {max_days}")
        self._max_days = max_days

    def name(self) -> str:
        return CHECK_NAME_EDGE_EVIDENCE_AGE

    def evaluate(self, ctx: HaltCheckContext) -> HaltCheckResult:
        return check_edge_evidence_age(
            deployment_started_at_ms=ctx.deployment_state.deployment_started_at_ms,
            now_ms=ctx.now_ms,
            max_days=self._max_days,
        )


class ThresholdUnmodifiedChecker:
    """Adapter for check_threshold_unmodified.

    Constructed with paths to the live config files. At each evaluation
    it re-hashes them and compares to the locked values stored in
    ``ctx.deployment_state``.

    The locked hashes are populated by the executor at first cold-start
    (see ``Executor.start``). On every restart they are already-stored
    values that the operator must not alter — only
    ``scripts/reset_deployment.py`` may re-initialise them.
    """

    def __init__(
        self,
        *,
        backtest_config_path: Path,
        calibration_config_path: Path,
    ) -> None:
        self._backtest_path = backtest_config_path
        self._calibration_path = calibration_config_path

    def name(self) -> str:
        return CHECK_NAME_THRESHOLD_UNMODIFIED

    def evaluate(self, ctx: HaltCheckContext) -> HaltCheckResult:
        if not self._backtest_path.is_file():
            return HaltCheckResult(
                check_name=CHECK_NAME_THRESHOLD_UNMODIFIED,
                should_halt=True,
                reason=(
                    f"config file missing at {self._backtest_path} — "
                    "cannot verify threshold lock"
                ),
            )
        if not self._calibration_path.is_file():
            return HaltCheckResult(
                check_name=CHECK_NAME_THRESHOLD_UNMODIFIED,
                should_halt=True,
                reason=(
                    f"calibration file missing at {self._calibration_path} — "
                    "cannot verify threshold lock"
                ),
            )
        active_backtest = sha256_of_file(self._backtest_path)
        active_calibration = sha256_of_file(self._calibration_path)
        return check_threshold_unmodified(
            active_backtest_sha256=active_backtest,
            locked_backtest_sha256=ctx.deployment_state.backtest_config_sha256,
            active_calibration_sha256=active_calibration,
            locked_calibration_sha256=ctx.deployment_state.calibration_config_sha256,
        )


class CapitalUnchangedChecker:
    """Adapter for check_capital_unchanged.

    Pulls every input from ``ctx``:
      - ``deployment_state.deployment_starting_balance_cents``
      - ``actual_balance_cents`` (Kalshi-side current cash)
      - ``sum_realized_pnl_cents`` (None until settlement tracking)
      - ``sum_fees_paid_cents`` (sum of ``fills.fee_cost_cents``)
    """

    def __init__(
        self,
        *,
        tolerance_cents: int = DEFAULT_CAPITAL_UNCHANGED_TOLERANCE_CENTS,
    ) -> None:
        if tolerance_cents < 0:
            raise ValueError(
                f"tolerance_cents must be >= 0, got {tolerance_cents}"
            )
        self._tolerance_cents = tolerance_cents

    def name(self) -> str:
        return CHECK_NAME_CAPITAL_UNCHANGED

    def evaluate(self, ctx: HaltCheckContext) -> HaltCheckResult:
        if ctx.actual_balance_cents is None or ctx.sum_fees_paid_cents is None:
            return HaltCheckResult(
                check_name=CHECK_NAME_CAPITAL_UNCHANGED,
                should_halt=True,
                reason=(
                    "actual_balance_cents and/or sum_fees_paid_cents missing "
                    "from HaltCheckContext — executor failed to populate "
                    "before evaluation. Failing closed"
                ),
            )
        return check_capital_unchanged(
            deployment_starting_balance_cents=(
                ctx.deployment_state.deployment_starting_balance_cents
            ),
            actual_balance_cents=ctx.actual_balance_cents,
            sum_realized_pnl_cents=ctx.sum_realized_pnl_cents,
            sum_fees_paid_cents=ctx.sum_fees_paid_cents,
            tolerance_cents=self._tolerance_cents,
        )


__all__ = [
    "CHECK_NAME_CAPITAL_FLOOR",
    "CHECK_NAME_EDGE_EVIDENCE_AGE",
    "CHECK_NAME_THRESHOLD_UNMODIFIED",
    "CHECK_NAME_CAPITAL_UNCHANGED",
    "DEFAULT_CAPITAL_FLOOR_CENTS",
    "DEFAULT_MAX_TRIAL_DAYS",
    "DEFAULT_CAPITAL_UNCHANGED_TOLERANCE_CENTS",
    "check_capital_floor",
    "check_edge_evidence_age",
    "check_threshold_unmodified",
    "check_capital_unchanged",
    "sha256_of_file",
    "CapitalFloorChecker",
    "EdgeEvidenceAgeChecker",
    "ThresholdUnmodifiedChecker",
    "CapitalUnchangedChecker",
]
