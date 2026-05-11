"""Executor — orchestrates intent placement, halt checks, and audit logging.

============================================================================
SINGLE-WRITER INVARIANT — read this before adding any new write path.
============================================================================
The Executor is the sole writer to ``data/execution_<env>.db`` via
ExecutionStore. UserStreamCollector receives WebSocket events via
callbacks and forwards them THROUGH this executor — it does not open
its own DB connection. Other processes (status reports, preflight,
reconciliation scripts) MAY open read-only connections; they MUST NOT
open a writeable one.
============================================================================

Step 2 scope (this file):
  - HaltChecker Protocol + AlwaysOkHaltChecker stub
  - HaltCheckResult + ExecutorGateError + PositionMismatchError
  - Executor class:
      __init__:    instantiation gate (env, flag, token, creds)
      start():     unified startup reconciliation
      process_intents(intents): pre-persist + place + update
      callbacks:   on_fill / on_order_update / on_control wired to store
      shutdown():  graceful close

Step 3 will replace AlwaysOkHaltChecker with the four real checks
(capital_floor, edge_evidence_age, threshold_unmodified, capital_unchanged).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol, runtime_checkable

from kalshi_bot.client import KalshiAPIError, KalshiClient
from kalshi_bot.config import KalshiConfig
from kalshi_bot.execution.schema import execution_db_path
from kalshi_bot.execution.store import (
    ORDER_STATUS_PENDING_LOST,
    ORDER_STATUS_RESTING,
    DeploymentState,
    ExecutionStore,
    StoredOrder,
)
from kalshi_bot.models import Fill, Order, Position
from kalshi_bot.strategy import TradeIntent
from kalshi_bot.storage import now_ms


_LOG = logging.getLogger("kalshi_bot.execution.executor")


# ----- value types -----


@dataclass(frozen=True)
class HaltCheckResult:
    """One halt-check evaluation.

    ``should_halt=True`` means new order placement stops this tick.
    ``reason`` is operator-readable; required when ``should_halt=True``,
    optional when False.
    """

    check_name: str
    should_halt: bool
    reason: str | None

    def __post_init__(self) -> None:
        if self.should_halt and not self.reason:
            raise ValueError(
                f"HaltCheckResult(should_halt=True) requires a reason; "
                f"check_name={self.check_name!r}"
            )


@runtime_checkable
class HaltChecker(Protocol):
    """One halt criterion.

    Implementations are pure — no I/O, no side effects. Inputs travel
    through ``ctx`` so the executor controls all data fetching and
    timing. Step 3 builds the four real checks; step 2 ships only
    AlwaysOkHaltChecker.
    """

    def name(self) -> str: ...

    def evaluate(self, ctx: "HaltCheckContext") -> HaltCheckResult: ...


@dataclass(frozen=True)
class HaltCheckContext:
    """Context passed to every halt check evaluation.

    Step 3 fields per ``halt_checks`` adapter requirements:
      - ``cash_cents`` / ``positions_value_cents`` → CapitalFloorChecker
      - ``actual_balance_cents`` / ``sum_fees_paid_cents`` /
        ``sum_realized_pnl_cents`` → CapitalUnchangedChecker
      - ``deployment_state.backtest_config_sha256`` /
        ``calibration_config_sha256`` → ThresholdUnmodifiedChecker
        (compared against ``active_*`` re-hashed at evaluation)
      - ``now_ms`` / ``deployment_state.deployment_started_at_ms`` →
        EdgeEvidenceAgeChecker

    Adapters that find their required fields ``None`` fail closed
    (return should_halt=True with "ctx field missing"). Tests can
    instantiate with only the subset they need.
    """

    now_ms: int
    deployment_state: DeploymentState
    cash_cents: int | None = None
    positions_value_cents: int | None = None
    actual_balance_cents: int | None = None
    sum_realized_pnl_cents: int | None = None
    sum_fees_paid_cents: int | None = None


class AlwaysOkHaltChecker:
    """Step-2-only no-op stub.

    Returns ``should_halt=False`` for every evaluation. Per Q-S2-2 it
    must be instantiated EXPLICITLY — Executor refuses to construct
    without a halt-checker list, so there is no silent-fallback path.
    Step 3 replaces uses of this class with the four real checks.
    """

    _STUB_NAME: str = "always_ok_stub"

    def name(self) -> str:
        return self._STUB_NAME

    def evaluate(self, ctx: HaltCheckContext) -> HaltCheckResult:
        return HaltCheckResult(
            check_name=self._STUB_NAME,
            should_halt=False,
            reason=None,
        )


# ----- errors -----


class ExecutorGateError(RuntimeError):
    """Refusal to instantiate Executor — gate condition failed.

    Raised for: missing or invalid KALSHI_ENV, LIVE_TRADING_ALLOWED!=true,
    invalid/expired deployment token, credential-environment mismatch.

    The message names the specific failed gate so the operator can fix
    the .env or re-run preflight without guessing.
    """


class PositionMismatchError(RuntimeError):
    """Startup reconciliation found local DB and Kalshi disagree.

    Carries the full diff so the operator reading the message at 11pm
    under stress doesn't need to run additional scripts to understand
    the situation.

    Not a frozen dataclass: Python's exception machinery assigns
    ``__traceback__`` on exception propagation, which would conflict
    with frozen-ness. The instance fields are written once in
    ``__init__`` and treated as read-only by convention.
    """

    def __init__(
        self,
        *,
        local_positions: dict[str, int],
        kalshi_positions: dict[str, int],
        mismatched_tickers: tuple[str, ...],
    ) -> None:
        self.local_positions = dict(local_positions)
        self.kalshi_positions = dict(kalshi_positions)
        self.mismatched_tickers = tuple(mismatched_tickers)
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        return self.__str__()

    def __str__(self) -> str:
        local_lines = (
            ", ".join(
                f"{t}={n}" for t, n in sorted(self.local_positions.items())
            ) or "(none)"
        )
        kalshi_lines = (
            ", ".join(
                f"{t}={n}" for t, n in sorted(self.kalshi_positions.items())
            ) or "(none)"
        )
        diffs = []
        for t in self.mismatched_tickers:
            local = self.local_positions.get(t, 0)
            kalshi = self.kalshi_positions.get(t, 0)
            diffs.append(f"{t}: local={local}, kalshi={kalshi}")
        diff_block = "\n  ".join(diffs) if diffs else "(none)"
        return (
            "Position reconciliation failed.\n"
            f"  Local DB shows: {local_lines}\n"
            f"  Kalshi shows:   {kalshi_lines}\n"
            f"  Mismatches:\n  {diff_block}\n"
            "  Resolve via: scripts/reconcile_positions.py --interactive"
        )


# ----- deployment token -----


# Default token path (data/.deployment_token, mode 0600). The
# preflight script writes; the executor reads. A 5-minute TTL bounds
# the window between confirmation and run start.
DEFAULT_TOKEN_PATH = Path("data/.deployment_token")
DEFAULT_TOKEN_TTL_SECONDS = 5 * 60


@dataclass(frozen=True)
class DeploymentToken:
    """Parsed token contents."""

    uuid: str
    issued_at_s: int
    commitment_sha256: str


def load_deployment_token(path: Path) -> DeploymentToken:
    """Read and parse the deployment token written by preflight.

    Raises ExecutorGateError on any failure — missing file, malformed
    JSON, missing fields. The error message names the specific failure
    so the operator can re-run preflight.
    """
    if not path.is_file():
        raise ExecutorGateError(
            f"Deployment token not found at {path}. "
            "Run scripts/preflight_check.py first; the token is valid for "
            f"{DEFAULT_TOKEN_TTL_SECONDS // 60} minutes."
        )
    try:
        raw = path.read_text(encoding="utf-8").strip()
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise ExecutorGateError(
            f"Deployment token at {path} is unreadable or malformed: {exc}"
        ) from exc
    for key in ("uuid", "issued_at_s", "commitment_sha256"):
        if key not in data:
            raise ExecutorGateError(
                f"Deployment token at {path} is missing field {key!r}. "
                "Re-run scripts/preflight_check.py."
            )
    return DeploymentToken(
        uuid=str(data["uuid"]),
        issued_at_s=int(data["issued_at_s"]),
        commitment_sha256=str(data["commitment_sha256"]),
    )


def commitment_doc_sha256(commitment_path: Path) -> str:
    """SHA-256 hex digest of the deployment commitment file.

    Pinned across preflight and executor: the token only validates if
    the file the operator confirmed at preflight is byte-identical to
    the file present at executor startup.
    """
    if not commitment_path.is_file():
        raise ExecutorGateError(
            f"Deployment commitment file not found at {commitment_path}. "
            "Phase 5 requires DEPLOYMENT_COMMITMENT.md to be present."
        )
    return hashlib.sha256(commitment_path.read_bytes()).hexdigest()


def _hash_file(path: Path) -> str:
    """SHA-256 hex digest of any on-disk file. Used to lock the
    backtest and calibration config files at first cold-start so
    threshold-unmodified can verify them on every halt-check pass."""
    if not path.is_file():
        raise ExecutorGateError(
            f"Required config file not found at {path}. "
            "Phase 5 step 3 requires both backtest_config_path and "
            "calibration_config_path to point at existing files when set."
        )
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----- executor -----


class Executor:
    """Top-level orchestrator for live order placement.

    Construction is gated; see ``__init__``. After construction the
    executor is inert until ``start()`` runs the unified startup
    reconciliation. After ``start()`` returns successfully,
    ``process_intents()`` may be invoked per tick.

    The executor takes a list of intents per call (per Q-S2-1, pure
    consumer). The cadence loop is ``run_bot.py``'s responsibility
    in step 5.
    """

    def __init__(
        self,
        *,
        config: KalshiConfig,
        store: ExecutionStore,
        client: KalshiClient,
        halt_checkers: list[HaltChecker],
        commitment_doc_path: Path,
        backtest_config_path: Path | None = None,
        calibration_config_path: Path | None = None,
        token_path: Path = DEFAULT_TOKEN_PATH,
        token_ttl_seconds: int = DEFAULT_TOKEN_TTL_SECONDS,
        consume_token: bool = True,
        env_overrides: dict[str, str] | None = None,
    ) -> None:
        """Build and gate the executor.

        Refusal cases (each raises ExecutorGateError with a specific message):
          - KALSHI_ENV not in {demo, prod}
          - LIVE_TRADING_ALLOWED != "true"
          - config.env mismatches the env that produced the credentials
            (e.g. KALSHI_ENV=prod but config has demo base_url)
          - deployment token missing, expired, or commitment hash mismatch
          - halt_checkers list is empty
        """
        env_lookup = env_overrides if env_overrides is not None else os.environ

        kalshi_env = env_lookup.get("KALSHI_ENV", "").strip()
        if kalshi_env not in {"demo", "prod"}:
            raise ExecutorGateError(
                "KALSHI_ENV must be exactly 'demo' or 'prod'. "
                f"Got: {kalshi_env!r}. Refusing to instantiate executor."
            )
        live_flag = env_lookup.get("LIVE_TRADING_ALLOWED", "").strip().lower()
        if live_flag != "true":
            raise ExecutorGateError(
                "LIVE_TRADING_ALLOWED must be exactly 'true' to instantiate "
                f"executor. Got: {live_flag!r}. "
                "This guard exists so accidentally running run_bot.py without "
                "intent never sends orders to Kalshi."
            )

        # Credential-environment match: config.env ↔ KALSHI_ENV ↔ base_url.
        if config.env != kalshi_env:
            raise ExecutorGateError(
                f"Credential environment mismatch: KALSHI_ENV={kalshi_env!r} "
                f"but loaded KalshiConfig.env={config.env!r}. "
                "This means the executor would talk to the wrong Kalshi "
                "endpoint OR sign requests with the wrong key. "
                "Refusing to start. Reload config with the correct .env."
            )
        if not halt_checkers:
            raise ExecutorGateError(
                "halt_checkers list is empty. The executor refuses to run "
                "without explicit halt criteria — pass at least the step-2 "
                "AlwaysOkHaltChecker stub or the step-3 real checks."
            )

        # Deployment token gate.
        token = load_deployment_token(token_path)
        now_s = int(time.time())
        if now_s - token.issued_at_s > token_ttl_seconds:
            age_s = now_s - token.issued_at_s
            raise ExecutorGateError(
                f"Deployment token at {token_path} is expired "
                f"(age={age_s}s, ttl={token_ttl_seconds}s). "
                "Re-run scripts/preflight_check.py to issue a fresh token."
            )
        actual_hash = commitment_doc_sha256(commitment_doc_path)
        if token.commitment_sha256 != actual_hash:
            raise ExecutorGateError(
                "Deployment commitment file has changed since preflight "
                f"issued the token (token sha256={token.commitment_sha256[:12]}…, "
                f"file sha256={actual_hash[:12]}…). "
                "Re-run scripts/preflight_check.py to confirm the new content."
            )

        self._config = config
        self._store = store
        self._client = client
        self._halt_checkers = list(halt_checkers)
        self._commitment_doc_path = commitment_doc_path
        self._commitment_sha256 = actual_hash
        self._backtest_config_path = backtest_config_path
        self._calibration_config_path = calibration_config_path
        self._started: bool = False
        self._started_at_ms: int | None = None
        self._deployment_state: DeploymentState | None = None

        # Token consumption: in production, reading the token deletes it
        # so a single preflight authorises a single run. Tests pass
        # consume_token=False to avoid filesystem coupling.
        if consume_token:
            try:
                token_path.unlink()
            except OSError:
                _LOG.warning(
                    "executor: failed to delete consumed token at %s — "
                    "continuing, but the next run must re-issue a fresh token",
                    token_path,
                )

        self._store.record_lifecycle(
            kind="startup",
            payload={
                "kalshi_env": config.env,
                "token_uuid": token.uuid,
                "commitment_sha256": actual_hash,
                "halt_checker_names": [c.name() for c in self._halt_checkers],
            },
        )

    # ----- properties -----

    @property
    def deployment_state(self) -> DeploymentState | None:
        return self._deployment_state

    @property
    def started(self) -> bool:
        return self._started

    # ----- startup reconciliation -----

    def start(self) -> DeploymentState:
        """Unified startup reconciliation.

        Reconciles two things in one pass (per Q-S2-4):
          1. Position reconciliation — local DB orders-with-position
             vs. Kalshi GET /portfolio/positions
          2. Pending-order recovery — for every pre-persisted 'pending'
             row, query Kalshi for the client_order_id; either advance
             the row to its real status or mark it 'pending_lost'.

        The five reconciliation rows from the design table:
          - both empty                  → cold start, init deployment_state
          - local empty, Kalshi non-empty → halt loudly
          - local non-empty, Kalshi empty → halt loudly
          - exact match                 → resume
          - mismatch                    → PositionMismatchError

        Idempotent: calling on an already-started executor is a no-op.
        Calling on an existing deployment state row reads the existing
        row rather than creating a duplicate (per the cold-start asserts).
        """
        if self._started:
            assert self._deployment_state is not None
            return self._deployment_state

        # 0. Settlement detection — runs first so the local settlements
        #    table is current before pending-order reconciliation, position
        #    reconciliation, and (later) every halt-check evaluation. A
        #    failure here is non-fatal: we log a lifecycle row and proceed
        #    with whatever the local table currently holds. Subsequent
        #    ticks will retry; the watermark + composite-key idempotency
        #    handle catch-up cleanly.
        self._detect_and_record_settlements_safe()

        # 1. Pending-order recovery — runs first so reconciliation views
        #    the orders table after we have the right view of pending rows.
        self._reconcile_pending_orders()

        # 2. Position reconciliation.
        local_positions = self._compute_local_positions()
        kalshi_positions = self._fetch_kalshi_positions()

        local_keys = set(local_positions.keys())
        kalshi_keys = set(kalshi_positions.keys())
        all_keys = local_keys | kalshi_keys
        mismatched = tuple(sorted(
            t for t in all_keys
            if local_positions.get(t, 0) != kalshi_positions.get(t, 0)
        ))

        self._store.record_lifecycle(
            kind="reconciliation",
            payload={
                "local_positions": local_positions,
                "kalshi_positions": kalshi_positions,
                "mismatched_tickers": list(mismatched),
                "verdict": "match" if not mismatched else "mismatch",
            },
        )

        if mismatched:
            raise PositionMismatchError(
                local_positions=local_positions,
                kalshi_positions=kalshi_positions,
                mismatched_tickers=mismatched,
            )

        # 3. Initialise (or load) deployment_state.
        existing = self._store.get_deployment_state()
        if existing is None:
            balance = self._client.get_balance()
            backtest_sha = (
                _hash_file(self._backtest_config_path)
                if self._backtest_config_path is not None
                else ""
            )
            calibration_sha = (
                _hash_file(self._calibration_config_path)
                if self._calibration_config_path is not None
                else ""
            )
            self._deployment_state = self._store.init_deployment_state(
                starting_balance_cents=balance.balance_cents,
                commitment_doc_sha256=self._commitment_sha256,
                backtest_config_sha256=backtest_sha,
                calibration_config_sha256=calibration_sha,
            )
        else:
            if existing.commitment_doc_sha256 != self._commitment_sha256:
                raise ExecutorGateError(
                    "deployment_state row's commitment hash does not match "
                    "the current DEPLOYMENT_COMMITMENT.md content. "
                    f"DB hash={existing.commitment_doc_sha256[:12]}…, "
                    f"file hash={self._commitment_sha256[:12]}…. "
                    "Either revert the file to the version captured at "
                    "deployment go-live, or re-initialise via "
                    "scripts/reset_deployment.py."
                )
            self._deployment_state = existing

        self._started = True
        self._started_at_ms = now_ms()
        return self._deployment_state

    def _reconcile_pending_orders(self) -> None:
        """For every pre-persisted 'pending' row, ask Kalshi about it.

        Decision rule (per Q-S2-4):
          - Kalshi has order with our client_order_id → advance the row
            to Kalshi's current status.
          - Kalshi doesn't have it → mark 'pending_lost' with reason.
        """
        pending = self._store.list_pending_orders()
        if not pending:
            return

        kalshi_orders = self._fetch_all_kalshi_orders()
        by_client_id: dict[str, Any] = {
            o.client_order_id: o for o in kalshi_orders
            if o.client_order_id
        }

        for row in pending:
            match = by_client_id.get(row.client_order_id)
            if match is None:
                self._store.mark_order_pending_lost(
                    order_row_id=row.id,
                    reason="restart_reconciliation_no_kalshi_record",
                )
                _LOG.warning(
                    "executor: pending order %s has no Kalshi record; "
                    "marked pending_lost",
                    row.client_order_id,
                )
                continue
            # Kalshi has it. Promote our row.
            self._store.mark_order_placed(
                order_row_id=row.id,
                order_id=match.order_id,
                status=match.status,
                response_body_json=match.model_dump_json(),
            )

    def _compute_local_positions(self) -> dict[str, int]:
        """Aggregate fills minus settlements into a per-ticker held count.

        Replaces the step-5a orders-aggregate proxy. The proxy summed
        ``orders.count`` across non-terminal rows per ticker, which
        overstated the position for partial fills (an order placed
        for 5 contracts that filled only 3 still contributed 5) and
        understated it after settlements (terminal-status orders
        contributed 0 even when partial fills had occurred).

        The new computation:

            held(ticker) = Σ filled_count − Σ settled_count, across all sides

        delegates to ``compute_position_states`` (which raises
        ``PositionStateInvariantError`` on impossible states) and folds
        per-(ticker, side) results to the ``dict[str, int]`` the
        existing reconciliation comparison expects.
        """
        from kalshi_bot.execution.positions import (
            compute_position_states,
            fold_positions_to_ticker_counts,
        )
        states = compute_position_states(self._store)
        return fold_positions_to_ticker_counts(states)

    def _fetch_kalshi_positions(self) -> dict[str, int]:
        """Fetch and aggregate Kalshi-side positions per ticker.

        Returns ticker → net contract count. Empty dict if Kalshi has
        no positions.
        """
        positions: list[Position] = self._client.get_positions()
        out: dict[str, int] = {}
        for p in positions:
            if p.position == 0:
                continue
            out[p.ticker] = out.get(p.ticker, 0) + abs(p.position)
        return out

    def _fetch_all_kalshi_orders(self) -> list[Order]:
        """Page through GET /portfolio/orders across resting + terminal statuses.

        We query each of {resting, executed, canceled} so that a pending
        row whose Kalshi counterpart has already terminated can be
        promoted to its actual final state rather than mis-classified as
        ``pending_lost``. The audit-trail cost of querying three
        statuses is one extra round-trip per status per restart — small
        next to the precision benefit.
        """
        all_orders: list[Order] = []
        for status in ("resting", "executed", "canceled"):
            cursor: str | None = None
            while True:
                page, next_cursor = self._client.get_orders(
                    status=status, limit=100, cursor=cursor,
                )
                all_orders.extend(page)
                if not next_cursor:
                    break
                cursor = next_cursor
        return all_orders

    # ----- per-tick processing -----

    def process_intents(self, intents: Iterable[TradeIntent]) -> None:
        """Place each intent through the halt-checks and KalshiClient.

        Per Q-S2-1: pure consumer — caller (run_bot.py) decides cadence.
        Per Q-S2-3: every halt check evaluation lands a halt_events row,
        even when should_halt=False.
        Per Q-S2-4 / brief Q2: each accepted intent gets an orders row
        committed BEFORE the HTTP send, with a fresh client_order_id.
        Per brief Q3: KalshiAPIError logs as rejected, no retry.
        """
        if not self._started:
            raise RuntimeError(
                "Executor.start() must be called before process_intents()"
            )
        intents_list = list(intents)
        if not intents_list:
            # Still run halt checks for audit even on quiet ticks.
            self._evaluate_all_halt_checks()
            return

        halt_results = self._evaluate_all_halt_checks()
        if any(r.should_halt for r in halt_results):
            # Halt: record every intent as rejected_pre_placement and stop.
            for intent in intents_list:
                first_halt = next(r for r in halt_results if r.should_halt)
                self._store.record_intent(
                    tick_at_ms=now_ms(),
                    ticker=intent.ticker,
                    side=intent.side,
                    direction=intent.direction,
                    size_contracts=intent.size_contracts,
                    limit_price_cents=intent.limit_price_cents,
                    model_probability=intent.model_probability,
                    reason=intent.reason,
                    status="rejected_pre_placement",
                    rejection_reason=(
                        f"halt[{first_halt.check_name}]: {first_halt.reason}"
                    ),
                )
            return

        for intent in intents_list:
            self._place_one(intent)

    def _evaluate_all_halt_checks(self) -> list[HaltCheckResult]:
        """Run every checker. Audit-log every result. Return all results.

        Populates ``HaltCheckContext`` with the observable state needed
        by the four real halt checks:
          - ``cash_cents`` and ``actual_balance_cents``: same value for
            now (cash-only balance from Kalshi /portfolio/balance).
          - ``positions_value_cents``: sum of cost basis across open
            Kalshi positions.
          - ``sum_fees_paid_cents``: sum from local fills table.
          - ``sum_realized_pnl_cents``: sum from local settlements
            table after running ``detect_and_record_settlements`` as
            the FIRST step of this method (load-bearing ordering — see
            below).

        Settlement detection runs BEFORE reading
        ``sum_realized_pnl_cents`` so any settlements that landed at
        Kalshi between the previous tick and this one are reflected in
        THIS tick's halt-check ctx (not next tick's). On
        ``KalshiAPIError`` from settlement detection, we log a
        lifecycle row and continue with the last-successful local
        settlements view; the four halt checks all run regardless. See
        ``_detect_and_record_settlements_safe`` for the rationale.
        """
        if self._deployment_state is None:
            raise RuntimeError(
                "deployment_state is None inside _evaluate_all_halt_checks; "
                "this means start() did not complete and we shouldn't be here."
            )
        # Step 1: refresh the local settlements view from Kalshi. Must
        # run BEFORE sum_realized_pnl_cents() is read so a settlement
        # that arrived between ticks is reflected in this tick's ctx.
        self._detect_and_record_settlements_safe()

        cash_cents, positions_value_cents = self._snapshot_account_value()
        ctx = HaltCheckContext(
            now_ms=now_ms(),
            deployment_state=self._deployment_state,
            cash_cents=cash_cents,
            positions_value_cents=positions_value_cents,
            actual_balance_cents=cash_cents,
            sum_realized_pnl_cents=self._store.sum_realized_pnl_cents(),
            sum_fees_paid_cents=self._store.sum_fees_paid_cents(),
        )
        results: list[HaltCheckResult] = []
        for checker in self._halt_checkers:
            result = checker.evaluate(ctx)
            self._store.record_halt_event(
                check_name=result.check_name,
                should_halt=result.should_halt,
                reason=result.reason,
            )
            results.append(result)
        return results

    def _detect_and_record_settlements_safe(self) -> None:
        """Settlement-detection wrapper with cached-sum failure semantics.

        On success, calls ``detect_and_record_settlements`` which polls
        Kalshi's ``/portfolio/settlements`` endpoint, ingests new
        records into the local table, and logs cost-basis discrepancies
        to ``lifecycle`` for post-trial review.

        On ``KalshiAPIError`` (Kalshi's API is down, rate-limited, or
        returning malformed payloads), this method:

          1. Logs a ``lifecycle`` row of kind='control' with
             ``type='settlement_detection_failed'`` and the error class
             + message, so the operator can grep the audit trail later
             to identify flaky-API days.
          2. Returns silently — does NOT raise. The surrounding halt-
             check loop continues with the previous tick's local
             settlements view.

        Why option (b) — cached-sum continuation — over option (a) —
        skip-tick:

          - The four halt criteria are independent commitments. A
            failure to fetch settlements should NOT silence the
            other three checks (capital_floor, edge_evidence_age,
            threshold_unmodified). Skipping a tick would produce a
            gap in the halt_events audit trail with no clear cause
            — the lifecycle log is more direct.
          - capital_unchanged itself is the safety net for sustained
            polling failure. If detection fails for long enough that
            real settlements have piled up at Kalshi, the local
            ``sum_realized_pnl_cents`` becomes stale and the cash
            balance will appear higher than ``starting + cached_pnl
            - fees + tolerance`` — which fires capital_unchanged
            naturally. The bot halts BEFORE placing orders against
            a fundamentally stale view.
          - When the API recovers, the watermark + composite-key
            idempotency guarantees a clean catch-up: every missed
            settlement is ingested at the next successful poll.

        At startup, the same wrapper is called: a settlement-detection
        failure does not prevent the executor from starting. We start
        with whatever the local settlements table holds (possibly
        empty on cold start) and rely on subsequent ticks to catch up.
        """
        from kalshi_bot.client import KalshiAPIError
        from kalshi_bot.execution.settlements import (
            detect_and_record_settlements,
        )

        try:
            detect_and_record_settlements(
                client=self._client, store=self._store,
            )
        except KalshiAPIError as exc:
            self._store.record_lifecycle(
                kind="control",
                payload={
                    "type": "settlement_detection_failed",
                    "error_class": type(exc).__name__,
                    "status_code": getattr(exc, "status_code", None),
                    "message": str(exc),
                },
            )
            _LOG.warning(
                "executor: settlement detection failed (%s); halt checks "
                "will run with last-successful realized_pnl sum",
                exc,
            )

    def _snapshot_account_value(self) -> tuple[int, int]:
        """Return (cash_cents, positions_value_cents) at this moment.

        ``positions_value_cents`` is computed as the sum of
        ``Position.market_exposure`` across all currently-held Kalshi
        positions (cost basis, not mark-to-market). For the capital-floor
        check this is conservative: cost basis ≥ mark-to-market for
        positions trading below cost, so passing the floor at cost
        basis means we definitely pass at MTM.
        """
        balance = self._client.get_balance()
        positions = self._client.get_positions()
        positions_value = sum(
            (p.market_exposure or 0) for p in positions if p.position != 0
        )
        return balance.balance_cents, positions_value

    def _place_one(self, intent: TradeIntent) -> None:
        """Pre-persist + place + update flow for a single intent.

        Direction discipline: Phase 5 v1 EnsembleStrategy is buy-only.
        Sells reach the executor only as a future-strategy concern;
        right now we surface them as rejected_pre_placement rather than
        silently treating them as buys.
        """
        if intent.direction != "buy":
            self._store.record_intent(
                tick_at_ms=now_ms(),
                ticker=intent.ticker,
                side=intent.side,
                direction=intent.direction,
                size_contracts=intent.size_contracts,
                limit_price_cents=intent.limit_price_cents,
                model_probability=intent.model_probability,
                reason=intent.reason,
                status="rejected_pre_placement",
                rejection_reason="phase_5_v1_is_buy_only",
            )
            return

        intent_id = self._store.record_intent(
            tick_at_ms=now_ms(),
            ticker=intent.ticker,
            side=intent.side,
            direction=intent.direction,
            size_contracts=intent.size_contracts,
            limit_price_cents=intent.limit_price_cents,
            model_probability=intent.model_probability,
            reason=intent.reason,
            status="accepted",
        )

        client_order_id = str(uuid.uuid4())
        # Build the full request body explicitly so the orders row holds
        # the exact thing we'd send. The KalshiClient.place_order call
        # below is responsible for stamping ts/expiration_ts of its own.
        request_body = {
            "action": "buy",
            "side": intent.side,
            "ticker": intent.ticker,
            "count": intent.size_contracts,
            "client_order_id": client_order_id,
            ("yes_price" if intent.side == "yes" else "no_price"): intent.limit_price_cents,
        }
        # We don't know expiration_ts until KalshiClient computes it —
        # for the orders row we record an estimate (now+65s) so the
        # row has a non-NULL value matching the contract; the actual
        # value sent to Kalshi is in response_body_json.
        expected_expiry_ts = int(time.time()) + 65

        order_row_id = self._store.prepersist_order(
            client_order_id=client_order_id,
            intent_id=intent_id,
            ticker=intent.ticker,
            side=intent.side,
            count=intent.size_contracts,
            limit_price_cents=intent.limit_price_cents,
            expiration_ts=expected_expiry_ts,
            request_body_json=json.dumps(request_body, sort_keys=True),
        )

        try:
            placed = self._client.place_order(
                ticker=intent.ticker,
                side=intent.side,
                count=intent.size_contracts,
                limit_price_cents=intent.limit_price_cents,
                client_order_id=client_order_id,
            )
        except KalshiAPIError as exc:
            # No retries. Audit-log as rejected and move on.
            self._store.mark_order_rejected(
                order_row_id=order_row_id,
                rejection_reason=f"kalshi_api_error: {exc}",
                response_body_json=None,
            )
            _LOG.warning(
                "executor: place_order failed for %s (cli=%s): %s",
                intent.ticker, client_order_id, exc,
            )
            return

        self._store.mark_order_placed(
            order_row_id=order_row_id,
            order_id=placed.order_id,
            status=placed.status or ORDER_STATUS_RESTING,
            response_body_json=placed.model_dump_json(),
        )

    # ----- WS callback wiring -----

    def on_fill(self, fill: Fill) -> None:
        """UserStreamCollector callback — record a fill, update its order row."""
        self._store.record_fill(
            trade_id=fill.trade_id,
            order_id=fill.order_id,
            client_order_id=fill.client_order_id,
            ticker=fill.ticker,
            side=fill.side,
            action=fill.action,
            count=fill.count,
            yes_price_cents=fill.yes_price_cents,
            no_price_cents=fill.no_price_cents,
            is_taker=fill.is_taker,
            fee_cost_cents=fill.fee_cost_cents,
            ts_ms=fill.ts_ms,
            post_position=fill.post_position,
            raw_payload_json=fill.model_dump_json(),
        )

    def on_order_update(self, order: Order) -> None:
        """UserStreamCollector callback — apply a status change.

        If Kalshi sends an order update for an ``order_id`` we don't
        recognise (account-shared session, manual web-UI activity, or
        an order placed by another process under the same key), record
        it as an ``unknown_order_update`` lifecycle event with the full
        payload. Audit-critical: silently dropping these would mask
        unauthorised activity on the trading account.
        """
        if not self._store.has_order_with_id(order.order_id):
            self._store.record_lifecycle(
                kind="control",
                payload={
                    "type": "unknown_order_update",
                    "order_id": order.order_id,
                    "ticker": order.ticker,
                    "status": order.status,
                    "raw_order": json.loads(order.model_dump_json()),
                },
            )
            return
        self._store.apply_order_status_update(
            order_id=order.order_id,
            new_status=order.status,
        )

    def on_control(self, payload: dict[str, Any]) -> None:
        """UserStreamCollector callback — append the opaque control event."""
        self._store.record_lifecycle(kind="control", payload=payload)

    # ----- shutdown -----

    def shutdown(self, *, reason: str = "graceful") -> None:
        """Persist a shutdown marker. Caller closes the store and client."""
        self._store.record_lifecycle(
            kind="shutdown",
            payload={
                "reason": reason,
                "started_at_ms": self._started_at_ms,
                "stopped_at_ms": now_ms(),
            },
        )


# ----- helpers exposed for testing -----


def write_deployment_token(
    *,
    path: Path,
    commitment_path: Path,
) -> DeploymentToken:
    """Write a fresh deployment token. Used by preflight (step 6) and
    by tests that need a valid token to instantiate the executor.

    Mode 0600. The file's content is JSON; the lifetime is enforced by
    the executor based on ``issued_at_s``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    token = DeploymentToken(
        uuid=str(uuid.uuid4()),
        issued_at_s=int(time.time()),
        commitment_sha256=commitment_doc_sha256(commitment_path),
    )
    path.write_text(
        json.dumps(
            {
                "uuid": token.uuid,
                "issued_at_s": token.issued_at_s,
                "commitment_sha256": token.commitment_sha256,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    os.chmod(path, 0o600)
    return token
