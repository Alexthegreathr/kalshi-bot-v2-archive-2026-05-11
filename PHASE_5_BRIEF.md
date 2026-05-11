# Phase 5 — Live execution, deploy to Kalshi production

Read this whole brief before writing code. Ask clarifying questions before scaffolding. Stop after the implementation outline phase for review before writing production code. Do NOT make any HTTP calls to Kalshi production at any point during build — this brief specifies the executor that will eventually do so, but the executor must not actually run against production until I explicitly authorize the first live run.

## Context

Phase 3a–3d completed an offline backtest harness, an ensemble probability strategy with locked parameters (base_sigma_f=1.8242, k=0.0), and validation analyses. The pre-deployment market-baseline analysis at N=3 was inconclusive and weakly negative. We are deploying anyway with a $150 first tranche under explicit halt criteria documented in DEPLOYMENT_COMMITMENT.md.

This deployment is operational validation, not a confidence statement. The bot exists to validate fills, fees, slippage, and execution mechanics agaial Kalshi infrastructure, while live data accumulates for a 30-day edge-evidence review.

The four halt criteria are encoded as hard checks in the executor. Violations halt new order placement immediately. They are not configurable at runtime — changing them requires a code change, a code review, and a deliberate intent to modify the binding commitment.

## Build order

Same checkpoint discipline as previous phases. Stop at each numbered checkpoint for review.

1. DEPLOYMENT_COMMITMENT.md — already saved at /root/kalshi-bot-v2/DEPLOYMENT_COMMITMENT.md (commit 6043d66). This is the canonical record.

1.5. Extend KalshiClient with order placement and user fills:
   - place_order(ticker, side, size, limit_price_cents): POST /portfolio/orders, returns order_id and initial status
   - cancel_order(order_id): DELETE /portfolio/orders/{id}
   - get_orders(status_filter, limit): GET /portfolio/orders, for reconciliation
   - WebSocket subscription to user_orders and user_fills channels (template from Phase 2's et data collector)
   - Tests against mocked HTTP responses, including: order placement returning unexpected error code logs as rejected intent, not silently retried.

2. Build the executor module: src/kalshi_bot/execution/executor.py
   - Takes a stream of TradeIntent objects from EnsembleStrategy
   - Validates each against the four halt criteria before placement
   - For valid intents: places real Kalshi orders via the extended KalshiClient
   - Logs every order, fill, rejection, and halt event to data/execution_<env>.db (filename derived from KALSHI_ENV)
   - Refuses to instantiate unless KALSHI_ENV=prod AND LIVE_TRADING_ALLOWED=true AND a separate deployment token is valid (see preflight)

3. Build the four halt criteria as explicit checks: src/kalshi_bot/execution/halt_checks.py
   Each check is a pure function returning HaltCheckResult(should_halt: bool, reason: str | None).
   - check_capital_floor(cash_cents, positions_value_cents, floor_cents=8000): halts if total account value < floor
   - check_edge_evidence_age(deployment_started_at_ms, now_ms, max_days=30): halts after 30 calendar days
   - check_threshold_unmodified(active_threshold_config, locked_threshold_config): hashes both config/backtest.yaml AND the calibration_config.yaml referenced by EnsembleStrategy at deployment start; verifies hash match at every halt check
   - check_capital_unchanged: accounting-based, expected_balance = deployment_starting_balance + sum(realized_pnl) - sum(fees_paid); halts if actual_balance > expected + 10 cents tolerance

   The executor runs all four before EVERY new order placement. Any halt result stops new orders. Existing positions remain open and settle naturally.

4. Build deployment state tracking: src/kalshi_bot/execution/deployment_state.py
   - On first run, reads current Kalshi balance, records as deployment_starting_balance_cents
   - Records deployment_started_at_ms
   - Stores in data/execution_<env>.db's deployment_state table (singleton row)
   - Subsequent starts read this table; refuse to overwrite without explicit operator action via scripts/reset_deployment.py

5. Build the executor's main loop: scripts/run_bot.py
   - Connects to live Kalshi WebSocket (proven in Phase 2)
   - On each cadence tick (60s default per backtest config):
     a. Run all four halt checks
     b. If any halt: log halt event, do not generate intents this tick, continue running so existing positions are tracked
     c. If no halt: invoke EnsembleStrategy.on_tick to generate intents
     d. For each intent: place via KalshiClient, log placement, log fills via user_fills WebSocket subscription
   - Position reconciliation at startup: query GET /portfolio/positions, compare against execution DB, halt loudly on any mismatch (count, ticker membership, or size). Don't auto-resolve. Mismatches require manual resolution via scripts/reconcile_positions.py.
   - Graceful SIGTERM: cancel pending orders that haven't filled, do not place new ones, exit
   - Persists state continuously so a restart resumes correctly
   - --max-runtime-hours flag for time-bounded runs (used in step 9 demo)

6. Build pre-flight checks: scripts/preflight_check.py
   - Verify KALSHI_ENV is set (demo or prod)
   - Verify LIVE_TRADING_ALLOWED=true
   - Verify production credentials load and authenticate against Kalshi (or demo credentials if env=demo)
   - Verify deployment commitment file exists at expected path
   - Verify the locked calibration_config.yaml exists and matches expected base_sigma_f and k values
   - Verify the four halt criteria modules import cleanly
   - Print a banner showing the deployment commitment summary
   - Operator must respond to a confirmation prompt with the exact string "I HAVE READ THE COMMITMENT" (case-sensitive)
   - Writes a short-lived signed token to data/.deployment_token (UUID + timestamp + SHA256 of DEPLOYMENT_COMMITMENT.md content), mode 0600, 5-minute TTL
   - run_bot.py reads, validates timestamp <5min old AND commitment hash matches current file, deletes on consumption
   - Any validation failure means run_bot.py refuses to start

7. Build observation: scripts/check_status.py and scripts/reconcile_positions.py
   - check_status.py: read-only status report. Shows current account balance vs floor, days elapsed of 30-day countdown, open positions, fills today, intents generated today, intents rejected today (and why), active halt status for each criterion. Read-only API calls only, safe to run anytime.
   - reconcile_positions.py: invoked when run_bot.py detects a position mismatch. Surfaces the discrepancy clearly, lets operator decide whether to update local DB to match Kalshi or pause trial. Does not auto-resolve.

8. Tests:
   - Each halt check tested in isolation against synthetic state
   - Integration test: synthetic 5-tick session where halt criterion fires mid-session and order placement stops
   - Integration test: deployment state persistence across restarts
   - Refuse-to-run tests: missing env flags, mismatched calibration config, missing commitment doc, expired token — all produce clear errors

9. 24our shadow run of the live execution layer in DEMO mode FIRST, before any production deployment:
   - All same code paths, but pointed at Kalshi demo (KALSHI_ENV=demo)
   - Logs to data/execution_demo.db
   - Strategy generates intents, executor places real demo orders, demo fills come back via user_fills WebSocket
   - Pass --max-runtime-hours 24 for self-termination
   - Validates: WebSocket fill subscription works, order placement RTT is reasonable, fills match intents, fee charges match predictions, position tracking stays consistent with Kalshi-side state
   - Stop after 24 hours. Present the demo run report for review BEFORE any production deployment. Production cutover is a separate explicit authorization, not a continuation.

## Database lifecycle

- Demo runs use data/execution_demo.db, never production data
- Production runs use data/execution_prod.db, fresh at production go-live (not migrated from demo)
- deployment_state row is fresh at production go-live — deployment_starting_balance and deplment_started_at recorded at that moment

## What I do NOT want in Phase 5

- Any new strategy logic. EnsembleStrategy with locked calibration_config.yaml is the only strategy that runs.
- Any modification to halt criteria thresholds without explicit code change and review.
- Any "smart" recovery logic that auto-restarts after a halt.
- Any abstraction layers preparing for "future strategies" or "multi-strategy execution."
- Any ML, agent, or LLM integration in the live path. Hot path is deterministic, auditable code only.
- Any actual production HTTP calls during build. Demo only until I explicitly authorize the production cutover.

## Your first action

Do not start coding. Read the brief. Then:
1. Ask clarifying questions about scope, edge cases, or design decisions
2. Propose the directory layout and confirm the build order
3. Wait for go-ahead before writing implementation code

Same discipline as Phase 3a and 3d. Stop after step 9 (24-hour demo run report) for the consequential review. Do NOT proceed to production deployment after the demo run completes — production deployment is a separate explicit authorization, not a continuation.
