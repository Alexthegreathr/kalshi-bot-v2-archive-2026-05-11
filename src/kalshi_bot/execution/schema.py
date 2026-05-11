"""SQL schema for the execution audit DB.

Seven tables, one writer (the executor). WAL mode for concurrent reads.

Lifecycle:
  - Demo runs use ``data/execution_demo.db``
  - Production runs use ``data/execution_prod.db``, fresh at production
    go-live (not migrated from demo)
  - ``deployment_state`` row is fresh at production go-live —
    ``deployment_starting_balance_cents`` and ``deployment_started_at_ms``
    captured at that moment, never overwritten without explicit operator
    action via ``scripts/reset_deployment.py`` (step 4)

Schema notes:
  - ``orders.client_order_id`` is UNIQUE: pre-persisted as the first
    write of the placement flow (per brief Q2). Once written, it is
    durably ours; if Kalshi never receives the request, the row stays
    in 'pending_lost' state on the next reconciliation pass.
  - ``orders.created_at_ms`` is the pre-persist timestamp;
    ``orders.placed_at_ms`` is when Kalshi acknowledged. Their delta
    measures round-trip time and pinpoints crash position if the bot
    died mid-placement.
  - ``fills.client_order_id`` joins fills back to intent-level identity
    even after Kalshi assigns its own ``order_id`` — useful for
    post-trial reconciliation and analysis.
  - ``halt_events`` is populated even when checks return OK, so an
    audit trail exists proving the checks ran on every tick.
  - ``deployment_state`` uses a fixed primary key of 1 to enforce
    singleton-row semantics at the schema layer.
"""

from __future__ import annotations

from typing import Final


SCHEMA: Final[str] = """
-- ----- intents: every TradeIntent the executor saw ---------------------
CREATE TABLE IF NOT EXISTS intents (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    tick_at_ms          INTEGER NOT NULL,
    ticker              TEXT NOT NULL,
    side                TEXT NOT NULL,        -- 'yes' | 'no'
    direction           TEXT NOT NULL,        -- 'buy' | 'sell'
    size_contracts      INTEGER NOT NULL,
    limit_price_cents   INTEGER NOT NULL,
    model_probability   REAL NOT NULL,
    reason              TEXT NOT NULL,
    status              TEXT NOT NULL,        -- 'accepted' | 'rejected_pre_placement'
    rejection_reason    TEXT                  -- NULL when accepted
);
CREATE INDEX IF NOT EXISTS idx_intents_tick_at_ms ON intents(tick_at_ms);

-- ----- orders: every place_order call ---------------------------------
CREATE TABLE IF NOT EXISTS orders (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    client_order_id     TEXT NOT NULL UNIQUE, -- pre-persisted UUID4
    intent_id           INTEGER,              -- FK to intents.id (nullable)
    created_at_ms       INTEGER NOT NULL,     -- pre-persist time
    placed_at_ms        INTEGER,              -- HTTP 2xx response time; NULL if never placed
    order_id            TEXT,                 -- Kalshi's ID; NULL until placed
    ticker              TEXT NOT NULL,
    side                TEXT NOT NULL,
    count               INTEGER NOT NULL,
    limit_price_cents   INTEGER NOT NULL,
    expiration_ts       INTEGER NOT NULL,     -- Unix seconds, see TECHDEBT 2026-05-01
    status              TEXT NOT NULL,        -- 'pending' | 'resting' | 'partially_filled' | 'executed' | 'canceled' | 'rejected' | 'pending_lost'
    rejection_reason    TEXT,                 -- NULL unless status='rejected' or 'pending_lost'
    request_body_json   TEXT NOT NULL,        -- verbatim body sent to Kalshi
    response_body_json  TEXT,                 -- verbatim body Kalshi returned (NULL on transport failure / pending)
    FOREIGN KEY(intent_id) REFERENCES intents(id)
);
CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);
CREATE INDEX IF NOT EXISTS idx_orders_order_id ON orders(order_id);
CREATE INDEX IF NOT EXISTS idx_orders_ticker_status ON orders(ticker, status);

-- ----- fills: every fill received via UserStreamCollector --------------
CREATE TABLE IF NOT EXISTS fills (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id            TEXT NOT NULL UNIQUE, -- Kalshi's fill UUID
    order_id            TEXT NOT NULL,        -- Kalshi's order ID
    client_order_id     TEXT,                 -- our pre-persisted UUID4 (joined from user_stream payload)
    ticker              TEXT NOT NULL,
    side                TEXT NOT NULL,
    action              TEXT NOT NULL,
    count               INTEGER NOT NULL,
    yes_price_cents     INTEGER,
    no_price_cents      INTEGER,
    is_taker            INTEGER NOT NULL,     -- bool 0/1
    fee_cost_cents      INTEGER NOT NULL,
    ts_ms               INTEGER NOT NULL,
    post_position       INTEGER,
    raw_payload_json    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fills_order_id ON fills(order_id);
CREATE INDEX IF NOT EXISTS idx_fills_client_order_id ON fills(client_order_id);
CREATE INDEX IF NOT EXISTS idx_fills_ts_ms ON fills(ts_ms);

-- ----- halt_events: every halt check evaluation ------------------------
-- Populated even when the check returns OK, to prove it ran.
CREATE TABLE IF NOT EXISTS halt_events (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms               INTEGER NOT NULL,
    check_name          TEXT NOT NULL,
    should_halt         INTEGER NOT NULL,     -- bool 0/1
    reason              TEXT                  -- NULL when should_halt=0
);
CREATE INDEX IF NOT EXISTS idx_halt_events_ts_ms ON halt_events(ts_ms);
CREATE INDEX IF NOT EXISTS idx_halt_events_check_name ON halt_events(check_name);

-- ----- deployment_state: singleton row ---------------------------------
-- backtest_config_sha256 and calibration_config_sha256 are captured at
-- first cold-start from the on-disk files referenced by the executor.
-- check_threshold_unmodified compares the live file hashes against
-- these locked values at every halt-check evaluation. Empty string
-- means the locked hashes were never populated (legacy rows or test
-- fixtures); the threshold check refuses to run in that case.
CREATE TABLE IF NOT EXISTS deployment_state (
    id                                INTEGER PRIMARY KEY CHECK (id = 1),
    deployment_started_at_ms          INTEGER NOT NULL,
    deployment_starting_balance_cents INTEGER NOT NULL,
    commitment_doc_sha256             TEXT NOT NULL,
    backtest_config_sha256            TEXT NOT NULL DEFAULT '',
    calibration_config_sha256         TEXT NOT NULL DEFAULT ''
);

-- ----- settlements: one row per Kalshi /portfolio/settlements record --
-- Idempotency key: composite (ticker, event_ticker, settled_at_ms).
-- Kalshi does not expose a unique settlement event ID — the composite
-- is the natural unique constraint. Watermark-based polling uses
-- settled_at_ms; the composite UNIQUE handles dedup so a future
-- accidental "WHERE settled_at_ms > watermark" optimisation cannot
-- silently skip backfilled records.
--
-- realized_pnl_cents is computed at INSERT time and stored for audit.
-- It is NEVER recomputed on read — that drift would make post-trial
-- forensics ambiguous about which formula produced which row.
CREATE TABLE IF NOT EXISTS settlements (
    id                          INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker                      TEXT NOT NULL,
    event_ticker                TEXT NOT NULL,
    market_result               TEXT NOT NULL,    -- yes | no | scalar | void
    settled_at_ms               INTEGER NOT NULL,
    yes_count                   INTEGER NOT NULL DEFAULT 0,
    no_count                    INTEGER NOT NULL DEFAULT 0,
    cost_basis_cents            INTEGER NOT NULL, -- yes_cost + no_cost from Kalshi (authoritative)
    revenue_cents               INTEGER NOT NULL,
    fee_cost_cents              INTEGER NOT NULL,
    realized_pnl_cents          INTEGER NOT NULL, -- computed once at insert, never recomputed
    raw_payload_json            TEXT NOT NULL,    -- verbatim Kalshi record for forensics
    detected_at_ms              INTEGER NOT NULL,
    UNIQUE(ticker, event_ticker, settled_at_ms)
);
CREATE INDEX IF NOT EXISTS idx_settlements_settled_at_ms
    ON settlements(settled_at_ms);
CREATE INDEX IF NOT EXISTS idx_settlements_ticker
    ON settlements(ticker);

-- ----- lifecycle: opaque control events + reconciliation snapshots -----
CREATE TABLE IF NOT EXISTS lifecycle (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms               INTEGER NOT NULL,
    kind                TEXT NOT NULL,        -- 'control' | 'reconciliation' | 'startup' | 'shutdown'
    payload_json        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_lifecycle_ts_ms ON lifecycle(ts_ms);
CREATE INDEX IF NOT EXISTS idx_lifecycle_kind ON lifecycle(kind);
"""


def execution_db_path(kalshi_env: str, *, data_dir: str = "data") -> str:
    """Return the canonical execution DB path for the given environment.

    Demo: ``data/execution_demo.db``
    Prod: ``data/execution_prod.db``

    The two databases are deliberately separated — production go-live
    starts fresh and never migrates demo state.
    """
    if kalshi_env not in {"demo", "prod"}:
        raise ValueError(
            f"kalshi_env must be 'demo' or 'prod', got {kalshi_env!r}"
        )
    return f"{data_dir}/execution_{kalshi_env}.db"
