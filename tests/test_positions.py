"""Pure-function tests for the fills-derived position computation.

The 13 pinned cases from the 5c proposal (1–11) plus the two additions
the operator locked in:
  - Test 16: fills with count=0 are handled (no divide-by-zero)
  - Test 17: settled > filled raises PositionStateInvariantError
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kalshi_bot.execution.positions import (
    PositionState,
    PositionStateInvariantError,
    compute_position_states,
    fold_positions_to_ticker_counts,
)
from kalshi_bot.execution.store import ExecutionStore


# ----- harness -----


def _make_store(tmp_path: Path) -> ExecutionStore:
    return ExecutionStore(tmp_path / "execution.db")


def _seed_fill(
    store: ExecutionStore,
    *,
    trade_id: str,
    ticker: str,
    side: str = "yes",
    count: int = 1,
    yes_price_cents: int | None = None,
    no_price_cents: int | None = None,
    action: str = "buy",
) -> None:
    store.record_fill(
        trade_id=trade_id,
        order_id=f"ord-{trade_id}",
        client_order_id=f"cli-{trade_id}",
        ticker=ticker,
        side=side,
        action=action,
        count=count,
        yes_price_cents=yes_price_cents,
        no_price_cents=no_price_cents,
        is_taker=False,
        fee_cost_cents=0,
        ts_ms=1700000000000,
        post_position=count,
        raw_payload_json="{}",
    )


def _seed_settlement(
    store: ExecutionStore,
    *,
    ticker: str,
    yes_count: int = 0,
    no_count: int = 0,
    settled_at_ms: int = 1777665600000,
    market_result: str = "yes",
    cost_basis_cents: int = 0,
    revenue_cents: int = 0,
    fee_cost_cents: int = 0,
    realized_pnl_cents: int = 0,
) -> None:
    store.record_settlement(
        ticker=ticker,
        event_ticker=ticker.rsplit("-", 1)[0],
        market_result=market_result,
        settled_at_ms=settled_at_ms,
        yes_count=yes_count,
        no_count=no_count,
        cost_basis_cents=cost_basis_cents,
        revenue_cents=revenue_cents,
        fee_cost_cents=fee_cost_cents,
        realized_pnl_cents=realized_pnl_cents,
        raw_payload_json="{}",
    )


# ----- Test 1: empty store → empty list -----


def test_empty_store_returns_empty_list(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    try:
        assert compute_position_states(store) == []
    finally:
        store.close()


# ----- Test 2: one fill, no settlement → held=count, cost matches -----


def test_one_fill_no_settlement_basic_case(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    try:
        _seed_fill(
            store, trade_id="t1", ticker="T-A",
            count=5, yes_price_cents=30,
        )
        states = compute_position_states(store)
        assert len(states) == 1
        s = states[0]
        assert s.ticker == "T-A"
        assert s.side == "yes"
        assert s.held_count == 5
        assert s.filled_count_total == 5
        assert s.settled_count_total == 0
        assert s.fill_total_cost_cents == 150  # 5 × 30
        assert s.weighted_cost_basis_cents == 150
    finally:
        store.close()


# ----- Test 3: two fills different prices → weighted-avg cost basis -----


def test_two_fills_different_prices_weighted_average(tmp_path: Path) -> None:
    """Intent A: 3 at 30¢ = 90¢. Intent B: 2 at 32¢ = 64¢.
    Total: 5 contracts, cost 154¢, weighted-avg 30.8¢/contract.
    Held=5 → cost = 154 (5 × 30.8 with banker's rounding round-half-even
    on the ×5 multiplied numerator)."""
    store = _make_store(tmp_path)
    try:
        _seed_fill(
            store, trade_id="t1", ticker="T-A",
            count=3, yes_price_cents=30,
        )
        _seed_fill(
            store, trade_id="t2", ticker="T-A",
            count=2, yes_price_cents=32,
        )
        states = compute_position_states(store)
        assert len(states) == 1
        s = states[0]
        assert s.held_count == 5
        assert s.filled_count_total == 5
        assert s.fill_total_cost_cents == 154
        # held=5, cost = 5 × (154/5) = 154 exactly
        assert s.weighted_cost_basis_cents == 154
    finally:
        store.close()


# ----- Test 4: partial settlement (3 of 5) → held=2, cost = avg × 2 -----


def test_partial_settlement_held_and_cost(tmp_path: Path) -> None:
    """Same fills as Test 3 (5 total at weighted-avg 30.8¢). Settle 3.
    held=2, weighted_cost = round(154 × 2 / 5) = round(61.6) = 62."""
    store = _make_store(tmp_path)
    try:
        _seed_fill(
            store, trade_id="t1", ticker="T-A",
            count=3, yes_price_cents=30,
        )
        _seed_fill(
            store, trade_id="t2", ticker="T-A",
            count=2, yes_price_cents=32,
        )
        _seed_settlement(store, ticker="T-A", yes_count=3)
        states = compute_position_states(store)
        assert len(states) == 1
        s = states[0]
        assert s.held_count == 2
        assert s.filled_count_total == 5
        assert s.settled_count_total == 3
        assert s.fill_total_cost_cents == 154
        # 154 * 2 = 308, 308 // 5 = 61, remainder 3 (>2.5 = half), round up → 62
        assert s.weighted_cost_basis_cents == 62
    finally:
        store.close()


# ----- Test 5: full settlement → held=0, cost=0, diagnostics intact -----


def test_full_settlement_held_zero_diagnostics_show_originals(
    tmp_path: Path,
) -> None:
    store = _make_store(tmp_path)
    try:
        _seed_fill(
            store, trade_id="t1", ticker="T-A",
            count=5, yes_price_cents=60,
        )
        _seed_settlement(store, ticker="T-A", yes_count=5)
        states = compute_position_states(store)
        assert len(states) == 1
        s = states[0]
        assert s.held_count == 0
        assert s.filled_count_total == 5  # diagnostics retain original
        assert s.settled_count_total == 5
        assert s.fill_total_cost_cents == 300
        assert s.weighted_cost_basis_cents == 0  # held=0 → cost=0
    finally:
        store.close()


# ----- Test 6: void settlement → identical to yes/no for held -----


def test_void_settlement_closes_local_position(tmp_path: Path) -> None:
    """Void counts identically to yes/no in the SQL aggregation —
    ``yes_count`` is populated regardless of ``market_result``."""
    store = _make_store(tmp_path)
    try:
        _seed_fill(
            store, trade_id="t1", ticker="T-VOID",
            count=4, yes_price_cents=40,
        )
        _seed_settlement(
            store, ticker="T-VOID", yes_count=4, market_result="void",
        )
        states = compute_position_states(store)
        assert len(states) == 1
        s = states[0]
        assert s.held_count == 0
        assert s.settled_count_total == 4
        # Fills row is unchanged — diagnostics show what was bought
        assert s.filled_count_total == 4
        assert s.fill_total_cost_cents == 160
    finally:
        store.close()


# ----- Test 7 + 8: settlement-detection lag window -----


def test_position_held_pre_ingest_then_zero_post_ingest(
    tmp_path: Path,
) -> None:
    """Pre-ingest: position reads as held (Kalshi may have settled,
    but local view shows it as still held). Post-ingest: held=0."""
    store = _make_store(tmp_path)
    try:
        _seed_fill(
            store, trade_id="t1", ticker="T-LAG",
            count=3, yes_price_cents=50,
        )

        # Pre-ingest: only the fill exists locally.
        states_pre = compute_position_states(store)
        assert len(states_pre) == 1
        assert states_pre[0].held_count == 3

        # Settlement is ingested (simulating
        # detect_and_record_settlements running at the next tick).
        _seed_settlement(store, ticker="T-LAG", yes_count=3)

        # Post-ingest: held drops to zero.
        states_post = compute_position_states(store)
        assert states_post[0].held_count == 0
    finally:
        store.close()


# ----- Test 9: both yes and no fills on same ticker → two PositionStates -----


def test_yes_and_no_fills_same_ticker_produces_two_position_states(
    tmp_path: Path,
) -> None:
    """A future strategy that buys both sides should produce one
    PositionState per side. The data model handles this even though
    EnsembleStrategy v1 is buy-only-yes."""
    store = _make_store(tmp_path)
    try:
        _seed_fill(
            store, trade_id="ty", ticker="T-AB", side="yes",
            count=3, yes_price_cents=40,
        )
        _seed_fill(
            store, trade_id="tn", ticker="T-AB", side="no",
            count=2, no_price_cents=60,
        )
        states = compute_position_states(store)
        assert len(states) == 2
        by_side = {s.side: s for s in states}
        assert by_side["yes"].held_count == 3
        assert by_side["yes"].fill_total_cost_cents == 120
        assert by_side["no"].held_count == 2
        assert by_side["no"].fill_total_cost_cents == 120
    finally:
        store.close()


# ----- Test 10: fold sums across sides -----


def test_fold_positions_to_ticker_counts_sums_across_sides() -> None:
    states = [
        PositionState(
            ticker="T-AB", side="yes", held_count=3,
            filled_count_total=3, settled_count_total=0,
            weighted_cost_basis_cents=120, fill_total_cost_cents=120,
        ),
        PositionState(
            ticker="T-AB", side="no", held_count=2,
            filled_count_total=2, settled_count_total=0,
            weighted_cost_basis_cents=120, fill_total_cost_cents=120,
        ),
        PositionState(
            ticker="T-OTHER", side="yes", held_count=1,
            filled_count_total=1, settled_count_total=0,
            weighted_cost_basis_cents=50, fill_total_cost_cents=50,
        ),
    ]
    result = fold_positions_to_ticker_counts(states)
    assert result == {"T-AB": 5, "T-OTHER": 1}


# ----- Test 11: fold drops zero counts -----


def test_fold_drops_zero_counts() -> None:
    """Fully-settled positions appear in PositionState list with
    held_count=0 (forensic record), but the fold drops them so the
    reconciliation comparison doesn't see ``ticker: 0`` noise."""
    states = [
        PositionState(
            ticker="T-CLOSED", side="yes", held_count=0,
            filled_count_total=5, settled_count_total=5,
            weighted_cost_basis_cents=0, fill_total_cost_cents=300,
        ),
        PositionState(
            ticker="T-OPEN", side="yes", held_count=2,
            filled_count_total=2, settled_count_total=0,
            weighted_cost_basis_cents=80, fill_total_cost_cents=80,
        ),
    ]
    result = fold_positions_to_ticker_counts(states)
    assert result == {"T-OPEN": 2}


# ----- Test 16: count=0 fill rows handled, no divide-by-zero -----


def test_count_zero_fills_handled_no_divide_by_zero(tmp_path: Path) -> None:
    """Defensive: a fill row with count=0 contributes 0 to numerator
    and denominator. If ALL fills have count=0 (degenerate edge case
    from a Kalshi correction or WebSocket replay), the weighted-avg
    must not crash; the resulting PositionState shows held=0 with
    zero cost basis."""
    store = _make_store(tmp_path)
    try:
        _seed_fill(
            store, trade_id="t1", ticker="T-ZERO",
            count=0, yes_price_cents=50,
        )
        _seed_fill(
            store, trade_id="t2", ticker="T-ZERO",
            count=0, yes_price_cents=60,
        )
        # Should not raise.
        states = compute_position_states(store)
        # filled_count=0 + settled_count=0 — entry skipped per the
        # "no activity" guard in compute_position_states.
        assert states == []

        # Now mix: one zero-count fill and one real fill.
        _seed_fill(
            store, trade_id="t3", ticker="T-ZERO",
            count=4, yes_price_cents=55,
        )
        states = compute_position_states(store)
        assert len(states) == 1
        s = states[0]
        # Only the count=4 fill contributes meaningfully.
        assert s.filled_count_total == 4
        assert s.fill_total_cost_cents == 220
        assert s.weighted_cost_basis_cents == 220
    finally:
        store.close()


# ----- Test 17: settled > filled raises PositionStateInvariantError -----


def test_settled_exceeds_filled_raises_invariant_error(
    tmp_path: Path,
) -> None:
    """Sanity check: if Σ settled_count > Σ filled_count for any
    (ticker, side), this is data corruption or a code bug. Loud
    failure, never silent compensation. The error message must
    include the diagnostic detail the operator needs."""
    store = _make_store(tmp_path)
    try:
        _seed_fill(
            store, trade_id="t1", ticker="T-BAD",
            count=3, yes_price_cents=50,
        )
        _seed_settlement(
            store, ticker="T-BAD", yes_count=5,  # settled 5 but only filled 3
        )
        with pytest.raises(PositionStateInvariantError) as exc_info:
            compute_position_states(store)
        msg = str(exc_info.value)
        assert "T-BAD" in msg
        assert "side=yes" in msg
        assert "filled_count_total=3" in msg
        assert "settled_count_total=5" in msg
        assert "delta=-2" in msg
        assert "scripts/reconcile_positions.py" in msg

        # The exception's structured violations field is also accessible.
        assert exc_info.value.violations == [("T-BAD", "yes", 3, 5)]
    finally:
        store.close()


# ----- Bonus: invariant error reports multiple violations -----


def test_invariant_error_reports_all_violations(tmp_path: Path) -> None:
    """When multiple (ticker, side) pairs are bad, every one shows up
    in the error's violations list — operator sees the full diff."""
    store = _make_store(tmp_path)
    try:
        # T-BAD-1: settled > filled on yes side
        _seed_fill(store, trade_id="t1", ticker="T-BAD-1",
                   count=2, yes_price_cents=50)
        _seed_settlement(store, ticker="T-BAD-1", yes_count=3)
        # T-BAD-2: settled > filled on no side
        _seed_fill(store, trade_id="t2", ticker="T-BAD-2", side="no",
                   count=1, no_price_cents=40)
        _seed_settlement(store, ticker="T-BAD-2", no_count=2)

        with pytest.raises(PositionStateInvariantError) as exc_info:
            compute_position_states(store)
        violations = exc_info.value.violations
        assert {(v[0], v[1]) for v in violations} == {
            ("T-BAD-1", "yes"), ("T-BAD-2", "no"),
        }
    finally:
        store.close()
