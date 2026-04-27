"""Tests for kalshi_bot.backtest.settlements.

Coverage:
  - Settlement dataclass invariants
  - settlements_db_path env-suffixed naming
  - SettlementsStore upsert/get/get_all
  - assert_all_settled raises on missing tickers, returns dict on success
  - settled_at_from_market parses close_time + settlement_timer_seconds
  - result_from_market handles 'finalized' status + valid results

Live REST fetcher (scripts/fetch_settlements.py) is exercised manually
during operator pre-flight; it's a thin wrapper around the API and is
deferred until we have a settled-trade integration test in step 13.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kalshi_bot.backtest.settlements import (
    Settlement,
    SettlementMissingError,
    SettlementsStore,
    assert_all_settled,
    result_from_market,
    settled_at_from_market,
    settlements_db_path,
)


# ===== Settlement dataclass =====


def _ok_settlement(**overrides: object) -> Settlement:
    base: dict[str, object] = {
        "ticker": "KXHIGHNY-26APR26-B57.5",
        "series": "KXHIGHNY",
        "settled_at_ms": 1_777_269_540_000,
        "result": "yes",
        "fetched_at_ms": 1_777_270_000_000,
        "source": "kalshi_rest_v2_close+timer",
    }
    base.update(overrides)
    return Settlement(**base)  # type: ignore[arg-type]


def test_settlement_constructs_with_valid_inputs() -> None:
    s = _ok_settlement()
    assert s.result == "yes"
    assert s.settlement_value_cents == 100


def test_settlement_no_pays_zero_cents() -> None:
    s = _ok_settlement(result="no")
    assert s.settlement_value_cents == 0


def test_settlement_void_pays_zero_cents() -> None:
    """VOID surfaces 0 — caller must check .result == 'void' before
    trusting the value."""
    s = _ok_settlement(result="void")
    assert s.settlement_value_cents == 0


def test_settlement_rejects_invalid_result() -> None:
    with pytest.raises(ValueError, match="result"):
        _ok_settlement(result="maybe")


def test_settlement_rejects_empty_ticker() -> None:
    with pytest.raises(ValueError, match="ticker"):
        _ok_settlement(ticker="")


def test_settlement_rejects_empty_series() -> None:
    with pytest.raises(ValueError, match="series"):
        _ok_settlement(series="")


def test_settlement_rejects_negative_settled_at_ms() -> None:
    with pytest.raises(ValueError, match="settled_at_ms"):
        _ok_settlement(settled_at_ms=-1)


# ===== settlements_db_path =====


def test_settlements_db_path_env_separation(tmp_path: Path) -> None:
    p_prod = settlements_db_path(data_dir=tmp_path, env="prod")
    p_demo = settlements_db_path(data_dir=tmp_path, env="demo")
    assert p_prod != p_demo
    assert p_prod.name == "settlements_prod.db"
    assert p_demo.name == "settlements_demo.db"


def test_settlements_db_path_rejects_invalid_env(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="env"):
        settlements_db_path(data_dir=tmp_path, env="staging")


# ===== SettlementsStore =====


def test_store_upsert_and_get_roundtrip(tmp_path: Path) -> None:
    db = tmp_path / "settlements.db"
    with SettlementsStore(db) as store:
        store.upsert(_ok_settlement())
        retrieved = store.get("KXHIGHNY-26APR26-B57.5")
    assert retrieved is not None
    assert retrieved.result == "yes"
    assert retrieved.settled_at_ms == 1_777_269_540_000


def test_store_get_missing_returns_none(tmp_path: Path) -> None:
    db = tmp_path / "settlements.db"
    with SettlementsStore(db) as store:
        assert store.get("NONEXISTENT") is None


def test_store_upsert_overwrites_existing_record(tmp_path: Path) -> None:
    db = tmp_path / "settlements.db"
    with SettlementsStore(db) as store:
        store.upsert(_ok_settlement(result="yes"))
        # E.g., correction after a settlement revision.
        store.upsert(_ok_settlement(result="no"))
        retrieved = store.get("KXHIGHNY-26APR26-B57.5")
    assert retrieved is not None
    assert retrieved.result == "no"


def test_store_get_all(tmp_path: Path) -> None:
    db = tmp_path / "settlements.db"
    with SettlementsStore(db) as store:
        store.upsert(_ok_settlement(ticker="A", result="yes"))
        store.upsert(_ok_settlement(ticker="B", result="no"))
        store.upsert(_ok_settlement(ticker="C", result="void"))
        result = store.get_all(["A", "B", "C", "MISSING"])
    assert set(result.keys()) == {"A", "B", "C"}
    assert result["A"].result == "yes"
    assert result["B"].result == "no"


def test_store_get_all_empty_input(tmp_path: Path) -> None:
    db = tmp_path / "settlements.db"
    with SettlementsStore(db) as store:
        store.upsert(_ok_settlement())
        assert store.get_all([]) == {}


def test_store_creates_table_idempotently(tmp_path: Path) -> None:
    """Re-opening an existing DB must not raise — we always
    CREATE TABLE IF NOT EXISTS."""
    db = tmp_path / "settlements.db"
    SettlementsStore(db).close()
    with SettlementsStore(db) as store:
        store.upsert(_ok_settlement())
        assert store.get("KXHIGHNY-26APR26-B57.5") is not None


# ===== assert_all_settled =====


def test_assert_all_settled_returns_dict_when_complete(tmp_path: Path) -> None:
    db = tmp_path / "settlements.db"
    with SettlementsStore(db) as store:
        store.upsert(_ok_settlement(ticker="A"))
        store.upsert(_ok_settlement(ticker="B"))
        result = assert_all_settled(store, ["A", "B"])
    assert set(result.keys()) == {"A", "B"}


def test_assert_all_settled_raises_with_missing_tickers(
    tmp_path: Path,
) -> None:
    db = tmp_path / "settlements.db"
    with SettlementsStore(db) as store:
        store.upsert(_ok_settlement(ticker="A"))
        with pytest.raises(SettlementMissingError) as exc_info:
            assert_all_settled(store, ["A", "B", "C"])
    msg = str(exc_info.value)
    assert "B" in msg
    assert "C" in msg
    assert "A" not in msg.split("missing", 1)[1]  # A is not in the missing list


# ===== settled_at_from_market =====


def test_settled_at_uses_close_time_plus_timer() -> None:
    market = {
        "close_time": "2026-04-27T04:59:00Z",
        "settlement_timer_seconds": 3600,
    }
    settled = settled_at_from_market(market)
    assert settled is not None
    # 2026-04-27 04:59:00 UTC + 3600s = 2026-04-27 05:59:00 UTC
    # epoch ms = 1777269540000
    assert settled == 1777269540000


def test_settled_at_handles_zero_timer() -> None:
    market = {
        "close_time": "2026-04-27T04:59:00Z",
        "settlement_timer_seconds": 0,
    }
    settled = settled_at_from_market(market)
    assert settled == 1777265940000  # = close_time epoch ms


def test_settled_at_returns_none_on_missing_close_time() -> None:
    assert settled_at_from_market({}) is None
    assert settled_at_from_market({"settlement_timer_seconds": 3600}) is None


def test_settled_at_returns_none_on_unparseable_close_time() -> None:
    assert settled_at_from_market({"close_time": "not-a-date"}) is None


# ===== result_from_market =====


def test_result_from_market_finalized_yes() -> None:
    market = {"status": "finalized", "result": "yes"}
    assert result_from_market(market) == "yes"


def test_result_from_market_finalized_no() -> None:
    market = {"status": "finalized", "result": "no"}
    assert result_from_market(market) == "no"


def test_result_from_market_unfinalized_returns_none() -> None:
    market = {"status": "active", "result": ""}
    assert result_from_market(market) is None


def test_result_from_market_finalized_empty_result_returns_none() -> None:
    """Defensive: 'finalized' with empty result shouldn't happen but
    don't crash on it."""
    market = {"status": "finalized", "result": ""}
    assert result_from_market(market) is None


def test_result_from_market_unknown_result_returns_none() -> None:
    """An unrecognized result string is treated as 'not parseable' —
    operator should investigate by hand."""
    market = {"status": "finalized", "result": "tbd"}
    assert result_from_market(market) is None
