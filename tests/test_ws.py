"""Tests for kalshi_bot.ws.

Targets pure / easy-to-test parts of the collector:
  - extract_ticker on real-shape payloads
  - classify_channel collapses orderbook_snapshot + orderbook_delta
  - backoff_delay schedule and jitter envelope
  - derive_ws_urls maps demo / prod REST → WSS correctly
  - WsCollector._handle_raw persists data and survives malformed input

The reconnect / asyncio integration is covered by the live demo run
in Phase 2's manual verification step — full mocking of websockets is
brittle and the live test catches the same bugs faster.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from kalshi_bot.config import KalshiConfig
from kalshi_bot.storage import EventStore, now_ms
from kalshi_bot.ws import (
    WsCollector,
    backoff_delay,
    classify_channel,
    derive_ws_urls,
    extract_ticker,
)


# ----- pure helpers -----


def test_extract_ticker_from_data_payload() -> None:
    payload = {
        "type": "ticker",
        "sid": 1,
        "msg": {"market_ticker": "KXHIGHNY-26APR25-T51", "price_dollars": "0.50"},
    }
    assert extract_ticker(payload) == "KXHIGHNY-26APR25-T51"


def test_extract_ticker_from_orderbook_snapshot() -> None:
    payload = {
        "type": "orderbook_snapshot",
        "sid": 1,
        "msg": {
            "market_ticker": "FED-23DEC-T3.00",
            "yes_dollars_fp": [["0.0800", "300.00"]],
        },
    }
    assert extract_ticker(payload) == "FED-23DEC-T3.00"


def test_extract_ticker_returns_none_for_control_messages() -> None:
    assert extract_ticker({"id": 1, "type": "subscribed"}) is None
    assert extract_ticker({"type": "error", "msg": "boom"}) is None
    assert extract_ticker({}) is None


def test_extract_ticker_returns_none_when_market_ticker_blank() -> None:
    assert extract_ticker({"msg": {"market_ticker": ""}}) is None


def test_classify_channel_collapses_orderbook_variants() -> None:
    assert classify_channel({"type": "orderbook_snapshot"}) == "orderbook_delta"
    assert classify_channel({"type": "orderbook_delta"}) == "orderbook_delta"


def test_classify_channel_passes_through_ticker_and_trade() -> None:
    assert classify_channel({"type": "ticker"}) == "ticker"
    assert classify_channel({"type": "trade"}) == "trade"


def test_classify_channel_falls_back_to_control() -> None:
    assert classify_channel({"type": "subscribed"}) == "_control"
    assert classify_channel({}) == "_control"
    assert classify_channel({"type": 42}) == "_control"


def test_backoff_delay_starts_low_and_caps_at_60s() -> None:
    # Use many samples to defeat jitter randomness.
    for attempt, expected_base in [(0, 1.0), (1, 2.0), (2, 4.0),
                                    (5, 32.0), (6, 60.0), (10, 60.0)]:
        for _ in range(20):
            d = backoff_delay(attempt)
            # ±20% jitter, so bounds are [0.8 * base, 1.2 * base]
            assert 0.8 * expected_base <= d <= 1.2 * expected_base, (
                f"attempt={attempt} got {d}, expected ~{expected_base}"
            )


def test_backoff_delay_rejects_negative_attempt() -> None:
    with pytest.raises(ValueError):
        backoff_delay(-1)


def test_derive_ws_urls_demo() -> None:
    urls = derive_ws_urls("https://demo-api.kalshi.co/trade-api/v2")
    assert urls.wss_url == "wss://demo-api.kalshi.co/trade-api/ws/v2"
    assert urls.signed_path == "/trade-api/ws/v2"


def test_derive_ws_urls_prod() -> None:
    urls = derive_ws_urls("https://api.elections.kalshi.com/trade-api/v2")
    assert urls.wss_url == "wss://api.elections.kalshi.com/trade-api/ws/v2"
    assert urls.signed_path == "/trade-api/ws/v2"


def test_derive_ws_urls_rejects_bad_scheme() -> None:
    with pytest.raises(ValueError, match="Unrecognised REST base URL"):
        derive_ws_urls("ftp://example.com")


# ----- handle_raw via a real EventStore -----


def _make_collector(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
    store: EventStore,
) -> WsCollector:
    _, pem_path = rsa_keypair
    cfg = KalshiConfig(
        env="demo",
        base_url="https://demo-api.kalshi.co/trade-api/v2",
        api_key_id="x",
        private_key_path=pem_path,
        live_trading_allowed=False,
    )
    return WsCollector(config=cfg, store=store, watchlist=["A", "B"])


def test_handle_raw_persists_data_event(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    store = EventStore(tmp_path / "events.db")
    try:
        col = _make_collector(rsa_keypair, store)
        raw = json.dumps({
            "type": "ticker",
            "sid": 1,
            "msg": {"market_ticker": "A", "price_dollars": "0.50"},
        })
        col._handle_raw(raw)  # noqa: SLF001
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT channel, ticker, payload_json FROM events"
        ).fetchall()
    finally:
        store.close()
    assert len(rows) == 1
    assert rows[0][0] == "ticker"
    assert rows[0][1] == "A"
    assert json.loads(rows[0][2])["msg"]["market_ticker"] == "A"


def test_handle_raw_persists_control_message_with_null_ticker(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    store = EventStore(tmp_path / "events.db")
    try:
        col = _make_collector(rsa_keypair, store)
        col._handle_raw('{"id":1,"type":"subscribed"}')  # noqa: SLF001
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT channel, ticker FROM events"
        ).fetchall()
    finally:
        store.close()
    assert rows[0] == ("_control", None)


def test_handle_raw_survives_malformed_json(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Malformed frames must NOT kill the collector. They land as control rows."""
    store = EventStore(tmp_path / "events.db")
    try:
        col = _make_collector(rsa_keypair, store)
        col._handle_raw("not json {")  # noqa: SLF001
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT channel, ticker, payload_json FROM events"
        ).fetchall()
    finally:
        store.close()
    assert len(rows) == 1
    assert rows[0][0] == "_control"
    assert rows[0][1] is None
    parsed = json.loads(rows[0][2])
    assert parsed["type"] == "_json_error"


def test_handle_raw_survives_non_dict_payload(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """A JSON array or scalar at the top level must not crash collection."""
    store = EventStore(tmp_path / "events.db")
    try:
        col = _make_collector(rsa_keypair, store)
        col._handle_raw("[1, 2, 3]")  # noqa: SLF001
        rows = store._conn.execute(  # noqa: SLF001
            "SELECT channel, payload_json FROM events"
        ).fetchall()
    finally:
        store.close()
    assert rows[0][0] == "_control"
    assert json.loads(rows[0][1])["type"] == "_unexpected_shape"


def test_collector_rejects_empty_watchlist(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    store = EventStore(tmp_path / "events.db")
    try:
        _, pem = rsa_keypair
        cfg = KalshiConfig(
            env="demo",
            base_url="https://demo-api.kalshi.co/trade-api/v2",
            api_key_id="x",
            private_key_path=pem,
            live_trading_allowed=False,
        )
        with pytest.raises(ValueError, match="watchlist must contain"):
            WsCollector(config=cfg, store=store, watchlist=[])
    finally:
        store.close()


# ===== ping/pong reconnect path (replaces old idle-timer behaviour) =====


def _make_silent_collector(
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
    store: EventStore,
    *,
    silence_threshold_s: float = 0.3,
    silence_check_interval_s: float = 0.05,
    silence_min_warning_interval_s: float = 0.0,
) -> WsCollector:
    """Helper that returns a WsCollector with very small silence timings,
    so silence-watchdog tests can assert in well under a second."""
    _, pem_path = rsa_keypair
    cfg = KalshiConfig(
        env="demo",
        base_url="https://demo-api.kalshi.co/trade-api/v2",
        api_key_id="x",
        private_key_path=pem_path,
        live_trading_allowed=False,
    )
    return WsCollector(
        config=cfg,
        store=store,
        watchlist=["A", "B"],
        silence_threshold_s=silence_threshold_s,
        silence_check_interval_s=silence_check_interval_s,
        silence_min_warning_interval_s=silence_min_warning_interval_s,
    )


async def test_run_records_disconnect_and_retries_on_connection_closed(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulates a ping-timeout failure (ConnectionClosedError) inside a
    session and verifies that run() records a `_disconnect` _control row
    AND re-attempts the session. The re-attempt is then short-circuited
    via CancelledError so the test exits deterministically.
    """
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    store = EventStore(tmp_path / "events.db")
    try:
        col = _make_collector(rsa_keypair, store)

        # Zero out backoff so the test doesn't wait.
        monkeypatch.setattr("kalshi_bot.ws.backoff_delay", lambda n: 0.0)

        call_count = {"n": 0}

        async def fake_session() -> None:
            call_count["n"] += 1
            if call_count["n"] == 1:
                # First attempt: simulate exactly the failure mode the
                # websockets library raises when its keepalive PING
                # times out (no PONG within ping_timeout).
                raise ConnectionClosedError(
                    Close(1011, "ping timeout"), None
                )
            # Second attempt: cancel cleanly so run() exits.
            raise asyncio.CancelledError()

        col._one_session = fake_session  # type: ignore[method-assign]

        with pytest.raises(asyncio.CancelledError):
            await col.run()

        assert call_count["n"] == 2

        rows = store._conn.execute(  # noqa: SLF001
            "SELECT payload_json FROM events WHERE channel='_control'"
        ).fetchall()
        disc_payloads = [
            json.loads(r[0]) for r in rows
            if json.loads(r[0]).get("type") == "_disconnect"
        ]
        assert len(disc_payloads) == 1
        assert "ConnectionClosedError" in disc_payloads[0]["error"]
    finally:
        store.close()


# ===== application-silence anomaly watchdog =====


def test_silence_check_warns_when_all_channels_silent(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """All three data channels silent for >threshold → WARNING +
    _application_silence_warning row. No reconnect side-effect."""
    store = EventStore(tmp_path / "events.db")
    try:
        col = _make_silent_collector(rsa_keypair, store,
                                      silence_threshold_s=10.0)
        # Session started 60s ago; no data has been received.
        col._session_established_at_ms = now_ms() - 60_000  # noqa: SLF001
        col._silence_check_once(now_ms())  # noqa: SLF001

        rows = store._conn.execute(  # noqa: SLF001
            "SELECT payload_json FROM events WHERE channel='_control'"
        ).fetchall()
        types = [json.loads(r[0]).get("type") for r in rows]
    finally:
        store.close()
    assert "_application_silence_warning" in types
    # Exactly one row — no re-warning on the same tick.
    assert types.count("_application_silence_warning") == 1


def test_silence_check_does_not_warn_when_one_channel_active(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """If even one data channel has recent activity, no warning."""
    store = EventStore(tmp_path / "events.db")
    try:
        col = _make_silent_collector(rsa_keypair, store,
                                      silence_threshold_s=10.0)
        col._session_established_at_ms = now_ms() - 60_000  # noqa: SLF001
        # ticker received a frame just now
        col._last_data_at_per_channel["ticker"] = now_ms()  # noqa: SLF001
        col._silence_check_once(now_ms())  # noqa: SLF001

        rows = store._conn.execute(  # noqa: SLF001
            "SELECT payload_json FROM events WHERE channel='_control'"
        ).fetchall()
        types = [json.loads(r[0]).get("type") for r in rows]
    finally:
        store.close()
    assert "_application_silence_warning" not in types


def test_silence_check_floors_at_session_start(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """Fresh session with no data must NOT trigger the warning even
    though `_last_data_at_per_channel` is empty. The floor is the
    session-establishment timestamp."""
    store = EventStore(tmp_path / "events.db")
    try:
        col = _make_silent_collector(rsa_keypair, store,
                                      silence_threshold_s=10.0)
        # Session JUST started — no time has passed since establishment.
        col._session_established_at_ms = now_ms()  # noqa: SLF001
        col._silence_check_once(now_ms())  # noqa: SLF001

        rows = store._conn.execute(  # noqa: SLF001
            "SELECT payload_json FROM events WHERE channel='_control'"
        ).fetchall()
        types = [json.loads(r[0]).get("type") for r in rows]
    finally:
        store.close()
    assert "_application_silence_warning" not in types


def test_silence_check_throttles_repeat_warnings(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """A second warning during the same continuous silence period must
    be suppressed by silence_min_warning_interval_s."""
    store = EventStore(tmp_path / "events.db")
    try:
        col = _make_silent_collector(rsa_keypair, store,
                                      silence_threshold_s=10.0,
                                      silence_min_warning_interval_s=3600.0)
        col._session_established_at_ms = now_ms() - 60_000  # noqa: SLF001
        # Trigger twice within the throttle window
        col._silence_check_once(now_ms())  # noqa: SLF001
        col._silence_check_once(now_ms() + 100)  # noqa: SLF001

        rows = store._conn.execute(  # noqa: SLF001
            "SELECT payload_json FROM events WHERE channel='_control'"
        ).fetchall()
        types = [json.loads(r[0]).get("type") for r in rows]
    finally:
        store.close()
    # Only one warning persists despite two checks.
    assert types.count("_application_silence_warning") == 1


async def test_silence_watchdog_can_be_cancelled_cleanly(
    tmp_path: Path,
    rsa_keypair: tuple[rsa.RSAPrivateKey, Path],
) -> None:
    """The watchdog must propagate CancelledError so _one_session
    can shut down cleanly when the connection closes."""
    store = EventStore(tmp_path / "events.db")
    try:
        col = _make_silent_collector(rsa_keypair, store)
        task = asyncio.create_task(col._silence_watchdog())  # noqa: SLF001
        # Let it loop a few times.
        await asyncio.sleep(0.15)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        store.close()


# ===== regression: 90s idle timer must be gone =====


def test_idle_timeout_constant_removed() -> None:
    """The old IDLE_TIMEOUT_S constant must not be re-introduced —
    it conflated quiet-market with dead-connection. See Phase 2 review."""
    import kalshi_bot.ws as ws_mod
    assert not hasattr(ws_mod, "IDLE_TIMEOUT_S"), (
        "IDLE_TIMEOUT_S was removed in the post-Phase-2 fix; "
        "do not re-introduce it. Use ping_interval_s/ping_timeout_s "
        "for liveness and silence_threshold_s for anomaly detection."
    )
