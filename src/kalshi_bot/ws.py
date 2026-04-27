"""Async WebSocket collector for Kalshi market-data channels.

Public surface:
  - WsCollector(...).run()  — coroutine; runs until cancelled
  - extract_ticker(payload) — pure helper, exported for testing
  - backoff_delay(attempt)  — pure helper, exported for testing

Design constraints:
  - The only async code in the project lives here. Everything outside
    this module remains synchronous.
  - No state-changing API calls. This module is read-only against
    Kalshi.
  - Per the brief: subscribes to orderbook_delta, ticker, trade for
    every ticker in the watchlist. One subscribe message per channel
    sent on each (re)connect.

Resilience:
  - Connection liveness is enforced by the websockets library's
    built-in PING/PONG keepalive (ping_interval=20s, ping_timeout=15s).
    Kalshi additionally sends server-side PING `heartbeat` frames every
    ~10s; the library auto-PONGs them. When pings are not answered
    within ping_timeout, the library raises ConnectionClosedError —
    the run() loop catches it, records a _disconnect _control row,
    and reconnects with exponential backoff (1s → 60s cap, ±20% jitter).
  - Application-data silence is observed but no longer reconnects:
    if all three data channels go simultaneously silent for more than
    `silence_threshold_s` (default 30 min), a single WARNING is logged
    and a `_application_silence_warning` _control row is persisted.
    This is purely observational — quiet markets are not a connection
    failure. Repeat warnings are throttled by
    `silence_min_warning_interval_s` to prevent log spam.
  - Graceful shutdown: cancellation cleanly closes the WS and lets
    the caller commit the final runs row.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
from dataclasses import dataclass
from typing import Any, Final

import websockets
from websockets.asyncio.client import ClientConnection

from kalshi_bot import auth
from kalshi_bot.config import KalshiConfig
from kalshi_bot.storage import EventStore, now_ms


_LOG = logging.getLogger("kalshi_bot.ws")

# The path used both for the WebSocket URL and for the RSA-signed
# handshake payload. Must match Kalshi's expected signed string.
_WS_PATH: Final[str] = "/trade-api/ws/v2"

# Channels we subscribe to on every connect. Order is stable so the
# subscribe IDs (1, 2, 3) are deterministic per session.
_CHANNELS: Final[tuple[str, ...]] = ("orderbook_delta", "ticker", "trade")

# Subset of _CHANNELS that count as "application data" for the silence
# watchdog. _control events (subscribe acks, internal disconnect rows,
# anomaly warnings) are excluded because they're metadata, not market
# activity.
_DATA_CHANNELS: Final[tuple[str, ...]] = ("orderbook_delta", "ticker", "trade")

# Reconnect backoff parameters.
_BACKOFF_BASE_S: Final[float] = 1.0
_BACKOFF_CAP_S: Final[float] = 60.0
_BACKOFF_JITTER: Final[float] = 0.2  # ±20% multiplicative

# WebSocket library PING/PONG keepalive parameters. With these set, the
# library sends a PING every PING_INTERVAL_S of inactivity and raises
# ConnectionClosedError if no PONG arrives within PING_TIMEOUT_S. Kalshi
# also sends its own server-side PING `heartbeat` every ~10s — the
# library auto-PONGs those frames invisibly to our application code.
PING_INTERVAL_S: Final[float] = 20.0
PING_TIMEOUT_S: Final[float] = 15.0

# Default threshold for the application-silence anomaly warning. Set well
# above any plausible quiet-market gap on these timeframes; a true 30-min
# blackout across all three channels is unusual enough to warrant a log
# line but is NOT treated as a connection problem.
APPLICATION_SILENCE_WARNING_S: Final[float] = 30 * 60.0

# How often the silence watchdog wakes up to evaluate gaps. Cheap.
_SILENCE_CHECK_INTERVAL_S: Final[float] = 60.0

# Minimum time between two _application_silence_warning rows on the
# same continuous silence period. Prevents spam if a market stays
# silent for hours.
_SILENCE_MIN_WARNING_INTERVAL_S: Final[float] = 3600.0

# Channel name written to the events table for non-data control
# messages (subscribe acks, errors, anything without a market_ticker).
_CONTROL_CHANNEL: Final[str] = "_control"


@dataclass(frozen=True)
class WsHostUrls:
    """The two pieces of WS connection identity.

    `wss_url` is what we open the socket against. `signed_path` is
    what gets fed into the RSA-PSS payload (Kalshi excludes the host
    and any query string from the signed string).
    """

    wss_url: str
    signed_path: str


def derive_ws_urls(rest_base_url: str) -> WsHostUrls:
    """Map a REST base URL to its WSS counterpart.

    REST: https://api.elections.kalshi.com/trade-api/v2
    WSS:  wss://api.elections.kalshi.com/trade-api/ws/v2

    REST: https://demo-api.kalshi.co/trade-api/v2
    WSS:  wss://demo-api.kalshi.co/trade-api/ws/v2
    """
    if rest_base_url.startswith("https://"):
        host = rest_base_url[len("https://"):].split("/", 1)[0]
    elif rest_base_url.startswith("http://"):
        host = rest_base_url[len("http://"):].split("/", 1)[0]
    else:
        raise ValueError(f"Unrecognised REST base URL: {rest_base_url!r}")
    wss_url = f"wss://{host}{_WS_PATH}"
    return WsHostUrls(wss_url=wss_url, signed_path=_WS_PATH)


def backoff_delay(attempt: int) -> float:
    """Return the sleep duration for reconnect attempt `attempt` (0-indexed).

    Schedule: 1s, 2s, 4s, 8s, 16s, 32s, 60s, 60s, ... with ±20% jitter.
    Pure function — exported for testing.
    """
    if attempt < 0:
        raise ValueError(f"attempt must be >= 0, got {attempt}")
    base = min(_BACKOFF_BASE_S * (2 ** attempt), _BACKOFF_CAP_S)
    jitter_factor = 1.0 + random.uniform(-_BACKOFF_JITTER, _BACKOFF_JITTER)
    return float(base * jitter_factor)


def extract_ticker(payload: dict[str, Any]) -> str | None:
    """Pull market_ticker out of an inbound message, if present.

    Kalshi puts the ticker inside `msg.market_ticker` for data events.
    Control messages (subscribe acks, errors) typically have no
    market_ticker — we return None and the caller stores the row with
    channel=_control, ticker=NULL.
    """
    msg = payload.get("msg")
    if isinstance(msg, dict):
        ticker = msg.get("market_ticker")
        if isinstance(ticker, str) and ticker:
            return ticker
    return None


def classify_channel(payload: dict[str, Any]) -> str:
    """Map an inbound message's `type` field to our channel column.

    Kalshi sends `orderbook_snapshot` and `orderbook_delta` from the
    same subscription — we collapse both under `orderbook_delta` so
    backtest queries don't need to know about the snapshot/delta split
    at the storage layer.

    Any message without a recognised type is stored under _control.
    """
    msg_type = payload.get("type")
    if not isinstance(msg_type, str):
        return _CONTROL_CHANNEL
    if msg_type in ("orderbook_snapshot", "orderbook_delta"):
        return "orderbook_delta"
    if msg_type in ("ticker", "trade"):
        return msg_type
    return _CONTROL_CHANNEL


class WsCollector:
    """Long-running WebSocket collector.

    Caller owns the EventStore and the run lifecycle. This class only
    manages the network connection and the persistence side-effect.
    """

    def __init__(
        self,
        *,
        config: KalshiConfig,
        store: EventStore,
        watchlist: list[str],
        ping_interval_s: float = PING_INTERVAL_S,
        ping_timeout_s: float = PING_TIMEOUT_S,
        silence_threshold_s: float = APPLICATION_SILENCE_WARNING_S,
        silence_check_interval_s: float = _SILENCE_CHECK_INTERVAL_S,
        silence_min_warning_interval_s: float = _SILENCE_MIN_WARNING_INTERVAL_S,
    ) -> None:
        if not watchlist:
            raise ValueError("watchlist must contain at least one ticker")
        self._config = config
        self._store = store
        self._watchlist = list(watchlist)
        self._private_key = auth.load_private_key(config.private_key_path)
        self._urls = derive_ws_urls(config.base_url)
        self._sub_id_counter = 0

        # Liveness / silence parameters (test-overridable).
        self._ping_interval_s = ping_interval_s
        self._ping_timeout_s = ping_timeout_s
        self._silence_threshold_s = silence_threshold_s
        self._silence_check_interval_s = silence_check_interval_s
        self._silence_min_warning_interval_s = silence_min_warning_interval_s

        # Per-channel last-data timestamps survive across sessions so a
        # genuine quiet market is detected even if a quick reconnect
        # happened in the middle. Initially empty; the watchdog floors
        # at the current session's start time so a fresh post-reconnect
        # session can't immediately fire a stale warning.
        self._last_data_at_per_channel: dict[str, int] = {}
        self._session_established_at_ms: int = 0
        self._last_silence_warning_at_ms: int = 0

    # ----- public entrypoint -----

    async def run(self) -> None:
        """Run forever (until cancelled). Reconnects on any error.

        Cancellation propagates as `asyncio.CancelledError` — caller
        is responsible for catching it and finishing the runs row.
        """
        attempt = 0
        while True:
            try:
                await self._one_session()
                # Clean disconnect: server closed normally. Reset and reconnect.
                _LOG.info("ws: peer closed connection cleanly; reconnecting")
                attempt = 0
            except asyncio.CancelledError:
                _LOG.info("ws: cancellation received; exiting run loop")
                raise
            except Exception as exc:  # noqa: BLE001 — top-level resilience
                delay = backoff_delay(attempt)
                _LOG.warning(
                    "ws: session ended with %s: %s; reconnecting in %.1fs (attempt #%d)",
                    type(exc).__name__,
                    exc,
                    delay,
                    attempt + 1,
                )
                self._record_control_event(
                    {"type": "_disconnect", "error": f"{type(exc).__name__}: {exc}"}
                )
                attempt += 1
                await asyncio.sleep(delay)

    # ----- single-session lifecycle -----

    async def _one_session(self) -> None:
        """One connect → subscribe → consume cycle.

        Returns normally on a clean close; raises on any error so the
        outer loop applies backoff. The websockets library raises
        ConnectionClosedError if its keepalive PING goes unanswered
        for `ping_timeout_s` — that's our real-dead-connection signal.
        """
        headers = self._handshake_headers()
        _LOG.info("ws: connecting to %s", self._urls.wss_url)
        async with websockets.connect(
            self._urls.wss_url,
            additional_headers=headers,
            open_timeout=10,
            close_timeout=5,
            max_size=2 ** 20,  # 1 MiB per message; Kalshi messages are tiny
            ping_interval=self._ping_interval_s,
            ping_timeout=self._ping_timeout_s,
        ) as conn:
            _LOG.info("ws: connected; subscribing to %d channels x %d tickers "
                      "(ping_interval=%.0fs ping_timeout=%.0fs)",
                      len(_CHANNELS), len(self._watchlist),
                      self._ping_interval_s, self._ping_timeout_s)
            await self._subscribe_all(conn)
            self._session_established_at_ms = now_ms()
            watchdog = asyncio.create_task(
                self._silence_watchdog(), name="ws-silence-watchdog"
            )
            try:
                await self._consume_loop(conn)
            finally:
                watchdog.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watchdog

    def _handshake_headers(self) -> dict[str, str]:
        """Build Kalshi's three auth headers for the WS handshake.

        Same RSA-PSS scheme as REST. The signed path is exactly
        `/trade-api/ws/v2` (no query string).
        """
        return auth.build_auth_headers(
            api_key_id=self._config.api_key_id,
            private_key=self._private_key,
            method="GET",
            path=self._urls.signed_path,
        )

    async def _subscribe_all(self, conn: ClientConnection) -> None:
        """Send one subscribe message per channel for the whole watchlist."""
        for channel in _CHANNELS:
            self._sub_id_counter += 1
            msg = {
                "id": self._sub_id_counter,
                "cmd": "subscribe",
                "params": {
                    "channels": [channel],
                    "market_tickers": list(self._watchlist),
                },
            }
            await conn.send(json.dumps(msg))
            _LOG.info("ws: sent subscribe id=%d channel=%s", self._sub_id_counter, channel)

    async def _consume_loop(self, conn: ClientConnection) -> None:
        """Read messages until the connection closes.

        No application-level idle timer here — connection liveness is
        the library's responsibility via PING/PONG. When the library's
        keepalive fails, `async for` exits with ConnectionClosedError,
        which propagates to `run()` for backoff + reconnect.
        """
        async for raw in conn:
            self._handle_raw(raw)

    async def _silence_watchdog(self) -> None:
        """Detect prolonged simultaneous silence on all data channels.

        Soft anomaly check. Logs WARNING + persists a `_control` row
        with type='_application_silence_warning' if every data channel
        has been silent for more than `silence_threshold_s` seconds at
        the current wakeup. Does NOT close the connection — quiet
        markets are not a connection problem.

        The per-channel timestamps are floored at the current session's
        established_at, so a freshly (re)connected session won't fire
        an immediate warning that's really a stale post-disconnect
        artefact. Repeat warnings are gated by
        `silence_min_warning_interval_s`.
        """
        try:
            while True:
                await asyncio.sleep(self._silence_check_interval_s)
                self._silence_check_once(now_ms())
        except asyncio.CancelledError:
            raise

    def _silence_check_once(self, now: int) -> None:
        """Single evaluation of the silence watchdog. Extracted for testing."""
        floor = self._session_established_at_ms or now
        gaps_per_channel: dict[str, float] = {}
        for ch in _DATA_CHANNELS:
            last = max(self._last_data_at_per_channel.get(ch, 0), floor)
            gaps_per_channel[ch] = (now - last) / 1000.0

        if not all(g > self._silence_threshold_s for g in gaps_per_channel.values()):
            return
        if (now - self._last_silence_warning_at_ms
                <= self._silence_min_warning_interval_s * 1000):
            return

        rounded = {ch: round(g, 1) for ch, g in gaps_per_channel.items()}
        _LOG.warning(
            "ws: all data channels silent for >%.0fs (per-channel: %s); "
            "no reconnect — observation only",
            self._silence_threshold_s, rounded,
        )
        self._record_control_event({
            "type": "_application_silence_warning",
            "threshold_seconds": self._silence_threshold_s,
            "gap_seconds_per_channel": rounded,
        })
        self._last_silence_warning_at_ms = now

    # ----- message handling -----

    def _handle_raw(self, raw: str | bytes) -> None:
        """Parse a single inbound frame and persist it.

        We never let a malformed frame kill the collector. Any parse
        error is recorded as a _control event and we keep going.
        Side-effect: updates `_last_data_at_per_channel` for data
        channels so the silence watchdog has fresh ground truth.
        """
        if isinstance(raw, bytes):
            try:
                raw = raw.decode("utf-8")
            except UnicodeDecodeError:
                _LOG.warning("ws: dropping non-utf8 binary frame (%d bytes)", len(raw))
                self._record_control_event(
                    {"type": "_decode_error", "bytes": len(raw)}
                )
                return

        try:
            payload: Any = json.loads(raw)
        except json.JSONDecodeError as exc:
            _LOG.warning("ws: dropping malformed JSON frame: %s", exc)
            self._record_control_event(
                {"type": "_json_error", "error": str(exc), "raw_len": len(raw)}
            )
            return

        if not isinstance(payload, dict):
            self._record_control_event(
                {"type": "_unexpected_shape", "got": type(payload).__name__}
            )
            return

        channel = classify_channel(payload)
        ticker = extract_ticker(payload)
        if channel in _DATA_CHANNELS:
            self._last_data_at_per_channel[channel] = now_ms()
        self._store.record_event(
            channel=channel,
            ticker=ticker,
            payload_json=raw,
        )

    def _record_control_event(self, payload: dict[str, Any]) -> None:
        """Persist an internally-generated control event.

        Used for disconnects, anomaly warnings, and frame-parse errors —
        anything that wasn't a message Kalshi actually sent. Stored
        with channel=_control, ticker=NULL so reads can filter cleanly.
        """
        self._store.record_event(
            channel=_CONTROL_CHANNEL,
            ticker=None,
            payload_json=json.dumps(payload),
        )
