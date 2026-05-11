"""Async WebSocket collector for Kalshi's user-private channels.

Public surface:
  - UserStreamCollector(...).run()   — coroutine; runs until cancelled
  - parse_user_message(payload, ...) — pure helper, exported for testing

Design constraints:
  - Mirrors `kalshi_bot.ws.WsCollector` shape: same RSA-PSS handshake,
    same exponential backoff, same per-session subscribe-on-connect
    discipline. Different channels and a different output sink.
  - Phase 5 step 1.5 is transport-only: this collector does NOT write
    to a database. It hands parsed events to caller-supplied callbacks.
    The executor (step 2) wires those callbacks to its own audit DB.
  - Subscribes to two private channels:
      - `fill`         (msg type: "fill")
      - `user_orders`  (msg type: "user_order")
  - No silence watchdog — a quiet fill stream is normal (no trades = no
    fills) and would generate spurious warnings.

Subscribe-channel vs message-type mapping (verified against Kalshi docs):
    subscribe channel "fill"        → inbound "type": "fill"
    subscribe channel "user_orders" → inbound "type": "user_order"

Authentication: identical RSA-PSS handshake to the public market-data
WS — Kalshi uses one auth scheme for both surfaces; the channel
subscription itself selects which streams flow.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
from typing import Any, Callable, Final

import websockets
from websockets.asyncio.client import ClientConnection

from kalshi_bot import auth
from kalshi_bot.config import KalshiConfig
from kalshi_bot.models import Fill, Order, parse_fill, parse_order
from kalshi_bot.ws import (
    PING_INTERVAL_S,
    PING_TIMEOUT_S,
    WsHostUrls,
    backoff_delay,
    derive_ws_urls,
)


_LOG = logging.getLogger("kalshi_bot.user_stream")


# Channels for the subscribe payload. Order is stable so subscribe IDs
# are deterministic per session (1=fill, 2=user_orders).
_USER_CHANNELS: Final[tuple[str, ...]] = ("fill", "user_orders")


# Map inbound message-type values to the channel they belong to. Kalshi
# uses singular-form types ("fill", "user_order") even though the
# subscribe channel is plural ("fill" — actually singular here, but
# "user_orders" is plural). Don't infer; consult the lookup table.
_TYPE_TO_CHANNEL: Final[dict[str, str]] = {
    "fill": "fill",
    "user_order": "user_orders",
}


# Re-export the public WS connection-keepalive constants so tests can
# build a collector that will actually try to connect (not strictly used
# here yet, but matches WsCollector's surface).
__all__ = [
    "UserStreamCollector",
    "parse_user_message",
    "PING_INTERVAL_S",
    "PING_TIMEOUT_S",
]


# Type aliases for caller callbacks. All are optional — the executor may
# only care about fills, or only order updates, or all three.
FillCallback = Callable[[Fill], None]
OrderCallback = Callable[[Order], None]
ControlCallback = Callable[[dict[str, Any]], None]


def parse_user_message(
    payload: dict[str, Any],
) -> tuple[str, Fill | Order | dict[str, Any]]:
    """Parse one inbound user-stream payload.

    Returns ``(kind, value)`` where ``kind`` is one of:
      - ``"fill"``    → value is a parsed Fill
      - ``"order"``   → value is a parsed Order (from a user_order update)
      - ``"control"`` → value is the raw payload dict (subscribe ack,
                       error, anything else)

    Pure function: never raises. Parse failures degrade to control
    events with a synthesized error type so the run loop can keep
    going. Callers must check ``kind`` before downcasting.
    """
    msg_type = payload.get("type")
    msg = payload.get("msg")
    if msg_type == "fill" and isinstance(msg, dict):
        try:
            return "fill", parse_fill(msg)
        except Exception as exc:  # noqa: BLE001 — collector resilience
            return "control", {
                "type": "_parse_error",
                "kind": "fill",
                "error": f"{type(exc).__name__}: {exc}",
                "raw": payload,
            }
    if msg_type == "user_order" and isinstance(msg, dict):
        try:
            return "order", parse_order(msg)
        except Exception as exc:  # noqa: BLE001 — collector resilience
            return "control", {
                "type": "_parse_error",
                "kind": "user_order",
                "error": f"{type(exc).__name__}: {exc}",
                "raw": payload,
            }
    return "control", payload


class UserStreamCollector:
    """Long-running user-private WS subscriber.

    Mirrors WsCollector's lifecycle: connect → subscribe to all private
    channels → consume → on any error, record a control event and
    reconnect with exponential backoff. Cancellation propagates as
    ``asyncio.CancelledError``.

    Output is delivered through caller-supplied callbacks. The
    collector itself owns no persistence; if the executor wants to log
    every event it can do so inside the callback.
    """

    def __init__(
        self,
        *,
        config: KalshiConfig,
        on_fill: FillCallback | None = None,
        on_order_update: OrderCallback | None = None,
        on_control: ControlCallback | None = None,
        ping_interval_s: float = PING_INTERVAL_S,
        ping_timeout_s: float = PING_TIMEOUT_S,
    ) -> None:
        self._config = config
        self._on_fill = on_fill
        self._on_order_update = on_order_update
        self._on_control = on_control
        self._ping_interval_s = ping_interval_s
        self._ping_timeout_s = ping_timeout_s
        self._private_key = auth.load_private_key(config.private_key_path)
        self._urls: WsHostUrls = derive_ws_urls(config.base_url)
        self._sub_id_counter = 0

    # ----- public entrypoint -----

    async def run(self) -> None:
        """Run forever (until cancelled). Reconnects on any error."""
        attempt = 0
        while True:
            try:
                await self._one_session()
                _LOG.info(
                    "user_stream: peer closed connection cleanly; reconnecting"
                )
                attempt = 0
            except asyncio.CancelledError:
                _LOG.info("user_stream: cancellation received; exiting")
                raise
            except Exception as exc:  # noqa: BLE001 — top-level resilience
                delay = backoff_delay(attempt)
                _LOG.warning(
                    "user_stream: session ended with %s: %s; "
                    "reconnecting in %.1fs (attempt #%d)",
                    type(exc).__name__, exc, delay, attempt + 1,
                )
                self._emit_control({
                    "type": "_disconnect",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                attempt += 1
                await asyncio.sleep(delay)

    # ----- single-session lifecycle -----

    async def _one_session(self) -> None:
        """One connect → subscribe → consume cycle.

        Returns normally on a clean close; raises on any error so the
        outer loop applies backoff. The websockets library raises
        ConnectionClosedError if its keepalive PING goes unanswered for
        ping_timeout_s — that's the real-dead-connection signal.
        """
        headers = self._handshake_headers()
        _LOG.info("user_stream: connecting to %s", self._urls.wss_url)
        async with websockets.connect(
            self._urls.wss_url,
            additional_headers=headers,
            open_timeout=10,
            close_timeout=5,
            max_size=2 ** 20,
            ping_interval=self._ping_interval_s,
            ping_timeout=self._ping_timeout_s,
        ) as conn:
            _LOG.info(
                "user_stream: connected; subscribing to %d private channels",
                len(_USER_CHANNELS),
            )
            await self._subscribe_all(conn)
            await self._consume_loop(conn)

    def _handshake_headers(self) -> dict[str, str]:
        """RSA-PSS handshake — same scheme as the public market-data WS."""
        return auth.build_auth_headers(
            api_key_id=self._config.api_key_id,
            private_key=self._private_key,
            method="GET",
            path=self._urls.signed_path,
        )

    async def _subscribe_all(self, conn: ClientConnection) -> None:
        """Send one subscribe message per private channel.

        The user-private channels do NOT take a market_tickers parameter
        — the server already knows which user owns the connection and
        streams all relevant fills/order updates.
        """
        for channel in _USER_CHANNELS:
            self._sub_id_counter += 1
            msg = {
                "id": self._sub_id_counter,
                "cmd": "subscribe",
                "params": {"channels": [channel]},
            }
            await conn.send(json.dumps(msg))
            _LOG.info(
                "user_stream: sent subscribe id=%d channel=%s",
                self._sub_id_counter, channel,
            )

    async def _consume_loop(self, conn: ClientConnection) -> None:
        """Read messages until the connection closes.

        Liveness is the websockets library's responsibility (PING/PONG).
        When keepalive fails, async-for exits with ConnectionClosedError,
        which propagates to run() for backoff + reconnect.
        """
        async for raw in conn:
            self._handle_raw(raw)

    # ----- message handling -----

    def _handle_raw(self, raw: str | bytes) -> None:
        """Parse a single inbound frame and dispatch to callbacks.

        Mirrors WsCollector._handle_raw's resilience: malformed frames
        emit a control event with a synthesized type rather than killing
        the collector.
        """
        if isinstance(raw, bytes):
            try:
                raw = raw.decode("utf-8")
            except UnicodeDecodeError:
                self._emit_control({"type": "_decode_error", "bytes": len(raw)})
                return
        try:
            payload: Any = json.loads(raw)
        except json.JSONDecodeError as exc:
            self._emit_control({
                "type": "_json_error",
                "error": str(exc),
                "raw_len": len(raw),
            })
            return
        if not isinstance(payload, dict):
            self._emit_control({
                "type": "_unexpected_shape",
                "got": type(payload).__name__,
            })
            return

        kind, value = parse_user_message(payload)
        if kind == "fill":
            assert isinstance(value, Fill)
            if self._on_fill is not None:
                self._on_fill(value)
        elif kind == "order":
            assert isinstance(value, Order)
            if self._on_order_update is not None:
                self._on_order_update(value)
        else:
            assert isinstance(value, dict)
            self._emit_control(value)

    def _emit_control(self, payload: dict[str, Any]) -> None:
        """Forward a control payload to the caller, if interested."""
        if self._on_control is not None:
            self._on_control(payload)
