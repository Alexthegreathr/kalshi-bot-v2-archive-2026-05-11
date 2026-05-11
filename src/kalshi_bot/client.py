"""KalshiClient — synchronous, signed REST access to Kalshi's API.

Phase 1 surface (read-only):
  - get_exchange_status()
  - get_markets(...)
  - get_market(ticker)
  - get_orderbook(ticker, depth=...)
  - get_balance()
  - get_positions()

Phase 5 surface (state-changing — runs only behind the executor's halt
checks; never call from non-executor code paths):
  - place_order(...)
  - cancel_order(order_id)
  - get_orders(...)

Logging rule: never log API key IDs, signatures, or full request
headers. URL paths and HTTP status codes are fair game.
"""

from __future__ import annotations

import time
import uuid
from types import TracebackType
from typing import Any

import httpx
from cryptography.hazmat.primitives.asymmetric import rsa

from kalshi_bot import auth
from kalshi_bot.config import KalshiConfig
from kalshi_bot.models import (
    Balance,
    ExchangeStatus,
    Market,
    Order,
    Orderbook,
    OrderSide,
    OrderStatus,
    Position,
    Settlement,
    parse_balance,
    parse_order,
    parse_orderbook,
    parse_settlement_record,
)


# Default expiry buffer for limit orders, per Phase 5 brief Q4: 60s
# strategy cadence + 5s clock-skew buffer = 65 seconds. Picked so that
# whatever didn't fill in the tick is auto-cancelled by Kalshi rather
# than requiring an explicit DELETE round-trip from the executor.
_ORDER_EXPIRY_SECONDS: int = 65

_DEFAULT_TIMEOUT = httpx.Timeout(connect=5.0, read=10.0, write=10.0, pool=5.0)


class KalshiAPIError(RuntimeError):
    """Raised on any non-2xx HTTP response from Kalshi.

    Carries the status code and a redacted message — never the
    request signature or key ID.
    """

    def __init__(self, status_code: int, path: str, body_snippet: str) -> None:
        super().__init__(
            f"Kalshi API returned HTTP {status_code} for {path}: {body_snippet}"
        )
        self.status_code = status_code
        self.path = path


class KalshiClient:
    """Synchronous httpx-based client.

    Construct with a `KalshiConfig` (resolved by `config.load_config()`)
    and an optional `httpx.Client` for testing. The client owns its
    httpx instance and can be used as a context manager to ensure
    sockets close cleanly.

    Every state-changing method (none in Phase 1) MUST live behind a
    risk check in Phase 5+. Read methods here are safe to call freely.
    """

    def __init__(
        self,
        config: KalshiConfig,
        *,
        http: httpx.Client | None = None,
    ) -> None:
        self._config = config
        self._private_key: rsa.RSAPrivateKey = auth.load_private_key(
            config.private_key_path
        )
        self._http: httpx.Client = http if http is not None else httpx.Client(
            base_url=config.base_url,
            timeout=_DEFAULT_TIMEOUT,
            headers={"Accept": "application/json"},
        )

    # ----- lifecycle -----

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "KalshiClient":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # ----- public read API -----

    def get_exchange_status(self) -> ExchangeStatus:
        """GET /exchange/status. Public, but we sign anyway for consistency."""
        data = self._signed_get("/exchange/status")
        return ExchangeStatus.model_validate(data)

    def get_markets(
        self,
        *,
        series_ticker: str | None = None,
        event_ticker: str | None = None,
        status: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> tuple[list[Market], str | None]:
        """GET /markets — returns (markets, next_cursor).

        Pagination is left to the caller — Phase 1 never asks for more
        than one page.
        """
        params: dict[str, str] = {}
        if series_ticker is not None:
            params["series_ticker"] = series_ticker
        if event_ticker is not None:
            params["event_ticker"] = event_ticker
        if status is not None:
            params["status"] = status
        if limit is not None:
            params["limit"] = str(limit)
        if cursor is not None:
            params["cursor"] = cursor
        data = self._signed_get("/markets", params=params)
        markets_raw = data.get("markets") or []
        markets = [_market_from_api(m) for m in markets_raw]
        next_cursor = data.get("cursor") or None
        return markets, next_cursor

    def get_market(self, ticker: str) -> Market:
        """GET /markets/{ticker}."""
        path = f"/markets/{ticker}"
        data = self._signed_get(path)
        market = data.get("market") or data
        return _market_from_api(market)

    def get_orderbook(self, ticker: str, *, depth: int | None = None) -> Orderbook:
        """GET /markets/{ticker}/orderbook."""
        params: dict[str, str] = {}
        if depth is not None:
            params["depth"] = str(depth)
        data = self._signed_get(
            f"/markets/{ticker}/orderbook", params=params
        )
        return parse_orderbook(ticker, data)

    def get_balance(self) -> Balance:
        """GET /portfolio/balance — requires authentication."""
        data = self._signed_get("/portfolio/balance")
        return parse_balance(data)

    def get_positions(self) -> list[Position]:
        """GET /portfolio/positions — requires authentication."""
        data = self._signed_get("/portfolio/positions")
        positions_raw = data.get("market_positions") or data.get("positions") or []
        return [Position.model_validate(p) for p in positions_raw]

    # ----- public Phase 5 write API -----

    def place_order(
        self,
        *,
        ticker: str,
        side: OrderSide,
        count: int,
        limit_price_cents: int,
        client_order_id: str | None = None,
        expiration_seconds: int = _ORDER_EXPIRY_SECONDS,
    ) -> Order:
        """POST /portfolio/orders — place a limit BUY order.

        Phase 5 v1 is buy-only and limit-only: there is no `action` or
        `type` parameter, by design. Future strategies that need sells
        require an explicit code change rather than a silent parameter.

        `client_order_id` defaults to a fresh UUID4 when omitted, but
        the executor MUST generate and persist its own UUID4 before
        calling this method so a crash between request send and
        response receipt is reconcilable on restart.

        `expiration_seconds` defaults to 65s (60s strategy cadence + 5s
        skew buffer per Phase 5 brief Q4). The order auto-cancels at
        the exchange if it hasn't filled by then.

        Returns the parsed Order from the response body. Any non-2xx
        from Kalshi raises KalshiAPIError — the client never retries.
        """
        if count <= 0:
            raise ValueError(f"count must be > 0, got {count}")
        if not (1 <= limit_price_cents <= 99):
            raise ValueError(
                f"limit_price_cents must be in [1, 99], got {limit_price_cents}"
            )

        body: dict[str, Any] = {
            "action": "buy",
            "side": side,
            "ticker": ticker,
            "count": count,
            "client_order_id": client_order_id or str(uuid.uuid4()),
            "expiration_ts": int(time.time()) + expiration_seconds,
        }
        if side == "yes":
            body["yes_price"] = limit_price_cents
        else:
            body["no_price"] = limit_price_cents

        data = self._signed_post("/portfolio/orders", json_body=body)
        order_raw = data.get("order")
        if not isinstance(order_raw, dict):
            raise KalshiAPIError(
                status_code=200,
                path="/portfolio/orders",
                body_snippet=(
                    f"expected 'order' object in response, got "
                    f"{type(order_raw).__name__}"
                ),
            )
        return parse_order(order_raw)

    def cancel_order(self, order_id: str) -> Order:
        """DELETE /portfolio/orders/{order_id} — cancel a resting order.

        Returns the (now-cancelled) Order. Kalshi returns 200 with a
        body even though it's a DELETE.
        """
        if not order_id:
            raise ValueError("order_id must be non-empty")
        path = f"/portfolio/orders/{order_id}"
        data = self._signed_delete(path)
        order_raw = data.get("order")
        if not isinstance(order_raw, dict):
            raise KalshiAPIError(
                status_code=200,
                path=path,
                body_snippet=(
                    f"expected 'order' object in response, got "
                    f"{type(order_raw).__name__}"
                ),
            )
        return parse_order(order_raw)

    def get_orders(
        self,
        *,
        status: OrderStatus | None = None,
        ticker: str | None = None,
        event_ticker: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> tuple[list[Order], str | None]:
        """GET /portfolio/orders — list orders for reconciliation.

        Returns (orders, next_cursor). Pagination is left to the caller.
        """
        params: dict[str, str] = {}
        if status is not None:
            params["status"] = status
        if ticker is not None:
            params["ticker"] = ticker
        if event_ticker is not None:
            params["event_ticker"] = event_ticker
        if limit is not None:
            params["limit"] = str(limit)
        if cursor is not None:
            params["cursor"] = cursor
        data = self._signed_get("/portfolio/orders", params=params)
        orders_raw = data.get("orders") or []
        orders = [parse_order(o) for o in orders_raw]
        next_cursor = data.get("cursor") or None
        return orders, next_cursor

    def get_settlements(
        self,
        *,
        ticker: str | None = None,
        event_ticker: str | None = None,
        min_ts: int | None = None,
        max_ts: int | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> tuple[list[Settlement], str | None]:
        """GET /portfolio/settlements — list settlement records.

        Mirrors ``get_orders`` shape. Returns (settlements, next_cursor).
        ``min_ts`` and ``max_ts`` are Unix SECONDS per Kalshi's docs (not
        milliseconds). Pagination is left to the caller; the
        settlements module wraps this with watermark-based polling.
        """
        params: dict[str, str] = {}
        if ticker is not None:
            params["ticker"] = ticker
        if event_ticker is not None:
            params["event_ticker"] = event_ticker
        if min_ts is not None:
            params["min_ts"] = str(min_ts)
        if max_ts is not None:
            params["max_ts"] = str(max_ts)
        if limit is not None:
            params["limit"] = str(limit)
        if cursor is not None:
            params["cursor"] = cursor
        data = self._signed_get("/portfolio/settlements", params=params)
        raw_list = data.get("settlements") or []
        settlements = [parse_settlement_record(s) for s in raw_list]
        next_cursor = data.get("cursor") or None
        return settlements, next_cursor

    # ----- internal -----

    def _signed_get(
        self,
        path: str,
        *,
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Issue a signed GET to `path` with optional `params`.

        `path` MUST start with '/' and must not include a query string —
        the query string is appended by httpx and is excluded from the
        signed payload (per Kalshi's signing rules).
        """
        return self._signed_request("GET", path, params=params, json_body=None)

    def _signed_post(
        self,
        path: str,
        *,
        json_body: dict[str, Any],
    ) -> dict[str, Any]:
        """Issue a signed POST. Body is sent as JSON; not part of the signed payload.

        Verified against Kalshi docs (see auth.py docstring): only
        timestamp + method + path are signed. The body travels as the
        HTTP request body but is not hashed into the signature.
        """
        return self._signed_request("POST", path, params=None, json_body=json_body)

    def _signed_delete(
        self,
        path: str,
        *,
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Issue a signed DELETE. Kalshi DELETE responses include a body."""
        return self._signed_request("DELETE", path, params=params, json_body=None)

    def _signed_request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None,
        json_body: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Sign-and-dispatch core for all REST calls.

        Owns: path validation, signing, transport, error normalisation,
        and JSON-object response shape check. No retries — every non-2xx
        surfaces as KalshiAPIError, and transport errors are wrapped
        with status_code=0.
        """
        if not path.startswith("/"):
            raise ValueError(f"path must start with '/': {path!r}")
        full_path_for_signing = f"/trade-api/v2{path}"
        headers = auth.build_auth_headers(
            api_key_id=self._config.api_key_id,
            private_key=self._private_key,
            method=method,
            path=full_path_for_signing,
        )
        if json_body is not None:
            headers["Content-Type"] = "application/json"
        try:
            resp = self._http.request(
                method,
                path,
                params=params,
                headers=headers,
                json=json_body,
            )
        except httpx.HTTPError as exc:
            raise KalshiAPIError(
                status_code=0,
                path=path,
                body_snippet=f"transport error: {exc}",
            ) from exc

        if resp.status_code >= 400:
            snippet = resp.text[:200].replace("\n", " ")
            raise KalshiAPIError(resp.status_code, path, snippet)

        result: Any = resp.json()
        if not isinstance(result, dict):
            raise KalshiAPIError(
                resp.status_code,
                path,
                f"expected JSON object, got {type(result).__name__}",
            )
        return result


def _market_from_api(raw: dict[str, Any]) -> Market:
    """Map Kalshi's market dict (with `_dollars` price strings) onto our model.

    Pydantic's `before` validators on the cent fields handle the actual
    conversion — this helper just renames the keys.
    """
    mapped = dict(raw)
    if "yes_bid_dollars" in mapped:
        mapped.setdefault("yes_bid_cents", mapped.pop("yes_bid_dollars"))
    if "yes_ask_dollars" in mapped:
        mapped.setdefault("yes_ask_cents", mapped.pop("yes_ask_dollars"))
    if "last_price_dollars" in mapped:
        mapped.setdefault("last_price_cents", mapped.pop("last_price_dollars"))
    # Legacy integer-cent fields (kept for compatibility if Kalshi returns them)
    if "yes_bid" in mapped and "yes_bid_cents" not in mapped:
        mapped["yes_bid_cents"] = mapped.pop("yes_bid")
    if "yes_ask" in mapped and "yes_ask_cents" not in mapped:
        mapped["yes_ask_cents"] = mapped.pop("yes_ask")
    if "last_price" in mapped and "last_price_cents" not in mapped:
        mapped["last_price_cents"] = mapped.pop("last_price")
    if "volume_fp" in mapped:
        mapped.setdefault("volume", mapped.pop("volume_fp"))
    if "open_interest_fp" in mapped:
        mapped.setdefault("open_interest", mapped.pop("open_interest_fp"))
    return Market.model_validate(mapped)
