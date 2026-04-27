"""KalshiClient — synchronous, signed REST access to Kalshi's API.

Phase 1 surface is read-only:
  - get_exchange_status()
  - get_markets(...)
  - get_market(ticker)
  - get_orderbook(ticker, depth=...)
  - get_balance()
  - get_positions()

Order placement and cancellation are deliberately out of scope here.
They land in Phase 5 inside `executor.py` so that risk checks always
sit in front of any state-changing call.

Logging rule: never log API key IDs, signatures, or full request
headers. URL paths and HTTP status codes are fair game.
"""

from __future__ import annotations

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
    Orderbook,
    Position,
    parse_balance,
    parse_orderbook,
)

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
        if not path.startswith("/"):
            raise ValueError(f"path must start with '/': {path!r}")
        full_path_for_signing = f"/trade-api/v2{path}"
        headers = auth.build_auth_headers(
            api_key_id=self._config.api_key_id,
            private_key=self._private_key,
            method="GET",
            path=full_path_for_signing,
        )
        try:
            resp = self._http.get(path, params=params, headers=headers)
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
