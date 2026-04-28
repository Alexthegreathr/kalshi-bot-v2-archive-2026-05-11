"""Tests for the --series flag on scripts/fetch_settlements.py.

The discovery helper paginates Kalshi's /markets endpoint and filters
by close_time within the requested ISO-date range. Mocked at the
``KalshiClient._signed_get`` boundary — no network.
"""

from __future__ import annotations

import logging
import sys
from datetime import date
from pathlib import Path
from unittest import mock

import pytest

# Path setup so the script module imports.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from scripts import fetch_settlements as fs_mod  # noqa: E402

from kalshi_bot.client import KalshiAPIError  # noqa: E402


# ===== fixture builders =====


def _market(ticker: str, close_time: str) -> dict:
    return {"ticker": ticker, "close_time": close_time}


def _page(markets: list[dict], next_cursor: str = "") -> dict:
    return {"markets": markets, "cursor": next_cursor}


def _make_client_with_pages(pages: list[dict]) -> mock.MagicMock:
    """Build a mocked KalshiClient whose _signed_get returns each page
    in sequence, then empty pages once exhausted."""
    client = mock.MagicMock()
    client._signed_get.side_effect = pages + [_page([], "")]
    return client


# ===== single-page discovery =====


def test_discovers_tickers_in_range_single_page() -> None:
    client = _make_client_with_pages([
        _page([
            _market("KXHIGHNY-26APR26-T58", "2026-04-27T04:59:00Z"),
            _market("KXHIGHNY-26APR26-B57.5", "2026-04-27T04:59:00Z"),
            _market("KXHIGHNY-26APR25-T55", "2026-04-26T04:59:00Z"),
        ]),
    ])
    log = logging.getLogger("test")
    result = fs_mod._expand_series_range(
        client, series="KXHIGHNY",
        start=date(2026, 4, 26), end=date(2026, 4, 27),
        log=log,
    )
    # Both 26APR26 (close_time 2026-04-27) and 26APR25 (close_time
    # 2026-04-26) are in range.
    assert set(result) == {
        "KXHIGHNY-26APR26-T58",
        "KXHIGHNY-26APR26-B57.5",
        "KXHIGHNY-26APR25-T55",
    }
    # Sorted output for determinism.
    assert result == sorted(result)


def test_filters_out_tickers_before_start() -> None:
    client = _make_client_with_pages([
        _page([
            _market("KXHIGHNY-26APR20-T55", "2026-04-21T04:59:00Z"),
            _market("KXHIGHNY-26APR26-T58", "2026-04-27T04:59:00Z"),
        ]),
    ])
    result = fs_mod._expand_series_range(
        client, series="KXHIGHNY",
        start=date(2026, 4, 27), end=date(2026, 4, 28),
        log=logging.getLogger("test"),
    )
    assert result == ["KXHIGHNY-26APR26-T58"]


def test_filters_out_tickers_after_end() -> None:
    client = _make_client_with_pages([
        _page([
            _market("KXHIGHNY-26APR26-T58", "2026-04-27T04:59:00Z"),
            _market("KXHIGHNY-26APR30-T70", "2026-05-01T04:59:00Z"),
        ]),
    ])
    result = fs_mod._expand_series_range(
        client, series="KXHIGHNY",
        start=date(2026, 4, 26), end=date(2026, 4, 27),
        log=logging.getLogger("test"),
    )
    assert result == ["KXHIGHNY-26APR26-T58"]


# ===== pagination =====


def test_paginates_through_multiple_pages() -> None:
    client = _make_client_with_pages([
        _page(
            [_market("KXHIGHNY-26APR26-T58", "2026-04-27T04:59:00Z")],
            next_cursor="cursor-page-2",
        ),
        _page(
            [_market("KXHIGHNY-26APR26-B57.5", "2026-04-27T04:59:00Z")],
            next_cursor="",  # last page
        ),
    ])
    # Patch sleep so the test runs fast.
    with mock.patch.object(fs_mod.time, "sleep"):
        result = fs_mod._expand_series_range(
            client, series="KXHIGHNY",
            start=date(2026, 4, 26), end=date(2026, 4, 28),
            log=logging.getLogger("test"),
        )
    assert set(result) == {
        "KXHIGHNY-26APR26-T58",
        "KXHIGHNY-26APR26-B57.5",
    }
    # Verify the second call passed the cursor.
    second_call = client._signed_get.call_args_list[1]
    assert second_call.kwargs.get("params", {}).get("cursor") == "cursor-page-2"


def test_stops_when_cursor_empty() -> None:
    """No more pages → no further API calls."""
    client = _make_client_with_pages([
        _page(
            [_market("KXHIGHNY-A", "2026-04-27T04:59:00Z")],
            next_cursor="",
        ),
    ])
    with mock.patch.object(fs_mod.time, "sleep"):
        fs_mod._expand_series_range(
            client, series="KXHIGHNY",
            start=date(2026, 4, 26), end=date(2026, 4, 28),
            log=logging.getLogger("test"),
        )
    # Only one API call — empty cursor stops pagination.
    assert client._signed_get.call_count == 1


# ===== resilience =====


def test_handles_api_error_gracefully() -> None:
    """API error mid-pagination logs WARNING and returns what we have."""
    client = mock.MagicMock()
    client._signed_get.side_effect = [
        _page(
            [_market("KXHIGHNY-A", "2026-04-27T04:59:00Z")],
            next_cursor="cursor-2",
        ),
        KalshiAPIError(503, "/markets", "service unavailable"),
    ]
    with mock.patch.object(fs_mod.time, "sleep"):
        result = fs_mod._expand_series_range(
            client, series="KXHIGHNY",
            start=date(2026, 4, 26), end=date(2026, 4, 28),
            log=logging.getLogger("test"),
        )
    # Returns what was collected before the error.
    assert result == ["KXHIGHNY-A"]


def test_skips_markets_without_close_time() -> None:
    client = _make_client_with_pages([
        _page([
            {"ticker": "KXHIGHNY-NO-CLOSE-TIME"},
            _market("KXHIGHNY-A", "2026-04-27T04:59:00Z"),
        ]),
    ])
    result = fs_mod._expand_series_range(
        client, series="KXHIGHNY",
        start=date(2026, 4, 26), end=date(2026, 4, 28),
        log=logging.getLogger("test"),
    )
    assert result == ["KXHIGHNY-A"]


def test_skips_markets_with_unparseable_close_time() -> None:
    client = _make_client_with_pages([
        _page([
            _market("KXHIGHNY-BAD", "not-a-timestamp"),
            _market("KXHIGHNY-A", "2026-04-27T04:59:00Z"),
        ]),
    ])
    result = fs_mod._expand_series_range(
        client, series="KXHIGHNY",
        start=date(2026, 4, 26), end=date(2026, 4, 28),
        log=logging.getLogger("test"),
    )
    assert result == ["KXHIGHNY-A"]


def test_empty_range_returns_empty_list() -> None:
    client = _make_client_with_pages([
        _page([
            _market("KXHIGHNY-A", "2026-01-01T04:59:00Z"),
        ]),
    ])
    result = fs_mod._expand_series_range(
        client, series="KXHIGHNY",
        start=date(2026, 4, 26), end=date(2026, 4, 28),
        log=logging.getLogger("test"),
    )
    assert result == []


def test_passes_series_and_status_filter() -> None:
    """Verify the API call uses series_ticker and status=settled."""
    client = _make_client_with_pages([_page([])])
    fs_mod._expand_series_range(
        client, series="KXHIGHNY",
        start=date(2026, 4, 26), end=date(2026, 4, 28),
        log=logging.getLogger("test"),
    )
    first_call = client._signed_get.call_args_list[0]
    params = first_call.kwargs.get("params", {})
    assert params.get("series_ticker") == "KXHIGHNY"
    assert params.get("status") == "settled"
    assert params.get("limit") == "200"
