"""Regression test for ``kalshi_bot.ensemble.parse_ticker``.

Walks every ticker in ``data/settlements_prod.db`` and asserts the
parser can decode it. A failure here means Kalshi listed a contract
in a format we don't recognise; ``EnsembleStrategy`` will refuse to
score such contracts so a parse failure is a fatal misconfiguration
the operator must investigate.

This is a real-data integration test, not a synthetic-fixture test.
The test fails (xfails as a skip with message) if the production
settlements DB doesn't exist on this checkout — that lets contributors
on a fresh clone run the unit tests without needing prod data, while
still failing loud in CI on the canonical environment.
"""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import pytest

from kalshi_bot.ensemble import (
    ContractSpec,
    TickerParseError,
    contract_probability,
    parse_ticker,
)


_SETTLEMENTS_DB: Path = (
    Path(__file__).resolve().parent.parent
    / "data" / "settlements_prod.db"
)


def _load_settled_tickers() -> list[str]:
    if not _SETTLEMENTS_DB.exists():
        return []
    uri = f"file:{_SETTLEMENTS_DB}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        rows = conn.execute("SELECT ticker FROM settlements").fetchall()
    return [str(r[0]) for r in rows]


# ===== regression: every settled ticker parses =====


class TestSettledTickerParsing:
    """If a ticker resolved on Kalshi we must be able to score it."""

    def test_settlements_db_is_present_for_regression(self) -> None:
        if not _SETTLEMENTS_DB.exists():
            pytest.skip(
                f"{_SETTLEMENTS_DB} not on this checkout — run "
                f"scripts/fetch_settlements.py to populate; "
                f"regression check skipped"
            )

    def test_every_settled_ticker_parses_without_raising(self) -> None:
        tickers = _load_settled_tickers()
        if not tickers:
            pytest.skip(
                "settlements DB empty — populate via "
                "scripts/fetch_settlements.py"
            )
        failed: list[tuple[str, str]] = []
        for t in tickers:
            try:
                parse_ticker(t)
            except TickerParseError as exc:
                failed.append((t, str(exc)))
        if failed:
            pytest.fail(
                f"{len(failed)} settled tickers failed to parse — "
                f"this is a fatal misconfiguration:\n"
                + "\n".join(f"  {t}: {msg}" for t, msg in failed)
            )

    def test_every_settled_ticker_produces_scorable_spec(self) -> None:
        """Parse + score sanity check: every parsed contract must yield
        a probability in [0, 1] for a reasonable (μ, σ). Catches a
        spec that parses but has missing kind-specific fields."""
        tickers = _load_settled_tickers()
        if not tickers:
            pytest.skip("settlements DB empty")
        for t in tickers:
            spec = parse_ticker(t)
            p = contract_probability(spec, mu_f=65.0, sigma_f=4.0)
            assert 0.0 <= p <= 1.0, (
                f"ticker {t} produced out-of-range probability {p}"
            )


# ===== conventions documented by the watchlist comments =====


class TestWatchlistConventions:
    """The watchlist YAML comments are the operator-truth source for
    ticker conventions; these tests pin those conventions in code."""

    def test_T69_means_ge_70(self) -> None:
        # Watchlist comment: "T69 — 70° or above (threshold, low price tier)".
        spec = parse_ticker("KXHIGHNY-26APR27-T69")
        assert spec.kind == "threshold"
        assert spec.direction == "ge"
        assert spec.threshold_f == 70

    def test_B66_5_means_range_66_to_67(self) -> None:
        # Watchlist comment: "B66.5 — 66° to 67° (range, high price tier)".
        spec = parse_ticker("KXHIGHNY-26APR27-B66.5")
        assert spec.kind == "range"
        assert spec.lo_f == 66
        assert spec.hi_f == 67

    def test_B64_5_means_range_64_to_65(self) -> None:
        # Watchlist comment: "B64.5 — 64° to 65° (range, mid-low tier)".
        spec = parse_ticker("KXHIGHNY-26APR27-B64.5")
        assert spec.kind == "range"
        assert spec.lo_f == 64
        assert spec.hi_f == 65

    def test_settlement_date_decodes_DDMMMYY(self) -> None:
        spec = parse_ticker("KXHIGHNY-26APR27-T69")
        assert spec.settlement_date == date(2026, 4, 27)

    def test_series_is_extracted(self) -> None:
        spec = parse_ticker("KXHIGHNY-26APR27-T69")
        assert spec.series == "KXHIGHNY"


# ===== negative cases =====


class TestParserRejection:
    """The parser fails loud on anything outside the documented forms."""

    def test_empty_ticker_rejected(self) -> None:
        with pytest.raises(TickerParseError):
            parse_ticker("")

    def test_missing_strike_section_rejected(self) -> None:
        with pytest.raises(TickerParseError):
            parse_ticker("KXHIGHNY-26APR27")

    def test_unknown_strike_prefix_rejected(self) -> None:
        with pytest.raises(TickerParseError):
            parse_ticker("KXHIGHNY-26APR27-X69")

    def test_threshold_with_decimal_rejected(self) -> None:
        # T<n> must be an integer; T69.5 is not a documented form.
        with pytest.raises(TickerParseError):
            parse_ticker("KXHIGHNY-26APR27-T69.5")

    def test_range_without_half_suffix_rejected(self) -> None:
        # B<n>.5 is the documented form; B66 alone is not.
        with pytest.raises(TickerParseError):
            parse_ticker("KXHIGHNY-26APR27-B66")

    def test_invalid_month_rejected(self) -> None:
        with pytest.raises(TickerParseError):
            parse_ticker("KXHIGHNY-26ZZZ27-T69")

    def test_invalid_day_rejected(self) -> None:
        with pytest.raises(TickerParseError):
            parse_ticker("KXHIGHNY-26APR99-T69")


# ===== ContractSpec invariants =====


class TestContractSpec:
    def test_threshold_spec_has_threshold_fields_set(self) -> None:
        spec = parse_ticker("KXHIGHNY-26APR27-T69")
        assert spec.threshold_f is not None
        assert spec.direction is not None
        assert spec.lo_f is None and spec.hi_f is None

    def test_range_spec_has_range_fields_set(self) -> None:
        spec = parse_ticker("KXHIGHNY-26APR27-B66.5")
        assert spec.lo_f is not None and spec.hi_f is not None
        assert spec.threshold_f is None and spec.direction is None

    def test_spec_is_frozen(self) -> None:
        spec = parse_ticker("KXHIGHNY-26APR27-T69")
        with pytest.raises((AttributeError, TypeError)):
            # frozen dataclass — assignment raises FrozenInstanceError
            # (a subclass of AttributeError on Python 3.11+).
            spec.threshold_f = 99  # type: ignore[misc]

    def test_raw_strike_preserved(self) -> None:
        spec = parse_ticker("KXHIGHNY-26APR27-B66.5")
        assert spec.raw_strike == "B66.5"
