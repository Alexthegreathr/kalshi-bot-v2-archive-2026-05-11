"""Tests for kalshi_bot.observations.

Coverage:
  - parse_clinyc on a real archived report (fixture file)
  - parse with MM (missing) values
  - parse with afternoon "VALID TODAY AS OF" update → returns None
  - malformed CLINYC → returns None
  - ObservationsStore: schema, upsert idempotence, get-by-date,
    db_path env separation
  - ObservationFetcher: mocked HTTP layer (list + fetch),
    target-date filter, two-day issuance fallback
  - backfill_dates summary counts
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import date
from pathlib import Path
from unittest import mock

import httpx
import pytest

from kalshi_bot.observations import (
    Observation,
    ObservationFetcher,
    ObservationsStore,
    backfill_dates,
    observations_db_path,
    parse_clinyc,
)


_FIXTURES = Path(__file__).resolve().parent / "fixtures"


# ===== parser =====


def test_parse_real_clinyc_fixture() -> None:
    text = (_FIXTURES / "clinyc_2026-04-26.txt").read_text()
    obs = parse_clinyc(text)
    assert obs is not None
    assert obs.date == date(2026, 4, 26)
    assert obs.station_id == "KNYC"
    assert obs.observed_high_f == 57
    assert obs.observed_low_f == 42
    assert obs.time_of_high == "438 PM"
    assert obs.time_of_low == "649 AM"
    assert obs.source == "iastate_mesonet_clinyc"
    # Raw text preserved for re-parse safety.
    assert "CLIMATE SUMMARY FOR APRIL 26 2026" in obs.raw_cli_text


def test_parse_handles_missing_values() -> None:
    """MM in either temperature field maps to None."""
    text = """
CLIMATE REPORT
NATIONAL WEATHER SERVICE NEW YORK, NY
...
...THE CENTRAL PARK NY CLIMATE SUMMARY FOR APRIL 26 2026...
TEMPERATURE (F)
 YESTERDAY
  MAXIMUM         MM    MM     MM    MM    MM    MM        MM
  MINIMUM         42    649 AM  31    1919  49     -7       53
"""
    obs = parse_clinyc(text)
    assert obs is not None
    assert obs.observed_high_f is None
    assert obs.observed_low_f == 42
    assert obs.time_of_high is None
    assert obs.time_of_low == "649 AM"


def test_parse_skips_partial_day_update() -> None:
    """Afternoon CLINYC ('VALID TODAY AS OF XPM') covers an in-progress
    day; the morning summary is what we want for backfill."""
    text = """
CLIMATE REPORT
...THE CENTRAL PARK NY CLIMATE SUMMARY FOR APRIL 27 2026...
VALID TODAY AS OF 0400 PM LOCAL TIME.

TEMPERATURE (F)
 YESTERDAY
  MAXIMUM         62    345 PM  92    2009  66     -4       57
"""
    assert parse_clinyc(text) is None


def test_parse_returns_none_when_no_summary_date() -> None:
    """No 'CLIMATE SUMMARY FOR ...' line → can't determine date."""
    assert parse_clinyc("garbage") is None


def test_parse_returns_none_when_both_temps_missing() -> None:
    """Both MAXIMUM and MINIMUM missing — likely malformed."""
    text = """
...THE CENTRAL PARK NY CLIMATE SUMMARY FOR APRIL 26 2026...
TEMPERATURE (F)
 YESTERDAY
  AVERAGE         50
"""
    assert parse_clinyc(text) is None


def test_parse_rejects_bad_month_name() -> None:
    text = """
...THE CENTRAL PARK NY CLIMATE SUMMARY FOR FEBRUWARY 26 2026...
"""
    assert parse_clinyc(text) is None


# ===== ObservationsStore =====


def test_observations_db_path_env_separation(tmp_path: Path) -> None:
    p_prod = observations_db_path(data_dir=tmp_path, env="prod")
    p_demo = observations_db_path(data_dir=tmp_path, env="demo")
    assert p_prod.name == "observations_prod.db"
    assert p_demo.name == "observations_demo.db"


def test_observations_db_path_rejects_invalid_env(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="env"):
        observations_db_path(data_dir=tmp_path, env="staging")


def _ok_obs(**overrides) -> Observation:  # type: ignore[no-untyped-def]
    base = {
        "date": date(2026, 4, 26),
        "station_id": "KNYC",
        "observed_high_f": 57,
        "observed_low_f": 42,
        "time_of_high": "438 PM",
        "time_of_low": "649 AM",
        "raw_cli_text": "raw",
        "fetched_at_ms": 1_000_000,
        "source": "iastate_mesonet_clinyc",
    }
    base.update(overrides)
    return Observation(**base)  # type: ignore[arg-type]


def test_store_upsert_and_get_roundtrip(tmp_path: Path) -> None:
    db = tmp_path / "observations.db"
    with ObservationsStore(db) as store:
        store.upsert(_ok_obs())
        retrieved = store.get(date(2026, 4, 26))
    assert retrieved is not None
    assert retrieved.observed_high_f == 57
    assert retrieved.time_of_high == "438 PM"


def test_store_get_missing_returns_none(tmp_path: Path) -> None:
    db = tmp_path / "observations.db"
    with ObservationsStore(db) as store:
        assert store.get(date(2025, 1, 1)) is None


def test_store_upsert_is_idempotent(tmp_path: Path) -> None:
    """Re-running the backfill is a no-op on already-stored rows
    (or harmlessly overwrites with fresher data)."""
    db = tmp_path / "observations.db"
    with ObservationsStore(db) as store:
        store.upsert(_ok_obs(observed_high_f=57))
        store.upsert(_ok_obs(observed_high_f=58))  # corrected
        assert store.count() == 1
        retrieved = store.get(date(2026, 4, 26))
    assert retrieved is not None
    assert retrieved.observed_high_f == 58


def test_store_persists_null_for_missing_temps(tmp_path: Path) -> None:
    """MM → NULL in DB, not 0 or skipped."""
    db = tmp_path / "observations.db"
    with ObservationsStore(db) as store:
        store.upsert(_ok_obs(
            observed_high_f=None, time_of_high=None,
            observed_low_f=42, time_of_low="649 AM",
        ))
        retrieved = store.get(date(2026, 4, 26))
    assert retrieved is not None
    assert retrieved.observed_high_f is None
    assert retrieved.observed_low_f == 42
    # Verify NULL at the SQL level too.
    with sqlite3.connect(db) as conn:
        row = conn.execute(
            "SELECT observed_high_f, observed_low_f FROM observations"
        ).fetchone()
    assert row[0] is None
    assert row[1] == 42


def test_store_creates_table_idempotently(tmp_path: Path) -> None:
    db = tmp_path / "observations.db"
    ObservationsStore(db).close()
    with ObservationsStore(db) as store:
        store.upsert(_ok_obs())
        assert store.get(date(2026, 4, 26)) is not None


# ===== ObservationFetcher (mocked HTTP) =====


def _list_response(product_ids: list[str]) -> dict:
    return {"data": [{"product_id": pid} for pid in product_ids]}


def _make_fetcher(responses: list) -> ObservationFetcher:
    """Build a fetcher whose HTTP client returns `responses` in
    sequence, no actual rate-limit sleep."""
    fixture_text = (_FIXTURES / "clinyc_2026-04-26.txt").read_text()

    def _fake_get(url: str, params: dict | None = None) -> mock.MagicMock:
        nonlocal_idx[0] += 1
        idx = nonlocal_idx[0] - 1
        r = mock.MagicMock(spec=httpx.Response)
        r.raise_for_status = mock.MagicMock()
        if idx >= len(responses):
            r.json.return_value = {"data": []}
            r.text = ""
            return r
        spec = responses[idx]
        if isinstance(spec, dict) and "json" in spec:
            r.json.return_value = spec["json"]
            r.text = ""
        elif isinstance(spec, dict) and "text" in spec:
            r.text = spec["text"]
            r.json.side_effect = ValueError("not json")
        elif spec == "fixture":
            r.text = fixture_text
            r.json.side_effect = ValueError("not json")
        else:
            raise ValueError(f"unknown response spec: {spec!r}")
        return r

    nonlocal_idx = [0]
    client = mock.MagicMock(spec=httpx.Client)
    client.get.side_effect = _fake_get
    fetcher = ObservationFetcher(client=client, rate_limit_sec=0.0)
    return fetcher


def test_fetcher_returns_observation_when_morning_summary_matches() -> None:
    """First lookup on issue_date = target_date + 1 returns 1 product
    whose body's CLIMATE SUMMARY FOR matches target_date."""
    fetcher = _make_fetcher([
        {"json": _list_response(["202604270619-KOKX-CDUS41-CLINYC"])},
        "fixture",  # the body
    ])
    obs = fetcher.fetch_for_date(date(2026, 4, 26))
    assert obs is not None
    assert obs.date == date(2026, 4, 26)
    assert obs.observed_high_f == 57


def test_fetcher_returns_none_when_no_listings() -> None:
    """Both issue_date+1 and issue_date searches return empty."""
    fetcher = _make_fetcher([
        {"json": {"data": []}},
        {"json": {"data": []}},
    ])
    assert fetcher.fetch_for_date(date(2025, 1, 1)) is None


def test_fetcher_falls_back_to_target_date_listings() -> None:
    """If target_date+1 has no CLINYC, also search target_date."""
    fetcher = _make_fetcher([
        # target_date+1 listing → empty
        {"json": {"data": []}},
        # target_date listing → one product
        {"json": _list_response(["202604260619-KOKX-CDUS41-CLINYC"])},
        # body
        "fixture",
    ])
    obs = fetcher.fetch_for_date(date(2026, 4, 26))
    assert obs is not None


def test_fetcher_skips_product_whose_date_does_not_match() -> None:
    """A listed product whose body covers a different date is skipped;
    fetcher continues searching."""
    fetcher = _make_fetcher([
        {"json": _list_response([
            "202604270619-KOKX-CDUS41-CLINYC",
            "202604280619-KOKX-CDUS41-CLINYC",
        ])},
        # First product covers April 25 (wrong)
        {"text": (
            "CLIMATE REPORT\n"
            "...THE CENTRAL PARK NY CLIMATE SUMMARY FOR APRIL 25 2026...\n"
            "TEMPERATURE (F)\n"
            " YESTERDAY\n"
            "  MAXIMUM         60    300 PM  92    2009  66     -6       70\n"
            "  MINIMUM         45    700 AM  31    1919  49     -4       55\n"
        )},
        # Second product covers April 26 (correct)
        "fixture",
    ])
    obs = fetcher.fetch_for_date(date(2026, 4, 26))
    assert obs is not None
    assert obs.date == date(2026, 4, 26)


def test_fetcher_handles_http_error_in_listing() -> None:
    """If listing API raises, returns None gracefully."""
    client = mock.MagicMock(spec=httpx.Client)
    client.get.side_effect = httpx.HTTPError("boom")
    fetcher = ObservationFetcher(client=client, rate_limit_sec=0.0)
    assert fetcher.fetch_for_date(date(2026, 4, 26)) is None


def test_fetcher_handles_http_error_on_text_fetch() -> None:
    """If the by-key fetch fails, fetcher continues and ultimately
    returns None for that date."""
    list_resp = mock.MagicMock(spec=httpx.Response)
    list_resp.raise_for_status = mock.MagicMock()
    list_resp.json.return_value = _list_response(
        ["202604270619-KOKX-CDUS41-CLINYC"]
    )

    text_resp_err = mock.MagicMock()

    call_state = {"calls": 0}

    def _get(url: str, params: dict | None = None) -> mock.MagicMock:
        call_state["calls"] += 1
        if call_state["calls"] == 1:
            return list_resp
        if call_state["calls"] == 2:
            raise httpx.HTTPError("text fetch failed")
        # Fallback path: list again on target_date, return empty.
        empty_resp = mock.MagicMock(spec=httpx.Response)
        empty_resp.raise_for_status = mock.MagicMock()
        empty_resp.json.return_value = {"data": []}
        return empty_resp

    client = mock.MagicMock(spec=httpx.Client)
    client.get.side_effect = _get
    fetcher = ObservationFetcher(client=client, rate_limit_sec=0.0)
    assert fetcher.fetch_for_date(date(2026, 4, 26)) is None


# ===== backfill_dates summary =====


def test_backfill_dates_writes_each_date(tmp_path: Path) -> None:
    db = tmp_path / "observations.db"
    fixture_text = (_FIXTURES / "clinyc_2026-04-26.txt").read_text()

    fake_obs = Observation(
        date=date(2026, 4, 26), station_id="KNYC",
        observed_high_f=57, observed_low_f=42,
        time_of_high="438 PM", time_of_low="649 AM",
        raw_cli_text=fixture_text, fetched_at_ms=1_000_000,
        source="iastate_mesonet_clinyc",
    )

    fetcher = mock.MagicMock(spec=ObservationFetcher)
    # Return the same observation for every call; storage upsert
    # uses the date field as PK so re-using one fixture is fine.
    fetcher.fetch_for_date.side_effect = lambda d: Observation(
        **{**fake_obs.__dict__, "date": d}
    )

    with ObservationsStore(db) as store:
        summary = backfill_dates(
            fetcher=fetcher, store=store,
            start=date(2026, 4, 24), end=date(2026, 4, 26),
            log=logging.getLogger("test"),
        )
    assert summary == {
        "written": 3,
        "skipped_unparseable": 0,
        "failed_no_data": 0,
    }
    with ObservationsStore(db) as store:
        assert store.count() == 3
        assert store.get(date(2026, 4, 25)) is not None


def test_backfill_dates_counts_failures(tmp_path: Path) -> None:
    db = tmp_path / "observations.db"
    fetcher = mock.MagicMock(spec=ObservationFetcher)
    fetcher.fetch_for_date.return_value = None

    with ObservationsStore(db) as store:
        summary = backfill_dates(
            fetcher=fetcher, store=store,
            start=date(2026, 4, 24), end=date(2026, 4, 26),
            log=logging.getLogger("test"),
        )
    assert summary == {
        "written": 0,
        "skipped_unparseable": 0,
        "failed_no_data": 3,
    }


def test_backfill_dates_counts_unparseable_temps(tmp_path: Path) -> None:
    """An observation parsed but with both temps MM is recorded as
    skipped_unparseable, NOT written."""
    db = tmp_path / "observations.db"
    fetcher = mock.MagicMock(spec=ObservationFetcher)
    fetcher.fetch_for_date.return_value = Observation(
        date=date(2026, 4, 26), station_id="KNYC",
        observed_high_f=None, observed_low_f=None,
        time_of_high=None, time_of_low=None,
        raw_cli_text="MM-only report",
        fetched_at_ms=1_000_000, source="test",
    )
    with ObservationsStore(db) as store:
        summary = backfill_dates(
            fetcher=fetcher, store=store,
            start=date(2026, 4, 26), end=date(2026, 4, 26),
            log=logging.getLogger("test"),
        )
    assert summary["skipped_unparseable"] == 1
    assert summary["written"] == 0
