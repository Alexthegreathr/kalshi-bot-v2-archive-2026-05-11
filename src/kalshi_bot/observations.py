"""NYC daily high/low temperature observation backfill.

Pulls authoritative observed daily-extreme temperatures for Central
Park, NY from Iowa State Mesonet's archive of NWS-NY/Upton (KOKX) text
products. The product is **CLINYC** (Climate Report, NYC), which is
the same source that drove yesterday's manual settlement verification
(see RUNBOOK.md "Settlement-day price discovery" appendix).

## Source

Iowa State University Iowa Environmental Mesonet (IEM) archives every
NWS text product. We use two of their API endpoints:

  - List CLINYC products issued on a calendar date::

        GET /api/1/nws/afos/list.json?cccc=KOKX&pil=CLINYC&date=YYYY-MM-DD

    Returns ``{"data": [{"product_id": "YYYYMMDDHHMM-CCCC-NNNXXX-AAAEEE",
    "entered": "ISO ts", ...}, ...]}``.

  - Fetch a product by ID (returns the raw text body)::

        GET /api/1/nwstext/{product_id}

  These endpoints have no key, no daily quota that we'll hit at the
  scale of one-row-per-day backfills, and are the canonical NWS
  archive used by NOAA-internal tooling.

## CLINYC structure

NWS issues CLINYC twice a day for KOKX:

  - **Morning summary** (~02:19 EDT / 06:19 UTC): covers the
    PRIOR day's complete observations. This is what we want for
    a settled-day backfill.
  - **Afternoon update** (~16:00–17:00 EDT): covers "today as of
    XPM local time". The day is still in progress; we ignore this
    for backfill purposes.

Both issuances appear in ``list.json`` for the issuance calendar date,
so we fetch ALL issuances on ``target_date + 1`` and pick the one
whose body parses with ``CLIMATE SUMMARY FOR <month> <target_date>``.

## Parser invariants

The CLI text format is fixed-width-ish; we parse line-by-line with
small regexes anchored on the literal labels ``MAXIMUM`` and
``MINIMUM``. ``MM`` (NWS missing-value sentinel) is mapped to
``None``. Times are kept as the literal ``"DDDM AM/PM"`` string from
the report so the operator's spot-check sees exactly what NWS
published.

## Storage

``data/observations_<env>.db`` holds one row per (``date``,
``station_id``) pair. ``raw_cli_text`` is preserved so we can
re-parse later if the parser turns out to be wrong on edge cases —
an explicit guard against silent parse drift.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import time as _time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Final

import httpx


_LIST_URL: Final[str] = (
    "https://mesonet.agron.iastate.edu/api/1/nws/afos/list.json"
)
_FETCH_URL_TEMPLATE: Final[str] = (
    "https://mesonet.agron.iastate.edu/api/1/nwstext/{product_id}"
)

_DEFAULT_USER_AGENT: Final[str] = (
    "kalshi-bot-observation-backfill alexanderyro@icloud.com"
)
_DEFAULT_TIMEOUT_SEC: Final[float] = 30.0

# Iowa State asks for ≤ 1 request per ≥ 1.5s on their public APIs.
# We use 2.0s to leave headroom and run two requests per backfilled date
# (list + fetch).
DEFAULT_RATE_LIMIT_SEC: Final[float] = 2.0

_MONTHS: Final[dict[str, int]] = {
    "JANUARY": 1, "FEBRUARY": 2, "MARCH": 3, "APRIL": 4,
    "MAY": 5, "JUNE": 6, "JULY": 7, "AUGUST": 8,
    "SEPTEMBER": 9, "OCTOBER": 10, "NOVEMBER": 11, "DECEMBER": 12,
}

# CCCC (issuing center) and PIL for our target product.
_CCCC: Final[str] = "KOKX"  # NWS New York/Upton, NY
_PIL: Final[str] = "CLINYC"  # Climate Report, NYC (Central Park)
_STATION_ID: Final[str] = "KNYC"  # Central Park observing station
_SOURCE: Final[str] = "iastate_mesonet_clinyc"


# ===== value type =====


@dataclass(frozen=True)
class Observation:
    """One day's observed daily-extreme temperatures.

    ``observed_high_f`` and ``observed_low_f`` are integer °F or
    ``None`` if the report had ``MM`` (missing). Times are the
    literal "DDDM AM/PM" strings from the report (e.g., "438 PM").

    ``raw_cli_text`` is the unparsed body, preserved so we can
    re-parse later if our parser turns out to be wrong on edge cases.
    """

    date: date
    station_id: str
    observed_high_f: int | None
    observed_low_f: int | None
    time_of_high: str | None
    time_of_low: str | None
    raw_cli_text: str
    fetched_at_ms: int
    source: str


# ===== parser =====


def parse_clinyc(text: str) -> Observation | None:
    """Parse a CLINYC text body into an ``Observation``.

    Returns ``None`` if:
      - The climate-summary date can't be located.
      - The summary covers a "today as of XPM" partial day (afternoon
        update). We only want the complete prior-day morning summary.
      - Both temperature fields are missing (likely malformed).

    The caller is responsible for setting ``fetched_at_ms``; this
    function stamps it from the current UTC clock for convenience.
    """
    obs_date = _parse_summary_date(text)
    if obs_date is None:
        return None
    if _is_partial_day_update(text):
        return None
    high_value, time_high = _parse_temp_line(text, "MAXIMUM")
    low_value, time_low = _parse_temp_line(text, "MINIMUM")
    if high_value is None and low_value is None:
        return None
    return Observation(
        date=obs_date,
        station_id=_STATION_ID,
        observed_high_f=high_value,
        observed_low_f=low_value,
        time_of_high=time_high,
        time_of_low=time_low,
        raw_cli_text=text,
        fetched_at_ms=int(datetime.now(timezone.utc).timestamp() * 1000),
        source=_SOURCE,
    )


_DATE_RE: Final[re.Pattern[str]] = re.compile(
    r"CLIMATE\s+SUMMARY\s+FOR\s+(\w+)\s+(\d+)\s+(\d{4})",
    re.IGNORECASE,
)


def _parse_summary_date(text: str) -> date | None:
    m = _DATE_RE.search(text)
    if not m:
        return None
    month_name = m.group(1).upper()
    if month_name not in _MONTHS:
        return None
    try:
        return date(
            year=int(m.group(3)),
            month=_MONTHS[month_name],
            day=int(m.group(2)),
        )
    except (TypeError, ValueError):
        return None


def _is_partial_day_update(text: str) -> bool:
    """Afternoon CLINYC updates carry a 'VALID TODAY AS OF XXXX PM' line.

    Those reports cover an in-progress day with the day's actual high
    not yet known. Skip them — we only want the morning summary that
    covers the complete prior day.
    """
    return bool(re.search(r"VALID\s+TODAY\s+AS\s+OF", text, re.IGNORECASE))


def _parse_temp_line(
    text: str, label: str
) -> tuple[int | None, str | None]:
    """Parse the MAXIMUM or MINIMUM line of the temperature section.

    Format example::

      MAXIMUM         57    438 PM  92    2009  66     -9       74

    Tokens after the label: ``[obs_value, time_part1, AM/PM,
    record_value, record_year, normal, departure, last_year]``. With
    missing values the layout is ``[MM, MM, MM, MM, MM, MM, MM]``.
    """
    pattern = re.compile(
        r"^\s+" + re.escape(label) + r"\s+(.+)$", re.MULTILINE,
    )
    m = pattern.search(text)
    if not m:
        return (None, None)
    tokens = m.group(1).split()
    if not tokens:
        return (None, None)
    val_token = tokens[0]
    val: int | None
    if val_token == "MM":
        val = None
    else:
        try:
            val = int(val_token)
        except ValueError:
            val = None
    time_str: str | None = None
    if len(tokens) >= 2 and tokens[1] != "MM":
        if len(tokens) >= 3 and tokens[2] in ("AM", "PM"):
            time_str = f"{tokens[1]} {tokens[2]}"
    return (val, time_str)


# ===== HTTP fetcher =====


class ObservationFetcher:
    """Fetches and parses CLINYC for arbitrary dates.

    Wraps an ``httpx.Client`` so the two-step (list + fetch) flow
    shares a connection. The instance enforces the configured
    rate-limit between successive HTTP calls.
    """

    def __init__(
        self,
        *,
        client: httpx.Client | None = None,
        rate_limit_sec: float = DEFAULT_RATE_LIMIT_SEC,
    ) -> None:
        self._own_client = client is None
        self._client: httpx.Client = client or httpx.Client(
            timeout=_DEFAULT_TIMEOUT_SEC,
            headers={"User-Agent": _DEFAULT_USER_AGENT},
        )
        self._rate_limit_sec = rate_limit_sec
        self._last_request_at: float = 0.0

    def close(self) -> None:
        if self._own_client:
            self._client.close()

    def __enter__(self) -> "ObservationFetcher":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def fetch_for_date(self, target_date: date) -> Observation | None:
        """Return the parsed Observation for ``target_date``, or
        ``None`` if no usable CLINYC could be retrieved.

        The lookup walks the CLINYC issuances on ``target_date + 1``
        (when the morning summary lands) AND ``target_date`` itself
        (defensive: extremely-late-night issuances have been observed
        in archived data). Returns the first product whose parsed
        climate-summary date equals ``target_date``.
        """
        for issue_date in (target_date + timedelta(days=1), target_date):
            for product_id in self._list_clinyc(issue_date):
                text = self._fetch_text(product_id)
                if text is None:
                    continue
                obs = parse_clinyc(text)
                if obs is not None and obs.date == target_date:
                    return obs
        return None

    # ----- helpers -----

    def _rate_limit(self) -> None:
        now = _time.monotonic()
        wait = self._rate_limit_sec - (now - self._last_request_at)
        if wait > 0:
            _time.sleep(wait)
        self._last_request_at = _time.monotonic()

    def _list_clinyc(self, issue_date: date) -> list[str]:
        """Return product_ids of CLINYC issuances on ``issue_date``."""
        self._rate_limit()
        try:
            resp = self._client.get(
                _LIST_URL,
                params={
                    "cccc": _CCCC,
                    "pil": _PIL,
                    "date": issue_date.isoformat(),
                },
            )
            resp.raise_for_status()
        except httpx.HTTPError:
            return []
        try:
            data = resp.json()
        except ValueError:
            return []
        rows = data.get("data") or []
        return [
            str(r["product_id"]) for r in rows if r.get("product_id")
        ]

    def _fetch_text(self, product_id: str) -> str | None:
        self._rate_limit()
        try:
            resp = self._client.get(
                _FETCH_URL_TEMPLATE.format(product_id=product_id),
            )
            resp.raise_for_status()
        except httpx.HTTPError:
            return None
        return resp.text


# ===== storage =====


_VALID_ENVS: Final[frozenset[str]] = frozenset({"prod", "demo"})

_CREATE_TABLE_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS observations (
    date           TEXT PRIMARY KEY,
    station_id     TEXT NOT NULL,
    observed_high_f INTEGER,
    observed_low_f  INTEGER,
    time_of_high   TEXT,
    time_of_low    TEXT,
    fetched_at_ms  INTEGER NOT NULL,
    source         TEXT NOT NULL,
    raw_cli_text   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_observations_date ON observations(date);
"""


def observations_db_path(*, data_dir: Path, env: str) -> Path:
    if env not in _VALID_ENVS:
        raise ValueError(f"invalid env: {env!r}")
    return data_dir / f"observations_{env}.db"


class ObservationsStore:
    """SQLite-backed cache of NWS daily-extreme observations."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.executescript(_CREATE_TABLE_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "ObservationsStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def upsert(self, obs: Observation) -> None:
        """Insert or replace an observation. Idempotent."""
        self._conn.execute(
            "INSERT OR REPLACE INTO observations"
            "(date, station_id, observed_high_f, observed_low_f, "
            " time_of_high, time_of_low, fetched_at_ms, source, "
            " raw_cli_text) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                obs.date.isoformat(),
                obs.station_id,
                obs.observed_high_f,
                obs.observed_low_f,
                obs.time_of_high,
                obs.time_of_low,
                obs.fetched_at_ms,
                obs.source,
                obs.raw_cli_text,
            ),
        )
        self._conn.commit()

    def get(self, target_date: date) -> Observation | None:
        row = self._conn.execute(
            "SELECT date, station_id, observed_high_f, observed_low_f, "
            "time_of_high, time_of_low, fetched_at_ms, source, "
            "raw_cli_text FROM observations WHERE date = ?",
            (target_date.isoformat(),),
        ).fetchone()
        if row is None:
            return None
        return Observation(
            date=date.fromisoformat(str(row[0])),
            station_id=str(row[1]),
            observed_high_f=row[2],
            observed_low_f=row[3],
            time_of_high=row[4],
            time_of_low=row[5],
            fetched_at_ms=int(row[6]),
            source=str(row[7]),
            raw_cli_text=str(row[8]),
        )

    def count(self) -> int:
        return int(
            self._conn.execute(
                "SELECT COUNT(*) FROM observations"
            ).fetchone()[0]
        )


# ===== convenience =====


def backfill_dates(
    *,
    fetcher: ObservationFetcher,
    store: ObservationsStore,
    start: date,
    end: date,
    log: logging.Logger,
) -> dict[str, Any]:
    """Walk every date in ``[start, end]`` inclusive; fetch + store.

    Idempotent: if a date already has a row, fetches and overwrites
    (re-running is safe and pulls fresh data if the source is updated).

    Returns a summary dict with counts of written/skipped/failed.
    """
    written = 0
    skipped_unparseable = 0
    failed_no_data = 0
    cur = start
    while cur <= end:
        obs = fetcher.fetch_for_date(cur)
        if obs is None:
            log.warning(
                "backfill_observations: %s — no usable CLINYC "
                "(parse failure or no data)", cur,
            )
            failed_no_data += 1
        elif obs.observed_high_f is None and obs.observed_low_f is None:
            log.warning(
                "backfill_observations: %s — both temps MM "
                "(skipping)", cur,
            )
            skipped_unparseable += 1
        else:
            store.upsert(obs)
            log.info(
                "backfill_observations: %s — high=%s low=%s",
                cur,
                obs.observed_high_f if obs.observed_high_f is not None else "MM",
                obs.observed_low_f if obs.observed_low_f is not None else "MM",
            )
            written += 1
        cur += timedelta(days=1)
    return {
        "written": written,
        "skipped_unparseable": skipped_unparseable,
        "failed_no_data": failed_no_data,
    }
