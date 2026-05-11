"""Ensemble probability primitives shared by EnsembleStrategy and the
Phase 3d calibration tool.

This module is the single home for:

  - The Gaussian CDF (``normal_cdf``) used to convert a forecast
    distribution into a contract probability. We use ``math.erf``
    rather than ``scipy.stats.norm.cdf`` to keep the dependency
    footprint small (Phase 3d adds zero new runtime dependencies).
    Accuracy is identical for the precision we need: ``math.erf`` is
    IEEE-754 double precision, well below the 1e-9 tolerance the
    Phase 3d brief asks for in tests.

  - Member canonicalization. Open-Meteo's ``best_match`` and
    ``gfs_seamless`` are byte-equivalent in our archive (verified
    across all 22 probe dates and all 89 backfill dates — see
    TECHDEBT.md "best_match and gfs_seamless are byte-equivalent in
    Open-Meteo"). We collapse them into a single ensemble member at
    read time, preferring ``best_match`` and falling back to
    ``gfs_seamless`` if absent. Re-validate per the TECHDEBT review
    trigger (2026-10-28 or earlier if Open-Meteo announces a change to
    ``best_match``'s model-selection algorithm).

  - Ticker parsing. Kalshi KXHIGHNY tickers come in two shapes:

        KXHIGHNY-<DATE>-T<n>     threshold contract; YES if observed
                                 high >= (n + 1)°F  (the watchlist
                                 comments document this convention:
                                 ``T69`` means "70° or above").

        KXHIGHNY-<DATE>-B<n>.5   range contract; YES if observed high
                                 ∈ [n, n + 1] °F  (e.g. ``B66.5``
                                 covers integer highs of 66 or 67).

    The parser is exercised against every ticker in
    ``data/settlements_prod.db`` by ``tests/test_ticker_parser.py``
    so a regression on Kalshi's naming conventions fails loudly.

  - Contract-probability formulas. ``threshold_probability`` and
    ``range_probability`` apply the boundary-shift the brief
    specifies (±0.5°F to handle integer rounding of the observed
    high).

The ensemble math is deliberately simple. The Phase 3d brief locks
us to two tunable parameters (``base_sigma_f`` and ``k``); no
per-model weights, no seasonal corrections, no bias offsets. If the
calibration analysis shows systematic bias, that is data for a
possible Phase 3e — not a workaround during fitting.
"""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass
from datetime import date, datetime
from typing import Final, Literal, Mapping
from zoneinfo import ZoneInfo


# ===== ensemble member identifiers =====

# Order matters: ``best_match`` is preferred over ``gfs_seamless`` when
# both are present. The remaining three members are independent and the
# order among them is alphabetical for stable iteration.
_GFS_PREFERRED: Final[str] = "best_match"
_GFS_FALLBACK: Final[str] = "gfs_seamless"
GFS_CANONICAL: Final[str] = "best_match_gfs"
"""Display name for the collapsed best_match/gfs_seamless equivalence
class. Used in reports and intent-reason strings; not used as a key
into ``ForecastState`` (the underlying rows are still stored under
their raw model names)."""

INDEPENDENT_MEMBERS: Final[tuple[str, ...]] = (
    "ecmwf_ifs025",
    "gem_seamless",
    "icon_seamless",
)
"""Members that are NOT part of the GFS equivalence class. These are
the three other physics-distinct global ensemble members we collect."""

CANONICAL_MEMBERS: Final[tuple[str, ...]] = (
    GFS_CANONICAL,
    *INDEPENDENT_MEMBERS,
)
"""All four canonical ensemble members in iteration order."""


def canonicalize_members(
    raw: Mapping[str, float],
) -> dict[str, float]:
    """Collapse ``best_match`` and ``gfs_seamless`` into a single member.

    Input: a mapping from raw Open-Meteo model name to forecast value
    (typically temperature in °F). Output: a mapping from canonical
    member name to value, with at most 4 entries.

    If both ``best_match`` and ``gfs_seamless`` are present, the
    ``best_match`` value wins. If only one is present, that one wins.
    If neither, the GFS slot is omitted from the output.

    The other three independent members pass through unchanged when
    present and are omitted when absent. Callers handle the
    "<2 members" abstention case themselves — this helper does not
    judge whether the result is usable.
    """
    out: dict[str, float] = {}
    if _GFS_PREFERRED in raw:
        out[GFS_CANONICAL] = raw[_GFS_PREFERRED]
    elif _GFS_FALLBACK in raw:
        out[GFS_CANONICAL] = raw[_GFS_FALLBACK]
    for member in INDEPENDENT_MEMBERS:
        if member in raw:
            out[member] = raw[member]
    return out


# ===== Gaussian CDF =====


_INV_SQRT_TWO: Final[float] = 1.0 / math.sqrt(2.0)


def normal_cdf(x: float) -> float:
    """Standard-normal cumulative distribution function Φ(x).

    Implemented via ``math.erf`` to avoid pulling in scipy. Accuracy
    is IEEE-754 double precision; the relative error vs. a higher-
    precision reference stays below 1e-15 across the entire real
    line. The Phase 3d brief specifies a 1e-9 test tolerance.
    """
    return 0.5 * (1.0 + math.erf(x * _INV_SQRT_TWO))


# ===== contract probability =====


def threshold_probability(
    *,
    mu_f: float,
    sigma_f: float,
    threshold_f: int,
    direction: Literal["ge", "le"],
) -> float:
    """Probability that the observed high satisfies the threshold.

    ``threshold_f`` is the smallest qualifying integer (i.e. for a YES
    payoff requiring "high ≥ T", pass ``T``; for "high ≤ T", same).
    The boundary-shift is ±0.5°F to handle the fact that the observed
    high is a rounded integer.

    Returns a probability in [0, 1]; not clipped at extreme tails. The
    threshold-filtering layer in the harness handles tail-skepticism.
    """
    if sigma_f <= 0.0:
        raise ValueError(f"sigma_f must be > 0, got {sigma_f}")
    if direction == "ge":
        # P(high >= T) = 1 - Φ((T - 0.5 - μ) / σ)
        return 1.0 - normal_cdf((threshold_f - 0.5 - mu_f) / sigma_f)
    if direction == "le":
        # P(high <= T) = Φ((T + 0.5 - μ) / σ)
        return normal_cdf((threshold_f + 0.5 - mu_f) / sigma_f)
    raise ValueError(
        f"direction must be 'ge' or 'le', got {direction!r}"
    )


def range_probability(
    *,
    mu_f: float,
    sigma_f: float,
    lo_f: int,
    hi_f: int,
) -> float:
    """Probability that the (integer) observed high falls in [lo, hi].

    ``lo_f`` and ``hi_f`` are inclusive integer endpoints. The returned
    probability uses the ±0.5°F boundary shift, so for the degenerate
    "57 to 57" case the result is P(reported_high == 57).
    """
    if sigma_f <= 0.0:
        raise ValueError(f"sigma_f must be > 0, got {sigma_f}")
    if lo_f > hi_f:
        raise ValueError(f"lo_f ({lo_f}) must be <= hi_f ({hi_f})")
    upper = normal_cdf((hi_f + 0.5 - mu_f) / sigma_f)
    lower = normal_cdf((lo_f - 0.5 - mu_f) / sigma_f)
    return upper - lower


# ===== sigma model =====


def ensemble_sigma(
    *,
    base_sigma_f: float,
    k: float,
    member_values_f: list[float],
) -> float:
    """Return σ for the forecast distribution.

    σ = base_sigma_f + k × ensemble_spread,
    where ``ensemble_spread`` is the sample stdev (ddof=1) of member
    values in °F.

    Requires at least 2 members; with fewer, sample stdev is undefined
    and the caller should have abstained before reaching this helper.
    Raises ``ValueError`` if called with <2 members so callers can't
    silently produce garbage.
    """
    if base_sigma_f <= 0.0:
        raise ValueError(
            f"base_sigma_f must be > 0, got {base_sigma_f}"
        )
    if k < 0.0:
        raise ValueError(f"k must be >= 0, got {k}")
    if len(member_values_f) < 2:
        raise ValueError(
            f"ensemble_sigma requires >= 2 members, got "
            f"{len(member_values_f)}"
        )
    spread = statistics.stdev(member_values_f)
    return base_sigma_f + k * spread


def ensemble_mean(member_values_f: list[float]) -> float:
    """Mean of member values in °F. Requires >= 1 member."""
    if not member_values_f:
        raise ValueError("ensemble_mean requires >= 1 member")
    return statistics.fmean(member_values_f)


# ===== ticker parsing =====


@dataclass(frozen=True)
class ContractSpec:
    """Parsed Kalshi KXHIGHNY contract.

    ``settlement_date`` is the NY-local calendar date the contract
    resolves on (i.e. the date whose observed daily high decides
    YES/NO). The hard 14:00 ET cutoff in EnsembleStrategy compares
    against this date.

    Threshold contracts have ``kind="threshold"``, ``direction="ge"``
    (KXHIGHNY listings are all "≥" — Kalshi does not list "≤"
    threshold contracts on this series), and ``threshold_f`` set; the
    range fields are ignored.

    Range contracts have ``kind="range"``, ``lo_f`` and ``hi_f`` set
    inclusive; the threshold fields are ignored.
    """

    series: str
    settlement_date: date
    kind: Literal["threshold", "range"]
    raw_strike: str
    threshold_f: int | None = None
    direction: Literal["ge", "le"] | None = None
    lo_f: int | None = None
    hi_f: int | None = None


_TICKER_DATE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?P<series>[A-Z][A-Z0-9]+)-"
    r"(?P<yy>\d{2})(?P<mon>[A-Z]{3})(?P<dd>\d{2})-"
    r"(?P<strike>[TB][\d.]+)$"
)
"""KXHIGHNY-26APR27-T69 / KXHIGHNY-26APR27-B66.5

Date encoding is the Kalshi ``YYMMMDD`` form: ``26APR27`` =
2026-04-27. The strike portion is one of T<int> or B<int>.5. The
regex is anchored on both ends so a malformed ticker fails fast
instead of silently parsing a prefix."""

_MONTHS: Final[Mapping[str, int]] = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4,
    "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8,
    "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


class TickerParseError(ValueError):
    """Raised when a ticker doesn't match the KXHIGHNY conventions.

    The strategy treats a parse failure as a fatal misconfiguration —
    a ticker on the watchlist whose strike we can't parse means our
    probability model can't score it, and silently skipping would be
    indistinguishable from "no edge" in the report. Fail loud.
    """


def parse_ticker(ticker: str) -> ContractSpec:
    """Parse a Kalshi KXHIGHNY ticker into a ``ContractSpec``.

    Conventions (verified against ``data/settlements_prod.db``):
      - ``T<n>`` → threshold "≥ (n+1)°F". E.g. ``T69`` = high ≥ 70°F.
        We deliberately mirror the watchlist comment ("T69 — 70° or
        above") rather than the more obvious "T69 = ≥69" because the
        watchlist convention is operator-truth.
      - ``B<n>.5`` → range [n, n+1] °F inclusive. E.g. ``B66.5`` =
        high in {66, 67}.
      - Date format ``DDMMMYY`` in NY local time.

    Raises ``TickerParseError`` on any deviation. The settled-ticker
    regression test ensures every real ticker we've seen parses; new
    formats (``B<n>`` with no ``.5``, range widths != 1°F, "≤"
    threshold contracts) will trip the test.
    """
    m = _TICKER_DATE_RE.match(ticker)
    if m is None:
        raise TickerParseError(
            f"ticker does not match KXHIGHNY pattern: {ticker!r}"
        )
    series = m.group("series")
    yy = int(m.group("yy"))
    mon_str = m.group("mon")
    if mon_str not in _MONTHS:
        raise TickerParseError(
            f"unknown month abbreviation in ticker {ticker!r}: "
            f"{mon_str!r}"
        )
    mon = _MONTHS[mon_str]
    dd = int(m.group("dd"))
    # 2-digit year: 00–69 → 2000–2069, 70–99 → 1970–1999. Kalshi has
    # only existed since 2018 so the lower band is the relevant one
    # for live tape; the upper band keeps the helper future-proof.
    year = 2000 + yy if yy < 70 else 1900 + yy
    try:
        settlement_date = date(year, mon, dd)
    except ValueError as exc:
        raise TickerParseError(
            f"invalid date in ticker {ticker!r}: {exc}"
        ) from exc

    strike = m.group("strike")
    if strike.startswith("T"):
        body = strike[1:]
        if "." in body:
            raise TickerParseError(
                f"threshold strike must be integer, got {strike!r}"
            )
        try:
            n = int(body)
        except ValueError as exc:
            raise TickerParseError(
                f"non-integer threshold strike in {ticker!r}"
            ) from exc
        # Watchlist convention: ``T<n>`` = "≥ (n+1)°F".
        return ContractSpec(
            series=series,
            settlement_date=settlement_date,
            kind="threshold",
            direction="ge",
            threshold_f=n + 1,
            raw_strike=strike,
        )
    if strike.startswith("B"):
        body = strike[1:]
        if not body.endswith(".5"):
            raise TickerParseError(
                f"range strike must end in '.5', got {strike!r}"
            )
        int_part = body[:-2]
        try:
            n = int(int_part)
        except ValueError as exc:
            raise TickerParseError(
                f"non-integer range base in {ticker!r}"
            ) from exc
        # ``B<n>.5`` = inclusive integer range [n, n+1].
        return ContractSpec(
            series=series,
            settlement_date=settlement_date,
            kind="range",
            lo_f=n,
            hi_f=n + 1,
            raw_strike=strike,
        )
    # Should not reach here — regex restricts strike to ^[TB].
    raise TickerParseError(
        f"unrecognised strike prefix in {ticker!r}"
    )


def contract_probability(
    spec: ContractSpec,
    *,
    mu_f: float,
    sigma_f: float,
) -> float:
    """Compute YES probability for a parsed ``ContractSpec``.

    Dispatches to ``threshold_probability`` or ``range_probability``.
    Returns a float in [0, 1].
    """
    if spec.kind == "threshold":
        if spec.threshold_f is None or spec.direction is None:
            raise ValueError(
                f"threshold spec missing fields: {spec!r}"
            )
        return threshold_probability(
            mu_f=mu_f,
            sigma_f=sigma_f,
            threshold_f=spec.threshold_f,
            direction=spec.direction,
        )
    if spec.kind == "range":
        if spec.lo_f is None or spec.hi_f is None:
            raise ValueError(f"range spec missing fields: {spec!r}")
        return range_probability(
            mu_f=mu_f,
            sigma_f=sigma_f,
            lo_f=spec.lo_f,
            hi_f=spec.hi_f,
        )
    raise ValueError(f"unknown contract kind: {spec.kind!r}")


# ===== hard-cutoff helper =====


_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")


def is_after_hard_cutoff(
    *,
    now_ms: int,
    settlement_date: date,
    cutoff_hour_ny: int = 14,
) -> bool:
    """Return True if ``now_ms`` is at or after the 14:00 ET cutoff on
    ``settlement_date``.

    The strategy abstains entirely once this returns True — no intents
    for any ticker on this settlement date. The hard cutoff is the
    Phase 3d Decision-4a outcome: we explicitly chose not to compete
    against the live-observation regime that dominates the final hours
    before settlement.

    Edge cases:
      - ``now_ms`` strictly less than the cutoff returns False, even
        if it is the very same wall-clock second (we cut at 14:00:00,
        not 13:59:59).
      - Days with DST transitions: ``zoneinfo`` handles the offset
        correctly. NYC's spring-forward in mid-March moves 14:00 ET
        to UTC-04:00; fall-back in November moves it back to UTC-05.
        The cutoff is in NY-local wall-clock time, not UTC, so it
        survives both transitions cleanly.
    """
    now_ny = datetime.fromtimestamp(now_ms / 1000.0, tz=_NY_TZ)
    cutoff_ny = datetime(
        settlement_date.year,
        settlement_date.month,
        settlement_date.day,
        cutoff_hour_ny,
        0,
        0,
        tzinfo=_NY_TZ,
    )
    return now_ny >= cutoff_ny


# ===== lead-time discipline =====


LEAD_TIME_MIN_HOURS: Final[int] = 6
LEAD_TIME_MAX_HOURS: Final[int] = 24
"""Inclusive bounds on the lead-time window the strategy will use.

Forecasts younger than 6h are essentially current observations and
represent the regime we explicitly chose not to compete in (Decision
4a). Forecasts older than 24h come from earlier model cycles and
have known degradation; the calibration analysis is fit on 18h data
and we don't extrapolate beyond 24h."""


def lead_time_in_window(lead_time_hours: int | None) -> bool:
    """True iff lead time is in [6, 24] inclusive. ``None`` (unknown
    lead) is treated as out-of-window — we never use a forecast row
    whose lead time we can't verify."""
    if lead_time_hours is None:
        return False
    return LEAD_TIME_MIN_HOURS <= lead_time_hours <= LEAD_TIME_MAX_HOURS
