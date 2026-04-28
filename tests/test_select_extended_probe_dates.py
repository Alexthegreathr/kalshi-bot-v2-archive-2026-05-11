"""Tests for scripts/select_extended_probe_dates.py.

The selection logic has three rules (R1 swings, R2 keywords, R3
summer canaries). These tests exercise the small pure-functions that
the SQL-driven selectors rely on, plus a couple of integration cases
on a synthetic observations DB. Determinism is the property we care
about most — same DB in, same picks out.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from scripts import select_extended_probe_dates as s  # noqa: E402


# ===== _build_swing_index =====


def test_build_swing_index_consecutive_days() -> None:
    rows = [
        ("2026-04-23", 73),
        ("2026-04-24", 68),
        ("2026-04-25", 50),  # 18°F drop from 24
        ("2026-04-26", 57),
    ]
    result = s._build_swing_index(rows)
    assert result == [
        ("2026-04-24", 68, 5),   # 73→68 = 5
        ("2026-04-25", 50, 18),  # 68→50 = 18
        ("2026-04-26", 57, 7),   # 50→57 = 7
    ]


def test_build_swing_index_skips_non_consecutive() -> None:
    """A multi-day gap means we cannot compute a meaningful swing —
    the prior-day weather isn't necessarily what the model was
    forecasting from. Skip those entries."""
    rows = [
        ("2026-04-23", 73),
        ("2026-04-25", 50),  # Skipped (gap of 1 day)
        ("2026-04-26", 57),
    ]
    result = s._build_swing_index(rows)
    # 23→25 is a 2-day gap; 25→26 is consecutive
    assert result == [("2026-04-26", 57, 7)]


def test_build_swing_index_handles_empty() -> None:
    assert s._build_swing_index([]) == []


def test_build_swing_index_handles_single_row() -> None:
    assert s._build_swing_index([("2026-04-23", 73)]) == []


# ===== _match_keyword =====


def test_match_keyword_finds_thunderstorm() -> None:
    text = "...WEATHER CONDITIONS...\nTHUNDERSTORM AT 1432Z\n..."
    assert s._match_keyword(text) == "thunderstorm"


def test_match_keyword_case_insensitive() -> None:
    assert s._match_keyword("Sea Breeze at 14Z") == "sea breeze"


def test_match_keyword_no_false_positive_substring() -> None:
    """Generic 'snow' is not in the keyword list, but 'snowfall'
    must NOT match against it indirectly."""
    text = "DAILY SNOWFALL: 0.5 INCHES"
    # No keyword should match — 'snow squall' is in the list but
    # 'snowfall' is not.
    assert s._match_keyword(text) is None


def test_match_keyword_word_boundary_for_listed_terms() -> None:
    """'cold front' should match exactly, not as part of 'old front
    porch' (synthetic edge case)."""
    assert s._match_keyword("a cold front passed at 09Z") == "cold front"


def test_match_keyword_returns_first_match() -> None:
    """When multiple keywords appear, return the first match in the
    keyword list — not the first occurrence in text — so the order is
    deterministic across runs."""
    text = "tornado warning preceded thunderstorm at 14Z"
    # 'thunderstorm' comes first in the keyword tuple
    assert s._match_keyword(text) == "thunderstorm"


def test_match_keyword_empty_input() -> None:
    assert s._match_keyword("") is None


# ===== integration: select against synthetic DB =====


def _make_db(tmp_path: Path) -> Path:
    db = tmp_path / "obs.db"
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE observations (
            date TEXT PRIMARY KEY,
            station_id TEXT NOT NULL,
            observed_high_f INTEGER,
            observed_low_f INTEGER,
            time_of_high TEXT,
            time_of_low TEXT,
            fetched_at_ms INTEGER NOT NULL,
            source TEXT NOT NULL,
            raw_cli_text TEXT NOT NULL
        );
    """)
    conn.commit()
    conn.close()
    return db


def _insert(
    db: Path, *, d: str, high: int, raw: str = "no notable weather"
) -> None:
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO observations VALUES "
            "(?, 'KNYC', ?, ?, NULL, NULL, 1, 'src', ?)",
            (d, high, high - 10, raw),
        )
        conn.commit()


def test_select_r1_picks_largest_swings_in_window(
    tmp_path: Path, caplog,
) -> None:
    import logging
    db = _make_db(tmp_path)
    # Two consecutive-day swings ≥ 15°F; one < 15°F (excluded)
    _insert(db, d="2026-02-10", high=20)
    _insert(db, d="2026-02-11", high=45)  # +25°F — large swing
    _insert(db, d="2026-02-12", high=50)  # +5°F — too small
    _insert(db, d="2026-03-01", high=60)
    _insert(db, d="2026-03-02", high=42)  # -18°F — large swing
    with sqlite3.connect(db) as conn:
        picks = s.select_r1_swings(
            conn, target=10, log=logging.getLogger("test"),
        )
    dates = [p.date for p in picks]
    # Both eligible swings are picked; sub-15 swing is skipped.
    assert "2026-02-11" in dates
    assert "2026-03-02" in dates
    assert "2026-02-12" not in dates
    # Order: largest swing first (25°F before 18°F)
    assert dates[0] == "2026-02-11"
    assert dates[1] == "2026-03-02"


def test_select_r1_skips_already_probed(
    tmp_path: Path,
) -> None:
    """Dates in the original 7-date probe must not be re-selected."""
    import logging
    db = _make_db(tmp_path)
    _insert(db, d="2026-04-24", high=68)
    _insert(db, d="2026-04-25", high=50)  # Already in original probe
    with sqlite3.connect(db) as conn:
        picks = s.select_r1_swings(
            conn, target=10, log=logging.getLogger("test"),
        )
    assert "2026-04-25" not in {p.date for p in picks}


def test_select_r2_finds_keyword_dates(
    tmp_path: Path,
) -> None:
    import logging
    db = _make_db(tmp_path)
    _insert(db, d="2026-02-01", high=30, raw="quiet day")
    _insert(db, d="2026-02-02", high=40,
            raw="thunderstorm activity 1430Z")
    _insert(db, d="2026-02-03", high=35, raw="sea breeze 16Z")
    with sqlite3.connect(db) as conn:
        picks = s.select_r2_keywords(
            conn, target=5, exclude_dates=set(),
            log=logging.getLogger("test"),
        )
    assert {p.date for p in picks} == {"2026-02-02", "2026-02-03"}


def test_select_r2_excludes_dates() -> None:
    """Dates in exclude_dates must not be picked even if they have a
    keyword hit."""
    import logging
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(Path(td))
        _insert(db, d="2026-02-02", high=40,
                raw="thunderstorm activity")
        _insert(db, d="2026-02-03", high=35, raw="sea breeze")
        with sqlite3.connect(db) as conn:
            picks = s.select_r2_keywords(
                conn, target=5, exclude_dates={"2026-02-02"},
                log=logging.getLogger("test"),
            )
        assert {p.date for p in picks} == {"2026-02-03"}


def test_select_r3_picks_hottest_and_coolest(
    tmp_path: Path,
) -> None:
    import logging
    db = _make_db(tmp_path)
    _insert(db, d="2025-06-15", high=75)
    _insert(db, d="2025-07-15", high=98)  # hottest
    _insert(db, d="2025-08-15", high=68)  # coolest
    with sqlite3.connect(db) as conn:
        picks = s.select_r3_summer(
            conn, target=10, exclude_dates=set(),
            log=logging.getLogger("test"),
        )
    dates = {p.date for p in picks}
    assert "2025-07-15" in dates  # hottest
    assert "2025-08-15" in dates  # coolest
