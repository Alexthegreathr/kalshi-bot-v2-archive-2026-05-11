"""Shared signal-to-stop-reason mapping for collectors.

Both `scripts/collect.py` and `scripts/collect_forecasts.py` finalise
their `runs` row with a `stop_reason` string when the process exits.
Operators query both DBs and expect identical naming on graceful
shutdown ('sigterm'/'sigint'), so the mapping lives in one place.
"""

from __future__ import annotations

import signal as _signal


def signal_stop_reason(signum: int) -> str:
    """Map a POSIX signal number to its lowercase name (e.g. 15 -> 'sigterm').

    Used by both collectors to record a consistent `stop_reason` on
    graceful shutdown. Falls back to 'signal_<n>' for signals without
    a recognised name (should not happen in practice — kept defensive).
    """
    try:
        return _signal.Signals(signum).name.lower()
    except ValueError:
        return f"signal_{signum}"
