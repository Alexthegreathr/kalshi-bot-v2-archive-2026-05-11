"""Minimal Protocol for the user-stream runner the main loop depends on.

The production runner is ``kalshi_bot.user_stream.UserStreamCollector``;
``run_bot.py`` constructs one with the executor's callbacks wired in.

Defining the dependency as a Protocol lets ``run_bot_main_loop`` accept
a real UserStreamCollector OR a test-only fake without coupling the
loop to the real WebSocket type.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class UserStreamRunner(Protocol):
    """Anything with an async ``run()`` coroutine that consumes the
    user-private WebSocket and forwards events to the executor.

    The real implementation
    (``kalshi_bot.user_stream.UserStreamCollector``) takes the
    executor's ``on_fill`` / ``on_order_update`` / ``on_control``
    methods as callbacks and runs forever until cancelled.

    For tests, a fake that returns immediately or sleeps until
    cancellation is enough.
    """

    async def run(self) -> None: ...


__all__ = ["UserStreamRunner"]
