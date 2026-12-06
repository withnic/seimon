"""Clock protocol and system clock implementation."""

from datetime import datetime
from typing import Protocol


class Clock(Protocol):
    """Abstraction over wall-clock time for deterministic testing."""

    def now_iso(self) -> str:
        """Return the current local timestamp formatted as ISO-8601 seconds."""
        ...


class SystemClock:
    """Default clock implementation backed by the system local timezone."""

    def now_iso(self) -> str:
        """Return current local ISO-8601 timestamp with timezone offset."""
        return datetime.now().astimezone().isoformat(timespec="seconds")
