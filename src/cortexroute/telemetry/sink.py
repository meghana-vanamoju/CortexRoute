"""Bounded in-memory telemetry sink with oldest-first eviction."""

from __future__ import annotations

from collections import deque
from typing import Literal

from cortexroute.telemetry.records import TelemetryRecord

DEFAULT_TELEMETRY_CAPACITY = 1_000
MAX_TELEMETRY_CAPACITY = 100_000


class InMemoryTelemetrySink:
    """Process-local telemetry buffer; never persists or emits content.

    The capacity is fixed at construction. When full, the oldest record is
    evicted first. ``emit`` returns ``False`` on invalid input or internal
    failure and never raises a validation detail to the caller.
    """

    def __init__(
        self,
        capacity: int = DEFAULT_TELEMETRY_CAPACITY,
        eviction_policy: Literal["oldest"] = "oldest",
    ) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError("capacity must be an integer")
        if not 1 <= capacity <= MAX_TELEMETRY_CAPACITY:
            raise ValueError("capacity is out of range")
        if eviction_policy != "oldest":
            raise ValueError("unsupported eviction policy")
        self.capacity = capacity
        self.eviction_policy = eviction_policy
        self._records: deque[TelemetryRecord] = deque(maxlen=capacity)
        self.dropped_count = 0

    def emit(self, record: TelemetryRecord) -> bool:
        """Append a valid record without exposing validation details."""

        try:
            if not isinstance(record, TelemetryRecord):
                return False
            record.model_validate(record.model_dump())
            if len(self._records) >= self.capacity:
                self.dropped_count += 1
            self._records.append(record)
            return True
        except Exception:  # noqa: BLE001 - telemetry must never obscure execution outcomes
            return False

    def records(self) -> tuple[TelemetryRecord, ...]:
        """Return an immutable snapshot of buffered records."""

        return tuple(self._records)

    def clear(self) -> None:
        """Clear buffered records; the dropped count is retained."""

        self._records.clear()
