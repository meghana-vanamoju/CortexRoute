"""Local resource monitoring for controlled empirical execution.

Reuses Stage 3B Linux /proc/meminfo semantics without weakening safeguards.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

from cortexroute.verification.records import ResourceSnapshot, utc_now


class ResourcePressureError(RuntimeError):
    pass


@dataclass(frozen=True)
class RealResourcePolicy:
    min_available_ram_bytes: int
    max_swap_growth_bytes: int
    max_context_tokens: int
    max_output_tokens: int
    timeout_seconds: float
    local_concurrency: int = 1

    def __post_init__(self) -> None:
        if self.min_available_ram_bytes < 1:
            raise ValueError("min_available_ram_bytes must be positive")
        if self.max_swap_growth_bytes < 0:
            raise ValueError("max_swap_growth_bytes must be non-negative")
        if self.max_context_tokens < 1 or self.max_output_tokens < 1:
            raise ValueError("token limits must be positive")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.local_concurrency != 1:
            raise ValueError("local_concurrency must be 1")


class LinuxProcResourceMonitor:
    """Read-only Linux memory monitor using MemAvailable; fail-closed on unavailability."""

    def __init__(
        self,
        policy: RealResourcePolicy,
        meminfo_path: Path = Path("/proc/meminfo"),
    ) -> None:
        self._policy = policy
        self._meminfo_path = meminfo_path
        self._baseline: ResourceSnapshot | None = None
        self._last: ResourceSnapshot | None = None
        self._minimum_available: int | None = None
        self._maximum_swap_growth: int = 0
        self._triggering_reason: str | None = None

    @property
    def baseline_sample(self) -> ResourceSnapshot | None:
        return self._baseline

    @property
    def last_sample(self) -> ResourceSnapshot | None:
        return self._last

    @property
    def minimum_available_ram_bytes(self) -> int | None:
        return self._minimum_available

    @property
    def maximum_swap_growth_bytes(self) -> int:
        return self._maximum_swap_growth

    @property
    def triggering_reason(self) -> str | None:
        return self._triggering_reason

    def sample(self) -> ResourceSnapshot:
        values = self._read_meminfo()
        available = values.get("MemAvailable")
        swap_total = values.get("SwapTotal", 0)
        swap_free = values.get("SwapFree", 0)
        if available is None:
            raise ResourcePressureError("MemAvailable unavailable")
        snap = ResourceSnapshot(
            timestamp_utc=utc_now(),
            available_ram_bytes=available,
            swap_total_bytes=swap_total,
            swap_used_bytes=max(0, swap_total - swap_free),
        )
        if self._baseline is None:
            self._baseline = snap
        self._last = snap
        if self._minimum_available is None or available < self._minimum_available:
            self._minimum_available = available
        growth = snap.swap_used_bytes - self._baseline.swap_used_bytes
        if growth > self._maximum_swap_growth:
            self._maximum_swap_growth = growth
        return snap

    def check(self, snap: ResourceSnapshot) -> None:
        assert self._baseline is not None
        if snap.available_ram_bytes < self._policy.min_available_ram_bytes:
            self._triggering_reason = "insufficient_available_memory"
            raise ResourcePressureError("insufficient_available_memory")
        growth = snap.swap_used_bytes - self._baseline.swap_used_bytes
        if growth > self._policy.max_swap_growth_bytes:
            self._triggering_reason = "excessive_swap_growth"
            raise ResourcePressureError("excessive_swap_growth")

    async def monitor(self, stop_event: asyncio.Event, poll_seconds: float = 0.25) -> None:
        if self._baseline is None:
            self.sample()
        while not stop_event.is_set():
            try:
                snap = self.sample()
                self.check(snap)
            except ResourcePressureError:
                raise
            except Exception as exc:
                self._triggering_reason = "resource_monitor_unavailable"
                raise ResourcePressureError("resource_monitor_unavailable") from exc
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=poll_seconds)
            except TimeoutError:
                pass

    def _read_meminfo(self) -> dict[str, int]:
        try:
            text = self._meminfo_path.read_text(encoding="utf-8")
        except Exception as exc:
            raise ResourcePressureError("resource_monitor_unavailable") from exc
        out: dict[str, int] = {}
        for line in text.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                try:
                    out[parts[0][:-1]] = int(parts[1]) * 1024
                except ValueError:
                    continue
        return out
