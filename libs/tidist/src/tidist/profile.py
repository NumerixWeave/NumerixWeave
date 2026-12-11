"""Opt-in exchange profiling: traffic and the time of each phase of a field exchange.

``NW_TIDIST_PROFILE`` switches it on for every schedule a context builds (or pass
``profile=`` to :class:`tidist.schedule.ScheduleFactory`):

``host`` (also ``1``, ``true``, ``yes``, ``on``)
    Wall-clock seconds of each phase as the host sees them, with no added synchronisation. On
    CUDA a kernel launch returns before the kernel has run, so ``pack`` and ``unpack`` then
    hold the launches, and the device time lands in whatever synchronises next.
``sync``
    The same, with a device synchronisation (``ti.sync()``, plus ``torch.cuda.synchronize()``
    once Torch holds a CUDA context) before packing and before waiting, and after packing,
    waiting and unpacking, so each phase holds only its own device work. Device work queued
    before a phase (the step's compute before ``pack``, kernels overlapped between ``start``
    and ``finish`` before ``wait``) is charged to no phase. The added synchronisations slow
    the step they measure.
unset, ``0``, ``off``
    Nothing is measured: no clock is read, no synchronisation added, nothing recorded.

The phases of one field exchange (:meth:`tidist.schedule.ExchangeSchedule.start` and
:meth:`~tidist.schedule.ExchangeSchedule.finish`):

========= =========================================================================
``pack``   the Taichi kernels that copy the sent rows or planes into the send buffer
``post``   ``transport.post`` without its fence
``fence``  the transport's fences (``PendingExchange.fence_seconds``): zero except on a
           device transport with ``fence='sync'``
``wait``   ``transport.wait`` without its fence
``unpack`` the kernels that write the received buffer into the field
========= =========================================================================

Traffic is counted per exchange from the schedule's plan: messages and bytes to and from
other ranks (zero-element messages are not sent and not counted), and bytes copied to the
rank itself (the local wrap of a periodic slab). Bytes include the debug sequence word when
the schedule carries one. Host-array exchanges (``refresh_ghosts``, ``reduce_to_owners``)
are not profiled.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

PROFILE_ENV = "NW_TIDIST_PROFILE"
"""Environment variable selecting the profile mode: ``host``, ``sync`` or off."""

PROFILE_MODES = ("off", "host", "sync")
"""Profile modes; see the module docstring."""

PHASES = ("pack", "post", "fence", "wait", "unpack")
"""The timed phases of a field exchange, in order."""

_ALIASES = {
    "": "off",
    "0": "off",
    "off": "off",
    "false": "off",
    "no": "off",
    "1": "host",
    "true": "host",
    "yes": "host",
    "on": "host",
    "host": "host",
    "sync": "sync",
}

__all__ = [
    "PHASES",
    "PROFILE_ENV",
    "PROFILE_MODES",
    "ExchangeProfile",
    "PassTraffic",
    "check_profile_mode",
    "device_sync",
    "profile_mode_from_environment",
]


def profile_mode_from_environment(environ: Mapping[str, str] | None = None) -> str:
    """The profile mode ``NW_TIDIST_PROFILE`` selects; ``off`` when it is unset.

    Raises:
        ValueError: the variable names no mode.
    """
    env = os.environ if environ is None else environ
    raw = env.get(PROFILE_ENV, "").strip().lower()
    if raw not in _ALIASES:
        raise ValueError(f"{PROFILE_ENV}={raw!r}; expected one of {PROFILE_MODES} (or 1/0)")
    return _ALIASES[raw]


def check_profile_mode(mode: Any) -> str:
    """Return ``mode`` if it is one of :data:`PROFILE_MODES`.

    Raises:
        ValueError: it is not.
    """
    if mode not in PROFILE_MODES:
        raise ValueError(f"profile mode must be one of {PROFILE_MODES}, got {mode!r}")
    return str(mode)


def device_sync() -> None:
    """Wait for the device work this process has queued (Taichi, and Torch on CUDA).

    Initialises nothing: Taichi is synchronised only once it runs, Torch only once it holds
    a CUDA context.
    """
    ti = sys.modules.get("taichi")
    if ti is not None:
        from taichi.lang import impl

        if impl.get_runtime().prog is not None:
            ti.sync()
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    is_initialized = getattr(cuda, "is_initialized", None)
    if callable(is_initialized) and is_initialized():
        cuda.synchronize()


@dataclass(frozen=True)
class PassTraffic:
    """What one exchange of one pass moves, seen from this rank."""

    messages_sent: int
    messages_received: int
    bytes_sent: int
    bytes_received: int
    local_copy_bytes: int

    def as_dict(self) -> dict[str, int]:
        return {
            "messages_sent": self.messages_sent,
            "messages_received": self.messages_received,
            "bytes_sent": self.bytes_sent,
            "bytes_received": self.bytes_received,
            "local_copy_bytes": self.local_copy_bytes,
        }


@dataclass
class ExchangeProfile:
    """Accumulated traffic and phase times of one schedule's field exchanges."""

    label: str | None
    schedule_id: int
    kind: str
    mode: str
    traffic: Mapping[str, PassTraffic]
    exchanges: dict[str, int] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=lambda: dict.fromkeys(PHASES, 0.0))

    @property
    def sync(self) -> bool:
        """Whether phases are closed by a device synchronisation (mode ``sync``)."""
        return self.mode == "sync"

    def count(self, name: str) -> None:
        """Record one exchange of pass ``name``."""
        self.exchanges[name] = self.exchanges.get(name, 0) + 1

    def add(self, phase: str, seconds: float) -> None:
        """Charge ``seconds`` to ``phase`` (one of :data:`PHASES`)."""
        self.seconds[phase] += seconds

    def as_dict(self) -> dict[str, Any]:
        """A JSON-ready summary: totals, per-pass traffic, and seconds per phase."""
        total = sum(self.exchanges.values())
        sums = dict.fromkeys(
            ("messages_sent", "messages_received", "bytes_sent", "bytes_received"), 0
        )
        sums["local_copy_bytes"] = 0
        for name, count in self.exchanges.items():
            for key, value in self.traffic[name].as_dict().items():
                sums[key] += count * value
        return {
            "label": self.label,
            "schedule_id": self.schedule_id,
            "kind": self.kind,
            "mode": self.mode,
            "exchanges": total,
            "exchanges_by_pass": dict(sorted(self.exchanges.items())),
            **sums,
            "per_exchange": {name: t.as_dict() for name, t in sorted(self.traffic.items())},
            "seconds": dict(self.seconds),
            "mean_seconds": {
                phase: (value / total if total else 0.0) for phase, value in self.seconds.items()
            },
        }
