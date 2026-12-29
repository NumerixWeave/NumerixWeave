"""From run options to one start on this machine: the provider's side.

:func:`describe_run_options` lists what an app offers here, and :func:`plan_launch` turns the
options of a start into a :class:`LaunchPlan` or refuses them. Both derive availability from
the same reasons, so a refusal says what the descriptor said. The app passes the plan to its
runner as flags; :mod:`nw_capabilities.rank_launcher` reads them there.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import ValidationError

from .contracts import (
    MAX_RUN_PROCESSES,
    Diagnostic,
    ErrorCode,
    MachineFacts,
    OptionChoice,
    ResourceLimits,
    RunOptions,
    RunOptionsDescriptor,
    SupportMaturity,
)
from .contracts.run_options import run_options_conflict
from .machine import NO_TREE_STOP, gpu_count_error, machine_facts, visible_devices
from .run_refusals import (
    DOCUMENT_SCOPE,
    RUN_OPTIONS_SCOPE,
    RunRefusal,
    run_option_diagnostics,
    scoped_diagnostic,
)

_BACKEND_TITLES = {
    "cpu": "CPU",
    "cuda": "NVIDIA GPU (CUDA)",
    "metal": "Apple GPU (Metal)",
    "vulkan": "GPU (Vulkan)",
}
#: ``parallel.transport`` values that work under each launcher.
_LAUNCHER_TRANSPORTS = {
    "loopback": ("auto",),
    "torchrun": ("auto", "host", "nccl"),
}

#: Time that several ranks get to finish a step and close their files after SIGTERM.
RANKS_GRACE_SECONDS = 10.0

_OptionsT = TypeVar("_OptionsT", bound=RunOptions)


@dataclass(frozen=True)
class LaunchPlan:
    """How the app's runner starts the run."""

    backend: str
    processes: int = 1
    launcher: str = "none"
    #: Value for ``CUDA_VISIBLE_DEVICES``; empty when the run does not set it.
    cuda_visible_devices: str = ""
    #: Value for ``CUDA_DEVICE_ORDER``, which says what the numbers in the mask count. Empty
    #: when CUDA's own order applies.
    cuda_device_order: str = ""
    #: Fail when Taichi cannot start ``backend``. Without it Taichi falls back to the CPU.
    require_backend: bool = False

    def runner_arguments(self) -> tuple[str, ...]:
        """The flags that follow ``--backend`` and ``--default-fp`` on the runner's command."""
        arguments: tuple[str, ...] = ()
        if self.cuda_visible_devices:
            arguments += ("--cuda-visible-devices", self.cuda_visible_devices)
        if self.cuda_device_order:
            arguments += ("--cuda-device-order", self.cuda_device_order)
        if self.require_backend:
            arguments += ("--require-backend",)
        if self.processes > 1:
            arguments += ("--launcher", self.launcher, "--processes", str(self.processes))
        return arguments

    def record(self) -> dict[str, Any]:
        """``RunSpec`` fields that follow from the plan; empty for a plain start.

        They say what was chosen. A run with several ranks also gets the lifeline that
        :mod:`nw_capabilities.rank_guard` needs, and a longer grace.
        """
        record: dict[str, Any] = {}
        if self.cuda_visible_devices:
            record["cuda_visible_devices"] = self.cuda_visible_devices
        if self.cuda_device_order:
            record["cuda_device_order"] = self.cuda_device_order
        if self.processes > 1:
            record |= {
                "launcher": self.launcher,
                "processes": self.processes,
                "lifeline": True,
                "limits": ResourceLimits(terminate_grace_seconds=RANKS_GRACE_SECONDS),
            }
        return record


def devices_need_cuda(options: _OptionsT) -> _OptionsT:
    """A rule for an app's options when its GPU is the one of its Taichi backend."""
    if options.devices is not None and options.backend != "cuda":
        raise run_options_conflict("GPU numbers need backend 'cuda'", "/devices", "/backend")
    return options


def service_backend() -> str:
    """The backend of a run that does not name one."""
    return os.environ.get("TI_BACKEND", "cpu").strip().lower()


def _mask_order() -> str:
    """The order in which the service's own mask counts the GPUs."""
    return os.environ.get("CUDA_DEVICE_ORDER", "").strip()


def _uncounted_gpus(machine: MachineFacts) -> str:
    error = gpu_count_error(machine)
    return f"The GPUs could not be counted: {error}. Try again." if error else ""


def _backend_reason(backend: str, machine: MachineFacts) -> str:
    """Why this machine cannot run on ``backend``; empty when it can."""
    if backend == "cuda" and machine.gpu_count == 0:
        if machine.gpu_source == "mask":
            return "CUDA_VISIBLE_DEVICES of the service hides every GPU."
        return _uncounted_gpus(machine) or (
            "No NVIDIA GPU was found: nvidia-smi is missing or lists none."
        )
    if backend == "metal" and machine.platform != "darwin":
        return "Metal exists on macOS only."
    return ""


def _launcher_reason(launcher: str, machine: MachineFacts) -> str:
    """Why this machine cannot use ``launcher``, apart from ``tree_stop``; empty when it can."""
    if launcher == "none":
        return ""
    if machine.platform == "win32":
        return "On Windows a run has one process."
    if launcher == "loopback":
        return "" if machine.cpu_count > 1 else "Several processes need more than one processor."
    if machine.gpu_count < 2:
        return _uncounted_gpus(machine) or (
            f"torchrun needs one NVIDIA GPU per process; {machine.gpu_count} found."
        )
    if not machine.torch_installed:
        return "PyTorch is not installed; install nw-tidist[torch]."
    return ""


def _max_processes(launcher: str, machine: MachineFacts) -> int:
    if launcher == "none":
        return 1
    available = machine.cpu_count if launcher == "loopback" else machine.gpu_count
    return max(1, min(MAX_RUN_PROCESSES, available))


def describe_run_options(
    app_id: str,
    options_model: type[RunOptions],
    *,
    backends: Iterable[str],
    experimental_backends: Iterable[str] = (),
    decomposed: bool = False,
) -> RunOptionsDescriptor:
    """The descriptor of an app; ``decomposed`` says that it can split its domain."""
    machine = machine_facts()
    experimental = frozenset(experimental_backends)
    launchers = [("none", "One process", SupportMaturity.STABLE)]
    if decomposed:
        launchers += [
            ("loopback", "Several processes on the CPU", SupportMaturity.EXPERIMENTAL),
            ("torchrun", "One process per GPU (torchrun)", SupportMaturity.EXPERIMENTAL),
        ]
    return RunOptionsDescriptor(
        app_id=app_id,
        supported=True,
        options_schema=options_model.model_json_schema(),
        backends=tuple(
            OptionChoice(
                value=backend,
                title=_BACKEND_TITLES[backend],
                maturity=SupportMaturity.EXPERIMENTAL
                if backend in experimental
                else SupportMaturity.STABLE,
                available=not (reason := _backend_reason(backend, machine)),
                unavailable_reason=reason,
            )
            for backend in backends
        ),
        launchers=tuple(
            OptionChoice(
                value=launcher,
                title=title,
                maturity=maturity,
                available=not (reason := _launcher_reason(launcher, machine)),
                unavailable_reason=reason,
                max_processes=_max_processes(launcher, machine),
            )
            for launcher, title, maturity in launchers
        ),
        machine=machine,
    )


def launch_without_options(backend: str) -> LaunchPlan:
    """One process on the service's backend.

    The runner does not inherit the service's environment. A service that was given certain
    GPUs therefore passes the first of them on, and one that was given none passes ``-1``;
    otherwise the run gets no GPU choice at all.
    """
    mask = visible_devices() if backend == "cuda" else None
    if mask is None:
        return LaunchPlan(backend)
    return LaunchPlan(
        backend,
        cuda_visible_devices=mask[0] if mask else "-1",
        cuda_device_order=_mask_order(),
    )


def plan_launch(
    options: RunOptions,
    *,
    options_model: type[RunOptions],
    parallel: Mapping[str, Any] | None = None,
    decomposition: str = "",
) -> LaunchPlan:
    """Check ``options`` against the app, this machine and the document, in that order.

    ``parallel`` is that block of the normalized document and ``decomposition`` the value of
    ``parallel.decomposition`` that splits the domain; an app without one leaves both out.

    Raises:
        RunRefusal: with a pointer to each option and document field that disagrees.
    """
    chosen = _resolved(options, options_model)
    backend, launcher = str(chosen.backend), str(chosen.launcher)
    machine = machine_facts()
    entries = visible_devices()
    order = _mask_order()
    if entries is None:
        # nvidia-smi counted the GPUs, and it numbers them by PCI bus.
        entries, order = tuple(str(index) for index in range(machine.gpu_count)), "PCI_BUS_ID"
    _check_machine(options, chosen, machine, len(entries))
    if decomposition:
        _check_document(chosen, dict(parallel or {}), decomposition)
    mask = ""
    if backend == "cuda":
        devices = chosen.devices or range(chosen.processes)
        mask = ",".join(entries[device] for device in devices)
    return LaunchPlan(
        backend,
        chosen.processes,
        launcher,
        cuda_visible_devices=mask,
        cuda_device_order=order if mask else "",
        # The ranks of a decomposed run never fall back.
        require_backend=backend != "cpu" and chosen.processes == 1,
    )


def _resolved(options: RunOptions, options_model: type[RunOptions]) -> RunOptions:
    """``options`` with a backend and a launcher, valid for the app."""
    given = options.model_dump()
    note = ""
    try:
        options_model.model_validate(given)
        if given["backend"] is None:
            given["backend"] = service_backend()
            note = f" (backend {given['backend']!r} is the service's TI_BACKEND)"
        if given["launcher"] is None:
            several = {"cpu": "loopback", "cuda": "torchrun"}.get(given["backend"])
            given["launcher"] = "none" if given["processes"] == 1 else several
        return options_model.model_validate(given)
    except ValidationError as exception:
        diagnostics = run_option_diagnostics(exception.errors())
        raise RunRefusal(
            diagnostics[0].message + note, diagnostics, code=ErrorCode.RUN_OPTIONS_INVALID
        ) from exception


def _check_machine(
    options: RunOptions, chosen: RunOptions, machine: MachineFacts, gpu_count: int
) -> None:
    backend, launcher = str(chosen.backend), str(chosen.launcher)
    if reason := _backend_reason(backend, machine):
        raise _unavailable(reason, "/backend")
    reason = _launcher_reason(launcher, machine)
    if not reason and launcher == "torchrun" and not machine.tree_stop:
        reason = NO_TREE_STOP
    if reason:
        # A launcher that nobody asked for follows from the number of processes.
        pointers = ("/processes",) if options.launcher is None else ("/launcher", "/processes")
        raise _unavailable(reason, *pointers)
    limit = _max_processes(launcher, machine)
    if chosen.processes > limit:
        what = "GPUs" if launcher == "torchrun" else "processors"
        raise _unavailable(
            f"{chosen.processes} processes need as many {what}; {limit} found.", "/processes"
        )
    missing = [index for index, device in enumerate(chosen.devices or ()) if not device < gpu_count]
    if missing:
        raise _unavailable(
            f"The service sees {gpu_count} GPUs, numbered from 0.",
            *(f"/devices/{index}" for index in missing),
        )


def _unavailable(reason: str, *pointers: str) -> RunRefusal:
    code = ErrorCode.RUN_OPTION_UNAVAILABLE
    return RunRefusal(
        reason,
        tuple(
            scoped_diagnostic(RUN_OPTIONS_SCOPE, pointer, reason, code=code) for pointer in pointers
        ),
        code=code,
    )


def _check_document(chosen: RunOptions, parallel: Mapping[str, Any], decomposition: str) -> None:
    split = parallel.get("decomposition") == decomposition
    if chosen.processes > 1 and not split:
        raise _disagreement(
            "run_decomposition_missing",
            f"{chosen.processes} processes need a document that splits the domain: set "
            f"parallel.decomposition to {decomposition!r} and allow_experimental to true.",
            option="/processes",
            field="/parallel/decomposition",
        )
    if chosen.processes == 1 and split:
        raise _disagreement(
            "run_processes_missing",
            f"The document splits the domain (parallel.decomposition: {decomposition}) and "
            "needs at least two processes.",
            option="/processes",
            field="/parallel/decomposition",
        )
    transports = _LAUNCHER_TRANSPORTS.get(str(chosen.launcher))
    transport = parallel.get("transport", "auto")
    if transports is not None and transport not in transports:
        raise _disagreement(
            "run_transport_mismatch",
            f"parallel.transport {transport!r} does not work with launcher "
            f"{chosen.launcher!r}; use {' or '.join(map(repr, transports))}.",
            option="/launcher",
            field="/parallel/transport",
        )


def _disagreement(code: str, message: str, *, option: str, field: str) -> RunRefusal:
    findings: tuple[Diagnostic, ...] = (
        scoped_diagnostic(RUN_OPTIONS_SCOPE, option, message, code=code),
        scoped_diagnostic(DOCUMENT_SCOPE, field, message, code=code),
    )
    return RunRefusal(message, findings)


__all__ = [
    "LaunchPlan",
    "describe_run_options",
    "devices_need_cuda",
    "launch_without_options",
    "plan_launch",
    "service_backend",
]
