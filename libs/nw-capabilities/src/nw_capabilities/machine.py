"""The facts of this machine that decide which run options are available.

Nothing here imports Torch or starts CUDA. ``nvidia-smi`` can take longer than the time budget
of a provider call, so the service asks the machine itself and hands the facts to the provider
process, where :func:`machine_facts` returns them.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping

from .contracts.run_options import MachineFacts

#: Without persistence mode the driver starts for this call, which can take most of this time.
NVIDIA_SMI_TIMEOUT_SECONDS = 30.0

NO_TREE_STOP = "The service cannot stop all ranks of a torchrun run on this machine."

_provided: MachineFacts | None = None


def visible_devices(environ: Mapping[str, str] | None = None) -> tuple[str, ...] | None:
    """The entries of ``CUDA_VISIBLE_DEVICES`` as written, or ``None`` when it is not set.

    CUDA ignores everything from the first invalid entry on, so the list ends at the first one
    that is neither an index nor a UUID. ``-1`` and Slurm's ``NoDevFiles`` mean no GPU.
    """
    mask = (os.environ if environ is None else environ).get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return None
    entries: list[str] = []
    for raw in mask.split(","):
        entry = raw.strip()
        if not (entry.isdecimal() or entry.upper().startswith(("GPU-", "MIG-"))):
            break
        entries.append(entry)
    return tuple(entries)


def _nvidia_smi_gpu_count() -> tuple[int, str]:
    """The number of GPUs, and why it is not known when ``nvidia-smi`` gave no answer."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return 0, ""
    try:
        listing = subprocess.run(
            [executable, "-L"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=NVIDIA_SMI_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 0, f"nvidia-smi gave no answer within {NVIDIA_SMI_TIMEOUT_SECONDS:g} s"
    except OSError as exception:
        return 0, f"nvidia-smi did not start ({type(exception).__name__})"
    if listing.returncode != 0:
        return 0, f"nvidia-smi ended with status {listing.returncode}"
    # MIG instances are indented below their GPU; without a mask CUDA counts whole GPUs.
    return sum(1 for line in listing.stdout.splitlines() if line.startswith("GPU ")), ""


def gpu_count_error(facts: MachineFacts) -> str:
    """Why ``gpu_count`` is 0 without having been counted; empty when it is a real count."""
    return str(getattr(facts, "gpu_error", ""))


def probe_machine() -> MachineFacts:
    """Ask the machine now.

    When the GPUs could not be counted, the facts carry the extra field ``gpu_error``
    (:func:`gpu_count_error`). Asking again later may give a count.
    """
    mask = visible_devices()
    gpu_count, gpu_error = (len(mask), "") if mask is not None else _nvidia_smi_gpu_count()
    affinity = getattr(os, "sched_getaffinity", None)
    return MachineFacts(
        platform=sys.platform,
        cpu_count=len(affinity(0)) if affinity is not None else os.cpu_count() or 1,
        gpu_count=gpu_count,
        gpu_source="mask" if mask is not None else "nvidia-smi" if gpu_count else "none",
        torch_installed=importlib.util.find_spec("torch") is not None,
        **({"gpu_error": gpu_error} if gpu_error else {}),
    )


def provide_machine_facts(facts: MachineFacts | None) -> None:
    """Make :func:`machine_facts` return ``facts`` in this process; ``None`` undoes it."""
    global _provided
    _provided = facts


def machine_facts() -> MachineFacts:
    """The facts the service handed to this process, else a fresh :func:`probe_machine`."""
    return _provided if _provided is not None else probe_machine()


__all__ = [
    "NO_TREE_STOP",
    "NVIDIA_SMI_TIMEOUT_SECONDS",
    "gpu_count_error",
    "machine_facts",
    "probe_machine",
    "provide_machine_facts",
    "visible_devices",
]
