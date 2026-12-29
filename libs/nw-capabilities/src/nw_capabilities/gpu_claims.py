"""The GPUs that the runs of one service use, as far as their ``RunSpec`` tells.

A provider says it with the extra fields ``backend: "cuda"``, ``cuda_visible_devices`` (the
mask of the run) and ``cuda_device_order`` (what the numbers in it count). A run on CUDA
without a mask counts as using every GPU. ``may_use_cuda: true`` marks a run whose backend is
another one but which can still use a GPU, for example through Torch.

Only runs of the same service are compared. Nothing here sees other programs on a GPU.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .contracts import RunSpec
from .machine import visible_devices

#: The order in which CUDA counts GPUs when ``CUDA_DEVICE_ORDER`` is not set.
_DEFAULT_ORDER = "FASTEST_FIRST"
_NOT_SEEN = "GPU use by programs outside this service is not seen."


@dataclass(frozen=True)
class GpuClaim:
    """The GPUs one run holds until it has ended."""

    #: Entries of its mask as written; ``None`` when the run may use every GPU.
    entries: tuple[str, ...] | None
    order: str = _DEFAULT_ORDER
    #: The run was asked to use CUDA, so it can be refused when its GPUs are taken.
    on_cuda: bool = True


class GpusInUseError(RuntimeError):
    """GPUs of a new run are held by an active one. The message is for the user."""


def gpu_claim(spec: RunSpec) -> GpuClaim | None:
    """What a run with ``spec`` holds; ``None`` for a run that uses no GPU through CUDA."""
    extra = spec.model_extra or {}
    on_cuda = extra.get("backend") == "cuda"
    if not on_cuda and extra.get("may_use_cuda") is not True:
        return None
    mask = extra.get("cuda_visible_devices")
    entries = None
    if isinstance(mask, str) and mask:
        entries = visible_devices({"CUDA_VISIBLE_DEVICES": mask})
        if not entries:
            return None
    order = str(extra.get("cuda_device_order") or _DEFAULT_ORDER)
    return GpuClaim(entries, order, on_cuda)


def refuse_gpus_in_use(wanted: GpuClaim, held: Iterable[GpuClaim]) -> None:
    """Raise when ``wanted`` and one of ``held`` may name the same GPU.

    Raises:
        GpusInUseError: names the GPUs by their number among those the service sees.
    """
    # Two entries of one mask are two GPUs, also when one is a number and one a UUID.
    service_mask = visible_devices() or ()
    taken: list[str] = []
    for claim in held:
        if claim.entries is None:
            raise GpusInUseError(
                "Another run of this service does not say which GPUs it uses, so all of them "
                f"count as in use. {_NOT_SEEN}"
            )
        if wanted.entries is None:
            raise GpusInUseError(
                "This run does not say which GPUs it uses, and another run of this service "
                f"uses some. {_NOT_SEEN}"
            )
        taken += [
            entry
            for entry in wanted.entries
            if entry not in taken
            and any(
                _may_be_same(entry, other, wanted.order == claim.order, service_mask)
                for other in claim.entries
            )
        ]
    if taken:
        names = ", ".join(
            str(service_mask.index(entry)) if entry in service_mask else entry for entry in taken
        )
        subject = f"GPU {names} is" if len(taken) == 1 else f"GPUs {names} are"
        raise GpusInUseError(f"{subject} in use by another run of this service. {_NOT_SEEN}")


def _may_be_same(one: str, other: str, same_order: bool, service_mask: tuple[str, ...]) -> bool:
    if one.isdecimal() and other.isdecimal():
        # Numbers in different orders cannot be compared.
        return not same_order or int(one) == int(other)
    if not one.isdecimal() and not other.isdecimal():
        # CUDA accepts the beginning of a UUID in place of the whole.
        first, second = sorted((one.casefold(), other.casefold()), key=len)
        return second.startswith(first)
    return not (one in service_mask and other in service_mask)


__all__ = ["GpuClaim", "GpusInUseError", "gpu_claim", "refuse_gpus_in_use"]
