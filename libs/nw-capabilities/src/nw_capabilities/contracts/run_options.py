"""How to start a run on this machine: backend, processes, launcher, GPUs.

Run options are not part of the document. A client reads what an app offers on this machine
(:class:`RunOptionsDescriptor`) and sends its choice (:class:`RunOptions`) with the start
request. Options that are absent mean a start without options, as before they existed.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

from .capabilities import SupportMaturity

RunBackend = Literal["cpu", "cuda", "vulkan", "metal"]
RunLauncher = Literal["none", "loopback", "torchrun"]
MAX_RUN_PROCESSES = 64

#: ``type`` of a validation error between fields; its ``ctx["pointers"]`` names those fields.
RUN_OPTIONS_CONFLICT = "run_options_conflict"


def run_options_conflict(message: str, *pointers: str) -> PydanticCustomError:
    """The error a validator of :class:`RunOptions` or of a subclass raises for ``pointers``."""
    return PydanticCustomError(RUN_OPTIONS_CONFLICT, message, {"pointers": list(pointers)})


class RunOptions(BaseModel):
    """The choices of one start. An app narrows them in a subclass.

    Unknown keys are refused, unlike in the other contract models: an option that is silently
    ignored would start another run than the one that was asked for.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    backend: RunBackend | None = Field(
        default=None,
        title="Backend",
        description="Where the kernels run. Without a value the service's TI_BACKEND decides, "
        "and cpu when that is not set.",
    )
    processes: int = Field(
        default=1,
        ge=1,
        le=MAX_RUN_PROCESSES,
        title="Processes",
        description="Number of processes. Several processes split the domain and need a "
        "decomposition in the document.",
    )
    launcher: RunLauncher | None = Field(
        default=None,
        title="Launcher",
        description="Program that starts the processes. Without a value: none for one process, "
        "loopback on cpu, torchrun on cuda.",
    )
    devices: tuple[int, ...] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_RUN_PROCESSES,
        title="GPUs",
        description="GPU numbers, one per process, counted among the GPUs the service sees. "
        "Without a value the first ones are used.",
    )

    @field_validator("devices", mode="before")
    @classmethod
    def _json_array(cls, value: Any) -> Any:
        """Strict validation takes a tuple only, but JSON has arrays."""
        return tuple(value) if isinstance(value, list) else value

    @model_validator(mode="after")
    def _fields_agree(self) -> RunOptions:
        if self.devices is not None:
            if any(device < 0 for device in self.devices):
                raise run_options_conflict("GPU numbers start at 0", "/devices")
            if len(set(self.devices)) != len(self.devices):
                raise run_options_conflict("each process needs a GPU of its own", "/devices")
            if len(self.devices) != self.processes:
                raise run_options_conflict(
                    "name exactly one GPU for each process", "/devices", "/processes"
                )
        if self.processes == 1:
            if self.launcher not in (None, "none"):
                raise run_options_conflict(
                    "one process takes launcher 'none'", "/launcher", "/processes"
                )
            return self
        if self.launcher == "none":
            raise run_options_conflict(
                "several processes need a launcher", "/launcher", "/processes"
            )
        if self.backend not in (None, "cpu", "cuda"):
            raise run_options_conflict(
                "several processes need backend 'cpu' or 'cuda'", "/backend", "/processes"
            )
        if self.launcher == "loopback" and self.backend not in (None, "cpu"):
            raise run_options_conflict(
                "launcher 'loopback' needs backend 'cpu'", "/launcher", "/backend"
            )
        if self.launcher == "torchrun" and self.backend != "cuda":
            raise run_options_conflict(
                "launcher 'torchrun' needs backend 'cuda'", "/launcher", "/backend"
            )
        return self


class OptionChoice(BaseModel):
    """One value a client can offer, with the reason when this machine cannot use it."""

    model_config = ConfigDict(frozen=True, extra="allow")

    value: str
    title: str = ""
    maturity: SupportMaturity = SupportMaturity.STABLE
    available: bool = True
    #: Shown to the user as it is.
    unavailable_reason: str = ""
    #: Launchers only: the most processes this machine takes.
    max_processes: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _unavailable_says_why(self) -> OptionChoice:
        if not self.available and not self.unavailable_reason.strip():
            raise ValueError(f"unavailable choice {self.value!r} must state a reason")
        return self


class MachineFacts(BaseModel):
    """What the choices were derived from."""

    model_config = ConfigDict(frozen=True, extra="allow")

    platform: str
    cpu_count: int = Field(ge=1)
    gpu_count: int = Field(ge=0)
    #: ``mask``: the entries of the service's CUDA_VISIBLE_DEVICES were counted.
    gpu_source: Literal["mask", "nvidia-smi", "none"]
    torch_installed: bool
    #: Whether the service can stop ranks that leave the process group of their launcher. The
    #: service sets it; a provider leaves it alone.
    tree_stop: bool = False


class RunOptionsDescriptor(BaseModel):
    """The run options of one app on this machine."""

    model_config = ConfigDict(frozen=True, extra="allow")

    app_id: str
    supported: bool
    unsupported_reason: str = ""
    #: JSON Schema of the app's :class:`RunOptions` subclass.
    options_schema: dict[str, Any] = Field(default_factory=dict)
    defaults: RunOptions = RunOptions()
    backends: tuple[OptionChoice, ...] = ()
    launchers: tuple[OptionChoice, ...] = ()
    machine: MachineFacts | None = None
