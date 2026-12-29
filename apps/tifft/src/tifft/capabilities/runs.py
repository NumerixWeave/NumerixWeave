"""TiFFT run preparation for the neutral capability supervisor: ``prepare_tifft_run``.

Turns an evaluated document into a RunSpec; spawning and cancellation stay in ``nw_capabilities``.
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
import zipfile
import zlib
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator

from nw_capabilities.contracts import (
    ArtifactDeclaration,
    Diagnostic,
    DiagnosticSource,
    DocumentEnvelope,
    EnvEntry,
    RunOptions,
    RunOptionsDescriptor,
    RunSpec,
    Severity,
    StagingAction,
    StagingEntry,
    resolve_pointer,
)
from nw_capabilities.input_files import named_input_files, replace_input_file
from nw_capabilities.provider import DocumentRefusedError
from nw_capabilities.run_launch import (
    describe_run_options,
    devices_need_cuda,
    launch_without_options,
    plan_launch,
)
from tifft.Sim_managers.config.loader import ConfigLoader
from tifft.Sim_managers.layer_resolution import can_miss_layers, describe, unresolved_layers
from tiprpo.pre import voxel_file

from .documents import (
    APP_ID,
    DOCUMENT_VERSION,
    INPUT_FILE_FIELDS,
    INPUT_FOLDER_FIELDS,
    PROVIDER_REVISION,
    SCHEMA_ID,
    evaluate_document,
    normalize_document,
    resolve_resource_path,
    schema_bundle,
)

# No "metal": not supported on Metal (docs/backend_support.md); the run is refused up front.
SUPPORTED_TAICHI_BACKENDS = frozenset({"cpu", "cuda", "vulkan"})
#: Voxels of the largest phase map that the preparation of a run reads, to stay quick and small.
LARGEST_PHASE_MAP = 256**3


class TifftRunOptions(RunOptions):
    """Run options of TiFFT, which runs in one process."""

    backend: Literal["cpu", "cuda", "vulkan"] | None = Field(
        default=None,
        title=RunOptions.model_fields["backend"].title,
        description="Where the Taichi kernels run. The document's optimization.torch_device "
        "decides where the FFTs run.",
    )
    processes: int = Field(default=1, ge=1, le=1, title="Processes")
    launcher: Literal["none"] | None = Field(default=None, title="Launcher")

    @model_validator(mode="after")
    def _devices_need_cuda(self) -> TifftRunOptions:
        return devices_need_cuda(self)


def tifft_run_options() -> RunOptionsDescriptor:
    """What TiFFT offers on this machine."""
    return describe_run_options(APP_ID, TifftRunOptions, backends=("cpu", "cuda", "vulkan"))


class RunPreparationError(DocumentRefusedError):
    """A document cannot safely be converted into a runnable TiFFT RunSpec."""


def _identity_diagnostics(document: DocumentEnvelope) -> tuple[Diagnostic, ...]:
    expected = (
        ("app_id", document.app_id, APP_ID),
        ("schema_id", document.schema_id, SCHEMA_ID),
        ("schema_version", str(document.schema_version), str(DOCUMENT_VERSION)),
    )
    return tuple(
        Diagnostic(
            code="tifft.run.document_identity",
            severity=Severity.ERROR,
            message=f"TiFFT run preparation requires {field}={wanted!r}, got {actual!r}.",
            source=DiagnosticSource.PROVIDER,
            details={"field": field, "expected": wanted, "actual": actual},
        )
        for field, actual, wanted in expected
        if actual != wanted
    )


def _selected_backend() -> str:
    backend = os.environ.get("TI_BACKEND", "cpu").strip().lower()
    if backend in SUPPORTED_TAICHI_BACKENDS:
        return backend
    supported = ", ".join(sorted(SUPPORTED_TAICHI_BACKENDS))
    diagnostic = Diagnostic(
        code="tifft.run.unsupported_backend",
        severity=Severity.ERROR,
        message=f"Unsupported TiFFT backend {backend!r}.",
        source=DiagnosticSource.PROVIDER,
        pointer="/optimization",
        details={"backend": backend, "supported": sorted(SUPPORTED_TAICHI_BACKENDS)},
    )
    raise RunPreparationError(
        f"unsupported TI_BACKEND {backend!r}; expected one of: {supported}", (diagnostic,)
    )


def _resolve_inputs(
    staged: dict[str, Any], document: DocumentEnvelope, repository_root: Path
) -> None:
    missing: list[Diagnostic] = []
    for pointer, authored in named_input_files(document.authored, INPUT_FILE_FIELDS):
        resolution = resolve_resource_path(
            authored,
            source=document.source,
            repository_root=repository_root,
            folder=pointer in INPUT_FOLDER_FIELDS,
        )
        if not resolution.exists:
            missing.append(
                Diagnostic(
                    code="tifft.run.input_missing",
                    severity=Severity.ERROR,
                    message=f"Run input {authored} does not exist.",
                    source=DiagnosticSource.PROVIDER,
                    pointer=pointer,
                    details=resolution.as_json(pointer),
                )
            )
            continue
        replace_input_file(staged, pointer, str(resolution.resolved))
    if missing:
        raise RunPreparationError("one or more TiFFT run inputs are missing", tuple(missing))


def _contain_outputs(staged: dict[str, Any]) -> bool:
    """Send every output into the run folder; returns whether the run writes checkpoints."""
    output, restart = staged.get("output"), staged.get("restart")
    if not isinstance(output, dict) or not isinstance(restart, dict):
        raise RunPreparationError(
            "normalized TiFFT output or restart configuration is not a mapping"
        )
    output["directory"] = "results"
    restart["checkpoint_directory"] = "checkpoints"

    debug = staged.get("debug")
    if isinstance(debug, dict):
        if debug.get("solver_iteration_csv") is not None:
            debug["solver_iteration_csv"] = "diagnostics/solver_iterations.csv"
        if debug.get("step_diagnostics_csv") is not None:
            debug["step_diagnostics_csv"] = "diagnostics/step_diagnostics.csv"
    return restart["checkpoint_frequency"] > 0


def _refuse_cufft_without_cuda(staged: dict[str, Any], backend: str) -> None:
    """Refuse a requested cuFFT backend when the Taichi backend of this run is not CUDA.

    The Taichi backend is chosen per run and is not in the document, so the schema cannot tell.
    """
    if backend == "cuda":
        return
    refused = tuple(
        Diagnostic(
            code="tifft.run.cufft_needs_cuda",
            severity=Severity.ERROR,
            message=f"solver.fft.{field}={value!r} needs the 'cuda' Taichi backend, but this run "
            f"uses {backend!r}. Choose the 'cuda' backend, or set solver.fft.{field} to 'auto'.",
            source=DiagnosticSource.PROVIDER,
            pointer=f"/solver/fft/{field}",
            details={"backend": backend},
        )
        for field, value in (
            ("backend", "cufft"),
            ("mechanical_backend", "cufft_fields"),
            ("phase_backend", "cufft_fields"),
        )
        if resolve_pointer(staged, f"/solver/fft/{field}", default=None) == value
    )
    if refused:
        raise RunPreparationError("TiFFT configuration requests cuFFT without CUDA", refused)


def _layer_diagnostics(staged: dict[str, Any]) -> list[dict[str, Any]]:
    """The warning of the run about layers that an even grid cannot resolve, before the run.

    Only for a voxel file of at most ``LARGEST_PHASE_MAP`` voxels; the run checks any size.
    Generated spheres are left to the run: they form no layers, and placing them can take long.
    """
    if resolve_pointer(staged, "/microstructure/type", default=None) != "voxel_file":
        return []
    config = ConfigLoader.from_dict(staged)
    if not can_miss_layers(config) or math.prod(config.grid.dims) > LARGEST_PHASE_MAP:
        return []
    try:
        phases = voxel_file(config.microstructure.params.path)
    except (
        OSError,
        ValueError,
        TypeError,  # among others an .npy file with the name .npz
        KeyError,
        EOFError,
        zipfile.BadZipFile,
        zlib.error,
    ):
        return []  # The run names what is wrong with the file.
    found = unresolved_layers(config, phases)
    if not found:
        return []
    nyquist = config.solver.fft.nyquist
    remark = Diagnostic(
        code="tifft.run.unresolved_layers",
        severity=Severity.WARNING,
        message=describe(found, nyquist),
        source=DiagnosticSource.PROVIDER,
        pointer="/solver/fft/nyquist",
        details={"nyquist": nyquist, "stiffness_error": {item.axis: item.error for item in found}},
    )
    return [remark.model_dump(mode="json")]


def prepare_tifft_run(
    document: DocumentEnvelope,
    *,
    repository_root: str | Path,
    options: RunOptions | None = None,
) -> RunSpec:
    """Prepare one evaluated TiFFT document for neutral supervised execution.

    Checkpoints go into the run folder, whatever the document names.
    """
    identity_diagnostics = _identity_diagnostics(document)
    if identity_diagnostics:
        raise RunPreparationError(
            "document identity is not runnable by TiFFT", identity_diagnostics
        )

    evaluation = evaluate_document(document)
    if not evaluation.valid:
        raise RunPreparationError(
            "TiFFT run preparation refused an invalid document", evaluation.blocking_diagnostics
        )
    if any(not state.enabled for state in evaluation.ui_state):
        diagnostics = tuple(
            Diagnostic(
                code="tifft.run.unsupported_configuration",
                severity=Severity.ERROR,
                message=state.reason or f"Configuration at {state.pointer} is unavailable.",
                source=DiagnosticSource.PROVIDER,
                pointer=state.pointer,
            )
            for state in evaluation.ui_state
            if not state.enabled
        )
        raise RunPreparationError(
            "TiFFT configuration selects an unavailable runtime mode", diagnostics
        )

    root = Path(repository_root).expanduser().resolve()
    normalized = normalize_document(document, repository_root=root)
    if not isinstance(normalized.normalized, dict):  # pragma: no cover - normalization invariant
        raise RunPreparationError("TiFFT normalization did not produce a configuration mapping")
    staged = deepcopy(normalized.normalized)
    _resolve_inputs(staged, document, root)
    checkpoints = _contain_outputs(staged)

    optimization = staged.get("optimization")
    if not isinstance(optimization, dict) or optimization.get("ti_type") not in {"f32", "f64"}:
        raise RunPreparationError("normalized TiFFT precision is invalid")
    precision = str(optimization["ti_type"])
    torch_device = optimization.get("torch_device", "auto")
    rendered = yaml.safe_dump(staged, allow_unicode=True, sort_keys=False)
    config_revision = f"sha256:{hashlib.sha256(rendered.encode('utf-8')).hexdigest()}"
    plan = (
        launch_without_options(_selected_backend())
        if options is None
        else plan_launch(options, options_model=TifftRunOptions)
    )
    _refuse_cufft_without_cuda(staged, plan.backend)
    schema = schema_bundle()

    return RunSpec(
        argv=(
            sys.executable,
            "-m",
            "tifft.capabilities.runner",
            "config.yaml",
            "--backend",
            plan.backend,
            "--default-fp",
            precision,
            *plan.runner_arguments(),
        ),
        env=(EnvEntry(name="HOME", value="runtime-home"),),
        staging=(
            StagingEntry(action=StagingAction.WRITE, target="config.yaml", content=rendered),
            StagingEntry(action=StagingAction.MKDIR, target="runtime-home"),
            StagingEntry(action=StagingAction.MKDIR, target="results"),
            StagingEntry(action=StagingAction.MKDIR, target="diagnostics"),
            StagingEntry(action=StagingAction.MKDIR, target="checkpoints"),
        ),
        artifacts=(
            ArtifactDeclaration(name="results", path="results/*"),
            ArtifactDeclaration(name="results", path="results/**/*"),
            ArtifactDeclaration(name="diagnostics", path="diagnostics/*"),
            ArtifactDeclaration(name="diagnostics", path="diagnostics/**/*"),
            *(
                [ArtifactDeclaration(name="checkpoints", path="checkpoints/*", optional=True)]
                if checkpoints
                else []
            ),
        ),
        app_id=APP_ID,
        provider_revision=PROVIDER_REVISION,
        document_schema_id=SCHEMA_ID,
        document_schema_version=str(DOCUMENT_VERSION),
        document_schema_revision=schema.revision,
        staged_config_revision=config_revision,
        backend=plan.backend,
        taichi_default_fp=precision,
        torch_device=torch_device,
        # Torch chooses its device apart from the backend, among all GPUs of the machine.
        may_use_cuda=torch_device in ("auto", "cuda"),
        diagnostics=_layer_diagnostics(staged),
        **plan.record(),
    )


__all__ = [
    "SUPPORTED_TAICHI_BACKENDS",
    "RunPreparationError",
    "TifftRunOptions",
    "prepare_tifft_run",
    "tifft_run_options",
]
