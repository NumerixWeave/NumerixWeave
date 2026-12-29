"""Validated TiFEM run preparation behind provider-neutral contracts.

Returns data only; the capability service owns staging, processes and cleanup.
"""

from __future__ import annotations

import hashlib
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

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
)
from nw_capabilities.input_files import named_input_files, replace_input_file
from nw_capabilities.provider import DocumentRefusedError
from nw_capabilities.run_launch import (
    LaunchPlan,
    describe_run_options,
    devices_need_cuda,
    launch_without_options,
    plan_launch,
)
from tifem.capabilities.support.yaml_render import dump_config
from tifem.parallel.admission import DECOMPOSITION, DECOMPOSITIONS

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
SUPPORTED_BACKENDS = frozenset({"cpu", "cuda", "vulkan"})
DEFAULT_TAICHI_PRECISION = "f64"
#: Index of the binary field output of each rank, which ``tifem-to-vtu`` reads.
RANK_MANIFESTS = "results/rank*/manifest.json"


class TifemRunOptions(RunOptions):
    """Run options of TiFEM."""

    backend: Literal["cpu", "cuda", "vulkan"] | None = Field(
        default=None,
        title=RunOptions.model_fields["backend"].title,
        description=RunOptions.model_fields["backend"].description,
    )

    @model_validator(mode="after")
    def _devices_need_cuda(self) -> TifemRunOptions:
        return devices_need_cuda(self)


def tifem_run_options() -> RunOptionsDescriptor:
    """What TiFEM offers on this machine."""
    return describe_run_options(
        APP_ID, TifemRunOptions, backends=("cpu", "cuda", "vulkan"), decomposed=True
    )


class RunPreparationError(DocumentRefusedError):
    """A document cannot safely be converted into a runnable specification."""


def _identity_diagnostics(document: DocumentEnvelope) -> tuple[Diagnostic, ...]:
    diagnostics: list[Diagnostic] = []
    expected = (
        ("app_id", document.app_id, APP_ID),
        ("schema_id", document.schema_id, SCHEMA_ID),
        ("schema_version", str(document.schema_version), str(DOCUMENT_VERSION)),
    )
    for field, actual, wanted in expected:
        if actual == wanted:
            continue
        diagnostics.append(
            Diagnostic(
                code="tifem.run.document_identity",
                severity=Severity.ERROR,
                message=f"TiFEM run preparation requires {field}={wanted!r}, got {actual!r}.",
                source=DiagnosticSource.PROVIDER,
                details={"field": field, "expected": wanted, "actual": actual},
            )
        )
    return tuple(diagnostics)


def _selected_backend() -> str:
    backend = os.environ.get("TI_BACKEND", "cpu").strip().lower()
    if backend not in SUPPORTED_BACKENDS:
        supported = ", ".join(sorted(SUPPORTED_BACKENDS))
        raise RunPreparationError(
            f"unsupported TI_BACKEND {backend!r}; expected one of: {supported}",
            (
                Diagnostic(
                    code="tifem.run.unsupported_backend",
                    severity=Severity.ERROR,
                    message=f"Unsupported TiFEM backend {backend!r}.",
                    source=DiagnosticSource.PROVIDER,
                    pointer="/optimization",
                    details={"backend": backend, "supported": sorted(SUPPORTED_BACKENDS)},
                ),
            ),
        )
    return backend


def _resolve_inputs(
    staged: dict[str, Any],
    document: DocumentEnvelope,
    repository_root: Path,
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
                    code="tifem.run.input_missing",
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
        raise RunPreparationError("one or more TiFEM run inputs are missing", tuple(missing))


def _case_diagnostics(staged: dict[str, Any]) -> list[Diagnostic]:
    """What the mesh and the output fields say, once every input path is absolute."""
    from tifem.Sim_managers.config.loader import ConfigLoader

    from .mesh_check import mesh_findings, output_findings

    config = ConfigLoader.from_dict(staged)
    findings = [*mesh_findings(config), *output_findings(config)]
    blocking = tuple(item for item in findings if item.severity is Severity.ERROR)
    if blocking:
        raise RunPreparationError("the case does not fit its mesh", tuple(findings))
    return findings


def _contain_outputs(staged: dict[str, Any]) -> None:
    output = staged.setdefault("output", {})
    if not isinstance(output, dict):
        raise RunPreparationError("normalized TiFEM output configuration is not a mapping")
    output["directory"] = "results"
    element_dump = output.get("element_dump")
    if isinstance(element_dump, dict):
        element_dump["directory"] = "element_dumps"

    restart = staged.setdefault("restart", {})
    if not isinstance(restart, dict):
        raise RunPreparationError("normalized TiFEM restart configuration is not a mapping")
    restart["checkpoint_directory"] = "checkpoints"

    debug = staged.get("debug")
    if isinstance(debug, dict):
        if debug.get("solver_iteration_csv") is not None:
            debug["solver_iteration_csv"] = "diagnostics/solver_iterations.csv"
        if debug.get("step_diagnostics_csv") is not None:
            debug["step_diagnostics_csv"] = "diagnostics/step_diagnostics.csv"


def _rank_artifacts(plan: LaunchPlan) -> tuple[ArtifactDeclaration, ...]:
    """One index per rank. The field files are too many to collect; the runner names them as
    far as the run's event limit allows."""
    if plan.processes == 1:
        return ()
    return (ArtifactDeclaration(name="results", path=RANK_MANIFESTS),)


def prepare_tifem_run(
    document: DocumentEnvelope,
    *,
    repository_root: str | Path,
    options: RunOptions | None = None,
) -> RunSpec:
    """Return a traceable, contained, argv-based run description.

    Without ``options`` the run is one process on the service's backend, also for a document
    with a decomposition.
    """
    identity_diagnostics = _identity_diagnostics(document)
    if identity_diagnostics:
        raise RunPreparationError(
            "document identity is not runnable by TiFEM", identity_diagnostics
        )

    evaluation = evaluate_document(document)
    if not evaluation.valid:
        raise RunPreparationError(
            "TiFEM run preparation refused an invalid document",
            evaluation.blocking_diagnostics,
        )

    root = Path(repository_root).expanduser().resolve()
    normalized = normalize_document(document, repository_root=root)
    if not isinstance(normalized.normalized, dict):  # pragma: no cover - normalization invariant
        raise RunPreparationError("TiFEM normalization did not produce a configuration mapping")
    staged = deepcopy(normalized.normalized)
    _resolve_inputs(staged, document, root)
    if options is None:
        plan = launch_without_options(_selected_backend())
    else:
        parallel = staged.get("parallel") or {}
        chosen = parallel.get("decomposition")
        plan = plan_launch(
            options,
            options_model=TifemRunOptions,
            parallel=parallel,
            # The one the document uses, or the one a refusal proposes.
            decomposition=chosen if chosen in DECOMPOSITIONS else DECOMPOSITION,
        )
    # Reading the mesh takes the longest, so a refusal of the options does not wait for it.
    remarks = _case_diagnostics(staged)
    _contain_outputs(staged)
    rendered = dump_config(staged)
    config_revision = f"sha256:{hashlib.sha256(rendered.encode('utf-8')).hexdigest()}"
    schema = schema_bundle()

    return RunSpec(
        argv=(
            sys.executable,
            "-m",
            "tifem.capabilities.runner",
            "config.yaml",
            "--backend",
            plan.backend,
            "--default-fp",
            DEFAULT_TAICHI_PRECISION,
            *plan.runner_arguments(),
        ),
        env=(EnvEntry(name="HOME", value="runtime-home"),),
        staging=(
            StagingEntry(action=StagingAction.WRITE, target="config.yaml", content=rendered),
            StagingEntry(action=StagingAction.MKDIR, target="runtime-home"),
            StagingEntry(action=StagingAction.MKDIR, target="results"),
            StagingEntry(action=StagingAction.MKDIR, target="checkpoints"),
            StagingEntry(action=StagingAction.MKDIR, target="diagnostics"),
        ),
        artifacts=(
            ArtifactDeclaration(name="results", path="results/*"),
            *_rank_artifacts(plan),
            ArtifactDeclaration(name="element-dumps", path="results/element_dumps/**/*"),
            ArtifactDeclaration(name="checkpoints", path="checkpoints/**/*"),
            ArtifactDeclaration(name="diagnostics", path="diagnostics/*"),
        ),
        app_id=APP_ID,
        provider_revision=PROVIDER_REVISION,
        document_schema_id=SCHEMA_ID,
        document_schema_version=str(DOCUMENT_VERSION),
        document_schema_revision=schema.revision,
        staged_config_revision=config_revision,
        backend=plan.backend,
        taichi_default_fp=DEFAULT_TAICHI_PRECISION,
        diagnostics=[item.model_dump(mode="json") for item in remarks],
        **plan.record(),
    )


__all__ = [
    "DEFAULT_TAICHI_PRECISION",
    "SUPPORTED_BACKENDS",
    "RunPreparationError",
    "TifemRunOptions",
    "prepare_tifem_run",
    "tifem_run_options",
]
