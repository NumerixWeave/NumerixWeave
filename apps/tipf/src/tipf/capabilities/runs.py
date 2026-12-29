"""App-owned TiPF run preparation for the provider-neutral supervisor."""

from __future__ import annotations

import hashlib
import os
import re
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import model_validator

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
    describe_run_options,
    devices_need_cuda,
    launch_without_options,
    plan_launch,
)
from nw_capabilities.run_refusals import RUN_OPTIONS_SCOPE, scoped_diagnostic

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

SUPPORTED_BACKENDS = frozenset({"cpu", "cuda", "metal", "vulkan"})
#: ``parallel.decomposition`` of a document that runs on several processes.
DECOMPOSITION = "x_slab"
RunPreparationStage = Literal["scaffold", "migration", "validation"]
_SAFE_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class TipfRunOptions(RunOptions):
    """Run options of TiPF."""

    @model_validator(mode="after")
    def _devices_need_cuda(self) -> TipfRunOptions:
        return devices_need_cuda(self)


def tipf_run_options() -> RunOptionsDescriptor:
    """What TiPF offers on this machine."""
    return describe_run_options(
        APP_ID,
        TipfRunOptions,
        backends=("cpu", "cuda", "vulkan", "metal"),
        experimental_backends=("metal",),
        decomposed=True,
    )


class RunPreparationError(DocumentRefusedError):
    """A document cannot safely be converted into a TiPF ``RunSpec``."""

    def __init__(
        self,
        message: str,
        *,
        stage: RunPreparationStage,
        diagnostics: tuple[Diagnostic, ...] = (),
    ) -> None:
        super().__init__(message, diagnostics)
        self.stage = stage


def _identity_diagnostics(document: DocumentEnvelope) -> tuple[Diagnostic, ...]:
    diagnostics: list[Diagnostic] = []
    for field, actual, expected in (
        ("app_id", document.app_id, APP_ID),
        ("schema_id", document.schema_id, SCHEMA_ID),
        ("schema_version", str(document.schema_version), str(DOCUMENT_VERSION)),
    ):
        if actual == expected:
            continue
        diagnostics.append(
            Diagnostic(
                code="tipf.run.document_identity",
                severity=Severity.ERROR,
                message=f"TiPF run preparation requires {field}={expected!r}, got {actual!r}.",
                source=DiagnosticSource.PROVIDER,
                details={"field": field, "expected": expected, "actual": actual},
            )
        )
    return tuple(diagnostics)


def _failure_stage(diagnostics: tuple[Diagnostic, ...]) -> RunPreparationStage:
    codes = {item.code for item in diagnostics}
    if any(code.startswith("tipf.scaffold.") for code in codes):
        return "scaffold"
    if "tipf.migration.required" in codes:
        return "migration"
    return "validation"


def _check_metal_scope(
    backend: str, precision: str, solver_kind: str, *, from_options: bool
) -> None:
    """Refuse a Metal run outside its experimental scope (f32; explicit_fd or imex_fd)."""
    from tipf.backend import check_metal_scope

    try:
        check_metal_scope(precision, solver_kind, arch_name=backend)
    except ValueError as exc:
        diagnostic = Diagnostic(
            code="tipf.run.metal_scope",
            severity=Severity.ERROR,
            message=str(exc),
            source=DiagnosticSource.PROVIDER,
            pointer="/optimization",
            details={"backend": backend, "precision": precision, "solver_kind": solver_kind},
        )
        diagnostics = (diagnostic,)
        if from_options:
            option = scoped_diagnostic(
                RUN_OPTIONS_SCOPE, "/backend", str(exc), code="tipf.run.metal_scope"
            )
            diagnostics = (option, diagnostic)
        raise RunPreparationError(str(exc), stage="validation", diagnostics=diagnostics) from exc


def _selected_backend() -> str:
    backend = os.environ.get("TI_BACKEND", "cpu").strip().lower()
    if backend in SUPPORTED_BACKENDS:
        return backend
    supported = ", ".join(sorted(SUPPORTED_BACKENDS))
    diagnostic = Diagnostic(
        code="tipf.run.unsupported_backend",
        severity=Severity.ERROR,
        message=f"Unsupported TiPF backend {backend!r}.",
        source=DiagnosticSource.PROVIDER,
        pointer="/optimization",
        details={"backend": backend, "supported": sorted(SUPPORTED_BACKENDS)},
    )
    raise RunPreparationError(
        f"unsupported TI_BACKEND {backend!r}; expected one of: {supported}",
        stage="validation",
        diagnostics=(diagnostic,),
    )


def _safe_run_name(value: Any) -> str:
    name = str(value).strip()
    candidate = Path(name)
    if (
        not name
        or name in {".", ".."}
        or candidate.is_absolute()
        or len(candidate.parts) != 1
        or "/" in name
        or "\\" in name
        or _SAFE_RUN_NAME.fullmatch(name) is None
    ):
        diagnostic = Diagnostic(
            code="tipf.run.unsafe_name",
            severity=Severity.ERROR,
            message="TiPF run names must be one non-empty path-safe component.",
            source=DiagnosticSource.PROVIDER,
            pointer="/name",
            details={"name": name},
        )
        raise RunPreparationError(
            "TiPF run name would escape or alias its contained output directory",
            stage="validation",
            diagnostics=(diagnostic,),
        )
    return name


def _resolve_inputs(
    staged: dict[str, Any], document: DocumentEnvelope, repository_root: str | Path
) -> None:
    """Put the absolute path of every input into ``staged``; the run works in another folder."""
    missing: list[Diagnostic] = []
    for pointer, authored in named_input_files(document.authored, INPUT_FILE_FIELDS):
        resolution = resolve_resource_path(
            authored,
            source=document.source,
            repository_root=repository_root,
            folder=pointer in INPUT_FOLDER_FIELDS,
        )
        if resolution.exists:
            replace_input_file(staged, pointer, str(resolution.resolved))
            continue
        missing.append(
            Diagnostic(
                code="tipf.run.input_missing",
                severity=Severity.ERROR,
                message=f"Run input {authored} does not exist.",
                source=DiagnosticSource.PROVIDER,
                pointer=pointer,
                details=resolution.as_json(pointer),
            )
        )
    if missing:
        raise RunPreparationError(
            "one or more TiPF run inputs are missing",
            stage="validation",
            diagnostics=tuple(missing),
        )


def _contain_outputs(staged: dict[str, Any]) -> tuple[str, str, str]:
    name = _safe_run_name(staged.get("name"))
    output, restart = staged.get("output"), staged.get("restart")
    if not isinstance(output, dict) or not isinstance(restart, dict):  # SimConfig invariant
        raise RunPreparationError(
            "normalized TiPF output or restart configuration is not a mapping",
            stage="validation",
        )
    output["directory"] = "results"
    restart["checkpoint_directory"] = "checkpoints"
    return name, str(output["handoff"]), str(output["format"])


def _artifact_declarations(
    name: str,
    handoff: str,
    visualization_format: str,
    *,
    decomposed: bool = False,
    checkpoints: bool = False,
) -> tuple[ArtifactDeclaration, ...]:
    root = f"results/{name}"
    if visualization_format == "npz":
        declarations: list[ArtifactDeclaration] = [
            ArtifactDeclaration(
                name="visualization",
                path=f"{root}/{name}_t*.npz",
                media_type="application/x-npz",
                optional=True,
            )
        ]
    else:
        declarations = [
            ArtifactDeclaration(
                name="visualization",
                path=f"{root}/*.vti",
                media_type="application/vnd.vtk.vti+xml",
                optional=True,
            ),
            ArtifactDeclaration(
                name="visualization",
                path=f"{root}/*.pvd",
                media_type="application/vnd.vtk.pvd+xml",
                optional=True,
            ),
        ]
    if decomposed:
        # The manifest lists the shards of every dump; they are too many to collect.
        declarations.append(
            ArtifactDeclaration(
                name="visualization",
                path=f"{root}/shards_manifest.json",
                media_type="application/json",
                optional=True,
            )
        )
    if checkpoints:
        declarations.append(
            ArtifactDeclaration(name="checkpoints", path="checkpoints/*", optional=True)
        )
    if handoff in {"label", "both"}:
        declarations.append(
            ArtifactDeclaration(
                name="handoff-label",
                path=f"{root}/handoff_label.npz",
                media_type="application/x-npz",
                optional=False,
            )
        )
    if handoff in {"continuous", "both"}:
        declarations.append(
            ArtifactDeclaration(
                name="handoff-continuous",
                path=f"{root}/handoff_continuous.npz",
                media_type="application/x-npz",
                optional=False,
            )
        )
    return tuple(declarations)


def prepare_tipf_run(
    document: DocumentEnvelope,
    *,
    repository_root: str | Path,
    options: RunOptions | None = None,
) -> RunSpec:
    """Validate and stage one exact, traceable TiPF schema-v2 run.

    A relative ``restart.restart_from`` is looked for in the folder of the case, then in
    ``repository_root``. Checkpoints go into the run folder, whatever the case names.
    """
    identity = _identity_diagnostics(document)
    if identity:
        stage: RunPreparationStage = (
            "migration" if str(document.schema_version) != str(DOCUMENT_VERSION) else "validation"
        )
        raise RunPreparationError(
            "document identity is not runnable by TiPF",
            stage=stage,
            diagnostics=identity,
        )

    evaluation = evaluate_document(document)
    if not evaluation.valid or not evaluation.runnable:
        diagnostics = evaluation.blocking_diagnostics
        raise RunPreparationError(
            "TiPF run preparation refused a non-runnable document",
            stage=_failure_stage(diagnostics),
            diagnostics=diagnostics,
        )

    normalized = normalize_document(document, repository_root=repository_root)
    if not isinstance(normalized.normalized, dict):  # pragma: no cover - normalization invariant
        raise RunPreparationError(
            "TiPF normalization did not produce a configuration mapping",
            stage="validation",
        )
    staged = deepcopy(normalized.normalized)
    _resolve_inputs(staged, document, repository_root)
    name, handoff, visualization_format = _contain_outputs(staged)
    checkpoints = staged["restart"]["checkpoint_frequency"] > 0
    rendered = yaml.safe_dump(staged, sort_keys=False)
    config_revision = f"sha256:{hashlib.sha256(rendered.encode('utf-8')).hexdigest()}"
    if options is None:
        plan = launch_without_options(_selected_backend())
    else:
        plan = plan_launch(
            options,
            options_model=TipfRunOptions,
            parallel=staged.get("parallel"),
            decomposition=DECOMPOSITION,
        )
    precision = str(staged["optimization"]["ti_type"])
    _check_metal_scope(
        plan.backend,
        precision,
        str(staged.get("solver", {}).get("kind", "")),
        from_options=options is not None,
    )
    schema = schema_bundle()

    return RunSpec(
        argv=(
            sys.executable,
            "-m",
            "tipf.capabilities.runner",
            "config.yaml",
            "--backend",
            plan.backend,
            "--default-fp",
            precision,
            *plan.runner_arguments(),
        ),
        staging=(
            StagingEntry(action=StagingAction.WRITE, target="config.yaml", content=rendered),
            StagingEntry(action=StagingAction.MKDIR, target="runtime-home"),
            StagingEntry(action=StagingAction.MKDIR, target="results"),
            StagingEntry(action=StagingAction.MKDIR, target="checkpoints"),
        ),
        env=(EnvEntry(name="HOME", value="runtime-home"),),
        artifacts=_artifact_declarations(
            name,
            handoff,
            visualization_format,
            decomposed=plan.processes > 1,
            checkpoints=checkpoints,
        ),
        app_id=APP_ID,
        provider_revision=PROVIDER_REVISION,
        document_schema_id=SCHEMA_ID,
        document_schema_version=str(DOCUMENT_VERSION),
        document_schema_revision=schema.revision,
        staged_config_revision=config_revision,
        backend=plan.backend,
        taichi_default_fp=precision,
        run_name=name,
        **plan.record(),
    )


__all__ = [
    "SUPPORTED_BACKENDS",
    "RunPreparationError",
    "TipfRunOptions",
    "prepare_tipf_run",
    "tipf_run_options",
]
