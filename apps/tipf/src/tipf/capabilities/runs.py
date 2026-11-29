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

from nw_capabilities.contracts import (
    ArtifactDeclaration,
    Diagnostic,
    DiagnosticSource,
    DocumentEnvelope,
    EnvEntry,
    RunSpec,
    Severity,
    StagingAction,
    StagingEntry,
)

from .documents import (
    APP_ID,
    DOCUMENT_VERSION,
    PROVIDER_REVISION,
    SCHEMA_ID,
    evaluate_document,
    normalize_document,
    schema_bundle,
)

SUPPORTED_BACKENDS = frozenset({"cpu", "cuda", "metal", "vulkan"})
RunPreparationStage = Literal["scaffold", "migration", "validation"]
_SAFE_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class RunPreparationError(ValueError):
    """A document cannot safely be converted into a TiPF ``RunSpec``."""

    def __init__(
        self,
        message: str,
        *,
        stage: RunPreparationStage,
        diagnostics: tuple[Diagnostic, ...] = (),
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.diagnostics = diagnostics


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


def _check_metal_scope(backend: str, precision: str, solver_kind: str) -> None:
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
        raise RunPreparationError(str(exc), stage="validation", diagnostics=(diagnostic,)) from exc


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


def _contain_outputs(staged: dict[str, Any]) -> tuple[str, str, str]:
    name = _safe_run_name(staged.get("name"))
    output = staged.get("output")
    if not isinstance(output, dict):  # normalized SimConfig invariant
        raise RunPreparationError(
            "normalized TiPF output configuration is not a mapping",
            stage="validation",
        )
    output["directory"] = "results"
    return name, str(output["handoff"]), str(output["format"])


def _artifact_declarations(
    name: str,
    handoff: str,
    visualization_format: str,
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
) -> RunSpec:
    """Validate and stage one exact, traceable TiPF schema-v2 run."""
    del repository_root  # Reserved for app-owned resource staging when file inputs are wired.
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

    normalized = normalize_document(document)
    if not isinstance(normalized.normalized, dict):  # pragma: no cover - normalization invariant
        raise RunPreparationError(
            "TiPF normalization did not produce a configuration mapping",
            stage="validation",
        )
    staged = deepcopy(normalized.normalized)
    name, handoff, visualization_format = _contain_outputs(staged)
    rendered = yaml.safe_dump(staged, sort_keys=False)
    config_revision = f"sha256:{hashlib.sha256(rendered.encode('utf-8')).hexdigest()}"
    backend = _selected_backend()
    precision = str(staged["optimization"]["ti_type"])
    _check_metal_scope(backend, precision, str(staged.get("solver", {}).get("kind", "")))
    schema = schema_bundle()

    return RunSpec(
        argv=(
            sys.executable,
            "-m",
            "tipf.capabilities.runner",
            "config.yaml",
            "--backend",
            backend,
            "--default-fp",
            precision,
        ),
        staging=(
            StagingEntry(action=StagingAction.WRITE, target="config.yaml", content=rendered),
            StagingEntry(action=StagingAction.MKDIR, target="runtime-home"),
            StagingEntry(action=StagingAction.MKDIR, target="results"),
        ),
        env=(EnvEntry(name="HOME", value="runtime-home"),),
        artifacts=_artifact_declarations(name, handoff, visualization_format),
        app_id=APP_ID,
        provider_revision=PROVIDER_REVISION,
        document_schema_id=SCHEMA_ID,
        document_schema_version=str(DOCUMENT_VERSION),
        document_schema_revision=schema.revision,
        staged_config_revision=config_revision,
        backend=backend,
        taichi_default_fp=precision,
        run_name=name,
    )


__all__ = [
    "SUPPORTED_BACKENDS",
    "RunPreparationError",
    "prepare_tipf_run",
]
