"""TiFFT run preparation for the neutral capability supervisor: ``prepare_tifft_run``.

Turns an evaluated document into a RunSpec; spawning and cancellation stay in ``nw_capabilities``.
"""

from __future__ import annotations

import hashlib
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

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
    resolve_resource_path,
    schema_bundle,
)

# No "metal": not supported on Metal (docs/backend_support.md); the run is refused up front.
SUPPORTED_TAICHI_BACKENDS = frozenset({"cpu", "cuda", "vulkan"})
_RESOURCE_POINTERS = (("/microstructure/params/path", ("microstructure", "params", "path")),)


class RunPreparationError(ValueError):
    """A document cannot safely be converted into a runnable TiFFT RunSpec."""

    def __init__(self, message: str, diagnostics: tuple[Diagnostic, ...] = ()) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


def _value_at(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for token in tokens:
        if not isinstance(current, dict) or token not in current:
            return None
        current = current[token]
    return current


def _set_value(document: dict[str, Any], tokens: tuple[str, ...], value: Any) -> None:
    current = document
    for token in tokens[:-1]:
        child = current.get(token)
        if not isinstance(child, dict):
            raise RunPreparationError(f"cannot stage resource at /{'/'.join(tokens)}")
        current = child
    current[tokens[-1]] = value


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
    for pointer, tokens in _RESOURCE_POINTERS:
        authored = _value_at(document.authored, tokens)
        if authored is None:
            continue
        resolution = resolve_resource_path(
            authored, source=document.source, repository_root=repository_root
        )
        if not resolution.exists:
            missing.append(
                Diagnostic(
                    code="tifft.run.input_missing",
                    severity=Severity.ERROR,
                    message=f"Run input {authored!s} does not exist.",
                    source=DiagnosticSource.PROVIDER,
                    pointer=pointer,
                    details=resolution.as_json(pointer),
                )
            )
            continue
        _set_value(staged, tokens, str(resolution.resolved))
    if missing:
        raise RunPreparationError("one or more TiFFT run inputs are missing", tuple(missing))


def _contain_outputs(staged: dict[str, Any]) -> None:
    output = staged.get("output")
    if not isinstance(output, dict):
        raise RunPreparationError("normalized TiFFT output configuration is not a mapping")
    output["directory"] = "results"

    debug = staged.get("debug")
    if isinstance(debug, dict):
        if debug.get("solver_iteration_csv") is not None:
            debug["solver_iteration_csv"] = "diagnostics/solver_iterations.csv"
        if debug.get("step_diagnostics_csv") is not None:
            debug["step_diagnostics_csv"] = "diagnostics/step_diagnostics.csv"


def prepare_tifft_run(
    document: DocumentEnvelope,
    *,
    repository_root: str | Path,
) -> RunSpec:
    """Prepare one evaluated TiFFT document for neutral supervised execution."""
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
    _contain_outputs(staged)

    optimization = staged.get("optimization")
    if not isinstance(optimization, dict) or optimization.get("ti_type") not in {"f32", "f64"}:
        raise RunPreparationError("normalized TiFFT precision is invalid")
    precision = str(optimization["ti_type"])
    rendered = yaml.safe_dump(staged, allow_unicode=True, sort_keys=False)
    config_revision = f"sha256:{hashlib.sha256(rendered.encode('utf-8')).hexdigest()}"
    backend = _selected_backend()
    schema = schema_bundle()

    return RunSpec(
        argv=(
            sys.executable,
            "-m",
            "tifft.capabilities.runner",
            "config.yaml",
            "--backend",
            backend,
            "--default-fp",
            precision,
        ),
        env=(EnvEntry(name="HOME", value="runtime-home"),),
        staging=(
            StagingEntry(action=StagingAction.WRITE, target="config.yaml", content=rendered),
            StagingEntry(action=StagingAction.MKDIR, target="runtime-home"),
            StagingEntry(action=StagingAction.MKDIR, target="results"),
            StagingEntry(action=StagingAction.MKDIR, target="diagnostics"),
        ),
        artifacts=(
            ArtifactDeclaration(name="results", path="results/*"),
            ArtifactDeclaration(name="results", path="results/**/*"),
            ArtifactDeclaration(name="diagnostics", path="diagnostics/*"),
            ArtifactDeclaration(name="diagnostics", path="diagnostics/**/*"),
        ),
        app_id=APP_ID,
        provider_revision=PROVIDER_REVISION,
        document_schema_id=SCHEMA_ID,
        document_schema_version=str(DOCUMENT_VERSION),
        document_schema_revision=schema.revision,
        staged_config_revision=config_revision,
        backend=backend,
        taichi_default_fp=precision,
        torch_device=optimization.get("torch_device", "auto"),
    )


__all__ = [
    "SUPPORTED_TAICHI_BACKENDS",
    "RunPreparationError",
    "prepare_tifft_run",
]
