"""Connection-independent run start, status, SSE replay, and cancellation routes."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, TypeAlias

from fastapi import APIRouter, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from ...contracts import (
    DiagnosticSource,
    DocumentEnvelope,
    ErrorCode,
    ErrorEnvelope,
    RunOptions,
    RunSpec,
    format_pointer,
)
from ...gpu_claims import GpusInUseError
from ...process_supervisor import (
    ArtifactResolutionError,
    ProcessSupervisor,
    RunPolicyError,
    RunStatus,
    UnknownRunError,
)
from ...run_refusals import (
    DOCUMENT_SCOPE,
    RUN_OPTIONS_SCOPE,
    run_option_diagnostics,
    scoped_diagnostic,
)
from ...services import ServiceBoundaryError, refusal_error
from ..handshake import SERVICE_PROTOCOL_VERSION

RUNS_PATH = "/api/runs"

#: Called as ``(app_id, document)``, or ``(app_id, document, options)`` when a start carries
#: run options. A resolver with two parameters takes starts without options only.
RunSpecResolver: TypeAlias = Callable[..., RunSpec | Awaitable[RunSpec]]


class StartRunRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    app_id: str
    document: DocumentEnvelope
    #: Absent or null: the start the app makes without options.
    options: RunOptions | None = None

    @model_validator(mode="after")
    def _selected_app_matches_document(self) -> StartRunRequest:
        if self.app_id != self.document.app_id:
            raise ValueError("selected app_id must match document.app_id")
        return self


class ResolveArtifactRequest(BaseModel):
    """One opaque handle previously issued in a run artifact event."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    handle: str


class ResolvedArtifactPath(BaseModel):
    """Contained local file projection consumed only by the native opener."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str


class _StartRunRoute(APIRoute):
    """Answers a malformed start request with an :class:`ErrorEnvelope`.

    The other routes keep FastAPI's own shape for body errors, which their clients know.
    """

    def get_route_handler(self) -> Callable[[Request], Any]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as exception:
                return _boundary_error(malformed_start(exception.errors()))

        return handle


def concerns_run_options(error: Any) -> bool:
    """Whether a body error lies in the ``options`` of the request."""
    return tuple(error["loc"][:2]) == ("body", "options")


def malformed_start(errors: Sequence[Any]) -> ServiceBoundaryError:
    """The findings of the options first, then those of the rest of the body."""
    source = DiagnosticSource.SERVICE
    in_options = [error for error in errors if concerns_run_options(error)]
    diagnostics = list(run_option_diagnostics(in_options, source=source, skip=2))
    authored = ("body", "document", "authored")
    for error in errors:
        if error in in_options:
            continue
        location = tuple(error["loc"])
        inside = location[:3] == authored
        # The location of a JSON syntax error is an offset, not a field.
        field = () if error["type"] == "json_invalid" else location[1:]
        diagnostics.append(
            scoped_diagnostic(
                DOCUMENT_SCOPE,
                format_pointer(str(part) for part in location[3:]) if inside else "",
                str(error["msg"]).removeprefix("Value error, "),
                code="run_request_invalid",
                source=source,
                request_pointer=format_pointer(str(part) for part in field),
            )
        )
    code = ErrorCode.RUN_OPTIONS_INVALID if in_options else ErrorCode.RUN_REFUSED
    message = "the run options are not valid" if in_options else "the start request is not valid"
    details = {} if in_options else {"request_pointer": diagnostics[0].details["request_pointer"]}
    return refusal_error(code, message, diagnostics[0].message, tuple(diagnostics), **details)


router = APIRouter(prefix=RUNS_PATH, tags=["runs"])


def _supervisor(request: Request) -> ProcessSupervisor:
    value = getattr(request.app.state, "run_supervisor", None)
    if not isinstance(value, ProcessSupervisor):  # pragma: no cover - installer invariant
        raise RuntimeError("capability app state is missing its process supervisor")
    return value


def _resolver(request: Request) -> RunSpecResolver:
    value = getattr(request.app.state, "run_spec_resolver", None)
    if not callable(value):  # pragma: no cover - installer invariant
        raise RuntimeError("capability app state is missing its RunSpec resolver")
    return value


def _error(code: str, message: str, status_code: int, **details: Any) -> JSONResponse:
    envelope = ErrorEnvelope(
        code=code,
        message=message,
        details=details,
        producer_version=SERVICE_PROTOCOL_VERSION,
    )
    return JSONResponse(status_code=status_code, content=envelope.model_dump(mode="json"))


def _boundary_error(exception: ServiceBoundaryError) -> JSONResponse:
    return JSONResponse(
        status_code=exception.status_code,
        content=exception.error.model_dump(mode="json"),
    )


async def _resolve_provider_spec(
    resolver: RunSpecResolver,
    app_id: str,
    document: DocumentEnvelope,
    options: RunOptions | None,
) -> RunSpec:
    arguments: tuple[Any, ...] = (app_id, document)
    if options is not None:
        arguments = (*arguments, options)
        try:
            inspect.signature(resolver).bind(*arguments)
        except TypeError as exception:
            raise refusal_error(
                ErrorCode.RUN_OPTIONS_UNSUPPORTED,
                f"{app_id} takes no run options",
                "This service starts runs without options only.",
                app_id=app_id,
            ) from exception
    if inspect.iscoroutinefunction(resolver):
        value = await resolver(*arguments)
    else:
        value = await asyncio.to_thread(resolver, *arguments)
        if inspect.isawaitable(value):
            value = await value
    if not isinstance(value, RunSpec):
        raise TypeError("provider prepare_run must return a structured RunSpec")
    return RunSpec.model_validate(value.model_dump(mode="python"))


def _gpus_in_use(app_id: str, options: RunOptions, reason: str) -> ServiceBoundaryError:
    """The refusal of a start whose GPUs another run holds.

    It points at ``devices``, where other GPUs can be named, or at the number of processes
    when that alone decided how many are taken.
    """
    pointer = "/processes" if options.devices is None and options.processes > 1 else "/devices"
    code = ErrorCode.RUN_OPTION_UNAVAILABLE
    finding = scoped_diagnostic(
        RUN_OPTIONS_SCOPE, pointer, reason, code=code, source=DiagnosticSource.SERVICE
    )
    advice = "Choose other GPUs, or wait until the other run has ended."
    return refusal_error(code, reason, advice, (finding,), app_id=app_id)


async def start_run(body: StartRunRequest, request: Request) -> Any:
    try:
        spec = await _resolve_provider_spec(
            _resolver(request), body.app_id, body.document, body.options
        )
        # The preparation can take longer than the client waits. A run that it never hears of
        # would hold the GPU without anybody who can stop it.
        gone = request.is_disconnected
        if await gone():
            return _error(
                "start_abandoned", "the client left before the run was started", 409, stage="start"
            )
        if body.options is None:
            # A client that sends no options may not know of them, nor of this refusal. Its
            # runs share a GPU as they always did, and hold it against starts with options.
            return await _supervisor(request).start(spec, abandoned=gone)
        try:
            return await _supervisor(request).start(spec, refuse_busy_gpus=True, abandoned=gone)
        except GpusInUseError as exception:
            raise _gpus_in_use(body.app_id, body.options, str(exception)) from exception
    except ServiceBoundaryError as exception:
        return _boundary_error(exception)
    except (RunPolicyError, TypeError, ValidationError, ValueError) as exception:
        return _error(
            ErrorCode.RUN_FAILED,
            "provider RunSpec was rejected by service execution policy",
            422,
            stage="run-spec-validation",
            exception_type=type(exception).__name__,
        )
    except Exception as exception:
        return _error(
            ErrorCode.RUN_FAILED,
            "the selected provider could not prepare the run",
            500,
            stage="provider-prepare-run",
            exception_type=type(exception).__name__,
        )


router.add_api_route(
    "",
    start_run,
    methods=["POST"],
    route_class_override=_StartRunRoute,
    response_model=RunStatus,
    status_code=202,
    responses={
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        413: {"model": ErrorEnvelope},
        422: {"model": ErrorEnvelope},
        502: {"model": ErrorEnvelope},
        503: {"model": ErrorEnvelope},
        504: {"model": ErrorEnvelope},
    },
    operation_id="startCapabilityRun",
)


@router.get(
    "/{run_id}",
    response_model=RunStatus,
    responses={404: {"model": ErrorEnvelope}},
    operation_id="getCapabilityRunStatus",
)
async def run_status(run_id: str, request: Request) -> Any:
    try:
        return _supervisor(request).status(run_id)
    except UnknownRunError:
        return _error("run_not_found", f"unknown run id {run_id!r}", 404, run_id=run_id)


@router.get(
    "/{run_id}/events",
    responses={404: {"model": ErrorEnvelope}},
    operation_id="streamCapabilityRunEvents",
)
async def run_events(
    run_id: str,
    request: Request,
    after: int = Query(default=-1, ge=-1),
) -> Any:
    supervisor = _supervisor(request)
    try:
        supervisor.status(run_id)
    except UnknownRunError:
        return _error("run_not_found", f"unknown run id {run_id!r}", 404, run_id=run_id)

    async def stream() -> Any:
        disconnected = False
        try:
            async for event in supervisor.subscribe(run_id, after=after):
                if await request.is_disconnected():
                    disconnected = True
                    return
                yield (
                    f"id: {event.sequence}\n"
                    f"event: {event.kind}\n"
                    f"data: {event.model_dump_json(exclude_none=True)}\n\n"
                )
        except asyncio.CancelledError:
            disconnected = True
            raise
        finally:
            if disconnected:
                task = asyncio.create_task(supervisor.handle_disconnect(run_id))
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    pass

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.delete(
    "/{run_id}",
    response_model=RunStatus,
    responses={404: {"model": ErrorEnvelope}},
    operation_id="cancelCapabilityRun",
)
async def cancel_run(run_id: str, request: Request) -> Any:
    try:
        return await _supervisor(request).cancel(run_id)
    except UnknownRunError:
        return _error("run_not_found", f"unknown run id {run_id!r}", 404, run_id=run_id)


@router.post(
    "/artifacts/resolve",
    response_model=ResolvedArtifactPath,
    responses={
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
    },
    operation_id="resolveCapabilityRunArtifact",
)
async def resolve_run_artifact(body: ResolveArtifactRequest, request: Request) -> Any:
    """Project an opaque completed-run artifact handle to one contained path."""

    try:
        path = _supervisor(request).resolve_artifact(body.handle)
    except ArtifactResolutionError as exception:
        if exception.reason == "not_completed":
            return _error(
                "artifact_not_ready",
                "the artifact is unavailable until its run completes successfully",
                409,
            )
        return _error(
            "artifact_unavailable",
            "the artifact handle is unknown, stale, or unavailable",
            404,
        )
    return ResolvedArtifactPath(path=str(path))


def bind_run_runtime(
    app: FastAPI,
    *,
    supervisor: ProcessSupervisor,
    resolve_run_spec: RunSpecResolver,
) -> None:
    """Bind runtime dependencies created and owned by the app lifespan."""

    app.state.run_supervisor = supervisor
    app.state.run_spec_resolver = resolve_run_spec


def install_run_routes(app: FastAPI) -> None:
    """Register run routes without creating or binding runtime resources."""

    app.include_router(router)


__all__ = [
    "RUNS_PATH",
    "ResolveArtifactRequest",
    "ResolvedArtifactPath",
    "RunSpecResolver",
    "StartRunRequest",
    "bind_run_runtime",
    "cancel_run",
    "concerns_run_options",
    "install_run_routes",
    "malformed_start",
    "resolve_run_artifact",
    "router",
    "run_events",
    "run_status",
    "start_run",
]
