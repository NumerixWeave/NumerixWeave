"""Connection-independent run start, status, SSE replay, and cancellation routes."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from typing import Any, TypeAlias

from fastapi import APIRouter, FastAPI, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from ...contracts import DocumentEnvelope, ErrorCode, ErrorEnvelope, RunSpec
from ...process_supervisor import (
    ArtifactResolutionError,
    ProcessSupervisor,
    RunPolicyError,
    RunStatus,
    UnknownRunError,
)
from ...services import ServiceBoundaryError
from ..handshake import SERVICE_PROTOCOL_VERSION

RUNS_PATH = "/api/runs"

RunSpecResolver: TypeAlias = Callable[
    [str, DocumentEnvelope],
    RunSpec | Awaitable[RunSpec],
]


class StartRunRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    app_id: str
    document: DocumentEnvelope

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
) -> RunSpec:
    if inspect.iscoroutinefunction(resolver):
        value = await resolver(app_id, document)
    else:
        value = await asyncio.to_thread(resolver, app_id, document)
        if inspect.isawaitable(value):
            value = await value
    if not isinstance(value, RunSpec):
        raise TypeError("provider prepare_run must return a structured RunSpec")
    return RunSpec.model_validate(value.model_dump(mode="python"))


@router.post(
    "",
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
async def start_run(body: StartRunRequest, request: Request) -> Any:
    try:
        spec = await _resolve_provider_spec(_resolver(request), body.app_id, body.document)
        return await _supervisor(request).start(spec)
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
    "install_run_routes",
    "resolve_run_artifact",
    "router",
    "run_events",
    "run_status",
    "start_run",
]
