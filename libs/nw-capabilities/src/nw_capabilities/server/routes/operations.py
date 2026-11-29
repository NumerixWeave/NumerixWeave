"""Provider-neutral operation discovery and invocation HTTP routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from ...contracts import ErrorEnvelope, OperationRequest, OperationResult, OperationSpec
from ...registry import ProviderRegistry
from ...services import ServiceBoundaryError, ServicePolicy
from ...services.operations import OperationService

APP_OPERATIONS_PATH = "/api/apps/{app_id}/operations"

router = APIRouter(tags=["operations"])


class OperationInvocationBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input: Any = None
    allow_side_effects: bool = False


def _registry(request: Request) -> ProviderRegistry:
    registry = request.app.state.provider_registry
    if not isinstance(registry, ProviderRegistry):  # pragma: no cover - app invariant
        raise RuntimeError("capability app state is missing its provider registry")
    return registry


def _service(request: Request) -> OperationService:
    policy = getattr(request.app.state, "service_policy", None)
    return OperationService(
        _registry(request),
        policy=policy if isinstance(policy, ServicePolicy) else None,
    )


async def _call(call: Any) -> Any:
    try:
        return await run_in_threadpool(call)
    except ServiceBoundaryError as exception:
        return JSONResponse(
            status_code=exception.status_code,
            content=exception.error.model_dump(mode="json"),
        )


_ERROR_RESPONSES = {
    404: {"model": ErrorEnvelope},
    409: {"model": ErrorEnvelope},
    413: {"model": ErrorEnvelope},
    422: {"model": ErrorEnvelope},
    502: {"model": ErrorEnvelope},
    503: {"model": ErrorEnvelope},
    504: {"model": ErrorEnvelope},
}


@router.get(
    APP_OPERATIONS_PATH,
    response_model=tuple[OperationSpec, ...],
    responses=_ERROR_RESPONSES,
    operation_id="listOperations",
)
async def list_operations(app_id: str, request: Request) -> Any:
    return await _call(lambda: _service(request).list(app_id))


@router.post(
    f"{APP_OPERATIONS_PATH}/{{operation_id}}",
    response_model=OperationResult,
    responses=_ERROR_RESPONSES,
    operation_id="invokeOperation",
)
async def invoke_operation(
    app_id: str,
    operation_id: str,
    payload: OperationInvocationBody,
    request: Request,
) -> Any:
    operation_request = OperationRequest(
        app_id=app_id,
        operation_id=operation_id,
        input=payload.input,
    )
    return await _call(
        lambda: _service(request).invoke(
            app_id,
            operation_request,
            allow_side_effects=payload.allow_side_effects,
        )
    )


def install_operation_routes(app: FastAPI) -> None:
    app.include_router(router)


__all__ = ["APP_OPERATIONS_PATH", "install_operation_routes", "router"]
