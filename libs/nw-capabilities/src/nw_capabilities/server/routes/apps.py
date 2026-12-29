"""Installed-app inventory and selected-provider metadata routes.

Every answer can need a provider process, so each is made in a worker thread and the service
keeps answering other requests meanwhile.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from ...contracts import (
    AppInventory,
    AppManifest,
    AuthoringProfile,
    Catalog,
    ErrorEnvelope,
    RunOptionsDescriptor,
    SchemaBundle,
    Template,
    Workflow,
)
from ...discovery import DuplicateProviderIdError
from ...registry import (
    ProviderRegistry,
    ProviderUnavailableError,
    UnknownAppError,
)
from ...services import ServiceBoundaryError, unavailable_status
from ...services.run_options import RunOptionsService

APPS_PATH = "/api/apps"

router = APIRouter(prefix=APPS_PATH, tags=["apps"])

_METADATA_ERRORS: dict[int | str, dict[str, Any]] = {
    404: {"model": ErrorEnvelope},
    409: {"model": ErrorEnvelope},
    503: {"model": ErrorEnvelope},
    504: {"model": ErrorEnvelope},
}


def _registry(request: Request) -> ProviderRegistry:
    registry = request.app.state.provider_registry
    if not isinstance(registry, ProviderRegistry):  # pragma: no cover - app invariant
        raise RuntimeError("capability app state is missing its provider registry")
    return registry


def _error_response(error: ErrorEnvelope, status_code: int) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=error.model_dump(mode="json"))


async def _provider_metadata(call: Callable[..., Any], *arguments: Any) -> Any:
    try:
        return await run_in_threadpool(call, *arguments)
    except UnknownAppError as exception:
        return _error_response(exception.error, 404)
    except ProviderUnavailableError as exception:
        return _error_response(exception.error, unavailable_status(exception.error))
    except DuplicateProviderIdError as exception:
        return _error_response(exception.error, 409)


@router.get(
    "",
    response_model=AppInventory,
    responses={409: {"model": ErrorEnvelope}},
    operation_id="listCapabilityProviders",
    summary="List installed capability providers without importing implementations",
)
async def list_apps(request: Request) -> Any:
    return await _provider_metadata(_registry(request).inventory)


@router.get(
    "/{app_id}/manifest",
    response_model=AppManifest,
    responses=_METADATA_ERRORS,
    operation_id="getCapabilityProviderManifest",
)
async def get_manifest(app_id: str, request: Request) -> Any:
    return await _provider_metadata(_registry(request).manifest, app_id)


@router.get(
    "/{app_id}/schemas",
    response_model=tuple[SchemaBundle, ...],
    responses=_METADATA_ERRORS,
    operation_id="getCapabilityProviderSchemas",
)
async def get_schemas(app_id: str, request: Request) -> Any:
    return await _provider_metadata(_registry(request).schemas, app_id)


@router.get(
    "/{app_id}/presentation",
    response_model=AuthoringProfile,
    responses=_METADATA_ERRORS,
    operation_id="getCapabilityProviderPresentation",
)
async def get_presentation(app_id: str, request: Request) -> Any:
    return await _provider_metadata(_registry(request).presentation, app_id)


@router.get(
    "/{app_id}/templates",
    response_model=tuple[Template, ...],
    responses=_METADATA_ERRORS,
    operation_id="getCapabilityProviderTemplates",
)
async def get_templates(app_id: str, request: Request) -> Any:
    return await _provider_metadata(_registry(request).templates, app_id)


@router.get(
    "/{app_id}/workflows",
    response_model=tuple[Workflow, ...],
    responses=_METADATA_ERRORS,
    operation_id="getCapabilityProviderWorkflows",
)
async def get_workflows(app_id: str, request: Request) -> Any:
    return await _provider_metadata(_registry(request).workflows, app_id)


@router.get(
    "/{app_id}/catalogs",
    response_model=tuple[Catalog, ...],
    responses=_METADATA_ERRORS,
    operation_id="getCapabilityProviderCatalogs",
)
async def get_catalogs(app_id: str, request: Request) -> Any:
    return await _provider_metadata(_registry(request).catalogs, app_id)


@router.get(
    "/{app_id}/run-options",
    response_model=RunOptionsDescriptor,
    responses={
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        502: {"model": ErrorEnvelope},
        503: {"model": ErrorEnvelope},
    },
    operation_id="getCapabilityProviderRunOptions",
    summary="Run options of an app on this machine; refresh asks the machine again",
)
async def get_run_options(app_id: str, request: Request, refresh: bool = False) -> Any:
    service = request.app.state.run_options_service
    if not isinstance(service, RunOptionsService):  # pragma: no cover - app invariant
        raise RuntimeError("capability app state is missing its run options service")
    try:
        return await asyncio.to_thread(service.describe, app_id, refresh=refresh)
    except ServiceBoundaryError as exception:
        return _error_response(exception.error, exception.status_code)


def install_app_routes(app: FastAPI) -> None:
    app.include_router(router)


__all__ = ["APPS_PATH", "install_app_routes", "router"]
