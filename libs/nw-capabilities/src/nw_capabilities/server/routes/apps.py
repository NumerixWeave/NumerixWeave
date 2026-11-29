"""Installed-app inventory and selected-provider metadata routes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

from ...contracts import (
    AppInventory,
    AppManifest,
    AuthoringProfile,
    Catalog,
    ErrorCode,
    ErrorEnvelope,
    SchemaBundle,
    Template,
)
from ...discovery import DuplicateProviderIdError
from ...registry import (
    ProviderRegistry,
    ProviderUnavailableError,
    UnknownAppError,
)

APPS_PATH = "/api/apps"

router = APIRouter(prefix=APPS_PATH, tags=["apps"])


def _registry(request: Request) -> ProviderRegistry:
    registry = request.app.state.provider_registry
    if not isinstance(registry, ProviderRegistry):  # pragma: no cover - app invariant
        raise RuntimeError("capability app state is missing its provider registry")
    return registry


def _error_response(error: ErrorEnvelope, status_code: int) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=error.model_dump(mode="json"))


def _provider_metadata(call: Callable[[], Any]) -> Any:
    try:
        return call()
    except UnknownAppError as exception:
        return _error_response(exception.error, 404)
    except ProviderUnavailableError as exception:
        status_code = 409 if exception.error.code == ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR else 503
        return _error_response(exception.error, status_code)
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
    try:
        return _registry(request).inventory()
    except DuplicateProviderIdError as exception:
        return _error_response(exception.error, 409)


@router.get(
    "/{app_id}/manifest",
    response_model=AppManifest,
    responses={
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        503: {"model": ErrorEnvelope},
    },
    operation_id="getCapabilityProviderManifest",
)
async def get_manifest(app_id: str, request: Request) -> Any:
    return _provider_metadata(lambda: _registry(request).manifest(app_id))


@router.get(
    "/{app_id}/schemas",
    response_model=tuple[SchemaBundle, ...],
    responses={
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        503: {"model": ErrorEnvelope},
    },
    operation_id="getCapabilityProviderSchemas",
)
async def get_schemas(app_id: str, request: Request) -> Any:
    return _provider_metadata(lambda: _registry(request).schemas(app_id))


@router.get(
    "/{app_id}/presentation",
    response_model=AuthoringProfile,
    responses={
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        503: {"model": ErrorEnvelope},
    },
    operation_id="getCapabilityProviderPresentation",
)
async def get_presentation(app_id: str, request: Request) -> Any:
    return _provider_metadata(lambda: _registry(request).presentation(app_id))


@router.get(
    "/{app_id}/templates",
    response_model=tuple[Template, ...],
    responses={
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        503: {"model": ErrorEnvelope},
    },
    operation_id="getCapabilityProviderTemplates",
)
async def get_templates(app_id: str, request: Request) -> Any:
    return _provider_metadata(lambda: _registry(request).templates(app_id))


@router.get(
    "/{app_id}/catalogs",
    response_model=tuple[Catalog, ...],
    responses={
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        503: {"model": ErrorEnvelope},
    },
    operation_id="getCapabilityProviderCatalogs",
)
async def get_catalogs(app_id: str, request: Request) -> Any:
    return _provider_metadata(lambda: _registry(request).catalogs(app_id))


def install_app_routes(app: FastAPI) -> None:
    app.include_router(router)


__all__ = ["APPS_PATH", "install_app_routes", "router"]
