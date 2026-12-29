"""Provider-neutral document lifecycle HTTP routes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field

from ...contracts import (
    DocumentEnvelope,
    DocumentSource,
    ErrorEnvelope,
    EvaluationResult,
    MigrationResult,
    ParseResult,
    RecognitionResult,
    RenderProfile,
    RenderResult,
    RunOptions,
    SemanticVersion,
    SourceFormat,
)
from ...registry import ProviderRegistry
from ...services import ServiceBoundaryError, ServicePolicy
from ...services.checks import CaseCheck, CaseCheckService
from ...services.documents import DocumentService
from .runs import concerns_run_options, malformed_start

DOCUMENTS_PATH = "/api/documents"
APP_DOCUMENTS_PATH = "/api/apps/{app_id}/documents"

router = APIRouter(tags=["documents"])


class RecognitionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str
    source: DocumentSource | None = None


class ParseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str
    source: DocumentSource


class CheckRequest(ParseRequest):
    #: The options of the start to check for, as in ``POST /api/runs``.
    options: RunOptions | None = None


class DocumentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: DocumentEnvelope


class MigrationRequest(DocumentRequest):
    target_version: SemanticVersion


class RenderingRequest(DocumentRequest):
    profile: RenderProfile
    source_format: SourceFormat = Field(alias="format")
    use_normalized: bool = False


def _registry(request: Request) -> ProviderRegistry:
    registry = request.app.state.provider_registry
    if not isinstance(registry, ProviderRegistry):  # pragma: no cover - app invariant
        raise RuntimeError("capability app state is missing its provider registry")
    return registry


def _policy(request: Request) -> ServicePolicy | None:
    policy = getattr(request.app.state, "service_policy", None)
    return policy if isinstance(policy, ServicePolicy) else None


def _service(request: Request) -> DocumentService:
    return DocumentService(_registry(request), policy=_policy(request))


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


@router.post(
    f"{DOCUMENTS_PATH}/recognize",
    response_model=RecognitionResult,
    responses=_ERROR_RESPONSES,
    operation_id="recognizeDocument",
)
async def recognize_document(payload: RecognitionRequest, request: Request) -> Any:
    return await _call(
        lambda: _service(request).recognize(payload.content.encode("utf-8"), payload.source)
    )


@router.post(
    f"{APP_DOCUMENTS_PATH}/parse",
    response_model=ParseResult,
    responses=_ERROR_RESPONSES,
    operation_id="parseDocument",
)
async def parse_document(app_id: str, payload: ParseRequest, request: Request) -> Any:
    return await _call(
        lambda: _service(request).parse(
            app_id,
            payload.content.encode("utf-8"),
            payload.source,
        )
    )


class _CheckRoute(APIRoute):
    """Answers malformed run options as a start does; other body errors keep FastAPI's shape."""

    def get_route_handler(self) -> Callable[[Request], Any]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as exception:
                errors = [item for item in exception.errors() if concerns_run_options(item)]
                if not errors:
                    raise
                refusal = malformed_start(errors)
                return JSONResponse(
                    status_code=refusal.status_code, content=refusal.error.model_dump(mode="json")
                )

        return handle


async def check_document(app_id: str, payload: CheckRequest, request: Request) -> Any:
    service = CaseCheckService(
        _registry(request),
        policy=_policy(request),
        run_options=getattr(request.app.state, "run_options_service", None),
    )
    return await _call(
        lambda: service.check(
            app_id,
            payload.content.encode("utf-8"),
            payload.source,
            payload.options,
        )
    )


router.add_api_route(
    f"{APP_DOCUMENTS_PATH}/check",
    check_document,
    methods=["POST"],
    route_class_override=_CheckRoute,
    response_model=CaseCheck,
    responses=_ERROR_RESPONSES,
    operation_id="checkDocument",
)


@router.post(
    f"{APP_DOCUMENTS_PATH}/evaluate",
    response_model=EvaluationResult,
    responses=_ERROR_RESPONSES,
    operation_id="evaluateDocument",
)
async def evaluate_document(app_id: str, payload: DocumentRequest, request: Request) -> Any:
    return await _call(lambda: _service(request).evaluate(app_id, payload.document))


@router.post(
    f"{APP_DOCUMENTS_PATH}/normalize",
    response_model=DocumentEnvelope,
    responses=_ERROR_RESPONSES,
    operation_id="normalizeDocument",
)
async def normalize_document(app_id: str, payload: DocumentRequest, request: Request) -> Any:
    return await _call(lambda: _service(request).normalize(app_id, payload.document))


@router.post(
    f"{APP_DOCUMENTS_PATH}/migrate",
    response_model=MigrationResult,
    responses=_ERROR_RESPONSES,
    operation_id="migrateDocument",
)
async def migrate_document(app_id: str, payload: MigrationRequest, request: Request) -> Any:
    return await _call(
        lambda: _service(request).migrate(
            app_id,
            payload.document,
            payload.target_version,
        )
    )


@router.post(
    f"{APP_DOCUMENTS_PATH}/render",
    response_model=RenderResult,
    responses=_ERROR_RESPONSES,
    operation_id="renderDocument",
)
async def render_document(app_id: str, payload: RenderingRequest, request: Request) -> Any:
    return await _call(
        lambda: _service(request).render(
            app_id,
            payload.document,
            payload.profile,
            payload.source_format,
            use_normalized=payload.use_normalized,
        )
    )


def install_document_routes(app: FastAPI) -> None:
    app.include_router(router)


__all__ = [
    "APP_DOCUMENTS_PATH",
    "DOCUMENTS_PATH",
    "install_document_routes",
    "router",
]
