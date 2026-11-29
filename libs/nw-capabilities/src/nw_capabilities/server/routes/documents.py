"""Provider-neutral document lifecycle HTTP routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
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
    SemanticVersion,
    SourceFormat,
)
from ...registry import ProviderRegistry
from ...services import ServiceBoundaryError, ServicePolicy
from ...services.documents import DocumentService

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


def _service(request: Request) -> DocumentService:
    policy = getattr(request.app.state, "service_policy", None)
    return DocumentService(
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
