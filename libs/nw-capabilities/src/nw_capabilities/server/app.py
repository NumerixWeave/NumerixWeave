"""Import-light FastAPI shell for the NumerixWeave capability protocol."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI

from ..openapi import install_authoritative_openapi
from ..process_supervisor import ProcessSupervisor
from ..registry import ProviderRegistry
from ..services import ServicePolicy
from ..services.runs import RunPreparationService
from .auth import AUTH_HEADER, TokenAndCorsMiddleware, generate_token
from .handshake import (
    HEALTH_PATH,
    OPENAPI_PATH,
    SERVICE_NAME,
    SERVICE_PROTOCOL_VERSION,
    SYSTEM_PATH,
    HealthResponse,
    SystemMetadataResponse,
    service_version,
)
from .routes import (
    bind_run_runtime,
    install_app_routes,
    install_document_routes,
    install_operation_routes,
    install_run_routes,
)


def create_app(
    token: str | None = None,
    *,
    provider_registry: ProviderRegistry | None = None,
    service_policy: ServicePolicy | None = None,
    run_root: Path | None = None,
) -> FastAPI:
    """Build the provider-neutral service without eagerly discovering providers."""

    auth_token = generate_token() if token is None else token
    registry = provider_registry if provider_registry is not None else ProviderRegistry()
    policy = service_policy if service_policy is not None else ServicePolicy()
    run_preparation = RunPreparationService(registry, policy=policy)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        temporary_root: TemporaryDirectory[str] | None = None
        supervisor: ProcessSupervisor | None = None
        try:
            if run_root is None:
                temporary_root = TemporaryDirectory(prefix="nw-capabilities-runs-")
                active_run_root = Path(temporary_root.name)
            else:
                active_run_root = Path(run_root).expanduser()
                active_run_root.mkdir(mode=0o700, parents=True, exist_ok=True)
                active_run_root = active_run_root.resolve()
            supervisor = ProcessSupervisor(
                run_root=active_run_root,
                env_allowlist=("HOME",),
            )
            bind_run_runtime(
                application,
                supervisor=supervisor,
                resolve_run_spec=run_preparation.prepare_run,
            )
            yield
        finally:
            try:
                if supervisor is not None:
                    await supervisor.shutdown()
            finally:
                if temporary_root is not None:
                    temporary_root.cleanup()

    app = FastAPI(
        title=SERVICE_NAME,
        version=str(SERVICE_PROTOCOL_VERSION),
        description="Client-neutral local service for NumerixWeave capability providers.",
        docs_url=None,
        redoc_url=None,
        openapi_url=OPENAPI_PATH,
        lifespan=lifespan,
    )
    app.add_middleware(TokenAndCorsMiddleware, token=auth_token)

    @app.get(
        HEALTH_PATH,
        response_model=HealthResponse,
        operation_id="getCapabilityServiceHealth",
        summary="Capability-service liveness and protocol version",
    )
    async def health() -> HealthResponse:
        return HealthResponse()

    @app.get(
        SYSTEM_PATH,
        response_model=SystemMetadataResponse,
        operation_id="getCapabilityServiceMetadata",
        summary="Authenticated capability-service metadata",
    )
    async def system_metadata() -> SystemMetadataResponse:
        return SystemMetadataResponse(
            service_version=service_version(),
            auth_header=AUTH_HEADER,
        )

    # Downstream B1-3 route installers consume these public state fields. The
    # middleware remains authoritative, including for routes they add later.
    app.state.auth_header = AUTH_HEADER
    app.state.protocol_version = SERVICE_PROTOCOL_VERSION
    app.state.provider_registry = registry
    app.state.service_policy = policy
    install_app_routes(app)
    install_document_routes(app)
    install_operation_routes(app)
    install_run_routes(app)
    install_authoritative_openapi(app)
    return app


__all__ = ["create_app"]
