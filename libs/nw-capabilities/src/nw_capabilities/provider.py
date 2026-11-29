"""Provider extension contract and lazy entry-point registration.

Entry points expose a :class:`ProviderRegistration`, not an application
provider instance.  Reading the registration may import this package and a
small provider descriptor module; importing the simulation implementation is
deferred until :meth:`ProviderRegistration.load` is called for a selected app.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, TypeAlias, runtime_checkable

if TYPE_CHECKING:
    from .contracts import (
        AppManifest,
        AuthoringProfile,
        Catalog,
        DocumentEnvelope,
        DocumentSource,
        EvaluationResult,
        MigrationResult,
        OperationRequest,
        OperationResult,
        OperationSpec,
        ParseResult,
        ProviderDescriptor,
        RecognitionCandidate,
        RenderProfile,
        RenderResult,
        RunSpec,
        SchemaBundle,
        SemanticVersion,
        SourceFormat,
        Template,
        Workflow,
    )


@runtime_checkable
class SimulationCapabilityProvider(Protocol):
    """Application-owned implementation of the shared capability surface.

    Every return value is a model from :mod:`nw_capabilities.contracts` (or a
    tuple of those models).  Providers send data; clients and the capability
    service retain ownership of presentation and process lifecycle.
    """

    def manifest(self) -> AppManifest: ...

    def schemas(self) -> tuple[SchemaBundle, ...]: ...

    def authoring_profile(self) -> AuthoringProfile: ...

    def catalogs(self) -> tuple[Catalog, ...]: ...

    def templates(self) -> tuple[Template, ...]: ...

    def workflows(self) -> tuple[Workflow, ...]: ...

    def operations(self) -> tuple[OperationSpec, ...]: ...

    def recognize(
        self, content: bytes, source: DocumentSource | None = None
    ) -> RecognitionCandidate: ...

    def parse(self, content: bytes, source: DocumentSource) -> ParseResult: ...

    def evaluate(self, document: DocumentEnvelope) -> EvaluationResult: ...

    def migrate(
        self, document: DocumentEnvelope, target_version: SemanticVersion
    ) -> MigrationResult: ...

    def normalize(self, document: DocumentEnvelope) -> DocumentEnvelope: ...

    def render(
        self,
        document: DocumentEnvelope,
        profile: RenderProfile,
        format: SourceFormat,
    ) -> RenderResult: ...

    def invoke_operation(self, request: OperationRequest) -> OperationResult: ...

    def prepare_run(self, document: DocumentEnvelope) -> RunSpec: ...


ProviderFactory: TypeAlias = Callable[[], SimulationCapabilityProvider]


@dataclass(frozen=True)
class ProviderRegistration:
    """Cheap metadata plus the explicit boundary that imports implementation.

    ``app_id`` is the stable entry-point name used for collision detection.
    ``provider_factory`` must remain lazy: descriptor discovery stores it but
    never calls it.
    """

    app_id: str
    descriptor: ProviderDescriptor
    provider_factory: ProviderFactory

    def __post_init__(self) -> None:
        from .contracts.apps import ProviderDescriptor

        if not self.app_id.strip():
            raise ValueError("a provider registration must name its app id")
        if not isinstance(self.descriptor, ProviderDescriptor):
            raise TypeError("descriptor must be a ProviderDescriptor")
        if not callable(self.provider_factory):
            raise TypeError("provider_factory must be callable")

    def load(self) -> SimulationCapabilityProvider:
        """Import and construct the selected provider implementation."""
        provider = self.provider_factory()
        if not isinstance(provider, SimulationCapabilityProvider):
            raise TypeError(
                f"provider for app {self.app_id!r} does not implement SimulationCapabilityProvider"
            )
        return provider


ProviderDescriptorFactory: TypeAlias = Callable[[], ProviderRegistration]


__all__ = [
    "ProviderDescriptorFactory",
    "ProviderFactory",
    "ProviderRegistration",
    "SimulationCapabilityProvider",
]
