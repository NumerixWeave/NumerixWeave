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
        Diagnostic,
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
        RunOptions,
        RunOptionsDescriptor,
        RunSpec,
        SchemaBundle,
        SemanticVersion,
        SourceFormat,
        Template,
        Workflow,
    )


class DocumentRefusedError(ValueError):
    """The provider works and refuses this document.

    Raise it from ``normalize``, ``render``, ``migrate`` or ``prepare_run`` when the document
    is at fault. ``diagnostics`` say what to change, each with the pointer of the field. The
    service passes them on and keeps the app available; any other exception counts as a
    failure of the provider and marks the app degraded.
    """

    def __init__(self, message: str, diagnostics: tuple[Diagnostic, ...] = ()) -> None:
        super().__init__(message)
        self.diagnostics = tuple(diagnostics)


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


@runtime_checkable
class RunOptionsProvider(Protocol):
    """What a provider adds to :class:`SimulationCapabilityProvider` to take run options.

    Optional. The service calls ``prepare_run`` with the document alone when a start carries no
    options, and refuses options for a provider without this surface. ``run_options()`` must not
    call ``ti.init``, start CUDA or import Torch. Both methods take the machine's facts from
    :func:`nw_capabilities.machine.machine_facts`, and refuse a start with
    :class:`nw_capabilities.run_refusals.RunRefusal`.
    """

    def run_options(self) -> RunOptionsDescriptor: ...

    def prepare_run(
        self, document: DocumentEnvelope, options: RunOptions | None = None
    ) -> RunSpec: ...


ProviderFactory: TypeAlias = Callable[[], SimulationCapabilityProvider]


@dataclass(frozen=True)
class ProviderRegistration:
    """Cheap metadata plus the explicit boundary that imports implementation.

    ``app_id`` is the stable entry-point name used for collision detection.
    ``provider_factory`` must remain lazy: descriptor discovery stores it but
    never calls it. ``label`` is the name of the application for a reader, such as
    ``"TiFEM"``; without one a client shows ``app_id``.
    """

    app_id: str
    descriptor: ProviderDescriptor
    provider_factory: ProviderFactory
    label: str = ""

    def __post_init__(self) -> None:
        from .contracts.apps import ProviderDescriptor

        if not self.app_id.strip():
            raise ValueError("a provider registration must name its app id")
        if not isinstance(self.descriptor, ProviderDescriptor):
            raise TypeError("descriptor must be a ProviderDescriptor")
        if not callable(self.provider_factory):
            raise TypeError("provider_factory must be callable")
        if not isinstance(self.label, str):
            raise TypeError("label must be a string")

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
    "DocumentRefusedError",
    "ProviderDescriptorFactory",
    "ProviderFactory",
    "ProviderRegistration",
    "RunOptionsProvider",
    "SimulationCapabilityProvider",
]
