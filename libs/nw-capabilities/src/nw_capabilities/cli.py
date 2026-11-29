"""Command-line entry point for the optional capability HTTP service.

The module deliberately imports neither the server stack nor providers at
import time. Contract-only consumers can therefore inspect CLI help without
installing the ``server`` extra, and provider discovery remains the server's
responsibility.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
from collections.abc import Sequence
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from .contracts import ErrorCode, ErrorEnvelope, SemanticVersion, is_incompatible_major
from .provider_loader import PROVIDER_API_VERSION
from .server.handshake import SERVICE_NAME, SERVICE_PROTOCOL_VERSION, service_version


class ProbeClassification(str, Enum):
    """Stable top-level environment outcomes consumed by native clients."""

    READY = "ready"
    MISSING_SERVER_DEPENDENCY = "missing_server_dependency"
    INCOMPATIBLE_PROTOCOL = "incompatible_protocol"
    NO_PROVIDERS = "no_providers"
    BROKEN_PROVIDERS = "broken_providers"


class ProtocolProbe(BaseModel):
    """Provided/required protocol versions and their major compatibility."""

    model_config = ConfigDict(frozen=True)

    provided: SemanticVersion
    required: SemanticVersion
    compatible: bool


class ProviderProbe(BaseModel):
    """One descriptor-only provider probe result."""

    model_config = ConfigDict(frozen=True)

    app_id: str
    distribution: str
    distribution_version: str
    entry_point: str
    classification: str
    error: ErrorEnvelope | None = None


class EnvironmentProbe(BaseModel):
    """Machine-readable result of probing one selected Python environment."""

    model_config = ConfigDict(frozen=True)

    classification: ProbeClassification
    service: str
    service_version: str
    protocol: ProtocolProbe
    server_dependencies: dict[str, bool]
    missing_server_dependencies: tuple[str, ...]
    providers: tuple[ProviderProbe, ...]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="numerixweave-capabilities",
        description="Run the NumerixWeave capability service.",
    )
    commands = parser.add_subparsers(dest="command")

    serve = commands.add_parser("serve", help="start the local capability HTTP service")
    serve.add_argument(
        "--host",
        default="127.0.0.1",
        help="interface to bind (default: 127.0.0.1)",
    )
    serve.add_argument(
        "--port",
        default=8000,
        type=int,
        help="TCP port to bind; use 0 for an OS-assigned port (default: 8000)",
    )
    serve.add_argument(
        "--run-root",
        type=Path,
        default=None,
        metavar="PATH",
        help="persistent run directory (default: an ephemeral directory removed on shutdown)",
    )
    serve.add_argument(
        "--token",
        default=None,
        metavar="TOKEN",
        help="authentication token supplied by a supervisor (default: securely generated)",
    )
    probe = commands.add_parser(
        "probe",
        help="classify the capability service and installed provider environment",
    )
    probe.add_argument(
        "--json",
        action="store_true",
        help="emit exactly one machine-readable JSON document",
    )
    probe.add_argument(
        "--required-protocol",
        "--protocol-version",
        "--require-protocol",
        default=str(SERVICE_PROTOCOL_VERSION),
        metavar="VERSION",
        help=(f"client protocol version to require (default: {SERVICE_PROTOCOL_VERSION})"),
    )
    return parser


def _serve(
    host: str,
    port: int,
    run_root: Path | None,
    token: str | None,
) -> int:
    if host != "127.0.0.1":
        raise SystemExit("The capability service may bind only to 127.0.0.1.")
    if not 0 <= port <= 65535:
        raise SystemExit("The capability service port must be between 0 and 65535.")
    if token is not None and (not token or any(character.isspace() for character in token)):
        raise SystemExit(
            "The capability service token must be non-empty and contain no whitespace."
        )
    try:
        from .server import generate_token, serve

        selected_token = generate_token() if token is None else token
        serve(
            host=host,
            port=port,
            token=selected_token,
            run_root=run_root,
        )
    except ModuleNotFoundError as exc:
        if exc.name not in {"fastapi", "starlette", "uvicorn"}:
            raise
        raise SystemExit(
            "The server dependencies are not installed. "
            "Install them with `pip install 'nw-capabilities[server]'`."
        ) from exc
    return 0


def _server_dependency_status() -> dict[str, bool]:
    status: dict[str, bool] = {}
    for name in ("fastapi", "uvicorn"):
        try:
            status[name] = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            status[name] = False
    return status


def _discover_provider_records() -> tuple[Any, ...]:
    """Discover cheap descriptors while keeping provider chatter off stdout."""

    from .registry import ProviderRegistry

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return ProviderRegistry(required_provider_api_version=PROVIDER_API_VERSION).inventory().apps


def _provider_probe(record: Any) -> ProviderProbe:
    state = getattr(record, "state", None)
    state_value = getattr(state, "value", state)
    if state_value is not None:
        if state_value == "available":
            classification = "available"
        elif state_value == "incompatible":
            classification = "incompatible"
        else:
            classification = "broken"
        provenance = record.provenance
        distribution = provenance.distribution
        distribution_version = provenance.distribution_version
        entry_point = provenance.entry_point_value
    else:
        if record.available:
            classification = "available"
        elif record.incompatible:
            classification = "incompatible"
        else:
            classification = "broken"
        distribution = record.distribution
        distribution_version = record.distribution_version
        entry_point = record.entry_point
    return ProviderProbe(
        app_id=record.app_id,
        distribution=distribution,
        distribution_version=distribution_version,
        entry_point=entry_point,
        classification=classification,
        error=record.error,
    )


def _discovery_failure(exception: Exception) -> ProviderProbe:
    error = getattr(exception, "error", None)
    if not isinstance(error, ErrorEnvelope):
        error = ErrorEnvelope(
            code=ErrorCode.PROVIDER_DEGRADED,
            message=f"provider discovery failed: {exception}",
            details={
                "stage": "provider-discovery",
                "exception_type": type(exception).__name__,
            },
            producer_version=PROVIDER_API_VERSION,
        )
    return ProviderProbe(
        app_id="<provider-discovery>",
        distribution="<unknown-distribution>",
        distribution_version="<unknown-version>",
        entry_point="",
        classification="broken",
        error=error,
    )


def probe_environment(
    *,
    required_protocol: SemanticVersion,
    server_dependencies: dict[str, bool],
    provider_records: Sequence[Any],
    discovery_error: Exception | None = None,
) -> EnvironmentProbe:
    """Classify an environment with deterministic, safety-first precedence."""

    missing = tuple(
        sorted(name for name, installed in server_dependencies.items() if not installed)
    )
    providers = tuple(
        sorted(
            (_provider_probe(record) for record in provider_records),
            key=lambda provider: (provider.app_id, provider.distribution, provider.entry_point),
        )
    )
    if discovery_error is not None:
        providers += (_discovery_failure(discovery_error),)

    compatible = not is_incompatible_major(SERVICE_PROTOCOL_VERSION, required_protocol)
    if missing:
        classification = ProbeClassification.MISSING_SERVER_DEPENDENCY
    elif not compatible:
        classification = ProbeClassification.INCOMPATIBLE_PROTOCOL
    elif discovery_error is not None or any(
        provider.classification != "available" for provider in providers
    ):
        classification = ProbeClassification.BROKEN_PROVIDERS
    elif not providers:
        classification = ProbeClassification.NO_PROVIDERS
    else:
        classification = ProbeClassification.READY

    return EnvironmentProbe(
        classification=classification,
        service=SERVICE_NAME,
        service_version=service_version(),
        protocol=ProtocolProbe(
            provided=SERVICE_PROTOCOL_VERSION,
            required=required_protocol,
            compatible=compatible,
        ),
        server_dependencies=dict(sorted(server_dependencies.items())),
        missing_server_dependencies=missing,
        providers=providers,
    )


def _probe(required_protocol: SemanticVersion, *, as_json: bool) -> int:
    dependencies = _server_dependency_status()
    discovery_error: Exception | None = None
    try:
        records = _discover_provider_records()
    except Exception as exception:  # discovery failures are probe data
        records = ()
        discovery_error = exception
    result = probe_environment(
        required_protocol=required_protocol,
        server_dependencies=dependencies,
        provider_records=records,
        discovery_error=discovery_error,
    )
    if as_json:
        print(json.dumps(result.model_dump(mode="json"), sort_keys=True, separators=(",", ":")))
    else:
        print(result.classification.value)
    return 0 if result.classification is ProbeClassification.READY else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run the capability-service CLI and return a process exit status."""

    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "serve":
        return _serve(
            args.host,
            args.port,
            args.run_root,
            args.token,
        )
    if args.command == "probe":
        try:
            required_protocol = SemanticVersion.parse(args.required_protocol)
        except ValueError as exception:
            parser.error(str(exception))
        return _probe(required_protocol, as_json=args.json)
    parser.error(f"unknown command: {args.command}")  # pragma: no cover


__all__ = ["main"]
