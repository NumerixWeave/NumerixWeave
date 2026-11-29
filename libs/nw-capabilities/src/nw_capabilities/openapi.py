"""Deterministic OpenAPI generation from the authoritative contract models."""

from __future__ import annotations

import json
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi.openapi.utils import get_openapi
from pydantic import BaseModel
from pydantic.json_schema import models_json_schema

from . import contracts
from .server.handshake import HEALTH_PATH, SERVICE_NAME, SERVICE_PROTOCOL_VERSION

if TYPE_CHECKING:
    from fastapi import FastAPI

OPENAPI_ARTIFACT = Path(__file__).with_name("openapi-v1.json")
_SECURITY_SCHEME = "AuthToken"

# FastAPI describes a response that declares only a model with the standard
# library's ``HTTPStatus`` phrase, and Python 3.13 renamed two of them (413 and
# 422).  Pinning the current wording here keeps the published document the same
# on every supported interpreter.  Add a code here if another phrase ever
# changes between supported Python versions.
_PINNED_STATUS_DESCRIPTIONS = {
    "413": "Content Too Large",
    "422": "Unprocessable Content",
}


def _pin_status_descriptions(schema: dict[str, Any]) -> None:
    """Replace interpreter-dependent default phrases with the pinned wording.

    Only descriptions equal to the stdlib phrase for their status are replaced,
    so explicit descriptions (for example "Validation Error") are kept.
    """

    methods = {"delete", "get", "head", "patch", "post", "put"}
    for path_item in schema.get("paths", {}).values():
        for method, operation in path_item.items():
            if method not in methods or not isinstance(operation, dict):
                continue
            for code, response in operation.get("responses", {}).items():
                pinned = _PINNED_STATUS_DESCRIPTIONS.get(code)
                if pinned is not None and response.get("description") == (
                    HTTPStatus(int(code)).phrase
                ):
                    response["description"] = pinned


def authoritative_contract_models() -> tuple[type[BaseModel], ...]:
    """Return every exported shared Pydantic model, deterministically."""

    by_identity: dict[int, type[BaseModel]] = {}
    for name in contracts.__all__:
        candidate = getattr(contracts, name)
        if isinstance(candidate, type) and issubclass(candidate, BaseModel):
            by_identity[id(candidate)] = candidate
    return tuple(
        sorted(
            by_identity.values(),
            key=lambda model: (model.__name__, model.__module__),
        )
    )


def _contract_schemas() -> dict[str, Any]:
    models = [(model, "validation") for model in authoritative_contract_models()]
    _, definitions = models_json_schema(
        models,
        ref_template="#/components/schemas/{model}",
    )
    return definitions.get("$defs", {})


def _mark_authenticated_operations(schema: dict[str, Any]) -> None:
    methods = {"delete", "get", "head", "patch", "post", "put"}
    for path, path_item in schema.get("paths", {}).items():
        for method, operation in path_item.items():
            if method not in methods or not isinstance(operation, dict):
                continue
            if path == HEALTH_PATH and method == "get":
                operation.pop("security", None)
            else:
                operation["security"] = [{_SECURITY_SCHEME: []}]
                operation.setdefault("responses", {})["401"] = {
                    "description": "Missing or invalid capability-service authentication token",
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/ErrorEnvelope"}
                        }
                    },
                }


def build_openapi(app: FastAPI) -> dict[str, Any]:
    """Build one schema from live routes plus all shared contract models."""

    schema = get_openapi(
        title=SERVICE_NAME,
        version=str(SERVICE_PROTOCOL_VERSION),
        description=app.description,
        routes=app.routes,
        openapi_version=app.openapi_version,
    )
    components = schema.setdefault("components", {})
    schemas = components.setdefault("schemas", {})
    for name, contract_schema in _contract_schemas().items():
        # FastAPI may render a route-referenced Pydantic model differently from
        # ``models_json_schema`` (notably discriminator mappings).  Shared
        # contracts are authoritative, so their deterministic rendering wins.
        schemas[name] = contract_schema
    components.setdefault("securitySchemes", {})[_SECURITY_SCHEME] = {
        "type": "apiKey",
        "in": "header",
        "name": "X-Auth-Token",
    }
    _mark_authenticated_operations(schema)
    _pin_status_descriptions(schema)
    return schema


def install_authoritative_openapi(app: FastAPI) -> None:
    """Make FastAPI's runtime OpenAPI endpoint use the same generator."""

    def openapi() -> dict[str, Any]:
        if app.openapi_schema is None:
            app.openapi_schema = build_openapi(app)
        return app.openapi_schema

    app.openapi = openapi  # type: ignore[method-assign]


def generate_openapi() -> dict[str, Any]:
    """Generate the authoritative schema without importing any provider."""

    from .server.app import create_app

    return create_app("openapi-generation-token").openapi()


def render_openapi() -> str:
    """Render the authoritative artifact with stable key and whitespace order."""

    return json.dumps(generate_openapi(), indent=2, sort_keys=True) + "\n"


def write_openapi(path: Path = OPENAPI_ARTIFACT) -> None:
    """Write the deterministic artifact used by downstream client generation."""

    path.write_text(render_openapi(), encoding="utf-8")


if __name__ == "__main__":  # pragma: no cover - deterministic generation entry point
    write_openapi()


__all__ = [
    "OPENAPI_ARTIFACT",
    "authoritative_contract_models",
    "build_openapi",
    "generate_openapi",
    "install_authoritative_openapi",
    "render_openapi",
    "write_openapi",
]
