"""Shared access to the JSON fixture corpus under ``libs/nw-capabilities/fixtures``."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from nw_capabilities.contracts import (
    AppManifest,
    CapabilitySpec,
    DomainVersions,
    ProviderDescriptor,
    SchemaRef,
    SemanticVersion,
    SourceFormat,
    escape_token,
)

FIXTURES_ROOT = Path(__file__).resolve().parents[1] / "fixtures"

#: Longest a test waits for a child process to get going: a fresh interpreter importing
#: the service stack, or a simulation run importing its app and compiling its Taichi
#: kernels. On a cold, loaded machine with packages on a network filesystem this takes
#: tens of seconds. A wait this long only delays the report of a real hang; it never
#: lets a wrong result pass.
COLD_START_SECONDS = 180.0


@pytest.fixture(scope="session")
def cold_start_seconds() -> float:
    return COLD_START_SECONDS


@pytest.fixture(scope="session")
def fixtures_root() -> Path:
    return FIXTURES_ROOT


@pytest.fixture(scope="session")
def load_fixture() -> Callable[[str], Any]:
    """Load one fixture by path relative to ``fixtures/``."""

    def _load(relative: str) -> Any:
        path = FIXTURES_ROOT / relative
        return json.loads(path.read_text(encoding="utf-8"))

    return _load


def _all_pointers(document: Any, prefix: str = "") -> list[str]:
    found = [prefix]
    if isinstance(document, dict):
        for key, value in document.items():
            found.extend(_all_pointers(value, f"{prefix}/{escape_token(key)}"))
    elif isinstance(document, list):
        for index, value in enumerate(document):
            found.extend(_all_pointers(value, f"{prefix}/{index}"))
    return found


@pytest.fixture(scope="session")
def all_pointers() -> Callable[[Any], list[str]]:
    """Every pointer addressing a node in a document, root first.

    Shared through a fixture rather than a cross-module import: the workspace
    runs pytest with ``--import-mode=importlib``, where test modules are not a
    package and cannot import each other.
    """
    return _all_pointers


MOCK_SCHEMA_ID = "https://numerixweave.invalid/schemas/mockapp/case"
_V1 = SemanticVersion(major=1, minor=0, patch=0)
_V1_2 = SemanticVersion(major=1, minor=2, patch=0)
_V2 = SemanticVersion(major=2, minor=0, patch=0)


def _domain_versions(**overrides: SemanticVersion) -> DomainVersions:
    base = {
        "protocol": _V1,
        "provider": _V1,
        "document_schema": _V1_2,
        "authoring_profile": _V2,
        "run_event": _V1,
        "widget": _V1,
    }
    base.update(overrides)
    return DomainVersions(**base)


def _mock_manifest(**overrides: Any) -> AppManifest:
    """A minimal in-code manifest for tests that do not need the JSON fixture."""
    payload: dict[str, Any] = {
        "app_id": "mockapp",
        "title": "Mock application",
        "versions": _domain_versions(),
        "provider": ProviderDescriptor(
            provider_id="mockapp",
            distribution="mockapp",
            distribution_version="0.1.0",
            provider_api_version=_V1,
        ),
        "document_formats": (SourceFormat.YAML,),
        "document_schemas": (SchemaRef(schema_id=MOCK_SCHEMA_ID, version=_V1_2),),
        "capabilities": (
            CapabilitySpec(id="document.evaluate", title="Evaluate", contract_version=_V1),
            CapabilitySpec(
                id="run.execute",
                title="Execute",
                contract_version=_V1,
                available=False,
                unavailable_reason="no runner in this environment",
            ),
        ),
    }
    payload.update(overrides)
    return AppManifest(**payload)


@pytest.fixture(scope="session")
def domain_versions() -> Callable[..., DomainVersions]:
    return _domain_versions


@pytest.fixture(scope="session")
def mock_manifest() -> Callable[..., AppManifest]:
    return _mock_manifest
