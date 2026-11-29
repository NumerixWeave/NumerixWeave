"""Authoritative and deterministic OpenAPI export coverage."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import nw_capabilities
from nw_capabilities.openapi import OPENAPI_ARTIFACT, generate_openapi, render_openapi

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_openapi_artifact_matches_authoritative_generation() -> None:
    # Both sides resolved: the artifact path is built from the unresolved module path, and
    # a checkout under a symlinked folder would otherwise compare a link with its target.
    assert OPENAPI_ARTIFACT.resolve().parent == Path(nw_capabilities.__file__).resolve().parent
    assert OPENAPI_ARTIFACT.read_text(encoding="utf-8") == render_openapi()


def test_openapi_contains_shared_contract_models_and_auth_semantics() -> None:
    schema = generate_openapi()
    components = schema["components"]

    assert schema["info"]["title"] == "NumerixWeave capability service"
    assert "AppManifest" in components["schemas"]
    assert "DocumentEnvelope" in components["schemas"]
    assert "OperationRequest" in components["schemas"]
    assert "RunEvent" in components["schemas"]
    assert components["securitySchemes"]["AuthToken"] == {
        "type": "apiKey",
        "in": "header",
        "name": "X-Auth-Token",
    }
    assert "security" not in schema["paths"]["/api/healthz"]["get"]
    assert schema["paths"]["/api/system"]["get"]["security"] == [{"AuthToken": []}]


def test_openapi_import_does_not_import_simulation_apps_or_providers() -> None:
    script = """
import json
import sys
from nw_capabilities.openapi import generate_openapi

generate_openapi()
forbidden = sorted(
    name for name in sys.modules
    if name == 'tifem' or name.startswith('tifem.')
    or name == 'tifft' or name.startswith('tifft.')
    or name == 'tipf' or name.startswith('tipf.')
    or name == 'nw_mock_provider' or name.startswith('nw_mock_provider.')
)
print(json.dumps(forbidden))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == []
