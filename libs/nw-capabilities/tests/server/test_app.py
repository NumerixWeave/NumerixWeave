"""Authentication, health, metadata, and CORS behavior of the service shell."""

from __future__ import annotations

from fastapi.testclient import TestClient

from nw_capabilities.registry import ProviderRegistry
from nw_capabilities.server import (
    AUTH_HEADER,
    HEALTH_PATH,
    OPENAPI_PATH,
    SYSTEM_PATH,
    create_app,
)

TOKEN = "unit-test-token"
ALLOWED_ORIGIN = "tauri://localhost"


def _client() -> TestClient:
    empty_registry = ProviderRegistry(entry_points=lambda: ())
    return TestClient(create_app(TOKEN, provider_registry=empty_registry))


def test_health_is_public_and_identifies_the_capability_service() -> None:
    response = _client().get(HEALTH_PATH)

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "NumerixWeave capability service",
        "protocol_version": {"major": 1, "minor": 0, "patch": 0},
    }


def test_system_metadata_requires_the_token() -> None:
    client = _client()

    missing = client.get(SYSTEM_PATH)
    wrong = client.get(SYSTEM_PATH, headers={AUTH_HEADER: "wrong"})
    accepted = client.get(SYSTEM_PATH, headers={AUTH_HEADER: TOKEN})

    assert missing.status_code == 401
    assert wrong.status_code == 401
    assert TOKEN not in missing.text
    assert TOKEN not in wrong.text
    assert accepted.status_code == 200
    assert accepted.json()["service"] == "NumerixWeave capability service"
    assert accepted.json()["protocol_version"] == {"major": 1, "minor": 0, "patch": 0}
    assert accepted.json()["auth_header"] == AUTH_HEADER


def test_provider_paths_require_auth_before_dispatch() -> None:
    client = _client()

    denied_listing = client.get("/api/apps")
    accepted_listing = client.get("/api/apps", headers={AUTH_HEADER: TOKEN})
    denied_mutation = client.post("/api/apps/mock/run")
    unknown_mutation = client.post(
        "/api/apps/mock/run",
        headers={AUTH_HEADER: TOKEN},
    )

    assert denied_listing.status_code == 401
    assert accepted_listing.status_code == 200
    assert accepted_listing.json() == {"apps": []}
    assert denied_mutation.status_code == 401
    assert unknown_mutation.status_code == 404


def test_allowed_cors_preflight_is_the_only_non_health_auth_exception() -> None:
    client = _client()
    headers = {
        "Origin": ALLOWED_ORIGIN,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": AUTH_HEADER,
    }

    response = client.options("/api/apps/mock/run", headers=headers)

    assert response.status_code == 204
    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN
    assert "POST" in response.headers["access-control-allow-methods"]
    assert AUTH_HEADER.lower() in response.headers["access-control-allow-headers"].lower()
    assert "access-control-allow-credentials" not in response.headers


def test_disallowed_cors_preflight_does_not_bypass_auth() -> None:
    client = _client()

    hostile_origin = client.options(
        "/api/apps",
        headers={
            "Origin": "https://localhost.evil.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    hostile_method = client.options(
        "/api/apps",
        headers={
            "Origin": ALLOWED_ORIGIN,
            "Access-Control-Request-Method": "TRACE",
        },
    )
    plain_options = client.options("/api/apps")

    assert hostile_origin.status_code == 401
    assert "access-control-allow-origin" not in hostile_origin.headers
    assert hostile_method.status_code == 401
    assert plain_options.status_code == 401


def test_actual_cross_origin_request_still_requires_auth() -> None:
    client = _client()

    denied = client.get(SYSTEM_PATH, headers={"Origin": ALLOWED_ORIGIN})
    accepted = client.get(
        SYSTEM_PATH,
        headers={"Origin": ALLOWED_ORIGIN, AUTH_HEADER: TOKEN},
    )

    assert denied.status_code == 401
    assert denied.headers["access-control-allow-origin"] == ALLOWED_ORIGIN
    assert accepted.status_code == 200
    assert accepted.headers["access-control-allow-origin"] == ALLOWED_ORIGIN


def test_runtime_openapi_is_authenticated() -> None:
    client = _client()

    denied = client.get(OPENAPI_PATH)
    accepted = client.get(OPENAPI_PATH, headers={AUTH_HEADER: TOKEN})

    assert denied.status_code == 401
    assert accepted.status_code == 200
    assert accepted.json()["info"]["title"] == "NumerixWeave capability service"
