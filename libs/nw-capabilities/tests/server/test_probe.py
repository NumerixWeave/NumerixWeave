"""Machine-readable capability-environment probe classifications."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from nw_capabilities import cli
from nw_capabilities.contracts import ErrorCode, ErrorEnvelope, SemanticVersion
from nw_capabilities.server import SERVICE_PROTOCOL_VERSION


def _record(*, app_id: str = "mockapp", available: bool = True, incompatible: bool = False):
    error = None
    if not available:
        error = ErrorEnvelope(
            code=(
                ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR
                if incompatible
                else ErrorCode.PROVIDER_DEGRADED
            ),
            message="fixture provider failure",
            producer_version=SERVICE_PROTOCOL_VERSION,
        )
    return SimpleNamespace(
        app_id=app_id,
        distribution=f"{app_id}-distribution",
        distribution_version="1.0.0",
        entry_point=f"{app_id}:register",
        available=available,
        incompatible=incompatible,
        error=error,
    )


@pytest.mark.parametrize(
    ("dependencies", "required", "records", "classification"),
    [
        (
            {"fastapi": False, "uvicorn": True},
            SERVICE_PROTOCOL_VERSION,
            (_record(),),
            "missing_server_dependency",
        ),
        (
            {"fastapi": True, "uvicorn": True},
            SemanticVersion(major=2, minor=0, patch=0),
            (_record(),),
            "incompatible_protocol",
        ),
        (
            {"fastapi": True, "uvicorn": True},
            SERVICE_PROTOCOL_VERSION,
            (),
            "no_providers",
        ),
        (
            {"fastapi": True, "uvicorn": True},
            SERVICE_PROTOCOL_VERSION,
            (_record(available=False),),
            "broken_providers",
        ),
        (
            {"fastapi": True, "uvicorn": True},
            SERVICE_PROTOCOL_VERSION,
            (_record(),),
            "ready",
        ),
    ],
)
def test_probe_classification_precedence(
    dependencies: dict[str, bool],
    required: SemanticVersion,
    records: tuple[SimpleNamespace, ...],
    classification: str,
) -> None:
    result = cli.probe_environment(
        required_protocol=required,
        server_dependencies=dependencies,
        provider_records=records,
    )

    assert result.classification.value == classification
    assert result.protocol.provided == SERVICE_PROTOCOL_VERSION
    assert result.protocol.required == required


def test_probe_json_is_one_parseable_document(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        cli,
        "_server_dependency_status",
        lambda: {"fastapi": True, "uvicorn": True},
    )
    monkeypatch.setattr(cli, "_discover_provider_records", lambda: (_record(),))

    status = cli.main(["probe", "--json", "--required-protocol", "1.0.0"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert status == 0
    assert captured.out.count("\n") == 1
    assert captured.err == ""
    assert payload["classification"] == "ready"
    assert payload["providers"][0]["app_id"] == "mockapp"


def test_broken_provider_details_are_structured() -> None:
    result = cli.probe_environment(
        required_protocol=SERVICE_PROTOCOL_VERSION,
        server_dependencies={"fastapi": True, "uvicorn": True},
        provider_records=(_record(available=False, incompatible=True),),
    )

    provider = result.providers[0]
    assert provider.classification == "incompatible"
    assert provider.error is not None
    assert provider.error.code == ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR
