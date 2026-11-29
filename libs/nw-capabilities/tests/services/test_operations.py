"""B1-4 operation discovery, policy, and output-boundary tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import nw_capabilities.services.operations as operations_module
from nw_capabilities.contracts import OperationRequest
from nw_capabilities.services import ServiceBoundaryError, ServicePolicy
from nw_capabilities.services.operations import OperationService


def _registry(registry_for: Any, app_id: str, target: str) -> Any:
    return registry_for((app_id, f"service_provider_targets:{target}"))


def test_mock_operation_discovery_and_invocation_are_provider_neutral(registry_for: Any) -> None:
    service = OperationService(_registry(registry_for, "mockapp", "mock_registration"))

    operations = service.list("mockapp")
    result = service.invoke(
        "mockapp",
        OperationRequest(
            app_id="mockapp",
            operation_id="document.inspect",
            input={"question": "ready"},
        ),
    )

    assert [operation.id for operation in operations] == ["document.inspect"]
    assert operations[0].safety.value == "read_only"
    assert result.ok is True
    assert result.output == {"received": {"question": "ready"}}


def test_mutating_operation_requires_explicit_confirmation(registry_for: Any) -> None:
    service = OperationService(
        _registry(registry_for, "mutating", "mutating_operation_registration")
    )
    request = OperationRequest(
        app_id="mutating", operation_id="workspace.generate", input={"path": "output.dat"}
    )

    with pytest.raises(ServiceBoundaryError) as raised:
        service.invoke("mutating", request)

    assert raised.value.error.code == "operation_confirmation_required"


def test_streaming_operation_is_not_misrepresented_as_buffered(registry_for: Any) -> None:
    service = OperationService(
        _registry(registry_for, "streaming", "streaming_operation_registration")
    )
    request = OperationRequest(app_id="streaming", operation_id="document.stream", input=None)

    with pytest.raises(ServiceBoundaryError) as raised:
        service.invoke("streaming", request)

    assert raised.value.error.code == "operation_streaming_unsupported"


def test_mismatched_operation_result_is_contained(registry_for: Any) -> None:
    service = OperationService(
        _registry(registry_for, "mismatched", "mismatched_operation_registration")
    )
    request = OperationRequest(app_id="mismatched", operation_id="document.inspect", input=None)

    with pytest.raises(ServiceBoundaryError) as raised:
        service.invoke("mismatched", request)

    assert raised.value.error.code == "provider_output_invalid"


def test_operation_output_is_validated_against_declared_json_schema(
    registry_for: Any,
) -> None:
    service = OperationService(
        _registry(
            registry_for,
            "invalid-schema-output",
            "invalid_schema_output_registration",
        )
    )
    request = OperationRequest(
        app_id="invalid-schema-output",
        operation_id="document.inspect",
        input={"question": "ready"},
    )

    with pytest.raises(ServiceBoundaryError) as raised:
        service.invoke("invalid-schema-output", request)

    assert raised.value.error.code == "provider_output_invalid"


def test_operation_specific_timeout_is_used_only_for_its_invocation(
    registry_for: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: list[tuple[str, float]] = []
    invoke_with_timeout = operations_module.invoke_with_timeout

    def record_timeout(*args: Any, **kwargs: Any) -> Any:
        observed.append((kwargs["method"], kwargs["policy"].provider_timeout_seconds))
        return invoke_with_timeout(*args, **kwargs)

    monkeypatch.setattr(operations_module, "invoke_with_timeout", record_timeout)
    service = OperationService(
        _registry(registry_for, "budgeted", "budgeted_operation_registration"),
        policy=ServicePolicy(provider_timeout_seconds=10.0),
    )

    result = service.invoke(
        "budgeted",
        OperationRequest(
            app_id="budgeted",
            operation_id="document.inspect",
            input={"question": "ready"},
        ),
    )

    assert result.ok is True
    assert ("operations", 10.0) in observed
    assert ("invoke_operation", 180.0) in observed


def test_confirmed_mutating_operation_can_run_within_policy(registry_for: Any) -> None:
    service = OperationService(
        _registry(registry_for, "mutating", "mutating_operation_registration")
    )
    request = OperationRequest(
        app_id="mutating", operation_id="workspace.generate", input={"path": "output.dat"}
    )

    result = service.invoke("mutating", request, allow_side_effects=True)

    assert result.ok is True
    assert result.operation_id == "workspace.generate"


def test_operation_policy_rejects_path_escape_and_oversized_input(
    registry_for: Any, tmp_path: Path
) -> None:
    service = OperationService(
        _registry(registry_for, "mockapp", "mock_registration"),
        policy=ServicePolicy(max_request_bytes=128, allowed_roots=(tmp_path,)),
    )

    with pytest.raises(ServiceBoundaryError) as escape:
        service.invoke(
            "mockapp",
            OperationRequest(
                app_id="mockapp",
                operation_id="document.inspect",
                input={"resource_path": "../secret.dat"},
            ),
        )
    with pytest.raises(ServiceBoundaryError) as large:
        service.invoke(
            "mockapp",
            OperationRequest(
                app_id="mockapp",
                operation_id="document.inspect",
                input={"value": "x" * 100},
            ),
        )

    assert escape.value.error.code == "path_outside_allowed_root"
    assert large.value.error.code == "request_too_large"
