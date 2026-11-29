"""Provider-neutral service policies and stable boundary failures."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from ..contracts import DEFAULT_AMBIGUITY_THRESHOLD, ErrorEnvelope, RecoveryHint
from ..provider_loader import PROVIDER_API_VERSION
from ..provider_runtime import (
    ProviderRuntimeError,
    ProviderRuntimeTimeout,
    invoke_provider_subprocess,
)

if TYPE_CHECKING:
    from ..registry import ProviderRegistry

DEFAULT_MAX_REQUEST_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
DEFAULT_PROVIDER_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class ServicePolicy:
    """Generic limits applied before and after every provider call."""

    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES
    provider_timeout_seconds: float = DEFAULT_PROVIDER_TIMEOUT_SECONDS
    ambiguity_margin: float = DEFAULT_AMBIGUITY_THRESHOLD
    minimum_recognition_score: float = 0.01
    allowed_roots: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        if self.max_request_bytes <= 0 or self.max_response_bytes <= 0:
            raise ValueError("service payload limits must be positive")
        if self.provider_timeout_seconds <= 0:
            raise ValueError("provider timeout must be positive")
        if not 0.0 <= self.ambiguity_margin <= 1.0:
            raise ValueError("ambiguity margin must be between zero and one")
        if not 0.0 <= self.minimum_recognition_score <= 1.0:
            raise ValueError("minimum recognition score must be between zero and one")
        object.__setattr__(
            self,
            "allowed_roots",
            tuple(Path(root).expanduser().resolve(strict=False) for root in self.allowed_roots),
        )


class ServiceBoundaryError(RuntimeError):
    """A contained service/provider failure ready to become an HTTP response."""

    def __init__(self, error: ErrorEnvelope, status_code: int) -> None:
        self.error = error
        self.status_code = status_code
        super().__init__(error.message)


def boundary_error(
    code: str,
    message: str,
    *,
    status_code: int = 422,
    details: dict[str, Any] | None = None,
    recovery_action: str = "",
) -> ServiceBoundaryError:
    hints = ()
    if recovery_action:
        hints = (RecoveryHint(action=recovery_action, message=message),)
    return ServiceBoundaryError(
        ErrorEnvelope(
            code=code,
            message=message,
            details=details or {},
            producer_version=PROVIDER_API_VERSION,
            recovery_hints=hints,
        ),
        status_code,
    )


def _json_compatible(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", round_trip=True)
    if isinstance(value, dict):
        return {key: _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    return value


def payload_size(value: Any) -> int:
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    try:
        encoded = json.dumps(
            _json_compatible(value),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exception:
        raise boundary_error(
            "request_validation_failed",
            f"payload is not JSON-compatible: {exception}",
            details={"stage": "payload-serialization"},
        ) from exception
    return len(encoded)


def ensure_payload_size(value: Any, *, policy: ServicePolicy, response: bool = False) -> None:
    actual = payload_size(value)
    limit = policy.max_response_bytes if response else policy.max_request_bytes
    if actual > limit:
        direction = "response" if response else "request"
        raise boundary_error(
            f"{direction}_too_large",
            f"{direction} payload is {actual} bytes; the configured limit is {limit}",
            status_code=502 if response else 413,
            details={"actual_bytes": actual, "limit_bytes": limit, "stage": direction},
        )


def ensure_contained_path(raw_path: str, *, policy: ServicePolicy, pointer: str = "") -> None:
    if not raw_path:
        return
    if "\x00" in raw_path:
        raise boundary_error(
            "path_outside_allowed_root",
            "paths must not contain NUL bytes",
            details={"path": raw_path, "pointer": pointer, "stage": "path-policy"},
        )
    path = Path(raw_path)
    if path.parts and path.parts[0].startswith("~"):
        raise boundary_error(
            "path_outside_allowed_root",
            f"path {raw_path!r} uses an unexpanded home-directory alias",
            details={"path": raw_path, "pointer": pointer, "stage": "path-policy"},
        )
    if not path.is_absolute() and ".." in path.parts:
        raise boundary_error(
            "path_outside_allowed_root",
            f"relative path {raw_path!r} escapes its document directory",
            details={"path": raw_path, "pointer": pointer, "stage": "path-policy"},
        )
    if not policy.allowed_roots:
        if path.is_absolute():
            raise boundary_error(
                "path_outside_allowed_root",
                f"absolute path {raw_path!r} is not permitted without an allowed root",
                details={"path": raw_path, "pointer": pointer, "stage": "path-policy"},
            )
        return

    candidates = (
        (path.resolve(strict=False),)
        if path.is_absolute()
        else tuple((root / path).resolve(strict=False) for root in policy.allowed_roots)
    )
    if any(
        any(candidate.is_relative_to(root) for root in policy.allowed_roots)
        for candidate in candidates
    ):
        return
    raise boundary_error(
        "path_outside_allowed_root",
        f"path {raw_path!r} is outside the configured roots",
        details={
            "path": raw_path,
            "pointer": pointer,
            "allowed_roots": [str(root) for root in policy.allowed_roots],
            "stage": "path-policy",
        },
    )


def _is_path_key(key: str) -> bool:
    normalized = key.lower()
    return normalized in {"path", "paths", "cwd", "directory"} or normalized.endswith(
        ("_path", "_paths", "_directory")
    )


def ensure_embedded_paths(value: Any, *, policy: ServicePolicy, pointer: str = "") -> None:
    node = _json_compatible(value)
    if isinstance(node, dict):
        for key, child in node.items():
            child_pointer = f"{pointer}/{key}" if pointer else f"/{key}"
            if _is_path_key(str(key)):
                paths = child if isinstance(child, (list, tuple)) else (child,)
                for raw_path in paths:
                    if isinstance(raw_path, str):
                        ensure_contained_path(raw_path, policy=policy, pointer=child_pointer)
            ensure_embedded_paths(child, policy=policy, pointer=child_pointer)
    elif isinstance(node, (list, tuple)):
        for index, child in enumerate(node):
            ensure_embedded_paths(child, policy=policy, pointer=f"{pointer}/{index}")


def invoke_with_timeout(
    registry: ProviderRegistry,
    *,
    app_id: str,
    method: str,
    args: tuple[Any, ...],
    policy: ServicePolicy,
) -> Any:
    try:
        target = registry.invocation_target(app_id)
        return invoke_provider_subprocess(
            target,
            method,
            args,
            timeout_seconds=policy.provider_timeout_seconds,
        )
    except ProviderRuntimeTimeout as exception:
        raise boundary_error(
            "provider_timeout",
            (
                f"provider {app_id!r} exceeded the {policy.provider_timeout_seconds:.3f}s "
                f"budget during {method}"
            ),
            status_code=504,
            details={
                "app_id": app_id,
                "method": method,
                "timeout_seconds": policy.provider_timeout_seconds,
                "stage": "provider-call",
            },
            recovery_action="retry_provider_call",
        ) from exception
    except ProviderRuntimeError as exception:
        remote_type = exception.exception_type
        safe_type = remote_type if remote_type.isidentifier() else "RemoteProviderError"
        remote_exception = type(safe_type, (RuntimeError,), {})(str(exception))
        error = registry.record_runtime_failure(app_id, method, remote_exception)
        from ..registry import ProviderUnavailableError

        raise ProviderUnavailableError(error) from exception


__all__ = [
    "DEFAULT_MAX_REQUEST_BYTES",
    "DEFAULT_MAX_RESPONSE_BYTES",
    "DEFAULT_PROVIDER_TIMEOUT_SECONDS",
    "ServiceBoundaryError",
    "ServicePolicy",
    "boundary_error",
    "ensure_contained_path",
    "ensure_embedded_paths",
    "ensure_payload_size",
    "invoke_with_timeout",
    "payload_size",
]
