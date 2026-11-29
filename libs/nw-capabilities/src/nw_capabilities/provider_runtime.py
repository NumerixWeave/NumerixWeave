"""Killable subprocess boundary for selected capability-provider calls.

The parent sends only entry-point identity plus JSON/shared-contract arguments.
The child reconstructs the registration and provider, invokes one allowlisted
protocol method, and returns a JSON/shared-contract result. A timed-out child is
terminated and reaped before the parent returns, so provider code cannot keep
running in a background thread after a 504 response.
"""

from __future__ import annotations

import base64
import contextlib
import importlib.metadata
import io
import json
import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from enum import Enum
from typing import Any

from pydantic import BaseModel

from .contracts import (
    DocumentEnvelope,
    DocumentSource,
    EvaluationResult,
    MigrationResult,
    OperationRequest,
    OperationResult,
    OperationSpec,
    ParseResult,
    RecognitionCandidate,
    RenderProfile,
    RenderResult,
    RunSpec,
    SemanticVersion,
    SourceFormat,
)
from .provider import ProviderRegistration

_MODEL_TYPES: dict[str, type[BaseModel]] = {
    model.__name__: model
    for model in (
        DocumentEnvelope,
        DocumentSource,
        EvaluationResult,
        MigrationResult,
        OperationRequest,
        OperationResult,
        OperationSpec,
        ParseResult,
        RecognitionCandidate,
        RenderResult,
        RunSpec,
        SemanticVersion,
    )
}
_ENUM_TYPES: dict[str, type[Enum]] = {enum.__name__: enum for enum in (RenderProfile, SourceFormat)}
_METHOD_ARITY = {
    "evaluate": 1,
    "invoke_operation": 1,
    "migrate": 2,
    "normalize": 1,
    "operations": 0,
    "parse": 2,
    "prepare_run": 1,
    "recognize": 2,
    "render": 3,
}


@dataclass(frozen=True)
class ProviderInvocationTarget:
    """Importable selected-provider identity copied from installed metadata."""

    app_id: str
    provider_id: str
    entry_point_group: str
    entry_point_name: str
    entry_point_value: str

    def model_dump(self) -> dict[str, str]:
        return {
            "app_id": self.app_id,
            "provider_id": self.provider_id,
            "entry_point_group": self.entry_point_group,
            "entry_point_name": self.entry_point_name,
            "entry_point_value": self.entry_point_value,
        }


class ProviderRuntimeTimeout(TimeoutError):
    """A child was killed and reaped after exceeding its time budget."""


class ProviderRuntimeError(RuntimeError):
    """A contained provider or transport failure."""

    def __init__(self, exception_type: str, message: str) -> None:
        self.exception_type = exception_type
        super().__init__(message)


def _encode_value(value: Any) -> dict[str, Any]:
    if isinstance(value, bytes):
        return {"kind": "bytes", "value": base64.b64encode(value).decode("ascii")}
    if isinstance(value, BaseModel):
        model_name = type(value).__name__
        if model_name not in _MODEL_TYPES:
            raise TypeError(f"unsupported provider contract model {model_name!r}")
        return {
            "kind": "model",
            "type": model_name,
            "value": value.model_dump(mode="json", round_trip=True, warnings=False),
        }
    if isinstance(value, Enum):
        enum_name = type(value).__name__
        if enum_name not in _ENUM_TYPES:
            raise TypeError(f"unsupported provider contract enum {enum_name!r}")
        return {"kind": "enum", "type": enum_name, "value": value.value}
    if isinstance(value, tuple):
        return {"kind": "tuple", "value": [_encode_value(item) for item in value]}
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exception:
        raise TypeError("provider value is not JSON-compatible") from exception
    return {"kind": "json", "value": value}


def _decode_value(payload: dict[str, Any], *, validate_models: bool) -> Any:
    kind = payload.get("kind")
    if kind == "bytes":
        return base64.b64decode(str(payload["value"]), validate=True)
    if kind == "model":
        model_name = str(payload["type"])
        model = _MODEL_TYPES.get(model_name)
        if model is None:
            raise TypeError(f"unsupported provider contract model {model_name!r}")
        value = payload["value"]
        if not isinstance(value, dict):
            raise TypeError(f"serialized {model_name} must be an object")
        if validate_models:
            return model.model_validate(value)
        # Preserve a hostile model_construct() result for the parent boundary
        # validator instead of accepting it in the transport codec.
        return model.model_construct(**value)
    if kind == "enum":
        enum_name = str(payload["type"])
        enum = _ENUM_TYPES.get(enum_name)
        if enum is None:
            raise TypeError(f"unsupported provider contract enum {enum_name!r}")
        return enum(payload["value"])
    if kind == "tuple":
        values = payload["value"]
        if not isinstance(values, list):
            raise TypeError("serialized tuple must be an array")
        return tuple(_decode_value(item, validate_models=validate_models) for item in values)
    if kind == "json":
        return payload.get("value")
    raise TypeError(f"unsupported provider runtime payload kind {kind!r}")


def _probe_environment() -> dict[str, str]:
    environment = os.environ.copy()
    paths = tuple(dict.fromkeys(os.path.abspath(path or os.getcwd()) for path in sys.path))
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    return environment


def _popen_group_options() -> dict[str, Any]:
    if os.name == "posix":
        return {"start_new_session": True}
    if os.name == "nt":  # pragma: no cover - exercised on Windows CI
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {}


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        process.communicate()
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif os.name == "nt":  # pragma: no cover - exercised on Windows CI
        completed = subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if completed.returncode != 0 and process.poll() is None:
            process.kill()
    else:  # pragma: no cover - defensive portability fallback
        process.kill()
    process.communicate()


def invoke_provider_subprocess(
    target: ProviderInvocationTarget,
    method: str,
    args: tuple[Any, ...],
    *,
    timeout_seconds: float,
) -> Any:
    """Invoke one provider method and return only after success or child reap."""
    if method not in _METHOD_ARITY or len(args) != _METHOD_ARITY[method]:
        raise ValueError(f"unsupported provider runtime method/arity: {method!r}/{len(args)}")
    request = {
        "target": target.model_dump(),
        "method": method,
        "args": [_encode_value(argument) for argument in args],
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "nw_capabilities.provider_runtime"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_probe_environment(),
        **_popen_group_options(),
    )
    try:
        stdout, stderr = process.communicate(
            json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False),
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exception:
        _terminate_process_tree(process)
        raise ProviderRuntimeTimeout(
            f"provider runtime exceeded its {timeout_seconds:.3f}s time budget"
        ) from exception
    try:
        payload = json.loads(stdout)
    except (json.JSONDecodeError, TypeError) as exception:
        detail = stderr.strip() or stdout.strip() or "provider runtime returned no result"
        raise ProviderRuntimeError("ProviderRuntimeTransportError", detail) from exception
    if process.returncode != 0 or not payload.get("ok"):
        raise ProviderRuntimeError(
            str(payload.get("exception_type", "ProviderRuntimeError")),
            str(payload.get("message", stderr.strip() or "provider runtime failed")),
        )
    try:
        return _decode_value(payload["result"], validate_models=False)
    except (KeyError, TypeError, ValueError) as exception:
        raise ProviderRuntimeError("ProviderRuntimeTransportError", str(exception)) from exception


def _load_selected_provider(target: dict[str, Any]) -> Any:
    entry_point = importlib.metadata.EntryPoint(
        name=str(target["entry_point_name"]),
        value=str(target["entry_point_value"]),
        group=str(target["entry_point_group"]),
    )
    descriptor_factory = entry_point.load()
    if not callable(descriptor_factory):
        raise TypeError("the entry-point target must be a descriptor factory")
    registration = descriptor_factory()
    if not isinstance(registration, ProviderRegistration):
        raise TypeError("the descriptor factory must return ProviderRegistration")
    if registration.app_id != target["app_id"]:
        raise ValueError("runtime registration app id changed after descriptor discovery")
    if registration.descriptor.provider_id != target["provider_id"]:
        raise ValueError("runtime provider id changed after descriptor discovery")
    return registration.load()


def _probe(request: dict[str, Any]) -> dict[str, Any]:
    method_name = str(request["method"])
    arguments = request["args"]
    if method_name not in _METHOD_ARITY or len(arguments) != _METHOD_ARITY[method_name]:
        raise ValueError("provider runtime request names an unsupported method or arity")
    provider = _load_selected_provider(request["target"])
    method = getattr(provider, method_name)
    if not callable(method):
        raise TypeError(f"provider attribute {method_name!r} is not callable")
    decoded = tuple(_decode_value(item, validate_models=True) for item in arguments)
    return {"ok": True, "result": _encode_value(method(*decoded))}


def main() -> int:
    try:
        request = json.loads(sys.stdin.read())
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            payload = _probe(request)
    except BaseException as exception:  # provider boundary also contains SystemExit
        payload = {
            "ok": False,
            "exception_type": type(exception).__name__,
            "message": str(exception),
        }
    print(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":  # pragma: no cover - exercised through parent subprocess
    raise SystemExit(main())


__all__ = [
    "ProviderInvocationTarget",
    "ProviderRuntimeError",
    "ProviderRuntimeTimeout",
    "invoke_provider_subprocess",
]
