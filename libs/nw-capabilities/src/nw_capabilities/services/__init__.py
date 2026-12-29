"""Provider-neutral service policies and stable boundary failures."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from ..contracts import (
    DEFAULT_AMBIGUITY_THRESHOLD,
    Diagnostic,
    DocumentSource,
    ErrorCode,
    ErrorEnvelope,
    MachineFacts,
    RecoveryHint,
)
from ..input_files import folder_files, included_files
from ..provider_loader import PROVIDER_API_VERSION
from ..provider_runtime import (
    DEFAULT_PROVIDER_START_TIMEOUT_SECONDS,
    ProviderRefusal,
    ProviderRuntimeError,
    ProviderRuntimeTimeout,
)
from ..run_refusals import DOCUMENT_SCOPE, RUN_OPTIONS_SCOPE

if TYPE_CHECKING:
    from ..registry import ProviderRegistry

DEFAULT_MAX_REQUEST_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
DEFAULT_PROVIDER_TIMEOUT_SECONDS = 10.0
#: Run preparation reads the mesh to compare it with the case. TiFEM does that for meshes up to
#: 200 MB, in Python, and spends at most 25 s on it; the rest is for the other work of the
#: preparation on a slow disk.
DEFAULT_RUN_PREPARATION_TIMEOUT_SECONDS = 120.0

#: Where the root of each diagnostic scope sits in the body of a start request.
_REQUEST_POINTERS = {DOCUMENT_SCOPE: "/document/authored", RUN_OPTIONS_SCOPE: "/options"}


@dataclass(frozen=True)
class ServicePolicy:
    """Generic limits applied before and after every provider call."""

    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES
    provider_timeout_seconds: float = DEFAULT_PROVIDER_TIMEOUT_SECONDS
    provider_start_timeout_seconds: float = DEFAULT_PROVIDER_START_TIMEOUT_SECONDS
    ambiguity_margin: float = DEFAULT_AMBIGUITY_THRESHOLD
    minimum_recognition_score: float = 0.01
    allowed_roots: tuple[Path, ...] = ()
    #: Where providers resolve relative paths; the service's own directory by default.
    provider_directory: Path | None = None
    #: The limit of ``prepare_run`` alone, in place of ``provider_timeout_seconds``.
    run_preparation_timeout_seconds: float = DEFAULT_RUN_PREPARATION_TIMEOUT_SECONDS
    #: Folders that the service itself needs, such as the checkout and the run root. They count
    #: beside ``allowed_roots``, and only when there are any. Clients are not told about them.
    own_roots: tuple[Path, ...] = ()

    @property
    def working_directory(self) -> Path:
        """Where providers resolve relative paths."""
        return self.provider_directory or Path.cwd()

    @property
    def roots(self) -> tuple[Path, ...]:
        """Every folder that may be used; empty without allowed roots."""
        return (*self.allowed_roots, *self.own_roots) if self.allowed_roots else ()

    def contains(self, place: Path) -> bool:
        """Whether ``place``, with its links resolved, is inside a folder that may be used."""
        return any(place.is_relative_to(root) for root in self.roots)

    def __post_init__(self) -> None:
        if self.max_request_bytes <= 0 or self.max_response_bytes <= 0:
            raise ValueError("service payload limits must be positive")
        if (
            self.provider_timeout_seconds <= 0
            or self.provider_start_timeout_seconds <= 0
            or self.run_preparation_timeout_seconds <= 0
        ):
            raise ValueError("provider timeouts must be positive")
        if not 0.0 <= self.ambiguity_margin <= 1.0:
            raise ValueError("ambiguity margin must be between zero and one")
        if not 0.0 <= self.minimum_recognition_score <= 1.0:
            raise ValueError("minimum recognition score must be between zero and one")
        for name in ("allowed_roots", "own_roots"):
            roots = tuple(
                Path(root).expanduser().resolve(strict=False) for root in getattr(self, name)
            )
            object.__setattr__(self, name, roots)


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
    pointer: str = "",
) -> ServiceBoundaryError:
    hints = ()
    if recovery_action:
        hints = (RecoveryHint(action=recovery_action, message=message),)
    return ServiceBoundaryError(
        ErrorEnvelope(
            code=code,
            message=message,
            pointer=pointer,
            details=details or {},
            producer_version=PROVIDER_API_VERSION,
            recovery_hints=hints,
        ),
        status_code,
    )


def refusal_error(
    code: str,
    message: str,
    reason: str,
    diagnostics: tuple[Diagnostic, ...] = (),
    **details: Any,
) -> ServiceBoundaryError:
    """A 422 for a run that was refused, with every finding in ``details.diagnostics``.

    A diagnostic's ``scope`` says what its pointer addresses; without one it is the authored
    document. ``details.request_pointer`` locates the first finding in the request body.
    ``ErrorEnvelope.pointer`` stays empty, because clients read it as a document pointer.
    """
    findings = [
        {**item.model_dump(mode="json"), "scope": getattr(item, "scope", DOCUMENT_SCOPE)}
        for item in diagnostics
    ]
    if findings:
        first = findings[0]
        details.setdefault(
            "request_pointer", _REQUEST_POINTERS.get(first["scope"], "") + first["pointer"]
        )
    return boundary_error(
        code,
        message,
        details={**details, "reason": reason, "diagnostics": findings},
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


def _real(path: Path) -> Path:
    # Unlike Path.resolve(), this does not raise for links that lead to each other.
    return Path(os.path.realpath(path))


def _places(path: Path, policy: ServicePolicy, base: Path | None) -> tuple[Path, ...]:
    """Where a provider would read ``path``, with links resolved.

    Providers look beside the document first and then in their own directory. A field for a file
    passes over a folder of that name and the other way round, so both kinds are looked for.
    """
    if path.is_absolute():
        return (_real(path),)
    starts = [policy.working_directory] if base is None else [base, policy.working_directory]
    # Links and ``..`` are resolved before anything is looked for, as providers do.
    candidates = [_real(start / path) for start in starts]
    found = [
        next((item for item in candidates if is_kind(item)), None)
        for is_kind in (os.path.isfile, os.path.isdir)
    ]
    there = [item for item in found if item is not None]
    return tuple(there or candidates[:1])


def without_places_outside(entry: dict[str, Any], policy: ServicePolicy) -> dict[str, Any]:
    """Do not tell where a file that was not chosen leads, when that is outside the folders."""
    if not policy.allowed_roots or not isinstance(entry.get("candidates"), (list, tuple)):
        return entry
    inside = [place for place in entry["candidates"] if policy.contains(_real(Path(place)))]
    return {**entry, "candidates": inside}


def _outside(
    path: Path, policy: ServicePolicy, base: Path | None, *, is_input: bool
) -> Path | None:
    """Where ``path`` leads out of the usable folders, or ``None`` when it stays inside."""
    if is_input or path.is_absolute() or ".." in path.parts:
        places = _places(path, policy, base)
        return next((place for place in places if not policy.contains(place)), None)
    # An output or a name in a result. Nothing says where it starts, so one folder is enough.
    places = tuple(_real(root / path) for root in policy.roots)
    return None if any(policy.contains(place) for place in places) else places[0]


def ensure_contained_path(
    raw_path: str,
    *,
    policy: ServicePolicy,
    pointer: str = "",
    base: Path | None = None,
    is_input: bool = False,
) -> None:
    """Refuse a path that leaves the allowed roots.

    ``base`` is the folder of the document that names the path. A ``..``, and every path with
    ``is_input``, is judged by where a provider would find it. Without allowed roots there is
    nothing to compare with, and a ``..`` is refused.
    """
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
    if not policy.allowed_roots:
        if not path.is_absolute() and ".." in path.parts:
            raise boundary_error(
                "path_outside_allowed_root",
                f"relative path {raw_path!r} escapes its document directory",
                details={"path": raw_path, "pointer": pointer, "stage": "path-policy"},
            )
        if path.is_absolute():
            raise boundary_error(
                "path_outside_allowed_root",
                f"absolute path {raw_path!r} is not permitted without an allowed root",
                details={"path": raw_path, "pointer": pointer, "stage": "path-policy"},
            )
        return

    outside = _outside(path, policy, base, is_input=is_input)
    if outside is None:
        return
    folder = outside if outside.is_dir() else outside.parent
    raise boundary_error(
        "path_outside_allowed_root",
        f"{raw_path!r} is outside the allowed folders. Its folder {folder} has to be added to "
        "the allowed folders first.",
        details={
            "path": raw_path,
            "pointer": pointer,
            "folder": str(folder),
            "allowed_roots": [str(root) for root in policy.allowed_roots],
            "stage": "path-policy",
        },
        # Clients read this one as a pointer into the authored document.
        pointer=pointer.removeprefix("/authored") if pointer.startswith("/authored/") else "",
    )


def _is_path_key(key: str) -> bool:
    normalized = key.rpartition("/")[2].lower()
    return normalized in {"path", "paths", "cwd", "directory"} or normalized.endswith(
        ("_path", "_paths", "_directory")
    )


def is_input_key(key: str) -> bool:
    """Whether a field can hold an input file or folder, by its name or its JSON pointer.

    The input fields of every application must be covered; their tests compare the two. The
    ``directory`` fields are outputs, and ``/solver/path`` of TiFEM is the choice of a method.
    """
    if key.endswith("/solver/path"):
        return False
    normalized = key.rpartition("/")[2].lower()
    names = {"path", "paths", "file", "geometry", "restart_from"}
    return normalized in names or normalized.endswith(("_path", "_paths"))


def _named_paths(
    node: Any, names_path: Callable[[str], bool], pointer: str
) -> Iterator[tuple[str, str]]:
    """The pointer and the text of every path field in JSON data.

    ``names_path`` is asked about the pointer of each field.
    """
    if isinstance(node, dict):
        for key, child in node.items():
            child_pointer = f"{pointer}/{key}"
            if names_path(child_pointer):
                for raw_path in child if isinstance(child, list) else (child,):
                    if isinstance(raw_path, str):
                        yield child_pointer, raw_path
            yield from _named_paths(child, names_path, child_pointer)
    elif isinstance(node, list):
        for index, child in enumerate(node):
            yield from _named_paths(child, names_path, f"{pointer}/{index}")


def ensure_embedded_paths(
    value: Any, *, policy: ServicePolicy, pointer: str = "", base: Path | None = None
) -> None:
    """Apply :func:`ensure_contained_path` to every path field inside ``value``."""
    for where, raw_path in _named_paths(_json_compatible(value), _is_path_key, pointer):
        ensure_contained_path(raw_path, policy=policy, pointer=where, base=base)


def _ensure_contained_contents(place: Path, *, policy: ServicePolicy, pointer: str) -> None:
    """Refuse a mesh that includes a file from outside, and a folder with a link that leads out."""

    def may_open(file: Path) -> bool:
        return policy.contains(_real(file))

    if place.is_dir():
        leads = [target for _, target, allowed in folder_files(place, may_open) if not allowed]
    else:
        leads = [target for _, target in included_files(place, may_open)]
    for target in leads:
        ensure_contained_path(str(target), policy=policy, pointer=pointer)


def ensure_contained_inputs(
    value: Any,
    *,
    policy: ServicePolicy,
    pointer: str = "",
    base: Path | None = None,
    contents: bool = False,
    absolute_only: bool = False,
) -> None:
    """With allowed roots, refuse an input outside them before a provider is told its name.

    ``contents`` also covers what a provider reads on the way: the files that a mesh includes
    and everything below a folder. ``base`` is the folder of the document; ``absolute_only``
    is for a document whose folder is not known.
    """
    if not policy.allowed_roots:
        return
    for where, raw_path in _named_paths(_json_compatible(value), is_input_key, pointer):
        if absolute_only and not os.path.isabs(raw_path):
            continue
        ensure_contained_path(raw_path, policy=policy, pointer=where, base=base, is_input=True)
        if contents and raw_path:
            for place in _places(Path(raw_path), policy, base):
                _ensure_contained_contents(place, policy=policy, pointer=where)


def ensure_contained_source(source: DocumentSource | None, *, policy: ServicePolicy) -> Path | None:
    """Check where a document stands, and return its folder as providers see it."""
    if source is None or not source.path:
        return None
    ensure_contained_path(source.path, policy=policy, pointer="/source/path", is_input=True)
    return _real(policy.working_directory / source.path).parent


def provider_timeout_error(
    app_id: str, method: str, exception: ProviderRuntimeTimeout
) -> ServiceBoundaryError:
    """A 504 for a provider call that was stopped. The app stays available."""
    activity = "import" if exception.stage == "provider-start" else method
    return boundary_error(
        "provider_timeout",
        (
            f"provider {app_id!r} exceeded the {exception.timeout_seconds:.3f}s "
            f"budget during {activity}"
        ),
        status_code=504,
        details={
            "app_id": app_id,
            "method": method,
            "timeout_seconds": exception.timeout_seconds,
            "stage": exception.stage,
        },
        recovery_action="retry_provider_call",
    )


def unavailable_status(error: ErrorEnvelope) -> int:
    """The HTTP status of a provider that gave no answer."""
    known = {ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR: 409, "provider_timeout": 504}
    return known.get(error.code, 503)


def _document_refused(app_id: str, method: str, exception: ProviderRefusal) -> ServiceBoundaryError:
    """A 422 for a document that ``normalize``, ``render`` or ``migrate`` cannot take."""
    return boundary_error(
        ErrorCode.DOCUMENT_REFUSED,
        "; ".join((str(exception), *(item.message for item in exception.diagnostics))),
        details={
            "app_id": app_id,
            "method": method,
            "stage": "provider-call",
            "diagnostics": [item.model_dump(mode="json") for item in exception.diagnostics],
        },
        pointer=next((item.pointer for item in exception.diagnostics if item.pointer), ""),
    )


def invoke_with_timeout(
    registry: ProviderRegistry,
    *,
    app_id: str,
    method: str,
    args: tuple[Any, ...],
    policy: ServicePolicy,
    machine: MachineFacts | None = None,
) -> Any:
    try:
        result = registry.workers.invoke(
            registry.invocation_target(app_id),
            method,
            args,
            timeout_seconds=policy.provider_timeout_seconds,
            start_timeout_seconds=policy.provider_start_timeout_seconds,
            directory=policy.provider_directory,
            machine=machine,
            folders=policy.roots,
        )
    except ProviderRuntimeTimeout as exception:
        raise provider_timeout_error(app_id, method, exception) from exception
    except ProviderRefusal as exception:
        if exception.code == ErrorCode.DOCUMENT_REFUSED:
            raise _document_refused(app_id, method, exception) from exception
        message, reason = f"{app_id} cannot run this document", str(exception)
        if exception.code == ErrorCode.RUN_OPTIONS_INVALID:
            message = "the run options are not valid"
        elif exception.code == ErrorCode.RUN_OPTION_UNAVAILABLE:
            message, reason = reason, "Choose a run option that this machine offers."
        raise refusal_error(
            exception.code,
            message,
            reason,
            tuple(
                item.model_copy(update={"details": without_places_outside(item.details, policy)})
                for item in exception.diagnostics
            ),
            app_id=app_id,
            stage=f"runtime-{method}",
        ) from exception
    except ProviderRuntimeError as exception:
        remote_type = exception.exception_type
        safe_type = remote_type if remote_type.isidentifier() else "RemoteProviderError"
        remote_exception = type(safe_type, (RuntimeError,), {})(str(exception))
        error = registry.record_runtime_failure(app_id, method, remote_exception)
        from ..registry import ProviderUnavailableError

        raise ProviderUnavailableError(error) from exception
    registry.clear_runtime_failure(app_id)
    return result


__all__ = [
    "DEFAULT_MAX_REQUEST_BYTES",
    "DEFAULT_MAX_RESPONSE_BYTES",
    "DEFAULT_PROVIDER_START_TIMEOUT_SECONDS",
    "DEFAULT_PROVIDER_TIMEOUT_SECONDS",
    "DEFAULT_RUN_PREPARATION_TIMEOUT_SECONDS",
    "ServiceBoundaryError",
    "ServicePolicy",
    "boundary_error",
    "ensure_contained_inputs",
    "ensure_contained_path",
    "ensure_contained_source",
    "ensure_embedded_paths",
    "ensure_payload_size",
    "invoke_with_timeout",
    "is_input_key",
    "payload_size",
    "provider_timeout_error",
    "refusal_error",
    "unavailable_status",
    "without_places_outside",
]
