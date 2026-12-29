"""Contained descriptor-entry-point probe used by :mod:`provider_loader`.

The module is intentionally a subprocess entry point.  Provider descriptor
code therefore cannot outlive a parent-side timeout, and its stdout/stderr
cannot corrupt capability-service or CLI protocol output.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import io
import json
import sys
from importlib.abc import MetaPathFinder
from types import ModuleType
from typing import Any

from .provider import ProviderRegistration


class _BlockedImportFinder(MetaPathFinder):
    def __init__(self, blocked_roots: frozenset[str]) -> None:
        self._blocked_roots = blocked_roots

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: ModuleType | None = None,
    ) -> Any:
        del path, target
        root = fullname.partition(".")[0]
        if root in self._blocked_roots:
            raise ImportError(f"descriptor imports may not load package {root!r}")
        return None


def _importable_callable_reference(factory: Any) -> tuple[str, str]:
    module_name = getattr(factory, "__module__", None)
    qualname = getattr(factory, "__qualname__", None)
    if not isinstance(module_name, str) or not isinstance(qualname, str):
        raise TypeError("provider_factory must be an importable module-level callable")
    if "<locals>" in qualname or "<lambda>" in qualname:
        raise TypeError("provider_factory must be an importable module-level callable")

    resolved: Any = importlib.import_module(module_name)
    for segment in qualname.split("."):
        resolved = getattr(resolved, segment)
    if resolved is not factory:
        raise TypeError("provider_factory reference does not resolve to the registered callable")
    return module_name, qualname


def _probe(specification: dict[str, Any]) -> dict[str, Any]:
    entry_point = importlib.metadata.EntryPoint(
        name=str(specification["name"]),
        value=str(specification["value"]),
        group=str(specification["group"]),
    )
    blocker = _BlockedImportFinder(frozenset(specification["blocked_import_roots"]))
    sys.meta_path.insert(0, blocker)
    try:
        target = entry_point.load()
        if not callable(target):
            raise TypeError("the entry-point target must be a descriptor factory")
        registration = target()
        if not isinstance(registration, ProviderRegistration):
            raise TypeError("the descriptor factory must return ProviderRegistration")
        module_name, qualname = _importable_callable_reference(registration.provider_factory)
        return {
            "ok": True,
            "app_id": registration.app_id,
            "label": registration.label,
            "descriptor": registration.descriptor.model_dump(mode="json"),
            "provider_factory_module": module_name,
            "provider_factory_qualname": qualname,
        }
    finally:
        sys.meta_path.remove(blocker)


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) != 1:
        return 2
    try:
        specification = json.loads(arguments[0])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            payload = _probe(specification)
    except BaseException as exception:  # descriptor boundary also contains SystemExit
        payload = {
            "ok": False,
            "exception_type": type(exception).__name__,
            "message": str(exception),
        }
    print(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":  # pragma: no cover - exercised through the parent subprocess
    raise SystemExit(main())
