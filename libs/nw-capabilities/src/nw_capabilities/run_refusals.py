"""Refusals of a run: the exception a provider raises and the diagnostics that explain it.

The service passes an exception from ``prepare_run`` on as a refusal when it has a
``diagnostics`` tuple; :class:`RunRefusal` is the ready-made one. Each diagnostic says with
``scope`` what its pointer addresses: the run options or the authored document.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .contracts import Diagnostic, DiagnosticSource, ErrorCode, Severity, format_pointer

RUN_OPTIONS_SCOPE = "run_options"
DOCUMENT_SCOPE = "document"

#: Codes a refusal may carry; any other is reported as ``run_refused``.
REFUSAL_CODES = frozenset(
    {ErrorCode.RUN_REFUSED, ErrorCode.RUN_OPTIONS_INVALID, ErrorCode.RUN_OPTION_UNAVAILABLE}
)


class RunRefusal(ValueError):
    """A run that cannot start as asked. The message is one plain sentence for the user."""

    def __init__(
        self,
        message: str,
        diagnostics: tuple[Diagnostic, ...] = (),
        *,
        code: str = ErrorCode.RUN_REFUSED,
    ) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics
        self.code = code


def scoped_diagnostic(
    scope: str,
    pointer: str,
    message: str,
    *,
    code: str,
    source: DiagnosticSource = DiagnosticSource.PROVIDER,
    **details: Any,
) -> Diagnostic:
    """An error at ``pointer`` inside the run options or the authored document."""
    return Diagnostic(
        code=code,
        severity=Severity.ERROR,
        message=message,
        source=source,
        pointer=pointer,
        details=details,
        scope=scope,
    )


def run_option_diagnostics(
    errors: Iterable[Mapping[str, Any]],
    *,
    source: DiagnosticSource = DiagnosticSource.PROVIDER,
    skip: int = 0,
) -> tuple[Diagnostic, ...]:
    """One diagnostic per field of the pydantic ``errors`` of a ``RunOptions`` validation.

    ``skip`` leading parts of each location lie outside the options. An error between fields
    names them in its context and gives one diagnostic for each.
    """
    return tuple(
        scoped_diagnostic(
            RUN_OPTIONS_SCOPE,
            pointer,
            str(error["msg"]),
            code=ErrorCode.RUN_OPTIONS_INVALID,
            source=source,
            type=str(error["type"]),
        )
        for error in errors
        for pointer in (error.get("ctx") or {}).get("pointers")
        or [format_pointer(str(part) for part in error["loc"][skip:])]
    )


__all__ = [
    "DOCUMENT_SCOPE",
    "REFUSAL_CODES",
    "RUN_OPTIONS_SCOPE",
    "RunRefusal",
    "run_option_diagnostics",
    "scoped_diagnostic",
]
