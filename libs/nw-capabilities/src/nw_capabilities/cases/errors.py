"""The one failure that the case tools report on purpose."""

from __future__ import annotations


class CaseToolError(RuntimeError):
    """A tool did not do what was asked; the message says why and what would help."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


__all__ = ["CaseToolError"]
