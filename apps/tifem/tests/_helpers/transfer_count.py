"""Count the device-host array transfers (``to_numpy`` / ``from_numpy``) of Taichi fields.

Taichi's ``ScalarField`` and ``MatrixField`` override ``Field.to_numpy`` / ``from_numpy``, so a
patch of ``Field`` alone sees nothing; ``count_transfers`` patches the two subclasses.
Each transfer is recorded as ``(direction, size class)``: direction ``"D->H"`` or ``"H->D"``,
size class ``"3N"`` (a nodal 3-vector field), ``"N"`` (a nodal scalar field), ``"E"`` (an
element-sized field) or ``"small"`` (anything else).
"""

from __future__ import annotations

import contextlib
from collections import Counter

import pytest


def size_class(field, nnodes: int, nelem: int) -> str:
    shape = tuple(field.shape)
    n = getattr(field, "n", None)
    if shape == (nnodes,):
        return "3N" if n == 3 else ("N" if n is None else "small")
    if shape and shape[0] == nelem and len(shape) == 1 and n is None:
        return "E"
    return "small"


@contextlib.contextmanager
def count_transfers(nnodes: int, nelem: int):
    """Yield a list that collects ``(direction, size class)`` for every field transfer."""
    from taichi.lang.field import ScalarField
    from taichi.lang.matrix import MatrixField

    log: list[tuple[str, str]] = []

    def wrap(cls, name, direction):
        original = getattr(cls, name)

        def counted(self, *args, **kwargs):
            log.append((direction, size_class(self, nnodes, nelem)))
            return original(self, *args, **kwargs)

        return counted

    with pytest.MonkeyPatch.context() as mp:
        for cls in (ScalarField, MatrixField):
            mp.setattr(cls, "to_numpy", wrap(cls, "to_numpy", "D->H"))
            mp.setattr(cls, "from_numpy", wrap(cls, "from_numpy", "H->D"))
        yield log


def summary(log) -> dict[str, int]:
    """``{"D->H 3N": count, ...}`` of a transfer log."""
    return dict(sorted(Counter(f"{d} {c}" for d, c in log).items()))
