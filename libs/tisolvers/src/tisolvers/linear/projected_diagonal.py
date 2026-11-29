"""Projected positive diagonal inverse on a constrained matrix-field space."""

import taichi as ti

from .base import PreconditionerBase


@ti.data_oriented
class ProjectedDiagonalPreconditioner(PreconditionerBase):
    """Apply ``G D^-1 G`` with an injected orthogonal projector ``G``; SPD on range(G) when D > 0.

    ``magnitude=False`` rejects non-positive entries. ``magnitude=True`` uses
    ``max(|d|, relative_floor * max|d|)``, an SPD scaling admissible to MINRES on
    an indefinite operator; the floor is relative so the scaling's condition
    number is capped at ``1 / relative_floor``. Keep assembly frozen per solve.
    """

    def __init__(
        self,
        diagonal,
        project,
        assemble_diagonal,
        *,
        magnitude: bool = False,
        relative_floor: float = 0.0,
    ):
        if not 0.0 <= relative_floor < 1.0:
            raise ValueError(f"relative_floor must lie in [0, 1), got {relative_floor!r}")
        if relative_floor and not magnitude:
            raise ValueError("relative_floor has no meaning unless magnitude=True")
        self.diagonal = diagonal
        self.project = project
        self.assemble_diagonal = assemble_diagonal
        self.magnitude = bool(magnitude)
        self.relative_floor = float(relative_floor)
        self.scratch = ti.Matrix.field(
            diagonal.n, diagonal.m, dtype=diagonal.dtype, shape=diagonal.shape
        )
        self.invalid = ti.field(ti.i32, shape=())
        self.peak = ti.field(diagonal.dtype, shape=())
        self.ready = False
        self.apply_calls = 0

    def assemble(self):
        self.ready = False
        self.assemble_diagonal()
        if self.magnitude:
            # Check finiteness before the transform: max(abs(NaN), floor) == floor
            # would launder a NaN into a valid-looking entry.
            self._validate_finite()
            if int(self.invalid[None]):
                raise ValueError("Projected diagonal requires finite positive entries")
            self._absolute_peak()
            self._to_magnitude(self.relative_floor * self.peak[None])
        self._validate()
        if int(self.invalid[None]):
            raise ValueError("Projected diagonal requires finite positive entries")
        self.ready = True

    @ti.kernel
    def _validate_finite(self):
        self.invalid[None] = 0
        for I in ti.grouped(self.diagonal):
            for i, j in ti.static(ti.ndrange(self.diagonal.n, self.diagonal.m)):
                value = self.diagonal[I][i, j]
                if ti.math.isnan(value) or ti.math.isinf(value):
                    ti.atomic_or(self.invalid[None], 1)

    @ti.kernel
    def _absolute_peak(self):
        self.peak[None] = 0.0
        for I in ti.grouped(self.diagonal):
            for i, j in ti.static(ti.ndrange(self.diagonal.n, self.diagonal.m)):
                ti.atomic_max(self.peak[None], ti.abs(self.diagonal[I][i, j]))

    @ti.kernel
    def _to_magnitude(self, floor: float):
        for I in ti.grouped(self.diagonal):
            for i, j in ti.static(ti.ndrange(self.diagonal.n, self.diagonal.m)):
                self.diagonal[I][i, j] = ti.max(ti.abs(self.diagonal[I][i, j]), floor)

    @ti.kernel
    def _validate(self):
        self.invalid[None] = 0
        for I in ti.grouped(self.diagonal):
            for i, j in ti.static(ti.ndrange(self.diagonal.n, self.diagonal.m)):
                value = self.diagonal[I][i, j]
                if value <= 0 or ti.math.isnan(value) or ti.math.isinf(value):
                    ti.atomic_or(self.invalid[None], 1)

    @ti.kernel
    def _divide(self):
        for I in ti.grouped(self.scratch):
            self.scratch[I] = self.scratch[I] / self.diagonal[I]

    def apply(self, z, r):
        if not self.ready:
            raise RuntimeError("Assemble projected diagonal before applying it")
        self.project(self.scratch, r)
        self._divide()
        self.project(z, self.scratch)
        self.apply_calls += 1
