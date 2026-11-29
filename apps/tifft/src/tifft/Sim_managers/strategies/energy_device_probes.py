"""Resident critical-direction assembly for the existing bounded curvature diagnostic."""

import math

import taichi as ti

from tisolvers.nonlinear.constrained_curvature import (
    FeasibleProbeWorkspace,
    bounded_feasible_probes,
)


@ti.data_oriented
class DeviceEnergyCurvatureProbes:
    """25 deterministic directions on the full compatible 3D grid; they detect, not certify.

    Storage is preallocated; a returned escape direction borrows workspace until the next call.
    """

    def __init__(self, backend):
        self.backend = backend
        self.source = backend.vector_factory()
        self.gradient = backend.vector_factory()
        self.workspace = FeasibleProbeWorkspace.allocate(backend.vector_factory)

    @ti.kernel
    def _fill(self, state: ti.template(), mode: ti.i32):
        for I in ti.grouped(self.source.damage):
            value = ti.Matrix.zero(ti.f64, 3, 3)
            damage = 0.0
            if mode < 18:
                axis, component, phase = mode // 6, (mode % 6) // 2, mode % 2
                wave = 2.0 * math.pi * I[axis] / ti.Vector(self.backend.dims)[axis]
                amplitude = ti.cos(wave) if phase == 0 else ti.sin(wave)
                value[axis, component] += 0.5 * amplitude
                value[component, axis] += 0.5 * amplitude
            elif mode == 18:
                damage = 1.0
            else:
                axis, phase = (mode - 19) // 2, (mode - 19) % 2
                wave = 2.0 * math.pi * I[axis] / ti.Vector(self.backend.dims)[axis]
                damage = ti.cos(wave) if phase == 0 else ti.sin(wave)
            d, lo, hi = state.damage[I], self.backend.accepted.damage[I], self.backend.upper[I]
            if lo >= hi:
                damage = 0.0
            elif d <= lo:
                damage = ti.max(0.0, damage) if ti.abs(self.gradient.damage[I]) <= 1e-9 else 0.0
            elif d >= hi:
                damage = ti.min(0.0, damage) if ti.abs(self.gradient.damage[I]) <= 1e-9 else 0.0
            self.source.mechanical[I], self.source.damage[I] = value, damage

    def diagnostic(self, problem, state, evaluation, generation, budget):
        problem.copy_gradient(self.gradient, evaluation)

        def directions():
            for mode in range(25):
                self._fill(state, mode)
                yield self.source

        return bounded_feasible_probes(
            problem,
            state,
            evaluation,
            generation,
            directions=directions(),
            budget=budget,
            max_hvps=25,
            workspace=self.workspace,
        )
