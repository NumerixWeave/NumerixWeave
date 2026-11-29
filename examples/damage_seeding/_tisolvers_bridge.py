"""App-layer ``tisolvers`` injection bridge for the damage-seeding demos.

This module is deliberately **outside** ``libs/tiprpo`` (INV-DG-1): it is the
one place in the ``examples/damage_seeding`` tree that imports both
``tiprpo`` (implicitly, via the ``ConstrainedRelaxationSolver`` protocol
shape it implements) and ``tisolvers``. ``examples/damage_seeding/02_*`` and
``03_*`` import :class:`TisolversFistaBridge` when their ``config.yaml``
selects ``equilibrium.method: implicit`` and inject it into
``SeederFactory.create(config, solver=...)`` — the library itself never sees
``tisolvers``.

The bridge mirrors ``libs/tiprpo/tests/plan_tests/test_P3-4.py``'s
``_TisolversFistaBridge`` (the proven Task P3-4 cross-package reference
wiring), trimmed to what a demo needs: no diagnostic "probe" fields, since
the demos report ``RelaxationResult`` diagnostics rather than running an
external KKT check.

Lipschitz handling (see lesson L060): the historical
zero-seed collapse in ``FISTASolver.estimate_lipschitz`` was fixed upstream
(issue #695 — a zero seed now falls back to a deterministic internal
vector), so the auto-estimate is safe. This bridge still supplies its own
explicit ``lipschitz=`` via a random-seeded NumPy power iteration over the
matrix-free operator: the pre-pass is cheap, avoids a Taichi round-trip,
and keeps the step size independent of the solver's internal seeding.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class TisolversFistaBridge:
    """``ConstrainedRelaxationSolver`` bridging tiprpo's NumPy driver to the
    real ``tisolvers.damage.FISTASolver`` via
    ``tiprpo.pre.damage_seeding.contracts.NumpyGridAdapter``.

    Owns the one-time Taichi ``FISTASolver`` allocation for a fixed grid
    ``shape`` and round-trips every array the driver hands it
    (matrix-free operator action, right-hand side, coordinate fields)
    through :class:`~tiprpo.pre.damage_seeding.contracts.NumpyGridAdapter`.
    """

    def __init__(
        self,
        ti_module: Any,
        shape: tuple[int, int, int],
        *,
        max_iter: int = 3000,
        tol: float = 1e-7,
        name: str = "demo_implicit_bridge",
    ) -> None:
        from tiprpo.pre.damage_seeding.contracts import NumpyGridAdapter
        from tisolvers.damage import DamageLayout, FISTASolver

        self._adapter = NumpyGridAdapter
        layout = DamageLayout(ndim=3, dims=shape, kind="scalar")
        self.layout = layout
        self._solver = FISTASolver(layout, dtype=ti_module.f64, name=name)
        self._d_field, self._d_old_field, self._rhs_field = self._solver.build_and_place(
            f"{name}_d", f"{name}_d_old", f"{name}_rhs"
        )
        self._solver.finalize()
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self._apply_A_numpy = None

    def set_operator(self, apply_A: Any) -> None:
        """Store the NumPy matrix-free action and bridge it through Taichi fields."""
        self._apply_A_numpy = apply_A

        def _bridge_apply(y_field: Any, x_field: Any) -> None:
            x_np = self._adapter.download(x_field).to_numpy()
            y_np = np.empty_like(x_np)
            apply_A(x_np, y_np)
            self._adapter.from_numpy(y_np).upload(y_field)

        self._solver.set_operator(_bridge_apply)

    def set_rhs(self, rhs: Any) -> None:
        """Upload the NumPy right-hand side into the Taichi rhs field."""
        self._adapter.from_numpy(rhs).upload(self._rhs_field)
        self._solver.set_rhs(self._rhs_field)

    def _lipschitz_numpy(
        self, shape: tuple[int, int, int], *, num_iter: int = 25, safety_factor: float = 1.05
    ) -> float:
        """Estimate the operator's spectral radius with a random-seeded power iteration.

        Kept alongside ``FISTASolver.estimate_lipschitz`` (whose zero-seed
        defect was fixed upstream in issue #695; see the module docstring)
        because it applies the NumPy operator directly — no Taichi
        round-trip needed for this cheap pre-pass.
        """
        assert self._apply_A_numpy is not None, "set_operator must be called before solve()"
        rng = np.random.default_rng(0)
        v = rng.standard_normal(shape)
        v /= np.linalg.norm(v)
        Av = np.empty_like(v)
        lam = 1.0
        for _ in range(num_iter):
            self._apply_A_numpy(v, Av)
            norm = float(np.linalg.norm(Av))
            if norm < 1e-300:
                return 1.0
            lam = norm
            v = Av / norm
        return max(lam, 1e-12) * safety_factor

    def solve(self, d: Any, d_old: Any, *, ub_scalar: float = 1.0, **kwargs: Any) -> dict[str, Any]:
        """Round-trip ``d``/``d_old`` through Taichi fields and run the real FISTA solve."""
        if kwargs:
            names = ", ".join(sorted(kwargs))
            raise TypeError(f"Unsupported TisolversFistaBridge solve options: {names}.")
        self._adapter.from_numpy(d).upload(self._d_field)
        self._adapter.from_numpy(d_old).upload(self._d_old_field)
        lipschitz = self._lipschitz_numpy(d.shape)
        info = self._solver.solve(
            self._d_field,
            self._d_old_field,
            lipschitz=lipschitz,
            max_iter=self.max_iter,
            tol=self.tol,
            ub_scalar=ub_scalar,
            verbose=0,
        )
        solved = self._adapter.download(self._d_field).to_numpy()
        np.copyto(d, solved)
        return info


__all__ = ["TisolversFistaBridge"]
