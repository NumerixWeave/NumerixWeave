"""Cross-package tisolvers-injected implicit damage-seeding equilibrium tests.

Proves the injected-FISTA implicit-equilibrium seam against the REAL
``tisolvers.damage.FISTASolver`` / ``tisolvers.damage.diagnostics.KKTChecker``
outside tiprpo's own suite (see ``test_tiprpo_ticonstit_phase_field_contract.py``
in this directory for the companion ticonstit-facing cross-package coverage).
``_TisolversFistaBridge`` below is the one place in this module that
legitimately imports both ``tiprpo`` and ``tisolvers``: tiprpo itself stays a
pure dependency leaf (INV-DG-1) — ``ImplicitRelaxation`` only ever sees the
local ``ConstrainedRelaxationSolver`` protocol, and an application (here, this
cross-package test) owns constructing and injecting the concrete
``tisolvers``-backed solver via
``tiprpo.pre.damage_seeding.contracts.NumpyGridAdapter``.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from tiprpo.pre.damage_seeding import SeederFactory
from tiprpo.pre.damage_seeding.contracts import NumpyGridAdapter
from tiprpo.pre.damage_seeding.patterns import DamagePatterns3D
from tiprpo.pre.damage_seeding.relaxation import RelaxationResult, RelaxOptions
from tiprpo.pre.damage_seeding.schema import DamageSeedingConfig

# ---------------------------------------------------------------------------
# Problem setup shared by all three tests: a 32^3 penny-crack seed under an
# affine AT2 law, for which ImplicitRelaxation's single-relinearization
# Newton step is EXACT (see relaxation.py's module docstring and
# test_damage_seeding_implicit_relaxation.py's `test_implicit_explicit_parity_small_grid`), so both engines
# converge cleanly and are directly comparable.
# ---------------------------------------------------------------------------
_N = 32
_H_SPACING = 1.0
_CRACK_CENTER = (0.0, 0.0, 0.0)
_CRACK_NORMAL = (0.0, 0.0, 1.0)
_CRACK_RADIUS = 8.0
_CRACK_ELL0 = 2.0
# Localized driving-force (history) amplitude/length-scale. Chosen so the
# unconstrained AT2 equilibrium stays strictly below the penny-crack seed cap
# everywhere active (upper_active_fraction == 0, verified empirically): this
# keeps the run in the clean "fully free, single-relinearization-exact"
# regime documented in relaxation.py, matching test_damage_seeding_implicit_relaxation.py's parity test.
_HISTORY_AMPLITUDE = 0.02
_HISTORY_LENGTHSCALE = 1.5
# The explicit engine's own convergence target ("the explicit engine's
# tolerance" from the AC) — deliberately looser than the implicit gate below
# so the AC's "implicit residual below the explicit engine's tolerance"
# comparison is meaningful rather than trivially both-near-machine-epsilon.
_EXPLICIT_TOLERANCE = 1e-3
# The implicit driver's own nonlinear-residual gate (tighter than the
# explicit target above): the real FISTA-bridged solve should comfortably
# beat this given AT2's affine exactness.
_IMPLICIT_TOLERANCE = 1e-4
# Stronger, wider driving-force amplitude/length-scale for the deliberately
# CAPPED-CORE regime: pushes the unconstrained AT2 equilibrium above the
# penny-crack seed cap over a nontrivial (empirically ~5-6% of the grid)
# core, mirroring test_damage_seeding_implicit_relaxation.py's
# `test_implicit_relaxation_active_upper_bound_caps_core` (same affine AT2
# law, same "uniform-ish strong H saturates the core" mechanism) but against
# the REAL tisolvers.damage.FISTASolver/KKTChecker instead of the toy NumPy
# FISTA double — this is the active-upper-bound branch relaxation.py:654 and
# test_damage_seeding_implicit_relaxation.py explicitly deferred to this task.
_CAPPED_HISTORY_AMPLITUDE = 1.0
_CAPPED_HISTORY_LENGTHSCALE = 3.0
# The FISTA sub-solve is measurably harder to drive to a tight absolute
# pg-norm floor once a genuine active set forms (verified empirically: 1e-7
# does not converge within max_iter=6000 on this problem, 1e-5 does) than on
# the fully-free regime above; loosen its internal tolerance accordingly —
# still far tighter than the outer driver's own equality gate
# (_IMPLICIT_TOLERANCE) and than the KKT checks' eps_grad below.
_CAPPED_INNER_TOLERANCE = 1e-5

_PATTERN_CFG: dict[str, Any] = {
    "type": "penny",
    "center": _CRACK_CENTER,
    "normal": _CRACK_NORMAL,
    "radius": _CRACK_RADIUS,
    "ell0": _CRACK_ELL0,
    "profile": "exp",
}
_LAW_CFG: dict[str, Any] = {
    "name": "at2",
    "Gf": 1.0,
    "ell0": _CRACK_ELL0,
    "ft": 3.0e6,
    "E0": 30.0e9,
}


@pytest.fixture(scope="module")
def taichi_cpu_f64():
    """Provide an isolated f64 CPU Taichi runtime for this integration module."""
    import taichi as ti

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    try:
        yield ti
    finally:
        gc.collect()
        ti.reset()


class _TisolversFistaBridge:
    """``ConstrainedRelaxationSolver`` bridging the NumPy driver to the REAL
    ``tisolvers.damage.FISTASolver`` via :class:`NumpyGridAdapter`.

    ``ImplicitRelaxation`` (tiprpo) hands this bridge a NumPy matrix-free
    operator, a NumPy right-hand side, and NumPy ``d``/``d_old`` coordinate
    grids. This class owns the one-time Taichi ``FISTASolver`` allocation for
    the grid shape, round-trips every array through :class:`NumpyGridAdapter`
    (finite/contiguity/dtype validation both ways), and returns the real
    ``tisolvers`` diagnostics dict — exercising the exact
    ``set_operator``/``set_rhs``/``solve`` contract documented in
    ``ConstrainedRelaxationSolver``.

    Always passes an explicit ``lipschitz=`` (via ``_lipschitz_numpy``, a
    random-seeded power iteration over the NumPy operator) rather than
    ``FISTASolver``'s own auto-estimate. Historically mandatory — with an
    all-zero initial ``d`` (this driver's ``d0=0`` start) the auto-estimate
    silently degenerated — the upstream zero-seed fallback (issue #695) has
    since fixed that; the explicit override is kept for determinism. See
    lesson L060.

    Also allocates and owns two extra "probe" fields (``_probe_d_field``,
    ``_probe_g_field``) purely for external diagnostics (e.g. the KKT checks
    below): callers that need ``grad E`` at an arbitrary ``d`` should use
    :meth:`compute_gradient_at` rather than reaching into the wrapped
    ``FISTASolver``'s own private iteration scratch (``solver.tmp2``/
    ``solver.g``), which is reused destructively across FISTA iterations.
    """

    def __init__(
        self,
        ti_module,
        shape: tuple[int, int, int],
        *,
        max_iter: int = 3000,
        tol: float = 1e-10,
        name: str = "tisolvers_seed_bridge",
    ) -> None:
        from tisolvers.damage import DamageLayout, FISTASolver

        layout = DamageLayout(ndim=3, dims=shape, kind="scalar")
        self.layout = layout
        self._solver = FISTASolver(layout, dtype=ti_module.f64, name=name)
        (
            self._d_field,
            self._d_old_field,
            self._rhs_field,
            self._probe_d_field,
            self._probe_g_field,
        ) = self._solver.build_and_place(
            f"{name}_d",
            f"{name}_d_old",
            f"{name}_rhs",
            f"{name}_probe_d",
            f"{name}_probe_g",
        )
        self._solver.finalize()
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self._apply_A_numpy = None

    def set_operator(self, apply_A) -> None:
        """Store the NumPy matrix-free action and bridge it through Taichi fields."""
        self._apply_A_numpy = apply_A

        def _bridge_apply(y_field: Any, x_field: Any) -> None:
            x_np = NumpyGridAdapter.download(x_field).to_numpy()
            y_np = np.empty_like(x_np)
            apply_A(x_np, y_np)
            NumpyGridAdapter.from_numpy(y_np).upload(y_field)

        self._solver.set_operator(_bridge_apply)

    def set_rhs(self, rhs) -> None:
        """Upload the NumPy right-hand side into the Taichi rhs field."""
        NumpyGridAdapter.from_numpy(rhs).upload(self._rhs_field)
        self._solver.set_rhs(self._rhs_field)

    def _lipschitz_numpy(
        self, shape: tuple[int, int, int], *, num_iter: int = 25, safety_factor: float = 1.05
    ) -> float:
        """Estimate the operator's spectral radius with a random-seeded power iteration.

        Historically bypassed ``FISTASolver.estimate_lipschitz``'s zero-seed
        defect (fixed upstream in issue #695; see the class docstring). Kept
        because it seeds from a random vector exactly as
        ``test_damage_seeding_implicit_relaxation.py``'s independent NumPy
        FISTA reference does, and applies the NumPy operator directly (no
        Taichi round-trip needed for this cheap pre-pass).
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

    def solve(self, d, d_old, *, ub_scalar: float = 1.0, **kwargs) -> dict[str, Any]:
        """Round-trip ``d``/``d_old`` through Taichi fields and run real FISTA."""
        if kwargs:
            names = ", ".join(sorted(kwargs))
            raise TypeError(f"Unsupported _TisolversFistaBridge solve options: {names}.")
        NumpyGridAdapter.from_numpy(d).upload(self._d_field)
        NumpyGridAdapter.from_numpy(d_old).upload(self._d_old_field)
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
        solved = NumpyGridAdapter.download(self._d_field).to_numpy()
        np.copyto(d, solved)
        return info

    def compute_gradient_at(self, d_field: Any) -> None:
        """Compute ``grad E`` at ``d_field`` into this bridge's own probe field.

        Uses the real ``FISTASolver.compute_gradient`` public API (which
        reads the operator/rhs installed by the last ``set_operator``/
        ``set_rhs`` call) but writes the result into ``self._probe_g_field``
        — a field this bridge allocates and owns itself — rather than the
        solver's private FISTA iteration scratch (``solver.tmp2``/``solver.g``).
        Those are internal workspace reused across iterations, not a stable
        diagnostics surface; a caller (e.g. an external KKT check) should
        never read them directly.
        """
        self._solver.compute_gradient(self._probe_g_field, d_field)


@dataclass
class _PennySeedingRun:
    bridge: _TisolversFistaBridge
    d_seed: np.ndarray
    H: np.ndarray
    implicit_result: RelaxationResult
    explicit_result: RelaxationResult


def _build_penny_seed_and_history(
    *,
    amplitude: float = _HISTORY_AMPLITUDE,
    lengthscale: float = _HISTORY_LENGTHSCALE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the 32^3 penny-crack seed cap, a localized history field, and d0.

    ``amplitude``/``lengthscale`` default to the fully-free regime; the
    capped-core fixture below overrides them with the stronger
    ``_CAPPED_HISTORY_*`` constants to drive a genuine active upper bound.
    """
    axis = np.arange(_N) - _N / 2.0
    gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
    points = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    pattern = DamagePatterns3D.penny_shaped_crack(
        center=np.array(_CRACK_CENTER),
        normal=np.array(_CRACK_NORMAL),
        radius=_CRACK_RADIUS,
        ell0=_CRACK_ELL0,
        profile="exp",
    )
    d_seed = pattern.eval(points).reshape(_N, _N, _N)
    H = amplitude * np.exp(-(gx * gx + gy * gy + gz * gz) / (2.0 * lengthscale**2))
    d0 = np.zeros((_N, _N, _N))
    return d_seed, H, d0


@pytest.fixture(scope="module")
def penny_seeding_run(taichi_cpu_f64) -> _PennySeedingRun:
    """Run the 32^3 injected-FISTA implicit seed once, shared by all 3 tests."""
    d_seed, H, d0 = _build_penny_seed_and_history()

    bridge = _TisolversFistaBridge(taichi_cpu_f64, shape=(_N, _N, _N), max_iter=6000, tol=1e-7)
    implicit_config = DamageSeedingConfig(
        pattern=_PATTERN_CFG, law=_LAW_CFG, equilibrium={"method": "implicit"}
    )
    implicit_seeder = SeederFactory.create(implicit_config, solver=bridge)
    assert implicit_seeder.engine is bridge  # solver-injection contract preserved

    implicit_result = implicit_seeder.run_equilibrium(
        d0,
        d_seed=d_seed,
        H=H,
        spacing=_H_SPACING,
        options=RelaxOptions(outer_iterations=1, tolerance=_IMPLICIT_TOLERANCE),
    )

    explicit_config = DamageSeedingConfig(pattern=_PATTERN_CFG, law=_LAW_CFG)
    explicit_seeder = SeederFactory.create(explicit_config)
    explicit_result = explicit_seeder.run_equilibrium(
        d0,
        d_seed=d_seed,
        H=H,
        spacing=_H_SPACING,
        options=RelaxOptions(
            constraint_mode="seed_limited",
            max_iterations=5000,
            tolerance=_EXPLICIT_TOLERANCE,
            step=0.2,
            edge_taper_factor=1.0,
            keep_core=False,
        ),
    )

    return _PennySeedingRun(
        bridge=bridge,
        d_seed=d_seed,
        H=H,
        implicit_result=implicit_result,
        explicit_result=explicit_result,
    )


@dataclass
class _CappedCoreRun:
    bridge: _TisolversFistaBridge
    d_seed: np.ndarray
    H: np.ndarray
    implicit_result: RelaxationResult


@pytest.fixture(scope="module")
def penny_capped_core_run(taichi_cpu_f64) -> _CappedCoreRun:
    """Run a 32^3 injected-FISTA implicit seed with a genuinely active upper bound.

    Same grid, seed pattern, and AT2 law as ``penny_seeding_run``, but with
    the stronger/wider ``_CAPPED_HISTORY_*`` driving force so the
    unconstrained equilibrium exceeds the penny-crack seed cap over a
    nontrivial core (empirically ~5-6% of the grid; verified in this task's
    review response). This is the active-upper-bound (capped-core) regime
    that ``penny_seeding_run`` deliberately avoids and that relaxation.py's
    module docstring / test_damage_seeding_implicit_relaxation.py's
    `test_implicit_relaxation_active_upper_bound_caps_core` deferred to a
    real ``tisolvers.damage.diagnostics.KKTChecker`` check.
    """
    d_seed, H, d0 = _build_penny_seed_and_history(
        amplitude=_CAPPED_HISTORY_AMPLITUDE, lengthscale=_CAPPED_HISTORY_LENGTHSCALE
    )

    bridge = _TisolversFistaBridge(
        taichi_cpu_f64,
        shape=(_N, _N, _N),
        max_iter=6000,
        tol=_CAPPED_INNER_TOLERANCE,
        name="tisolvers_seed_bridge_capped",
    )
    implicit_config = DamageSeedingConfig(
        pattern=_PATTERN_CFG, law=_LAW_CFG, equilibrium={"method": "implicit"}
    )
    implicit_seeder = SeederFactory.create(implicit_config, solver=bridge)
    assert implicit_seeder.engine is bridge  # solver-injection contract preserved

    implicit_result = implicit_seeder.run_equilibrium(
        d0,
        d_seed=d_seed,
        H=H,
        spacing=_H_SPACING,
        options=RelaxOptions(outer_iterations=1, tolerance=_IMPLICIT_TOLERANCE),
    )

    return _CappedCoreRun(bridge=bridge, d_seed=d_seed, H=H, implicit_result=implicit_result)


class TestTisolversInjectedImplicitSeeding:
    """Cross-package tests for the tisolvers-injected implicit seeding equilibrium."""

    @pytest.mark.integration
    def test_injected_fista_seed_32_cubed(self, penny_seeding_run: _PennySeedingRun) -> None:
        """Verifies: 32^3 grid seeded via injected tisolvers.damage.FISTASolver.

        AC: Implicit residual is below the explicit engine tolerance.

        Passes when: A 32^3 penny-crack seed solved by ImplicitRelaxation
        with tisolvers.damage.FISTASolver produces a valid RelaxationResult
        with damage field converged to the prescribed tolerance.
        """
        result = penny_seeding_run.implicit_result
        d_seed = penny_seeding_run.d_seed

        assert isinstance(result, RelaxationResult)
        assert result.d.shape == (_N, _N, _N)
        assert np.all(np.isfinite(result.d))
        assert np.all(result.d >= -1e-12)
        assert np.all(result.d <= d_seed + 1e-9)
        assert np.all(result.d <= 1.0 + 1e-12)
        # AT2 is affine -> the single relinearization is exact (see relaxation.py).
        assert result.converged is True, (
            f"implicit solve failed to converge: residual={result.residual_history}"
        )
        assert result.iterations > 0
        assert len(result.residual_history) >= 1
        stats = result.constraint_stats
        assert set(stats) >= {
            "relinearizations",
            "final_residual",
            "converged",
            "inner_converged",
            "s_min",
            "s_max",
            "d_max",
            "seed_cap_fraction",
            "upper_active_fraction",
        }
        assert stats["inner_converged"] == 1.0, "the real FISTASolver failed to converge internally"
        # The crack occupies a genuinely nontrivial fraction of the seed cap.
        assert float(np.max(d_seed)) > 0.5
        assert float(np.max(result.d)) > 1e-3, "seed solve produced a degenerate (near-zero) field"

    @pytest.mark.integration
    def test_implicit_vs_explicit_residual_comparison(
        self, penny_seeding_run: _PennySeedingRun
    ) -> None:
        """Verifies: Implicit (FISTA-injected) and explicit solvers agree on residual.

        AC: Implicit residual is below the explicit engine tolerance.

        Passes when: The implicit solver's final residual ||div q + Q||_inf
        is strictly less than the explicit engine's tolerance, and the two
        solutions agree within the expected numerical tolerance.
        """
        implicit_result = penny_seeding_run.implicit_result
        explicit_result = penny_seeding_run.explicit_result

        implicit_residual = implicit_result.residual_history[-1]
        explicit_residual = explicit_result.residual_history[-1]
        assert implicit_result.converged is True
        assert explicit_result.converged is True
        assert implicit_residual < _EXPLICIT_TOLERANCE, (
            f"implicit residual {implicit_residual:.3e} not below explicit "
            f"engine tolerance {_EXPLICIT_TOLERANCE:.3e}"
        )
        assert explicit_residual <= _EXPLICIT_TOLERANCE

        # Interior parity: exclude the explicit engine's edge-taper band
        # (ceil(edge_taper_factor * ell0 / spacing) = ceil(1.0 * 2.0 / 1.0) = 2 cells),
        # mirroring test_damage_seeding_implicit_relaxation.py's `test_implicit_explicit_parity_small_grid`.
        border = 2
        interior = (slice(border, -border),) * 3
        max_abs_diff = float(
            np.max(np.abs(implicit_result.d[interior] - explicit_result.d[interior]))
        )
        assert max_abs_diff <= 5e-3, (
            f"interior |implicit - explicit|_inf = {max_abs_diff:.3e} exceeds 5e-3 "
            f"(implicit residual={implicit_residual:.3e}, explicit residual={explicit_residual:.3e})"
        )

    @pytest.mark.integration
    def test_kkt_diagnostic_pass(self, penny_seeding_run: _PennySeedingRun) -> None:
        """Verifies: KKT conditions pass for the fully-free implicit solution.

        AC: KKTChecker passes.

        Passes when: tisolvers.damage.diagnostics.KKTChecker().check(result)
        returns True or a passing diagnostic report on the implicit solver's
        result, confirming feasibility and optimality. A deliberately wrong
        (unsolved, zero) field is checked first to prove the checker actually
        discriminates rather than passing vacuously.

        This covers the fully-free regime (``upper_active_fraction == 0``,
        see ``penny_seeding_run``'s docstring); the active-upper-bound
        (capped-core) regime — where the KKT check must instead verify
        complementarity on a genuinely saturated set — is covered separately
        by :meth:`test_kkt_diagnostic_pass_active_upper_bound`.
        """
        from tisolvers.damage import KKTChecker

        bridge = penny_seeding_run.bridge

        # --- Discrimination check: a deliberately WRONG field must fail. ---
        # The zero field is not the solution of the nonzero-rhs affine system
        # solved above (the crack seed drives real damage growth), so its
        # gradient is nonzero somewhere on the active (nonzero-seed) support.
        # Uses the bridge's own dedicated probe fields (not tisolvers'
        # private FISTA iteration scratch `solver.tmp2`/`solver.g`).
        wrong_np = np.zeros((_N, _N, _N))
        NumpyGridAdapter.from_numpy(wrong_np).upload(bridge._probe_d_field)
        bridge.compute_gradient_at(bridge._probe_d_field)
        wrong_kkt = KKTChecker(bridge.layout).check(
            bridge._probe_d_field,
            bridge._probe_g_field,
            bridge._d_old_field,
            ub_scalar=1.0,
            eps_bound=1e-6,
            eps_grad=1e-6,
        )
        assert wrong_kkt["total_violations"] > 0, (
            "KKTChecker passed a deliberately wrong (unsolved zero) field — "
            "the check is vacuous and cannot be trusted below"
        )

        # --- Real check: the converged implicit solution must pass. ---
        # bridge._d_field/_d_old_field and the wrapped solver's _apply_A/_rhs
        # still hold the state from the LAST (converged) relinearization's
        # solve() call.
        bridge.compute_gradient_at(bridge._d_field)
        real_kkt = KKTChecker(bridge.layout).check(
            bridge._d_field,
            bridge._probe_g_field,
            bridge._d_old_field,
            ub_scalar=1.0,
            eps_bound=1e-6,
            eps_grad=1e-4,
        )
        assert real_kkt["total_violations"] == 0, (
            f"KKTChecker found violations on the converged solution: {real_kkt} "
            f"(implicit residual={penny_seeding_run.implicit_result.residual_history[-1]:.3e})"
        )
        assert real_kkt["bound_violations"] == 0
        assert real_kkt["lower_violations"] == 0
        assert real_kkt["upper_violations"] == 0
        assert real_kkt["free_violations"] == 0

    @pytest.mark.integration
    def test_kkt_diagnostic_pass_active_upper_bound(
        self, penny_capped_core_run: _CappedCoreRun
    ) -> None:
        """Verifies: KKT complementarity holds on a genuinely active upper bound.

        AC: KKTChecker passes.

        Passes when: the real ``tisolvers.damage.diagnostics.KKTChecker``
        finds zero violations on the capped-core solution, where a nontrivial
        fraction of the active seed support has saturated at the upper bound
        (``s = 1``, ``d = d_seed``) — the branch ``diagnostics.py:197-200``
        that ``test_kkt_diagnostic_pass`` above never exercises because its
        driving force is deliberately tuned to stay fully free.

        ``ImplicitRelaxation``'s own equality-residual gate honestly reports
        ``result.converged is False`` in this regime (the residual there is
        the nonzero constraint multiplier, not a solve failure — see
        relaxation.py:647-657 and test_damage_seeding_implicit_relaxation.py's
        `test_implicit_relaxation_active_upper_bound_caps_core`), so this
        test asserts on the real KKTChecker verdict, never on
        ``result.converged``.
        """
        from tisolvers.damage import KKTChecker

        result = penny_capped_core_run.implicit_result
        d_seed = penny_capped_core_run.d_seed
        bridge = penny_capped_core_run.bridge

        # The capped-core driving force must have actually produced a
        # genuinely active upper-bound set; otherwise this test would
        # silently degrade to a duplicate of the fully-free case above.
        stats = result.constraint_stats
        assert stats["upper_active_fraction"] > 0.0, (
            f"capped-core scenario failed to saturate any voxel at the upper bound (stats={stats})"
        )
        assert stats["seed_cap_fraction"] > 0.0
        assert stats["inner_converged"] == 1.0, "the real FISTASolver failed to converge internally"

        # Feasibility: never over the seed cap, regardless of the driver's
        # own equality-residual gate outcome.
        assert np.all(np.isfinite(result.d))
        assert np.all(result.d >= -1e-12)
        assert np.all(result.d <= d_seed + 1e-9)
        assert np.all(result.d <= 1.0 + 1e-12)
        assert float(np.max(result.d)) <= float(np.max(d_seed)) + 1e-9

        # Real check: KKT stationarity/complementarity on the capped-core
        # solution, using the bridge's own dedicated probe field (not
        # tisolvers' private FISTA scratch).
        bridge.compute_gradient_at(bridge._d_field)
        real_kkt = KKTChecker(bridge.layout).check(
            bridge._d_field,
            bridge._probe_g_field,
            bridge._d_old_field,
            ub_scalar=1.0,
            eps_bound=1e-6,
            eps_grad=1e-4,
        )
        assert real_kkt["total_violations"] == 0, (
            f"KKTChecker found violations on the active-upper-bound solution: {real_kkt} "
            f"(upper_active_fraction={stats['upper_active_fraction']:.4f}, "
            f"final_residual={stats['final_residual']:.3e})"
        )
        assert real_kkt["bound_violations"] == 0
        assert real_kkt["lower_violations"] == 0
        assert real_kkt["upper_violations"] == 0
        assert real_kkt["free_violations"] == 0
