"""Binary Allen-Cahn: explicit, implicit, and IMEX FD in 2-D and 3-D under periodic,
Neumann, Dirichlet, and mixed policies, each matched step by step to a NumPy
first-principles reference with a wrong-convention discriminator.
"""

from __future__ import annotations

import copy
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import taichi as ti
from dense_boundary_reference import (
    FACE_NAMES_2D,
    assemble_dense_helmholtz,
    dense_dirichlet_elimination,
    face_kinds,
    face_names,
    fold,
    numpy_g_and_mask,
)
from snode_reclaim import reclaim_snode_trees

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.migrate_tipf_case import migrate

from tipf.bcs.runtime import BoundaryPlan
from tipf.bcs.schema import BCConfig, FieldBCConfig
from tipf.grid import grid_2D, grid_3D
from tipf.Models.binary_ac import BinaryAllenCahn
from tipf.Models.registry import BoundaryFieldSpec
from tipf.Sim_managers.factories import StrategyFactory

#: Nonzero prescribed values. The all-face Dirichlet policy must share ONE
#: value across faces: SimConfig's corner-consistency validation rejects
#: distinct Dirichlet values on intersecting faces, so the manager-reachable
#: all-Dirichlet policy is uniform (and deliberately nonzero, exercising the
#: H(g) coupling and the exact writeback).
_D_UNIFORM = 0.25
_D_MIN = 0.15

_POLICY_SEED = {"periodic": 1, "neumann": 2, "dirichlet": 3, "mixed": 4}

_AXIAL_3D = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)
_FACE_DIAG_3D = (
    tuple((sa, sb, 0) for sa in (1, -1) for sb in (1, -1))
    + tuple((sa, 0, sb) for sa in (1, -1) for sb in (1, -1))
    + tuple((0, sa, sb) for sa in (1, -1) for sb in (1, -1))
)


# ---------------------------------------------------------------------------
# Independent NumPy references (first-principles — no tipf stepping code)
# ---------------------------------------------------------------------------


def _fold_tables(shape: tuple[int, ...], kinds: dict[str, str]) -> list[dict[int, Any]]:
    """Per-axis folded neighbor index tables for offsets -1 / 0 / +1."""
    tables: list[dict[int, Any]] = []
    for axis in range(len(shape)):
        ax = "xyz"[axis]
        n = shape[axis]
        kmin, kmax = kinds[f"{ax}_min"], kinds[f"{ax}_max"]
        tables.append(
            {
                -1: np.array([fold(i - 1, n, kmin, kmax) for i in range(n)], dtype=np.intp),
                0: np.arange(n, dtype=np.intp),
                1: np.array([fold(i + 1, n, kmin, kmax) for i in range(n)], dtype=np.intp),
            }
        )
    return tables


def _shift(phi: np.ndarray, offsets: tuple[int, ...], tables: list[dict[int, Any]]) -> np.ndarray:
    """Gather the folded neighbor field at the given per-axis offsets."""
    return phi[np.ix_(*(tables[axis][off] for axis, off in enumerate(offsets)))]


def _lap_karma_2d(phi: np.ndarray, dx: float, tables: list[dict[int, Any]]) -> np.ndarray:
    """Karma-compact 9-point isotropic Laplacian from its coefficient table."""
    l10 = (
        _shift(phi, (1, 0), tables)
        + _shift(phi, (-1, 0), tables)
        + _shift(phi, (0, 1), tables)
        + _shift(phi, (0, -1), tables)
        - 4.0 * phi
    ) / dx**2
    l11 = (
        _shift(phi, (1, 1), tables)
        + _shift(phi, (-1, 1), tables)
        + _shift(phi, (1, -1), tables)
        + _shift(phi, (-1, -1), tables)
        - 4.0 * phi
    ) / (2.0 * dx**2)
    return (2.0 / 3.0) * l10 + (1.0 / 3.0) * l11


def _lap_19pt_3d(phi: np.ndarray, dx: float, tables: list[dict[int, Any]]) -> np.ndarray:
    """Isotropic 19-point Laplacian ``[2·axial + face-diag - 24·u]/(6·dx²)``."""
    axial = sum(_shift(phi, offs, tables) for offs in _AXIAL_3D)
    diag = sum(_shift(phi, offs, tables) for offs in _FACE_DIAG_3D)
    return (2.0 * axial + diag - 24.0 * phi) / (6.0 * dx**2)


def _g_prime(phi: np.ndarray) -> np.ndarray:
    return 2.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi)


def _binary_rate(
    phi: np.ndarray,
    w_coeff: float,
    kappa: float,
    mobility: float,
    dx: float,
    tables: list[dict[int, Any]],
) -> np.ndarray:
    """First-principles Allen-Cahn rate ``L·(κ·∇²φ - W·g'(φ))`` (Df = 0)."""
    lap = _lap_karma_2d(phi, dx, tables) if phi.ndim == 2 else _lap_19pt_3d(phi, dx, tables)
    return mobility * (kappa * lap - w_coeff * _g_prime(phi))


# ---------------------------------------------------------------------------
# Policy matrix + production-seam construction helpers
# ---------------------------------------------------------------------------


def _policy_faces(bc_policy: str, ndim: int) -> dict[str, tuple[str, Any]]:
    """Per-face ``(kind, value)`` specs for a named matrix policy.

    Every policy here is manager-reachable: values lie in [0, 1]
    (``unit_interval``) and Dirichlet faces on intersecting axes share one
    value (SimConfig corner-consistency).
    """
    faces = face_names(ndim)
    if bc_policy in ("periodic", "neumann"):
        return dict.fromkeys(faces, (bc_policy, None))
    if bc_policy == "dirichlet":
        return {face: ("dirichlet", [_D_UNIFORM]) for face in faces}
    if bc_policy == "mixed":
        specs: dict[str, tuple[str, Any]] = {
            "x_min": ("dirichlet", [_D_MIN]),
            "x_max": ("neumann", None),
            "y_min": ("periodic", None),
            "y_max": ("periodic", None),
        }
        if ndim == 3:
            specs["z_min"] = ("neumann", None)
            specs["z_max"] = ("neumann", None)
        return specs
    raise ValueError(f"unknown bc_policy {bc_policy!r}")


def _alt_face_kinds(kinds: dict[str, str]) -> dict[str, str]:
    """A deliberately WRONG uniform topology for the discriminators."""
    alt = "neumann" if set(kinds.values()) != {"neumann"} else "periodic"
    return dict.fromkeys(kinds, alt)


def _model_cfg(ndim: int) -> dict[str, Any]:
    """Small deterministic Binary construction dict (dx = 1, natural units).

    ``time_step`` bounds ``dt`` well below the explicit diffusive clamp so the
    per-step motion stays smooth on a random initial condition while remaining
    large enough (~1e-2) that every discriminator is non-vacuous.
    """
    return {
        "dimensions": ndim,
        "space_step": 1.0,
        "length_factor": 1.0,
        "physical_domain": (9.0, 5.0) if ndim == 2 else (5.0, 4.0, 3.0),
        "stencil": 3,
        "number_of_cells_in_the_interface": 8,
        "interface_energy_01": 1.0,
        "mobility_01": 1.0,
        "time_step": 1.0e-3,
    }


def _plan_from_specs(grid: Any, face_specs: dict[str, tuple[str, Any]]) -> BoundaryPlan:
    policy = FieldBCConfig.model_validate(
        {
            face: ({"kind": kind, "value": list(value)} if kind == "dirichlet" else {"kind": kind})
            for face, (kind, value) in face_specs.items()
        }
    )
    return BoundaryPlan.compile(
        BCConfig(fields={"phis": policy}),
        (BoundaryFieldSpec("phis", 1),),
        grid,
        ti.f64,
    )


def _build_model(
    tmp_path: Path, name: str, ndim: int, face_specs: dict[str, tuple[str, Any]]
) -> BinaryAllenCahn:
    """Construct through the production seam: injected plan, no BC strings."""
    cfg = _model_cfg(ndim)
    grid = grid_2D(cfg) if ndim == 2 else grid_3D(cfg)
    return BinaryAllenCahn(
        cfg,
        grid,
        str(tmp_path / name),
        dtype=ti.f64,
        boundary_plan=_plan_from_specs(grid, face_specs),
    )


def _seed_random(model: BinaryAllenCahn, seed: int) -> np.ndarray:
    """Seed a deterministic random state (rough along EVERY axis so wrong
    folding on any face is visible), re-pin the prescribed slabs, and return
    the resulting production-consistent initial state."""
    shape = tuple(model.grid.d_size)
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0.1, 0.9, size=shape)
    model.phis.from_numpy(phi[..., np.newaxis])
    model.boundary.final_writeback()
    return model.phis.to_numpy()[..., 0].copy()


def _cfg_ns(kind: str) -> SimpleNamespace:
    """Minimal config stand-in exposing the factory reads — DEFAULT options
    only (``implicit=None`` / ``imex=None``), i.e. no solver tuning."""
    return SimpleNamespace(solver=SimpleNamespace(kind=kind, implicit=None, imex=None))


# One shared model per (ndim, policy) and one factory-built strategy per
# (kind, ndim, policy), reused across the matrix tests. Taichi never frees
# SNode trees inside a session, so per-test construction of ~30 models plus
# ~20 solver stacks exhausts the runtime's tree budget when this file runs
# after the rest of the tipf suite (materialization segfault on arm64).
# Every consumer reseeds the state deterministically (_seed_random +
# model.imex_split() for the IMEX solve state), so sharing adds no coupling.
_CASE_MODELS: dict[tuple[int, str], BinaryAllenCahn] = {}
_CASE_STRATEGIES: dict[tuple[str, int, str], Any] = {}
_CASE_DIFFERS: dict[tuple[int, str], Any] = {}


def _clear_case_caches() -> None:
    _CASE_MODELS.clear()
    _CASE_STRATEGIES.clear()
    _CASE_DIFFERS.clear()


@pytest.fixture
def _fresh_case_caches():
    """Drop the shared case objects around a test that re-initialises Taichi.

    ``ti.init`` frees every field of the previous runtime, so cached models,
    strategies and comparators built before it hold freed memory. A later test
    that reuses them reads that memory: depending on the heap it passes, fails
    an assertion or segfaults (seen on Linux arm64).
    """
    _clear_case_caches()
    yield
    _clear_case_caches()


@pytest.fixture(scope="module", autouse=True)
def _reclaim_module_snode_trees():
    """Return this module's ~100 SNode trees at teardown.

    see lesson L078
    """
    with reclaim_snode_trees(before_destroy=_clear_case_caches):
        yield


def _case_model(tmp_factory: Any, ndim: int, policy: str) -> BinaryAllenCahn:
    key = (ndim, policy)
    model = _CASE_MODELS.get(key)
    if model is None:
        base = tmp_factory.mktemp(f"binary_{policy}_{ndim}d")
        model = _build_model(base, "model", ndim, _policy_faces(policy, ndim))
        _CASE_MODELS[key] = model
    return model


def _case_strategy(tmp_factory: Any, kind: str, ndim: int, policy: str):
    """Return the shared ``(model, strategy)`` pair for one matrix cell."""
    model = _case_model(tmp_factory, ndim, policy)
    key = (kind, ndim, policy)
    strategy = _CASE_STRATEGIES.get(key)
    if strategy is None:
        strategy = StrategyFactory.create(_cfg_ns(kind), model)
        _CASE_STRATEGIES[key] = strategy
    return model, strategy


def _case_differ(model: BinaryAllenCahn, ndim: int, policy: str):
    key = (ndim, policy)
    differ = _CASE_DIFFERS.get(key)
    if differ is None:
        differ = _DeviceMaxDiff(model.phis, model._imex_phi)
        _CASE_DIFFERS[key] = differ
    return differ


def _uniform_faces(kind: str, ndim: int) -> dict[str, dict[str, str]]:
    return {name: {"kind": kind} for name in face_names(ndim)}


def _manager_config(
    source: dict[str, Any],
    *,
    tmp_path: Path,
    name: str,
    fields: dict[str, Any],
    solver: dict[str, Any] | None = None,
    n_steps: int | None = None,
    dt: float | None = None,
):
    """Schema-v2 Binary SimConfig via the production migration tool."""
    from tipf.Sim_managers.config.schema import SimConfig

    nested = migrate(copy.deepcopy(source), verbose=False)
    nested["name"] = name
    nested["physics"]["model"] = "binary_allen_cahn"
    # The migrated legacy dict carries the KKS-only ``initial_condition``
    # (CASE_2); Binary AC accepts only its own IC vocabulary.
    nested["physics"].pop("initial_condition", None)
    nested["bc"] = {"fields": fields}
    nested.setdefault("output", {})
    nested["output"]["directory"] = str(tmp_path)
    if solver is not None:
        nested["solver"] = solver
    if n_steps is not None:
        nested["time"]["n_steps"] = n_steps
    if dt is not None:
        nested["time"]["dt"] = float(dt)
    nested["materials"].update(
        {
            "n_phases": 1,
            "n_species": 0,
            "interactions": {"01": {"interface_energy": 1.0, "mobility": 1.0e-12}},
            "phase_species": {},
        }
    )
    nested["output"]["fields"] = ["phis"]
    return SimConfig.model_validate(nested)


# ---------------------------------------------------------------------------
# Host-copy guards + device-side state comparison
# ---------------------------------------------------------------------------


class _HostCopyForbiddenError(AssertionError):
    """Raised when a device-only path host-copies a guarded field."""


def _raise_host_copy(*_args: Any, **_kwargs: Any) -> None:
    raise _HostCopyForbiddenError(
        "to_numpy/from_numpy invoked on a guarded field inside a device-only IMEX step path."
    )


@contextmanager
def _forbid_host_copies(*fields: Any):
    """Shadow ``to_numpy``/``from_numpy`` on field INSTANCES with raisers."""
    try:
        for field in fields:
            field.to_numpy = _raise_host_copy
            field.from_numpy = _raise_host_copy
        yield
    finally:
        for field in fields:
            del field.to_numpy
            del field.from_numpy


@ti.data_oriented
class _DeviceMaxDiff:
    """Device-side ``max |phis[I][0] - scalar[I]|`` (no ``.to_numpy()``)."""

    def __init__(self, phis: Any, scalar: Any) -> None:
        self._phis = phis
        self._scalar = scalar
        self._out = ti.field(ti.f64, shape=())

    @ti.kernel
    def _run(self):
        self._out[None] = 0.0
        for I in ti.grouped(self._scalar):
            ti.atomic_max(self._out[None], ti.abs(self._phis[I][0] - self._scalar[I]))

    def max_abs_diff(self) -> float:
        self._run()
        return float(self._out[None])


class _RecordingViz:
    """Viz stub capturing every dumped field payload."""

    def __init__(self, records: list[np.ndarray]) -> None:
        self._records = records

    def should_dump(self, step: int, t: float) -> bool:
        return True

    def dump(self, *, step: int, t: float, fields: dict) -> None:
        self._records.append(np.array(fields["phis"], copy=True))


# ---------------------------------------------------------------------------
# Strategy-matrix regression tests
# ---------------------------------------------------------------------------


class TestBinaryMixedBoundaryMatrix:
    """Binary 2-D/3-D mixed-boundary regression coverage across all strategies."""

    @pytest.mark.regression
    @pytest.mark.taichi
    @pytest.mark.parametrize("ndim", [2, 3])
    @pytest.mark.parametrize(
        "bc_policy",
        [
            "periodic",
            "neumann",
            "dirichlet",
            "mixed",
        ],
    )
    def test_binary_explicit_strategy_2d_3d_matrix(
        self,
        ndim: int,
        bc_policy: str,
        tmp_path_factory,
        skip_if_no_taichi,
        taichi_initialized,
    ) -> None:
        """Explicit steps match the folded forward-Euler reference; Dirichlet slabs stay exact."""
        face_specs = _policy_faces(bc_policy, ndim)
        model, strategy = _case_strategy(tmp_path_factory, "explicit_fd", ndim, bc_policy)
        phi0 = _seed_random(model, 100 * ndim + _POLICY_SEED[bc_policy])
        # Production wiring: the applicator hook IS the model's bound runtime.
        assert strategy._dirichlet_applicator is not None
        assert strategy._dirichlet_applicator._boundary_plan is model.boundary

        shape = tuple(model.grid.d_size)
        kinds = face_kinds(face_specs)
        g_np, free_np = numpy_g_and_mask(shape, 1, face_specs)
        tables = _fold_tables(shape, kinds)
        dt = float(model.dt[None])
        dx = float(model.dx)
        con = free_np == 0

        actual = phi0
        phi_ref = phi0.copy()
        for k in range(3):
            strategy.step(k)
            # Independent reference step: folded-stencil rate at φⁿ, forward
            # Euler everywhere, then the exact writeback re-pins the slabs.
            phi_ref = phi_ref + dt * _binary_rate(
                phi_ref, model.W, model.kappa, model.L, dx, tables
            )
            phi_ref[con] = g_np[con]
            actual = model.phis.to_numpy()[..., 0]
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual, phi_ref, rtol=1e-10, atol=1e-12)
            # Exact prescribed values after EVERY step — no rounding.
            np.testing.assert_array_equal(actual[con], g_np[con])
            assert actual.min() >= -1e-6 and actual.max() <= 1.0 + 1e-6
        assert not np.array_equal(actual, phi0)

        # Wrong-convention discriminator: the same 3 steps under a WRONG
        # uniform topology with NO boundary writeback must not reproduce the
        # strategy state (proves folding + writeback are both load-bearing).
        alt_tables = _fold_tables(shape, _alt_face_kinds(kinds))
        phi_alt = phi0.copy()
        for _ in range(3):
            phi_alt = phi_alt + dt * _binary_rate(
                phi_alt, model.W, model.kappa, model.L, dx, alt_tables
            )
        assert not np.allclose(actual, phi_alt, rtol=0.0, atol=1e-9)

    @pytest.mark.regression
    @pytest.mark.taichi
    @pytest.mark.parametrize("ndim", [2, 3])
    @pytest.mark.parametrize(
        "bc_policy",
        [
            "periodic",
            "neumann",
            "dirichlet",
            "mixed",
        ],
    )
    def test_binary_implicit_strategy_2d_3d_matrix(
        self,
        ndim: int,
        bc_policy: str,
        tmp_path_factory,
        skip_if_no_taichi,
        taichi_initialized,
    ) -> None:
        """Default Newton-Krylov steps solve folded backward Euler; Dirichlet slabs stay exact."""
        face_specs = _policy_faces(bc_policy, ndim)
        model, strategy = _case_strategy(tmp_path_factory, "implicit_fd", ndim, bc_policy)
        _seed_random(model, 200 * ndim + _POLICY_SEED[bc_policy])
        # Production wiring + honest Dirichlet detection.
        assert strategy._boundary_plan is model.boundary

        shape = tuple(model.grid.d_size)
        kinds = face_kinds(face_specs)
        g_np, free_np = numpy_g_and_mask(shape, 1, face_specs)
        assert strategy._has_dirichlet == bool((free_np == 0).any())
        tables = _fold_tables(shape, kinds)
        alt_tables = _fold_tables(shape, _alt_face_kinds(kinds))
        dt = float(model.dt[None])
        dx = float(model.dx)
        con = free_np == 0
        free = free_np == 1

        for k in range(2):
            phi_before = model.phis.to_numpy()[..., 0].copy()
            result = strategy.step(k)
            assert result.linear_converged
            vals = model.phis.to_numpy()[..., 0]
            assert np.isfinite(vals).all()
            assert vals.min() >= -1e-6 and vals.max() <= 1.0 + 1e-6
            assert not np.array_equal(vals, phi_before)
            # Exact prescribed values — identity rows, never a penalty limit.
            np.testing.assert_array_equal(vals[con], g_np[con])

            # First-principles backward-Euler residual on the free nodes:
            # φ* - φⁿ - Δt·L·(κ·∇²φ* - W·g'(φ*)) with the FOLDED stencil.
            rate = _binary_rate(vals, model.W, model.kappa, model.L, dx, tables)
            residual = vals - phi_before - dt * rate
            assert np.linalg.norm(residual[free]) <= 1.0e-7

            # Discriminators. (a) A wrong uniform topology does NOT satisfy
            # the same equation (skipped for all-face Dirichlet, where free
            # rows never consume a fold — their neighbors are the pinned
            # in-range slabs, so (b) below is the active discriminator).
            if bc_policy != "dirichlet":
                alt_rate = _binary_rate(vals, model.W, model.kappa, model.L, dx, alt_tables)
                alt_residual = vals - phi_before - dt * alt_rate
                assert np.linalg.norm(alt_residual[free]) > 1.0e-4
            # (b) Pinned rows genuinely violate the free PDE — an
            # implementation that evolved them instead of constraining them
            # would zero this residual too.
            if con.any():
                assert np.linalg.norm(residual[con]) > 1.0e-4

    @pytest.mark.regression
    @pytest.mark.taichi
    @pytest.mark.parametrize("ndim", [2, 3])
    @pytest.mark.parametrize(
        "bc_policy",
        [
            "periodic",
            "neumann",
            "dirichlet",
            "mixed",
        ],
    )
    def test_binary_imex_strategy_2d_3d_matrix(
        self,
        ndim: int,
        bc_policy: str,
        tmp_path_factory,
        skip_if_no_taichi,
        taichi_initialized,
    ) -> None:
        """Default IMEX steps match the dense Dirichlet elimination; solve state == phis bitwise."""
        face_specs = _policy_faces(bc_policy, ndim)
        model, strategy = _case_strategy(tmp_path_factory, "imex_fd", ndim, bc_policy)
        phi0 = _seed_random(model, 300 * ndim + _POLICY_SEED[bc_policy])
        # Reseed the shared solve state from the fresh phis (device-side; the
        # factory does the same via imex_split() at strategy construction).
        model.imex_split()
        assert strategy._integrator.boundary_plan is model.boundary
        assert strategy._state_sync == model.imex_sync_to_phis
        assert strategy._physical_state is model.phis

        shape = tuple(model.grid.d_size)
        kinds = face_kinds(face_specs)
        g_np, free_np = numpy_g_and_mask(shape, 1, face_specs)
        dt = float(model.dt[None])
        dx = float(model.dx)
        coeff = dt * model.L * model.kappa
        con = free_np == 0
        free_flat = free_np.reshape(-1)
        g_flat = g_np.reshape(-1)

        # Independent dense operators: the IMEX stiff substep uses the AXIAL
        # 5/7-point Helmholtz, assembled here from the folding rules alone.
        h_mat = assemble_dense_helmholtz(shape, dx, coeff, kinds)
        h_alt = assemble_dense_helmholtz(shape, dx, coeff, _alt_face_kinds(kinds))

        actual = phi0
        phi_ref = phi0.copy()
        phi_alt = phi0.copy()
        b_flat = np.empty(phi0.size)
        for k in range(2):
            result = strategy.step(k)
            assert result.linear_converged
            # Reference: b = φⁿ + Δt·L·(-W·g'(φⁿ)), then eliminated solve.
            b_flat = (phi_ref + dt * model.L * (-model.W * _g_prime(phi_ref))).reshape(-1)
            phi_ref = dense_dirichlet_elimination(h_mat, b_flat, free_flat, g_flat).reshape(shape)
            # Counter-reference: WRONG topology and UNPINNED boundary rows.
            b_alt = (phi_alt + dt * model.L * (-model.W * _g_prime(phi_alt))).reshape(-1)
            phi_alt = dense_dirichlet_elimination(
                h_alt, b_alt, np.ones_like(free_flat), g_flat
            ).reshape(shape)

            actual = model.phis.to_numpy()[..., 0]
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual, phi_ref, rtol=1e-6, atol=1e-7)
            # Solve state and physical state agree bitwise after the step.
            np.testing.assert_array_equal(actual, model._imex_phi.to_numpy())
            np.testing.assert_array_equal(actual[con], g_np[con])
            assert actual.min() >= -1e-6 and actual.max() <= 1.0 + 1e-6
        assert not np.array_equal(actual, phi0)

        # Discriminators: the wrong-convention references must NOT match.
        assert not np.allclose(actual, phi_alt, rtol=0.0, atol=1e-9)
        if con.any():
            phi_wrong = dense_dirichlet_elimination(
                h_mat, b_flat, free_flat, g_flat, hg_sign=+1.0
            ).reshape(shape)
            assert not np.allclose(phi_ref, phi_wrong, rtol=1e-6, atol=1e-6)
            assert not np.allclose(actual, phi_wrong, rtol=1e-6, atol=1e-6)

    @pytest.mark.regression
    @pytest.mark.taichi
    @pytest.mark.usefixtures("bit_identity_cpu", "_fresh_case_caches")
    def test_binary_2d_periodic_trajectory_bit_identical_baseline(
        self,
        minimal_config_dict,
        tmp_path: Path,
        skip_if_no_taichi,
        taichi_initialized,
    ) -> None:
        """The manager 2-D periodic run equals the bare kernel loop bitwise and NumPy at 1e-12."""
        from tipf.Sim_managers.unified_manager import UnifiedSimManager

        n_steps = 10
        dt = 5.0e9  # < the diffusive clamp 1/(8·L·κ) ≈ 1.04e10 for L=1e-12, κ=12
        cfg = _manager_config(
            minimal_config_dict,
            tmp_path=tmp_path / "mgr",
            name="binary_periodic_trajectory",
            fields={"phis": _uniform_faces("periodic", 2)},
            n_steps=n_steps,
            dt=dt,
        )
        manager = UnifiedSimManager(cfg)

        # Pre-feature baseline: hand-built legacy dict mirroring the manager's
        # documented translation, bare kernels, no strategy, no boundary hook.
        base_dict = {
            "dimensions": 2,
            "space_step": 1.0e-9,
            "length_factor": 1.0e-9,
            "physical_domain": (12.0e-9, 6.0e-9),
            "stencil": 3,
            "number_of_cells_in_the_interface": 4,
            "interface_energy_01": 1.0,
            "mobility_01": 1.0e-12,
            "time_step": dt,
        }
        grid = grid_2D(base_dict)
        baseline = BinaryAllenCahn(
            base_dict,
            grid,
            str(tmp_path / "baseline"),
            dtype=ti.f64,
            boundary_plan=BoundaryPlan.compile(
                BCConfig(fields={"phis": FieldBCConfig.uniform("periodic", 2)}),
                (BoundaryFieldSpec("phis", 1),),
                grid,
                ti.f64,
            ),
        )

        # The hand-built dict really is the production mapping: identical
        # deterministic initial state and identical clamped dt — bitwise.
        np.testing.assert_array_equal(
            manager._legacy_model.phis.to_numpy(), baseline.phis.to_numpy()
        )
        assert float(manager._legacy_model.dt[None]) == float(baseline.dt[None])
        phi0 = baseline.phis.to_numpy()[..., 0].copy()

        # Production path (manager → factory → strategy loop).
        manager.run()

        # Pre-feature loop: the strategy's exact kernel + sync cadence, bare.
        for _ in range(n_steps):
            baseline.compute_phi_rate()
            ti.sync()
            baseline.advance_phi()
            ti.sync()

        new_phis = manager._legacy_model.phis.to_numpy()
        base_phis = baseline.phis.to_numpy()
        assert np.array_equal(new_phis, base_phis), (
            "2D periodic Binary trajectory is no longer bit-identical to the "
            "pre-feature bare-kernel baseline."
        )
        assert np.array_equal(
            manager._legacy_model.energy_density.to_numpy(),
            baseline.energy_density.to_numpy(),
        )

        # Independent NumPy trajectory (folded == wrapped for pure periodic).
        kinds = dict.fromkeys(FACE_NAMES_2D, "periodic")
        tables = _fold_tables(phi0.shape, kinds)
        dt_val = float(baseline.dt[None])
        dx = float(baseline.dx)
        phi_ref = phi0.copy()
        for _ in range(n_steps):
            phi_ref = phi_ref + dt_val * _binary_rate(
                phi_ref, baseline.W, baseline.kappa, baseline.L, dx, tables
            )
        np.testing.assert_allclose(base_phis[..., 0], phi_ref, rtol=1e-12, atol=1e-13)

        # Non-vacuity + discriminator: the field moved, and a Neumann-clamped
        # counter-trajectory (the x-wrap crosses the 0↔1 tanh jump) differs.
        assert not np.array_equal(base_phis[..., 0], phi0)
        alt_tables = _fold_tables(phi0.shape, dict.fromkeys(FACE_NAMES_2D, "neumann"))
        phi_alt = phi0.copy()
        for _ in range(n_steps):
            phi_alt = phi_alt + dt_val * _binary_rate(
                phi_alt, baseline.W, baseline.kappa, baseline.L, dx, alt_tables
            )
        assert not np.allclose(base_phis[..., 0], phi_alt, rtol=0.0, atol=1e-9)

    @pytest.mark.regression
    @pytest.mark.taichi
    @pytest.mark.parametrize("ndim", [2, 3])
    def test_binary_state_synchronization_no_host_transfer(
        self,
        ndim: int,
        tmp_path_factory,
        skip_if_no_taichi,
        taichi_initialized,
    ) -> None:
        """IMEX steps run without host copies, keep solve state == phis, dump the synced state."""
        model, strategy = _case_strategy(tmp_path_factory, "imex_fd", ndim, "mixed")
        _seed_random(model, 500 + ndim)
        model.imex_split()  # device-side reseed of the shared solve state
        differ = _case_differ(model, ndim, "mixed")

        # The guard genuinely fires (non-vacuous raiser shadowing).
        with _forbid_host_copies(model.phis), pytest.raises(_HostCopyForbiddenError):
            model.phis.to_numpy()

        # The device comparator genuinely detects divergence (non-vacuous).
        vals0 = model.phis.to_numpy()
        model.phis.from_numpy(vals0 + 1.0e-3)
        assert differ.max_abs_diff() >= 1.0e-3 - 1.0e-12
        model.phis.from_numpy(vals0)
        assert differ.max_abs_diff() == 0.0

        phi_start = model.phis.to_numpy()[..., 0].copy()
        for step_index in range(3):
            with _forbid_host_copies(model.phis, model._imex_phi, model._imex_rate):
                result = strategy.step(step_index)
                assert result.linear_converged
                # Device-side comparison INSIDE the guarded region: the
                # post-step physical field equals the solve state exactly,
                # proven without any host copy.
                assert differ.max_abs_diff() == 0.0
        assert not np.array_equal(model.phis.to_numpy()[..., 0], phi_start)

        # Output/handoff consumers observe the synchronized physical state:
        # the dump payload IS model.phis (post-sync), bitwise. The viz hook is
        # attached to the same production-wired strategy for one step.
        dumped: list[np.ndarray] = []
        strategy._output_managers = (_RecordingViz(dumped), None)
        try:
            strategy.step(3)
        finally:
            strategy._output_managers = ()
        assert len(dumped) == 1
        np.testing.assert_array_equal(dumped[0][..., 0], model.phis.to_numpy()[..., 0])
        np.testing.assert_array_equal(model.phis.to_numpy()[..., 0], model._imex_phi.to_numpy())
