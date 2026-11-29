"""Boundary-runtime gates: kernel-launch counts (profiler) and no allocation in warmed steps.

Kernel names are matched by family (Taichi's specialization suffix stripped).
The module owns a profiler-enabled Taichi program; re-initialising also frees
every SNode tree it allocated (see lesson L078).
"""

from __future__ import annotations

import gc
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ---------------------------------------------------------------------------
# Module Taichi runtime — profiler ON, own program lifecycle (SNode reclaim)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def _profiler_runtime():
    """Re-init Taichi with the kernel profiler for this module; restore the plain runtime after."""
    try:
        import taichi as ti
    except ImportError:  # pragma: no cover — taichi always present in tipf CI
        yield None
        return
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, kernel_profiler=True)
    try:
        yield ti
    finally:
        gc.collect()
        ti.init(arch=ti.cpu, default_fp=ti.f64)


@pytest.fixture
def ti_profiled(_profiler_runtime):
    if _profiler_runtime is None:
        pytest.skip("taichi not installed")
    return _profiler_runtime


# ---------------------------------------------------------------------------
# Kernel-family helpers (robust substring/family matching, not brittle names)
# ---------------------------------------------------------------------------

#: Boundary/lifting kernel families owned by the tipf BC runtime + lifted
#: operator. A launch of any of these is a "BoundaryPlan kernel launch".
_BOUNDARY_KERNEL_FAMILIES = frozenset(
    {
        "_project_free_kernel",  # DirichletApplicator.project_free — project/copy (P)
        "_add_identity_rows",  # LiftedDirichletOperator — constrained-row overwrite (I-P)
        "_recover_kernel",  # DirichletApplicator.recover — g + P w
        "_writeback_2d",  # exact Dirichlet slab writeback
        "_writeback_3d",
    }
)

#: The two boundary kernel families a lifted linear operator apply exercises.
_LIFTED_APPLY_FAMILIES = frozenset({"_project_free_kernel", "_add_identity_rows"})


def _kernel_family(name: str) -> str:
    """Strip Taichi's specialization/offload suffixes to a base family name.

    ``_combine_c88_1_kernel_0_range_for`` -> ``_combine``. Assumes no real base
    name contains a ``_c<digits>_`` segment.
    """
    fam = re.sub(r"_c\d+_.*$", "", name)
    fam = re.sub(r"_\d+_kernel_\d+.*$", "", fam)
    fam = re.sub(r"_kernel_\d+.*$", "", fam)
    return fam


def _family_calls(report: Any, family: str) -> int:
    """Total launch count across every instance of one kernel family."""
    return sum(
        kt.n_calls for name, kt in report.per_kernel.items() if _kernel_family(name) == family
    )


def _boundary_families_present(report: Any) -> set[str]:
    """Boundary/lifting families that were actually launched in the window."""
    return {
        _kernel_family(name)
        for name in report.per_kernel
        if _kernel_family(name) in _BOUNDARY_KERNEL_FAMILIES
    }


class _StepDriver:
    """Minimal ``manager._strategy``-shaped adapter so ``profile_step`` can time
    an arbitrary per-iteration callable."""

    def __init__(self, fn):
        self._fn = fn

    def step(self, i: int) -> None:
        self._fn(i)


def _profile(fn, n_steps: int) -> Any:
    """Profile ``n_steps`` invocations of ``fn(i)`` via ``profile_step``."""
    from tipf.debug.kernel_profiler import profile_step

    return profile_step(SimpleNamespace(_strategy=_StepDriver(fn)), n_steps=n_steps)


# ---------------------------------------------------------------------------
# Bound boundary-plan / integrator builders
# ---------------------------------------------------------------------------


def _grid(ti, domain: tuple[float, ...]):
    from tipf.grid import grid_2D

    return grid_2D(
        {
            "space_step": 1.0,
            "length_factor": 1.0,
            "physical_domain": domain,
            "stencil": 3,
        }
    )


def _bound_plan(ti, dtype, *, domain: tuple[float, ...], faces: dict[str, Any]):
    """Compile+bind a scalar ``phis`` boundary plan for a policy dict."""
    from tipf.bcs.runtime import BoundaryPlan
    from tipf.bcs.schema import BCConfig, FieldBCConfig
    from tipf.Models.registry import BoundaryFieldSpec

    grid = _grid(ti, domain)
    policy = FieldBCConfig.model_validate(faces)
    compiled = BoundaryPlan.compile(
        BCConfig(fields={"phis": policy}),
        (BoundaryFieldSpec("phis", 1),),
        grid,
        dtype,
    )
    state = ti.field(dtype=dtype, shape=grid.d_size)
    return compiled.bind({"phis": state}), state, tuple(grid.d_size)


def _bound_uniform_plan(ti, dtype, *, domain: tuple[float, ...], kind: str):
    """Compile+bind a UNIFORM (no-Dirichlet) plan — the fast-path case."""
    faces = {name: {"kind": kind} for name in ("x_min", "x_max", "y_min", "y_max")}
    return _bound_plan(ti, dtype, domain=domain, faces=faces)


_MIXED_FACES = {
    "x_min": {"kind": "dirichlet", "value": [1.25]},
    "x_max": {"kind": "neumann"},
    "y_min": {"kind": "neumann"},
    "y_max": {"kind": "dirichlet", "value": [-0.5]},
}

_ONE_DIRICHLET_FACE = {
    "x_min": {"kind": "dirichlet", "value": [0.2]},
    "x_max": {"kind": "neumann"},
    "y_min": {"kind": "neumann"},
    "y_max": {"kind": "neumann"},
}

_ALL_DIRICHLET_FACES = {
    name: {"kind": "dirichlet", "value": [0.2]} for name in ("x_min", "x_max", "y_min", "y_max")
}


# ---------------------------------------------------------------------------
# Allocation-guard context managers
# ---------------------------------------------------------------------------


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
            for attr in ("to_numpy", "from_numpy"):
                if attr in field.__dict__:
                    delattr(field, attr)


def _raise_host_copy(*_args: Any, **_kwargs: Any) -> None:
    raise AssertionError("host transfer (to_numpy/from_numpy) inside a warmed step loop")


@contextmanager
def _forbid_field_allocations(ti):
    """Raise if ``ti.field`` / vector / matrix / ``FieldsBuilder`` is used."""
    from taichi._snode.fields_builder import FieldsBuilder

    def _raise(*_a: Any, **_k: Any):
        raise AssertionError("field allocation inside a warmed step loop")

    saved = {
        "field": ti.field,
        "vfield": ti.Vector.field,
        "mfield": ti.Matrix.field,
        "fb_init": FieldsBuilder.__init__,
    }
    ti.field = _raise
    ti.Vector.field = _raise
    ti.Matrix.field = _raise
    FieldsBuilder.__init__ = _raise
    try:
        yield
    finally:
        ti.field = saved["field"]
        ti.Vector.field = saved["vfield"]
        ti.Matrix.field = saved["mfield"]
        FieldsBuilder.__init__ = saved["fb_init"]


def _build_min_manager(minimal_config_dict: dict[str, Any], tmp_path: Path):
    """Build a no-Dirichlet (Neumann) explicit-FD manager from the fixture."""
    from tools.migrate_tipf_case import migrate

    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    nested = migrate(minimal_config_dict, verbose=False)
    nested["name"] = "warmed_alloc"
    nested.setdefault("output", {})
    nested["output"]["directory"] = str(tmp_path)
    return UnifiedSimManager(SimConfig.model_validate(nested))


class TestBoundaryPerformanceGates:
    """Allocation and kernel-launch performance gates for the boundary runtime."""

    @pytest.mark.regression
    @pytest.mark.taichi
    @pytest.mark.parametrize("kind", ["periodic", "neumann"])
    def test_no_dirichlet_launch_sequence_zero_boundaryplan_kernels(
        self, ti_profiled, kind: str
    ) -> None:
        """A uniform plan keeps the bare Helmholtz operator and launches no boundary kernels."""
        ti = ti_profiled
        from tipf.integrators import IMEXIntegrator

        dims = (8, 6)
        dx = 1.0
        bound, state, cdims = _bound_uniform_plan(
            ti, ti.f64, domain=(float(dims[0] - 1), float(dims[1] - 1)), kind=kind
        )
        assert cdims == dims
        state.from_numpy(np.arange(np.prod(dims), dtype=np.float64).reshape(dims) / 13.0)
        integrator = IMEXIntegrator(dims, dx, stiff_coeff=5.0, boundary_plan=bound, rtol=1.0e-11)

        # The compiled plan topology equals the operator's own string-built map.
        from tipf.integrators.operators import StencilLaplacianOperator2D

        reference = StencilLaplacianOperator2D(dims, dx, sign=-1.0, stencil=3, bc=kind)
        ref_map = reference.neighbor_map.field.to_numpy()
        cand_map = integrator._lap.neighbor_map.field.to_numpy()
        for axis in ("x", "y"):
            np.testing.assert_array_equal(cand_map[axis], ref_map[axis])

        # No lifting injected: bare Helmholtz, no shifted-RHS buffer.
        assert integrator._operator is integrator._helmholtz
        assert integrator._shifted_rhs is None

        integrator.step(state, None, 0.1)  # compile before profiling
        report = _profile(lambda i: integrator.step(state, None, 0.1), 8)
        assert report.per_kernel  # the window recorded launches
        assert _boundary_families_present(report) == set()

    @pytest.mark.regression
    @pytest.mark.taichi
    def test_lifted_operator_fixed_two_boundary_kernel_launches(self, ti_profiled) -> None:
        """A lifted apply launches project x2 + overwrite x1 for any grid size and face count."""
        ti = ti_profiled
        from tipf.integrators import IMEXIntegrator

        # (grid domain, face policy) — varies BOTH cell count AND # Dirichlet faces.
        cases = [
            ((5.0, 4.0), _ONE_DIRICHLET_FACE),  # 6x5 grid, 1 Dirichlet face
            ((9.0, 7.0), _ALL_DIRICHLET_FACES),  # 10x8 grid, 4 Dirichlet faces
        ]
        signatures: list[tuple[int, float]] = []
        for domain, faces in cases:
            bound, state, dims = _bound_plan(ti, ti.f64, domain=domain, faces=faces)
            state.fill(0.3)
            integrator = IMEXIntegrator(
                dims, 1.0, stiff_coeff=8.0, boundary_plan=bound, rtol=1.0e-11
            )
            lifted = integrator._operator
            assert type(lifted).__name__ == "LiftedDirichletOperator"

            x = ti.field(dtype=ti.f64, shape=dims)
            y = ti.field(dtype=ti.f64, shape=dims)
            x.from_numpy(np.linspace(0.0, 1.0, int(np.prod(dims)), dtype=np.float64).reshape(dims))

            lifted.apply_A(y, x)  # warm-up compile (cleared by profile_step)
            n_applies = 6
            report = _profile(lambda i, _op=lifted, _y=y, _x=x: _op.apply_A(_y, _x), n_applies)

            families = _boundary_families_present(report)
            per_apply_launches = sum(_family_calls(report, fam) for fam in families) / n_applies
            signatures.append((len(families), per_apply_launches))

            # Exactly the two expected boundary families, nothing else.
            assert families == set(_LIFTED_APPLY_FAMILIES)
            # project/copy runs on both sides -> 2 launches; overwrite -> 1.
            assert _family_calls(report, "_project_free_kernel") == 2 * n_applies
            assert _family_calls(report, "_add_identity_rows") == n_applies

        # Invariant across grid sizes AND Dirichlet-face counts.
        assert signatures[0] == signatures[1]
        assert signatures[0] == (2, 3.0)

    @pytest.mark.regression
    @pytest.mark.taichi
    def test_hg_cache_one_evaluation_per_coefficient_change_not_per_krylov_iter(
        self, ti_profiled
    ) -> None:
        """H(g) is evaluated once per coefficient change, not per Krylov iteration.

        Window A (fixed coefficient) and window B (new coefficient every step)
        do equal Krylov work, so ``(combineB - itersB) - (combineA - itersA)``
        isolates the H(g) launches.
        """
        ti = ti_profiled
        from tipf.integrators import IMEXIntegrator

        bound, state, dims = _bound_plan(ti, ti.f64, domain=(11.0, 9.0), faces=_MIXED_FACES)
        state.from_numpy(
            np.arange(np.prod(dims), dtype=np.float64).reshape(dims) / float(np.prod(dims))
        )
        integrator = IMEXIntegrator(dims, 1.0, stiff_coeff=8.0, boundary_plan=bound, rtol=1.0e-11)
        assert integrator._has_dirichlet

        # Warm up: compiles every kernel (incl. the g-specialized H(g) instance)
        # and populates the H(g) cache at coeff(dt=0.1).
        integrator.step(state, None, 0.1)
        assert integrator._lift_cache_refreshes == 1
        assert integrator.last_result.linear_iters >= 3  # genuinely multi-iteration

        n = 6

        # --- Window A: N steps at the SAME coefficient -> zero H(g) evals ---
        refreshes_before_a = integrator._lift_cache_refreshes
        iters_a: list[int] = []

        def _step_fixed(_i: int) -> None:
            integrator.step(state, None, 0.1)
            iters_a.append(integrator.last_result.linear_iters)

        report_a = _profile(_step_fixed, n)
        assert integrator._lift_cache_refreshes == refreshes_before_a  # cache never refreshed
        combine_a = _family_calls(report_a, "_combine")
        sum_iters_a = sum(iters_a)
        assert sum_iters_a >= 3 * n  # many Krylov iterations happened

        # H(g) is NOT re-evaluated per Krylov iteration: were it, the combine
        # launches would roughly DOUBLE (a second H apply per iteration).
        assert combine_a < 1.5 * sum_iters_a

        # --- Window B: N steps EACH at a distinct coefficient -> N H(g) evals ---
        refreshes_before_b = integrator._lift_cache_refreshes
        iters_b: list[int] = []
        dts = [0.1 + 0.01 * (k + 1) for k in range(n)]

        def _step_changing(i: int) -> None:
            integrator.step(state, None, dts[i])
            iters_b.append(integrator.last_result.linear_iters)

        report_b = _profile(_step_changing, n)
        assert integrator._lift_cache_refreshes == refreshes_before_b + n  # one per change
        combine_b = _family_calls(report_b, "_combine")
        sum_iters_b = sum(iters_b)

        # Differential: the per-solve Krylov+setup combine work (identical count
        # per step in both equal-length windows) cancels, leaving only the N
        # cached H(g) evaluations from window B.
        hg_launches = (combine_b - sum_iters_b) - (combine_a - sum_iters_a)
        assert hg_launches == n
        assert hg_launches == integrator._lift_cache_refreshes - refreshes_before_b

    @pytest.mark.regression
    @pytest.mark.taichi
    def test_allocation_identity_stable_across_warmed_steps(
        self, ti_profiled, minimal_config_dict, tmp_path
    ) -> None:
        """Warmed manager steps allocate no field and copy nothing to host."""
        ti = ti_profiled
        from tipf.debug.kernel_profiler import trace_memory

        manager = _build_min_manager(minimal_config_dict, tmp_path)

        def _snapshot():
            report = trace_memory(manager)
            alloc_key = {(a.name, a.dtype, a.shape, a.bytes) for a in report.allocations}
            identities = {name: id(f) for name, f in manager._allocated_fields.items()}
            return report, alloc_key, identities

        # Warm the step loop so all kernels are compiled before the guarded
        # window (steps 0/1 may hit the viz frequency gate; snapshot AFTER).
        manager._strategy.step(0)
        manager._strategy.step(1)
        report0, keys0, ids0 = _snapshot()

        # Guarded >=2 warmed steps: no field allocation and no host transfer.
        # Disable the viz dump gate so output staging cannot host-copy phis.
        viz = manager._viz_output_manager
        original_should_dump = viz.should_dump
        viz.should_dump = lambda *a, **k: False
        try:
            registered = tuple(manager._allocated_fields.values())
            with _forbid_field_allocations(ti), _forbid_host_copies(*registered):
                manager._strategy.step(2)
                manager._strategy.step(3)
        finally:
            viz.should_dump = original_should_dump

        report1, keys1, ids1 = _snapshot()

        # Allocation identity / count / bytes unchanged across warmed steps.
        assert report1.total_bytes == report0.total_bytes
        assert keys1 == keys0
        assert len(report1.allocations) == len(report0.allocations)
        assert ids1 == ids0
