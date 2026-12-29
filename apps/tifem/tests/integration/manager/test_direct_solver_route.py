"""``solver.mechanical.linear_solver: direct`` (experimental) on roller and cohesive decks.

The two-block cohesive deck (``_helpers.cohesive_two_blocks``) with a loading nose: the CSR the
direct solve factorises is the projected matrix-free operator (roller in contact, interface
softening), the factory wires a direct solver into Newton and the path solver, a few
arc-length steps agree with GMRES, a non-CPU backend without NW_Engine's sparse.direct_solver
is refused before anything is built, and on CUDA with it (skipped elsewhere) a Newton step
matches the CPU run.

The CUDA route that builds the tangent values on the device runs here on a CPU program
through stand-ins (arch, engine description, cuDSS as SciPy's LU, the assembly op as a numpy
scatter): the values equal the host CSR, a Newton step and arc-length steps match the host
route, and what the device fill cannot cover is refused by name.

With the thermal PDE and with phase-field damage (a two-element column, HEX8 and HEX20, loaded
into softening and unloaded): the matrix last factorised is the projected operator, the run
agrees with CG, a constant tangent is factorised once and a moving one once per pass, and a
failed solve stops or fails the step. Three closed forms check the physics apart from CG: the
prescribed nodal temperatures, the damage of a homogeneous AT2 bar and the free thermal expansion.
"""

import numpy as np
import pytest
import taichi as ti
from _helpers import eigenstrain_block as eb
from _helpers.cohesive_two_blocks import K_N, LOWER, SIGMA_N, TOP_BLOCK, UPPER
from _helpers.cohesive_two_blocks import build_two_block_manager as _manager
from _helpers.cohesive_two_blocks import cohesive_card as _cohesive
from _helpers.cohesive_two_blocks import two_block_raw as _raw
from _helpers.layered_column import column_levels, column_manager
from _helpers.roller_decks import elastic, fixed, mechanical, ramp, roller, rollers_of, sim_of

from tisolvers import _nw_engine

_RADIUS = 2.0


def _nose(amplitude=None):
    return roller(
        "nose",
        "top",
        axis=(0.3, 1.0, 0.0),  # skew: the normal couples x and y
        radius=_RADIUS,
        center=(0.5, 0.5, 1.0 + _RADIUS),
        penalty=1.0e13,
        travel=(0.0, 0.0, -2.0e-6),
        amplitude=amplitude,
    )


#: Formulation, and storage form and variant of the cohesive tangent; ``exact`` gives an
#: unsymmetric matrix.
_TANGENTS = pytest.mark.parametrize(
    ("formulation", "storage", "variant"),
    [
        ("small_strain", "assembled", "symmetric"),
        ("total_lagrangian", "assembled", "symmetric"),
        ("small_strain", "assembled", "exact"),
        ("total_lagrangian", "matrix_free", "exact"),
    ],
)


def _with_tangent(raw, storage, variant):
    raw["mesh"].update(cohesive_tangent=storage, cohesive_tangent_variant=variant)
    return raw


def _is_symmetric(A):
    return bool(np.abs(A - A.T).max() <= 1.0e-12 * np.abs(A).max())


def _deck(tmp_path, linear_solver, *, path=True, ks_ratio=0.4):
    tmp_path.mkdir(parents=True, exist_ok=True)
    cohesive = _cohesive()
    cohesive["Cohesive"]["K_s"] = ks_ratio * K_N
    raw = _raw(
        tmp_path,
        materials=[elastic(0, [1, 2], 200.0e9, nu=0.25), cohesive],
        rollers=[_nose(None if path else ramp(0.0, 1.0))],
        dirichlet=[fixed("bottom")],
        rtol=1.0e-8,
        atol=1.0e-4,  # contact forces are about 1e6 N
    )
    mech = raw["solver"]["mechanical"]
    mech["linear_solver"] = linear_solver
    if linear_solver == "direct":
        mech["preconditioner"] = "none"
    if path:
        raw["solver"]["path"] = "arc_length"
        raw["solver"]["arc_length"] = {
            "dlam0": 0.05,
            "max_steps": 6,
            "lam_max": 1.0,
            "control": {
                "type": "indirect",
                "plus": "iface_upper",
                "minus": "iface_lower",
                "direction": [0.0, 0.0, 1.0],
                "lambda_weight": 1.0e-6,
            },
            "predictor": "secant",
            "step_control": "iterations",
            "max_cutbacks": 6,
            "krylov_rtol": 1.0e-10,
            "tol_constraint": 1.0e-12,
        }
    return raw


def _dense_projected(manager):
    """The projected Newton operator on every unit vector (node-major columns)."""
    sim = sim_of(manager)
    n = 3 * int(sim.Nnodes)
    _, _, jvp = manager.strategy._newton_callbacks(manager.strategy._get_constraints())
    x = ti.Vector.field(3, sim.Force.dtype, shape=sim.Force.shape)
    y = ti.Vector.field(3, sim.Force.dtype, shape=sim.Force.shape)
    A = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        x.from_numpy(e.reshape(-1, 3))
        jvp(y, x)
        A[:, j] = y.to_numpy().reshape(-1)
    return A


# ----------------------------------------------------------------------------- factory


def test_factory_wires_a_direct_solver_into_newton_and_the_path_solver(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    from tisolvers.linear import SparseDirectSolver

    manager = _manager(_deck(tmp_path, "direct"))
    solvers = manager.components.solvers
    assert solvers.direct and solvers.linear is None and solvers.preconditioner is None
    for owner in (solvers.nonlinear, solvers.path):
        assert owner.method == "direct" and owner.preconditioner is None
        assert isinstance(owner.linear_solver, SparseDirectSolver)
        assert owner.linear_solver._csr_provider is not None
    assert solvers.nonlinear.linear_solver is not solvers.path.linear_solver


def test_krylov_decks_are_not_wired_direct(fresh_taichi_cpu_runtime_per_test, tmp_path):
    manager = _manager(_deck(tmp_path, "gmres"))
    solvers = manager.components.solvers
    assert not solvers.direct
    assert solvers.nonlinear.method == "gmres" and solvers.path.method == "gmres"


def test_non_cpu_backend_is_refused_before_the_solvers_are_built(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    import tisolvers.linear.sparse_direct as sd

    # CUDA without NW_Engine's sparse.direct_solver: the auto selection refuses.
    monkeypatch.setattr(sd, "_current_arch", lambda: ti.cuda)
    monkeypatch.setattr(_nw_engine, "supports", lambda *a, **k: False)
    with pytest.raises(Exception) as info:
        _manager(_deck(tmp_path, "direct"))
    text = str(info.value)
    cause = info.value.__cause__ or info.value.__context__
    while cause is not None:
        text += " | " + str(cause)
        cause = cause.__cause__ or cause.__context__
    assert "sparse.direct_solver" in text and "linear_solver 'direct'" in text


_CUDSS = pytest.mark.skipif(
    not _nw_engine.supports("sparse.direct_solver", dtype="f64", arch="cuda"),
    reason="needs NW_Engine with sparse.direct_solver on CUDA (capability version 32)",
)


@_CUDSS
@pytest.mark.gpu
def test_newton_time_step_on_cuda_matches_the_cpu_run(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """One Newton step of the roller/cohesive deck with ``linear_solver: direct``: the cuDSS
    route (EngineDirectBackend) on CUDA against the Taichi LU route on a CPU program. With
    the engine's ``sparse.assemble_csr_values_into`` the CUDA run builds the tangent values
    on the device (the solver has a device source); without it, on the host.

    ``TI_ARCH`` overrides the arch passed to ``ti.init``, so it is cleared for the CPU half
    (a CUDA lane sets it) and restored before the CUDA half.
    """
    import gc

    from tifem.fe_operators.tangent_device import device_tangent_assembly_available
    from tisolvers.linear import EngineDirectBackend, TaichiLUBackend

    def run(tag, backend_cls):
        manager = _manager(_deck(tmp_path / tag, "direct", path=False))
        inner = manager.components.solvers.nonlinear.linear_solver
        assert isinstance(inner.backend, backend_cls)
        on_device = backend_cls is EngineDirectBackend and device_tangent_assembly_available(
            bsr=False
        )
        assert (inner.device_source is not None) is on_device
        strategy = manager.strategy
        strategy.initialize()
        result = strategy._advance_execution_step(0)
        assert result.converged
        return np.asarray(sim_of(manager).Displacement.to_numpy(), dtype=np.float64).copy()

    with monkeypatch.context() as env:
        env.delenv("TI_ARCH", raising=False)
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64)
        assert ti.lang.impl.current_cfg().arch != ti.cuda
        u_cpu = run("cpu", TaichiLUBackend)
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64)
    if ti.lang.impl.current_cfg().arch != ti.cuda:
        pytest.skip("no CUDA device")
    u_cuda = run("cuda", EngineDirectBackend)
    assert np.abs(u_cpu).max() > 0.0
    # Each run stops at the Newton tolerance (rtol 1e-8), as in the GMRES comparisons.
    np.testing.assert_allclose(u_cuda, u_cpu, rtol=0.0, atol=1.0e-7 * np.abs(u_cpu).max())


# ----------------------------------------------------------------------------- matrix


@pytest.mark.parametrize("eta", [0.0, 0.005])
@_TANGENTS
def test_factorised_matrix_is_the_projected_operator(
    fresh_taichi_cpu_runtime_per_test, tmp_path, formulation, eta, storage, variant
):
    """Roller in contact (skew normal), interface softening in mixed mode, Dirichlet rows."""
    raw = _with_tangent(_deck(tmp_path, "direct", path=False), storage, variant)
    raw["materials"][1]["Cohesive"]["eta_visc"] = eta
    raw["physics"]["mechanics"]["formulation"] = formulation
    manager = _manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    sim = sim_of(manager)
    d0 = SIGMA_N / K_N
    u = np.zeros((int(sim.Nnodes), 3))
    u[TOP_BLOCK, 2] = 3.0 * d0
    u[TOP_BLOCK, 0] = 2.0 * d0
    u[TOP_BLOCK] += 1.0e-3 * d0 * np.random.default_rng(0).standard_normal((TOP_BLOCK.size, 3))
    sim.Displacement.from_numpy(u)
    rollers_of(manager).amp.from_numpy(np.array([0.5]))
    constraints = strategy._get_constraints()
    assemble, residual, _ = strategy._newton_callbacks(constraints)
    constraints.apply_state(sim.Displacement, None)
    from tifem.Sim_managers.strategies.base import time_increment

    direct = manager.components.solvers.nonlinear.linear_solver
    with time_increment(strategy._mech_op, 0.125):
        residual()
        assemble()
        A = direct._csr_provider().toarray()
        expected = _dense_projected(manager)
    if eta:
        residual()
        assemble()
        frozen = direct._csr_provider().toarray()
        assert np.max(np.abs(A - frozen)) > 1.0e-3 * np.max(np.abs(frozen))
    assert rollers_of(manager).diagnostics()["n_active"][0] >= 1

    mask = constraints.mask.to_numpy().reshape(-1) != 0
    expected[mask, :] = 0.0
    expected[:, mask] = 0.0
    expected[mask, mask] = 1.0
    scale = np.abs(expected).max()
    np.testing.assert_allclose(A, expected, rtol=0.0, atol=1.0e-12 * scale)
    assert _is_symmetric(A) is (variant == "symmetric")
    if not eta:
        # Relaxation can keep the tangent positive even past onset.
        free = ~mask
        assert np.linalg.eigvalsh(0.5 * (A + A.T)[np.ix_(free, free)]).min() < 0.0
    # The cohesive part comes in its consistent form, not the secant one hp_multigrid takes.
    assert mechanical(manager).preconditioner_matrix == "secant"


# ----------------------------------------------------------------------------- path


def _run_path(manager, steps):
    strategy = manager.strategy
    strategy.initialize()
    sim = sim_of(manager)
    lams, us = [], []
    for step in range(steps):
        result = strategy._advance_execution_step(step)
        assert result.converged, result
        lams.append(float(result.metadata["lam"]))
        us.append(np.asarray(sim.Displacement.to_numpy(), dtype=np.float64).copy())
    return np.array(lams), us


def test_arc_length_steps_with_the_nose_agree_with_gmres(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    steps = 4
    manager = _manager(_deck(tmp_path / "d", "direct"))
    lam_d, u_d = _run_path(manager, steps)
    assert rollers_of(manager).diagnostics()["n_active"][0] >= 1
    lam_g, u_g = _run_path(_manager(_deck(tmp_path / "g", "gmres")), steps)
    np.testing.assert_allclose(lam_d, lam_g, rtol=1.0e-8)
    for a, b in zip(u_d, u_g, strict=True):
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1.0e-8 * np.abs(b).max())
    assert lam_d[-1] > lam_d[0] > 0.0


def _snap_back_deck(tmp_path, linear_solver):
    """Mode-I opening by a ramped top face, indirect control on the opening (snap-back)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    raw = _raw(
        tmp_path,
        materials=[elastic(0, [1, 2], 200.0e9, nu=0.0), _cohesive()],
        dirichlet=[fixed("bottom"), fixed("top", ("z",), ramp(0.0, 4.0e-4))],
        rtol=1.0e-10,
        atol=1.0e-14,
    )
    mech = raw["solver"]["mechanical"]
    mech["linear_solver"] = linear_solver
    if linear_solver == "direct":
        mech["preconditioner"] = "none"
    raw["solver"]["path"] = "arc_length"
    raw["solver"]["arc_length"] = {
        "dlam0": 0.05,
        "max_steps": 80,
        "lam_max": 1.0,
        "control": {
            "type": "indirect",
            "plus": "iface_upper",
            "minus": "iface_lower",
            "direction": [0.0, 0.0, 1.0],
            "lambda_weight": 5.0e-6,
        },
        "predictor": "secant",
        "step_control": "iterations",
        "max_cutbacks": 8,
        "ds_max_factor": 4.0,
        "krylov_rtol": 1.0e-10,
        "tol_constraint": 1.0e-10,
    }
    return raw


def test_arc_length_through_softening_agrees_with_gmres(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """The steps up to and past the peak (indefinite tangent once the interface softens)."""
    steps = 14
    lam_d, u_d = _run_path(_manager(_snap_back_deck(tmp_path / "d", "direct")), steps)
    lam_g, u_g = _run_path(_manager(_snap_back_deck(tmp_path / "g", "gmres")), steps)
    opening = [u[UPPER, 2].mean() - u[LOWER, 2].mean() for u in u_d]
    assert max(opening) > 2.0 * SIGMA_N / K_N  # past onset: the interface softens
    np.testing.assert_allclose(lam_d, lam_g, rtol=1.0e-7)
    for a, b in zip(u_d, u_g, strict=True):
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1.0e-7 * np.abs(b).max())


def test_newton_time_step_agrees_with_gmres(fresh_taichi_cpu_runtime_per_test, tmp_path):
    def run(linear_solver):
        raw = _deck(tmp_path / linear_solver, linear_solver, path=False)
        manager = _manager(raw)
        strategy = manager.strategy
        strategy.initialize()
        result = strategy._advance_execution_step(0)
        assert result.converged
        return np.asarray(sim_of(manager).Displacement.to_numpy(), dtype=np.float64).copy()

    u_d = run("direct")
    u_g = run("gmres")
    assert np.abs(u_g).max() > 0.0
    np.testing.assert_allclose(u_d, u_g, rtol=0.0, atol=1.0e-7 * np.abs(u_g).max())


def _viscous_opening_deck(tmp_path, linear_solver, eta_visc):
    """Mode-I opening by a ramped top face through onset and softening, eight equal steps."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    cohesive = _cohesive()
    cohesive["Cohesive"]["eta_visc"] = eta_visc
    raw = _raw(
        tmp_path,
        # Blocks far stiffer than the softening slope sigma_n^2 / (2 G_Ic) ~ 1.6e12 Pa/m over
        # their 2 m height, so the prescribed travel is the opening and softening is stable
        # under displacement control (a test value, not a material).
        materials=[elastic(0, [1, 2], 1.0e15, nu=0.0), cohesive],
        dirichlet=[fixed("bottom"), fixed("top", ("z",), ramp(0.0, 1.2e-5))],
        rtol=1.0e-10,
        atol=1.0e-6,  # about 3e-14 relative to the 30 MN peak force
        n_steps=8,
        total=1.0,
        dt=0.125,
    )
    mech = raw["solver"]["mechanical"]
    mech["linear_solver"] = linear_solver
    if linear_solver == "direct":
        mech["preconditioner"] = "none"
    return raw


def test_viscous_cohesive_time_steps_agree_with_gmres(fresh_taichi_cpu_runtime_per_test, tmp_path):
    """A viscous card on the direct solve: the factorised matrix carries the attempt's time
    increment (the viscous tangent), so the steps through onset and softening match GMRES."""
    eta = 0.05 * 0.125  # 0.05 of a step, the V06a ratio

    def run(linear_solver):
        manager = _manager(_viscous_opening_deck(tmp_path / linear_solver, linear_solver, eta))
        strategy = manager.strategy
        strategy.initialize()
        sim = sim_of(manager)
        us, dmg = [], []
        for step in range(8):
            result = strategy._advance_execution_step(step)
            strategy._time = result.time
            strategy._finish_execution_step()
            assert result.converged, result
            us.append(np.asarray(sim.Displacement.to_numpy(), dtype=np.float64).copy())
            dmg.append(float(sim.cohesive_element.damage.to_numpy().max()))
        return us, np.array(dmg)

    u_d, d_d = run("direct")
    u_g, d_g = run("gmres")
    assert d_d[-1] > 0.1  # past onset: the viscous damage has grown
    np.testing.assert_allclose(d_d, d_g, rtol=0.0, atol=1.0e-8)
    for a, b in zip(u_d, u_g, strict=True):
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1.0e-7 * np.abs(b).max())


# ----------------------------------------------------------------------------- device values
#
# The CUDA route of the direct solve with stand-ins, on a CPU program: the wiring sees the
# arch CUDA and an engine describing sparse.direct_solver and sparse.assemble_csr_values_into;
# the engine's DirectSolver is SciPy's LU over the arrays it is given, and the assembly op a
# numpy scatter. The device route then runs end to end through the factory.

_DIRECT_OPS = ("sparse.direct_solver", "sparse.assemble_csr_values_into")


class _EngineDescription:
    """``ti.nw`` of an engine that offers only the given operations."""

    CAPABILITIES_VERSION = 0

    def __init__(self, operations):
        self.operations = set(operations)

    def supports(self, operation, *, dtype=None, arch=None, **_):
        return operation in self.operations and dtype in (None, "f64") and arch in (None, "cuda")


class _ScipyDirectSolver:
    """``ti.nw.sparse.DirectSolver`` over SciPy's LU; reads ``values`` at every phase."""

    def __init__(self, indptr, indices, *, n, matrix_type="general"):
        self.ptr, self.cols, self.n = indptr.to_numpy(), indices.to_numpy(), n
        self.read = []
        self.lu = None

    def analyse(self, values):
        self.read.append(values)
        return 0

    def _factor(self, values):
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla

        self.read.append(values)
        A = sp.csr_matrix((values.to_numpy(), self.cols, self.ptr), shape=(self.n, self.n))
        self.lu = spla.splu(A.tocsc())
        return 0

    factorise = refactorise = _factor

    def solve(self, b, x):
        x.from_numpy(self.lu.solve(b.to_numpy()))
        return 0

    def diagnostics(self):
        return {"status": 0}

    def close(self):
        pass


def _scatter_assemble(out, tangent, dst, held, status, *, local_shape, add=False, chain=False,
                      **_):  # fmt: skip
    if chain and int(status[None]) != 0:
        return
    status[None] = 0
    acc = out.to_numpy().reshape(-1) if add else np.zeros(int(out.shape[0]))
    s = dst.to_numpy().astype(np.int64)
    keep = s >= 0
    np.add.at(acc, s[keep], tangent.to_numpy().reshape(-1)[keep])
    if held is not None:
        acc[held.to_numpy().astype(np.int64)] = 1.0
    out.from_numpy(acc)


@pytest.fixture
def cuda_stand_in(monkeypatch):
    """Install the stand-ins; returns a function that narrows the described operations."""
    import types

    import tisolvers.linear.sparse_direct as sd
    from tifem.fe_operators import tangent_device

    previous = _nw_engine.set_path_override(None)

    def use(operations=_DIRECT_OPS):
        description = _EngineDescription(operations)
        monkeypatch.setattr(_nw_engine, "engine", lambda: description)
        monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: "cuda")
        monkeypatch.setattr(sd, "_current_arch", lambda: ti.cuda)
        monkeypatch.setattr(sd, "_engine_direct_solver_class", lambda: _ScipyDirectSolver)
        ops = types.SimpleNamespace(assemble_csr_values_into=_scatter_assemble)
        monkeypatch.setattr(tangent_device, "_engine_sparse", lambda: ops)

    use()
    yield use
    _nw_engine.set_path_override(previous)


@pytest.fixture
def cpu_program(fresh_taichi_cpu_runtime_per_test):
    """A CPU program for the whole test, whatever ``TI_ARCH`` the lane sets.

    ``TI_ARCH`` overrides the arch given to ``ti.init``, so it is cleared here, in its own
    patch context: a test that undoes its ``monkeypatch`` (the stand-ins) keeps it cleared.
    """
    import gc

    with pytest.MonkeyPatch.context() as env:
        env.delenv("TI_ARCH", raising=False)
        if ti.lang.impl.current_cfg().arch == ti.cuda:
            gc.collect()
            ti.reset()
            ti.init(arch=ti.cpu, default_fp=ti.f64)
        assert ti.lang.impl.current_cfg().arch != ti.cuda
        yield


def test_cuda_route_builds_the_values_on_the_device(
    fresh_taichi_cpu_runtime_per_test, tmp_path, cuda_stand_in
):
    """Newton and the path solver each get a CSR-only consistent plan with its own values
    array over one pattern; the engine reads those arrays in place."""
    from tifem.fe_operators.tangent_device import DeviceTangentAssembly
    from tisolvers.linear import EngineDirectBackend

    manager = _manager(_deck(tmp_path, "direct"))
    solvers = manager.components.solvers
    newton, path = solvers.nonlinear.linear_solver, solvers.path.linear_solver
    for inner in (newton, path):
        assert isinstance(inner.backend, EngineDirectBackend)
        assert isinstance(inner.device_source, DeviceTangentAssembly)
        assert inner.device_source.bsr is False
    assert newton.device_source.values is not path.device_source.values
    assert newton.device_source._dst_bulk is path.device_source._dst_bulk


@_TANGENTS
def test_device_values_equal_the_host_csr_over_refreshes(
    fresh_taichi_cpu_runtime_per_test, tmp_path, cuda_stand_in, formulation, storage, variant
):
    """Roller in contact (skew normal) and an interface past onset: at three states the values
    the direct solver factorises equal the host consistent_tangent_csr_provider's (rtol 1e-12),
    on its exact pattern, with one analysis."""
    raw = _with_tangent(_deck(tmp_path, "direct", path=False), storage, variant)
    raw["physics"]["mechanics"]["formulation"] = formulation
    manager = _manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    sim = sim_of(manager)
    direct = manager.components.solvers.nonlinear.linear_solver
    source = direct.device_source
    constraints = strategy._get_constraints()
    assemble, residual, _ = strategy._newton_callbacks(constraints)
    from tifem.Sim_managers.strategies.base import time_increment

    d0 = SIGMA_N / K_N
    rng = np.random.default_rng(0)
    for k, (opening, amp) in enumerate(((0.5, 0.2), (3.0, 0.5), (1.5, 0.8))):
        u = np.zeros((int(sim.Nnodes), 3))
        u[TOP_BLOCK, 2] = opening * d0
        u[TOP_BLOCK, 0] = 0.7 * opening * d0
        u[TOP_BLOCK] += 1.0e-3 * d0 * rng.standard_normal((TOP_BLOCK.size, 3))
        sim.Displacement.from_numpy(u)
        rollers_of(manager).amp.from_numpy(np.array([amp]))
        constraints.apply_state(sim.Displacement, None)
        with time_increment(strategy._mech_op, 0.125):
            residual()
            assemble()
            assert direct.factorize()
            host = direct._csr_provider()
        host.sort_indices()
        np.testing.assert_array_equal(source.indptr, host.indptr)
        np.testing.assert_array_equal(source.indices, host.indices)
        np.testing.assert_allclose(source.values.to_numpy(), host.data, rtol=1e-12, atol=0.0)
        assert source.n_refreshes == k + 1
        softening = opening == 3.0
        if softening:
            assert _is_symmetric(host.toarray()) is (variant == "symmetric")
    assert rollers_of(manager).diagnostics()["n_active"][0] >= 1
    assert direct.n_analyses == 1


def test_newton_step_on_the_device_route_matches_the_cpu_route(
    cpu_program, tmp_path, cuda_stand_in, monkeypatch
):
    """One Newton step of the roller/cohesive deck through the device route against the
    Taichi LU route with the host CSR, both on one CPU program (the device route through
    the stand-ins)."""
    from tisolvers.linear import EngineDirectBackend, TaichiLUBackend

    def run(tag, backend_cls):
        manager = _manager(_deck(tmp_path / tag, "direct", path=False))
        inner = manager.components.solvers.nonlinear.linear_solver
        assert isinstance(inner.backend, backend_cls)
        assert (inner.device_source is not None) is (backend_cls is EngineDirectBackend)
        strategy = manager.strategy
        strategy.initialize()
        result = strategy._advance_execution_step(0)
        assert result.converged
        return np.asarray(sim_of(manager).Displacement.to_numpy(), dtype=np.float64).copy()

    u_dev = run("device", EngineDirectBackend)
    monkeypatch.undo()  # back to the CPU program as it is
    u_cpu = run("cpu", TaichiLUBackend)
    assert np.abs(u_cpu).max() > 0.0
    np.testing.assert_allclose(u_dev, u_cpu, rtol=0.0, atol=1.0e-7 * np.abs(u_cpu).max())


def test_arc_length_steps_on_the_device_route_match_the_cpu_route(
    cpu_program, tmp_path, cuda_stand_in, monkeypatch
):
    """Two arc-length steps with the nose: Newton's and the path solver's factorisations stay
    on their own values arrays. Both runs on one CPU program."""
    from tisolvers.linear import TaichiLUBackend

    lam_d, u_d = _run_path(_manager(_deck(tmp_path / "d", "direct")), 2)
    monkeypatch.undo()
    host = _manager(_deck(tmp_path / "c", "direct"))
    assert isinstance(host.components.solvers.path.linear_solver.backend, TaichiLUBackend)
    lam_c, u_c = _run_path(host, 2)
    np.testing.assert_allclose(lam_d, lam_c, rtol=1.0e-8)
    for a, b in zip(u_d, u_c, strict=True):
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1.0e-8 * np.abs(b).max())


def test_cuda_route_refuses_a_load_without_device_blocks(
    fresh_taichi_cpu_runtime_per_test, tmp_path, cuda_stand_in, monkeypatch
):
    from tifem.bc_loads.roller import RollerContact

    monkeypatch.delattr(RollerContact, "tangent_block_field")
    with pytest.raises(NotImplementedError) as err:
        _manager(_deck(tmp_path, "direct", path=False))
    text = str(err.value)
    assert "linear_solver 'direct' on CUDA" in text
    assert "has no device nodal blocks (tangent_block_field)" in text


def test_engine_without_the_assembly_op_keeps_the_host_values_and_says_why(
    fresh_taichi_cpu_runtime_per_test, tmp_path, cuda_stand_in, caplog
):
    from tisolvers.linear import EngineDirectBackend

    cuda_stand_in(operations=("sparse.direct_solver",))
    with caplog.at_level("WARNING"):
        manager = _manager(_deck(tmp_path, "direct", path=False))
    inner = manager.components.solvers.nonlinear.linear_solver
    assert isinstance(inner.backend, EngineDirectBackend) and inner.device_source is None
    assert "the engine does not provide sparse.assemble_csr_values_into" in caplog.text


# ----------------------------------------------------------------------------- thermal, damage
#
# A 1 x 1 x 2 column, clamped at the bottom, its top face pulled to 1.5e-3 strain and unloaded.
# Under homogeneous AT2 damage the stress peaks at a phase field of 1/4; Gc puts the largest
# strain past it. The spall drive is volumetric, so its elastic energy is smaller.
#
# HEX20 with the 2x2x2 rule has a mode without stiffness in this column: with a, b, c the element
# coordinates, u = (a (3 b^2 - 1), -b (3 a^2 - 1), 0) times any linear function of c strains no
# integration point. The clamped bottom face leaves one amplitude per node plane above it, so x
# and y are held on both of them (z1 and z2); holding the top face alone would leave one mode.

_OWNERS = (0, 0)
_T0 = 300.0
_LOAD_STEPS = 3
_PULL = (0.0, 1.5e-3, 3.0e-3, 1.0e-3)  # top displacement at the end of each step
_E, _NU, _ELL = 1.0e5, 0.3, 0.5
_GC = {"spall": 0.02, "spectral": 0.15, "modal_amor": 0.15}
# The homogeneous bar stays below the peak (phase field 0.2 at the largest strain).
_GC_HOMOGENEOUS = 0.375


def _coupled_manager(
    directory,
    linear_solver,
    *,
    element="hex8",
    thermal=None,
    coupling="staggered",
    pf_type=None,
    formulation="small_strain",
    homogeneous=False,
):
    """``thermal``: None, ``prescribed`` (every node) or ``conducted`` (both end faces).

    ``homogeneous``: no lateral displacement and no thermal expansion, so the strain is uniform.
    """
    eigenstrain = thermal is not None and not homogeneous
    card = {"type": "Elastic", "Elastic": {"E": _E, "nu": _NU, "rho": 1.0}}
    pull = {"type": "tabular", "table": [[t, u] for t, u in enumerate(_PULL)]}
    dirichlet = [fixed("z0"), fixed("z2", ("z",), pull)]
    if homogeneous or element == "hex20":
        dirichlet += [fixed(name, ("x", "y")) for name in ("z1", "z2")]
    direct = linear_solver == "direct"
    mech = {
        "type": "newton_krylov",
        "linear_solver": linear_solver,
        "preconditioner": "none" if direct else "diagonal",
        "rtol": 1.0e-10,
        "atol": 1.0e-10,
        "maxiter": 50,
        "stagger_tol": 1.0e-9,
    }
    solver = {"damage": {"max_stagger": 400, "stagger_tol": 1.0e-7}}
    options = {}
    if thermal is not None:
        card["Thermal"] = {"specific_heat": 1.0, "conductivity": 1.0}
        if eigenstrain:
            card["Thermal"].update(thermal_expansion=1.0e-5, stress_free_temperature=_T0)
            options["mechanics"] = {"eigenstrains": ["thermal"]}
        levels = [("z0", 0.0), ("z2", 2.0)]
        if thermal == "prescribed":
            levels = column_levels(_OWNERS, element)
        dirichlet += [
            {
                "field": "temperature",
                "region": name,
                "value": ramp(_T0, _T0 + 25.0 * height, t_end=float(_LOAD_STEPS)),
            }
            for name, height in levels
        ]
        options["thermal"] = {"enabled": True, "coupling": coupling, "initial_temperature": _T0}
        solver["thermal"] = {
            "type": "implicit",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1.0e-13,
            "maxiter": 2000,
        }
    if pf_type is not None:
        gc = _GC_HOMOGENEOUS if homogeneous else _GC[pf_type]
        card["PF_model"] = {
            "pf_type": pf_type,
            "params": {"model": "at2_miehe", "Gc": gc, "ell": _ELL},
        }
        if pf_type in ("spectral", "modal_amor"):
            card["PF_model"]["mechanical_degradation"] = pf_type
        options["damage"] = {
            "enabled": True,
            "model": "phase_field",
            "pf_type": pf_type,
            "solver_approach": "history",
        }
    return column_manager(
        directory,
        {0: card},
        _OWNERS,
        analysis="quasi_static",
        formulation=formulation,
        dirichlet=dirichlet,
        time={"total": float(_LOAD_STEPS), "dt": 1.0},
        mechanical=mech,
        solver=solver,
        element=element,
        allow_experimental=True,
        **options,
    )


def _march(manager, steps=_LOAD_STEPS):
    """Advance ``steps`` steps; displacement, phase field and temperature after each (None for a
    field the run does not have), and the pass counts."""
    strategy = manager.strategy
    strategy.initialize()
    sim = sim_of(manager)
    active = [("Displacement", "mechanical"), ("Phi", "phase_field"), ("Temperature", "thermal")]
    operators = manager.components.fe_operators
    states, passes = [], []
    for step in range(steps):
        result = strategy._advance_execution_step(step)
        assert result.converged, result
        strategy._time = result.time
        strategy._finish_execution_step()
        states.append(
            tuple(
                getattr(sim, name).to_numpy().copy() if owner in operators else None
                for name, owner in active
            )
        )
        passes.append(result.iterations)
    return states, passes


def _assert_same_states(states, reference):
    """Displacement and temperature to 1e-5 of their largest value, the phase field to 1e-5."""
    for state, expected in zip(states, reference, strict=True):
        for value, ref, scale in zip(state, expected, (None, 1.0, None), strict=True):
            assert (value is None) is (ref is None)
            if ref is not None:
                atol = 1.0e-5 * (scale or np.abs(ref).max())
                np.testing.assert_allclose(value, ref, rtol=0.0, atol=atol)


def _direct_of(manager):
    return manager.components.solvers.nonlinear.linear_solver


def _assert_factorised_matrix_is_the_operator(manager):
    """The matrix of the last factorisation against ``P K P + (I - P)`` column by column."""
    import scipy.sparse as sp

    # A step that finds itself converged assembles once more without a solve.
    _direct_of(manager).factorize()
    csr = _direct_of(manager)._csr
    A = sp.csr_matrix((csr.data, csr.indices, csr.indptr), shape=csr.shape).toarray()
    sim, op = sim_of(manager), mechanical(manager)
    x = ti.Vector.field(3, ti.f64, shape=sim.Force.shape)
    y = ti.Vector.field(3, ti.f64, shape=sim.Force.shape)
    expected = np.zeros_like(A)
    for j in range(A.shape[0]):
        e = np.zeros(A.shape[0])
        e[j] = 1.0
        x.from_numpy(e.reshape(-1, 3))
        op.apply_A(x, None, y)
        expected[:, j] = y.to_numpy().reshape(-1)
    held = manager.strategy._get_constraints().mask.to_numpy().reshape(-1) != 0
    assert held.any() and not held.all()
    expected[held, :] = 0.0
    expected[:, held] = 0.0
    expected[held, held] = 1.0
    np.testing.assert_allclose(A, expected, rtol=0.0, atol=1.0e-12 * np.abs(expected).max())
    return A[np.ix_(~held, ~held)]


# One case per element tangent (total Lagrangian, degraded, split, HEX20) and stagger.
_COUPLED = {
    "thermal_conducted_tl": {"thermal": "conducted", "formulation": "total_lagrangian"},
    "spall": {"pf_type": "spall"},
    "spall_tl": {"pf_type": "spall", "formulation": "total_lagrangian"},
    "spectral": {"pf_type": "spectral"},
    "modal_amor": {"pf_type": "modal_amor"},
    "thermal_spall_hex20": {
        "thermal": "prescribed",
        "coupling": "sequential",
        "pf_type": "spall",
        "element": "hex20",
    },
}


@pytest.mark.parametrize("case", sorted(_COUPLED))
def test_coupled_runs_factorise_the_operator_and_agree_with_cg(cpu_program, tmp_path, case):
    options = _COUPLED[case]
    manager = _coupled_manager(tmp_path / "direct", "direct", **options)
    states, passes = _march(manager)
    free = _assert_factorised_matrix_is_the_operator(manager)
    direct = _direct_of(manager)
    assert direct.last_solve_certified
    if "thermal" in options:
        # Both tangents move with the state: one factorisation per stagger pass.
        assert (direct.n_analyses, direct.n_factorizations) == (1, sum(passes))
    if options.get("element") == "hex20":
        # No mode without stiffness, whose amplitude a direct solve would leave to round-off.
        eigenvalues = np.linalg.eigvalsh(0.5 * (free + free.T))
        assert eigenvalues[0] > 1.0e-10 * eigenvalues[-1], eigenvalues[:3]
    _assert_same_states(states, _march(_coupled_manager(tmp_path / "cg", "cg", **options))[0])
    if "pf_type" in options:
        loaded, unloaded = states[-2][1], states[-1][1]
        assert loaded.max() > 0.25  # past the peak of the homogeneous bar
        assert np.all(unloaded >= loaded - 1.0e-6)  # kept in the unloading


def test_prescribed_temperature_and_homogeneous_damage_have_their_closed_forms(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """The column in uniform uniaxial strain ``e`` with a temperature prescribed at every node.

    AT2 with the spall drive ``H = K e^2 / 2`` and no gradient of the phase field:
    ``d Gc / ell = 2 (1 - d) H``, so ``d = 2 H / (Gc / ell + 2 H)`` for the largest strain so far.
    """
    manager = _coupled_manager(
        tmp_path, "direct", thermal="prescribed", pf_type="spall", homogeneous=True
    )
    states, _ = _march(manager)
    z = sim_of(manager).position.to_numpy()[:, 2]
    bulk = _E / (3.0 * (1.0 - 2.0 * _NU))
    for step, (u, phi, temperature) in enumerate(states, 1):
        heated = _T0 + 25.0 * z * step / _LOAD_STEPS
        np.testing.assert_allclose(temperature, heated, rtol=1.0e-12)
        strain = _PULL[step] / 2.0
        np.testing.assert_allclose(u[:, 2], strain * z, rtol=0.0, atol=1.0e-6 * max(_PULL))
        drive = bulk * (max(_PULL[: step + 1]) / 2.0) ** 2  # 2 H
        damage = drive / (_GC_HOMOGENEOUS / _ELL + drive)
        np.testing.assert_allclose(phi, damage, rtol=0.0, atol=1.0e-6)
    assert states[-1][1].min() > 0.19


def test_a_free_bar_expands_by_its_closed_form(fresh_taichi_cpu_runtime_per_test, tmp_path):
    """A uniformly heated bar held on its symmetry planes: ``u = alpha (T - T_sf) x``, no stress."""
    alpha, start, end, steps = 1.2e-5, 300.0, 400.0, 2
    raw = eb.bar_config(
        eb.write_bar(tmp_path / "bar.inp", (0, 0)),
        tmp_path / "out",
        [eb.card(0, alpha=alpha, t_sf=start)],
        eb.dirichlet("free", 2),
        t0=start,
        steps=steps,
        temperature_ramp=(start, end),
        linear_solver="direct",
    )
    raw["solver"]["mechanical"]["preconditioner"] = "none"
    raw["allow_experimental"] = True
    manager = eb.build(raw)
    strategy = manager.strategy
    strategy.initialize()
    for step in range(steps):
        result = strategy._advance_execution_step(step)
        assert result.converged, result
        strategy._time = result.time
        strategy._finish_execution_step()
        strain = alpha * (end - start) * (step + 1) / steps
        u = manager.fields.to_original_numpy("Displacement")
        np.testing.assert_allclose(u, strain * eb.bar_nodes(2), rtol=0.0, atol=1.0e-9 * strain)
        stress = sim_of(manager).Stress.to_numpy()
        assert np.abs(stress).max() < 1.0e-8 * eb.E_PA * strain


def test_a_constant_tangent_is_factorised_once(fresh_taichi_cpu_runtime_per_test, tmp_path):
    manager = _coupled_manager(tmp_path, "direct", thermal="conducted")
    solvers = manager.components.solvers
    assert solvers.linear is solvers.nonlinear.linear_solver  # one set of factors
    _, passes = _march(manager)
    direct = _direct_of(manager)
    assert sum(passes) > _LOAD_STEPS
    assert (direct.n_analyses, direct.n_factorizations) == (1, 1)
    assert direct.n_solves == sum(passes)


def _break_solver(monkeypatch, direct, failure):
    """Break the route through the host matrix; on CUDA the values never pass through it."""
    if failure == "factorisation":
        monkeypatch.setattr(direct.backend, "factorize", lambda data: False)
        return
    import scipy.sparse as sp

    provider = direct._csr_provider

    def wrong_matrix():
        A = provider()
        return sp.csr_matrix((1.5 * A.data, A.indices, A.indptr), shape=A.shape)

    direct._csr_provider = wrong_matrix


@pytest.mark.parametrize("failure", ["factorisation", "wrong_matrix"])
def test_a_failed_direct_solve_stops_the_thermal_stagger(
    cpu_program, tmp_path, monkeypatch, failure
):
    manager = _coupled_manager(tmp_path, "direct", thermal="conducted")
    manager.config.solver.time.cutback.enabled = False
    manager.strategy.initialize()
    _break_solver(monkeypatch, _direct_of(manager), failure)
    with pytest.raises(RuntimeError, match="direct mechanical solve failed at step 1") as info:
        manager.strategy._advance_execution_step(0)
    assert "solver.time.cutback.enabled: true" in str(info.value)
    sim = sim_of(manager)
    assert not np.any(sim.dU.to_numpy())
    assert not np.any(sim.Displacement0.to_numpy())


def test_a_failed_direct_solve_cuts_the_step_of_the_thermal_stagger(
    cpu_program, tmp_path, monkeypatch
):
    """A total-Lagrangian tangent, which the retry assembles and factorises again. The factors of
    a constant tangent are kept per revision, and so is their failure."""
    manager = _coupled_manager(tmp_path, "direct", **_COUPLED["thermal_conducted_tl"])
    strategy, direct = manager.strategy, _direct_of(manager)
    strategy.initialize()
    factorize = direct.backend.factorize
    monkeypatch.setattr(
        direct.backend, "factorize", lambda data: strategy._dt < 0.75 and factorize(data)
    )
    result = strategy._advance_execution_step(0)
    assert result.converged and result.time == 1.0
    assert (result.metadata["cutback"]["cuts"], result.metadata["cutback"]["substeps"]) == (1, 2)
    top = sim_of(manager).Displacement.to_numpy()[:, 2].max()
    np.testing.assert_allclose(top, _PULL[1], rtol=1e-12)


def test_a_failed_direct_solve_fails_the_damage_step(cpu_program, tmp_path, monkeypatch):
    manager = _coupled_manager(tmp_path, "direct", pf_type="spall")
    manager.strategy.initialize()
    _break_solver(monkeypatch, _direct_of(manager), "factorisation")
    manager.strategy._step_count = 1
    result = manager.strategy._step()
    assert result.converged is False and result.solver_failed is True
    assert not np.any(sim_of(manager).Phi0.to_numpy())


def test_cuda_route_fills_the_coupled_tangents_on_the_device(
    fresh_taichi_cpu_runtime_per_test, tmp_path, cuda_stand_in
):
    """HEX20, damaged, in the thermal stagger; the fill reads one element-tangent field, whatever
    law wrote it, and HEX8 under Newton is covered by the roller deck above."""
    manager = _coupled_manager(tmp_path, "direct", **_COUPLED["thermal_spall_hex20"])
    _march(manager, 1)
    direct = _direct_of(manager)
    host = direct._csr_provider()
    host.sort_indices()
    source = direct.device_source
    np.testing.assert_array_equal(source.indices, host.indices)
    scale = np.abs(host.data).max()
    np.testing.assert_allclose(source.values.to_numpy(), host.data, rtol=0.0, atol=1e-12 * scale)
    assert source.n_refreshes == direct.n_factorizations


@pytest.mark.parametrize("case", ["thermal_conducted_tl", "spall"])
def test_coupled_runs_refuse_host_values_on_cuda(
    fresh_taichi_cpu_runtime_per_test, tmp_path, cuda_stand_in, case
):
    cuda_stand_in(operations=("sparse.direct_solver",))
    with pytest.raises(NotImplementedError) as err:
        _coupled_manager(tmp_path, "direct", **_COUPLED[case])
    assert "on the device only" in str(err.value)
    assert "sparse.assemble_csr_values_into" in str(err.value)


@_CUDSS
@pytest.mark.gpu
@pytest.mark.parametrize("case", ["spectral", "thermal_spall_hex20"])
def test_coupled_runs_on_cuda_match_the_cpu_run(cpu_program, tmp_path, case):
    """cuDSS with device values against the Taichi LU, under Newton and in the thermal stagger:
    displacement, phase field and temperature."""
    import gc

    cpu = _march(_coupled_manager(tmp_path / "cpu", "direct", **_COUPLED[case]))[0]
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64)
    if ti.lang.impl.current_cfg().arch != ti.cuda:
        pytest.skip("no CUDA device")
    manager = _coupled_manager(tmp_path / "cuda", "direct", **_COUPLED[case])
    assert _direct_of(manager).device_source is not None
    _assert_same_states(_march(manager)[0], cpu)
