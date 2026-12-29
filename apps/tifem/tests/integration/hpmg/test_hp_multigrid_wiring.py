"""``preconditioner: hp_multigrid`` from schema to a live NewtonKrylov + CG solve.

The schema validates the options and the symmetric-solver rule, the factory resolves the
pending sentinel post-BC into one AMG instance on both solver slots with the live constrained
CSR and BC selection, and 00_elastic_smoke converges with the BSR fine operator.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import taichi as ti
from _helpers.hpmg_structured_mesh import (
    StructuredHex8Mesh,
    restore_session_taichi,
    smoke_raw_config,
)
from pydantic import ValidationError

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


# ===========================================================================
# AC1 / AC2 — schema (pure pydantic; no Taichi).
# ===========================================================================
class TestSchema:
    def test_hp_multigrid_config_loads(self):
        from tifem.Sim_managers.config.schema import (
            HpMultigridOptions,
            MechanicalSolverConfig,
        )

        cfg = MechanicalSolverConfig(
            linear_solver="cg",
            preconditioner="hp_multigrid",
            hp_multigrid={"theta": 0.05, "smoother_steps": 2, "max_coarse": 64},
        )
        assert cfg.preconditioner == "hp_multigrid"
        assert isinstance(cfg.hp_multigrid, HpMultigridOptions)
        assert cfg.hp_multigrid.theta == 0.05
        assert cfg.hp_multigrid.smoother_steps == 2
        assert cfg.hp_multigrid.max_coarse == 64

    def test_hp_multigrid_options_extra_forbid(self):
        """An unknown key in the options block fails validation cleanly."""
        from tifem.Sim_managers.config.schema import MechanicalSolverConfig

        with pytest.raises(ValidationError):
            MechanicalSolverConfig(
                linear_solver="cg",
                preconditioner="hp_multigrid",
                hp_multigrid={"theta": 0.08, "not_a_real_key": 7},
            )

    def test_hp_multigrid_refresh_route(self):
        """refresh_route defaults to 'auto', accepts 'host' and nothing else."""
        from tifem.Sim_managers.config.schema import HpMultigridOptions

        assert HpMultigridOptions().refresh_route == "auto"
        assert HpMultigridOptions(refresh_route="host").refresh_route == "host"
        with pytest.raises(ValidationError):
            HpMultigridOptions(refresh_route="device")

    def test_hp_multigrid_missing_options_block_rejected(self):
        """preconditioner=hp_multigrid without an options block fails."""
        from tifem.Sim_managers.config.schema import MechanicalSolverConfig

        with pytest.raises(ValidationError, match="hp_multigrid"):
            MechanicalSolverConfig(
                linear_solver="cg",
                preconditioner="hp_multigrid",
                # no hp_multigrid options block
            )

    @pytest.mark.parametrize("solver", ["cg", "fgmres"])
    def test_hp_multigrid_accepts_symmetric_solver(self, solver):
        from tifem.Sim_managers.config.schema import MechanicalSolverConfig

        cfg = MechanicalSolverConfig(
            linear_solver=solver,
            preconditioner="hp_multigrid",
            hp_multigrid={},
        )
        assert cfg.linear_solver == solver

    def test_hp_multigrid_rejects_minres_under_newton(self):
        from tifem.Sim_managers.config.schema import MechanicalSolverConfig

        with pytest.raises(ValidationError, match=r"requires CG or flexible FGMRES.*MINRES"):
            MechanicalSolverConfig(
                linear_solver="minres",
                preconditioner="hp_multigrid",
                hp_multigrid={},
            )

    @pytest.mark.parametrize("solver", ["gmres"])
    def test_hp_multigrid_rejects_nonsymmetric_solver(self, solver):
        from tifem.Sim_managers.config.schema import MechanicalSolverConfig

        with pytest.raises(ValidationError, match="requires CG or flexible"):
            MechanicalSolverConfig(
                linear_solver=solver,
                preconditioner="hp_multigrid",
                hp_multigrid={},
            )


# ===========================================================================
# AC1/AC5 — _create_preconditioner sentinel + no-regression on other paths.
# ===========================================================================
class TestSolverFactorySentinel:
    def test_hp_multigrid_returns_pending_sentinel(self):
        from types import SimpleNamespace

        from tifem.Sim_managers.factories.solver_factory import _create_preconditioner

        cfg = SimpleNamespace(preconditioner="hp_multigrid")
        assert _create_preconditioner(cfg, layout=object()) == "hp_multigrid_pending"


# ===========================================================================
# AC3 / AC4 / AC6 — component_factory wiring with a realistic mock.
# ===========================================================================
def _two_hex8():
    """Two HEX8 elements sharing a 4-node face (the P1-1 stencil). 12 nodes."""
    conn = np.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [4, 5, 6, 7, 8, 9, 10, 11],
        ],
        dtype=np.int32,
    )
    return conn, 12, 3


def _spd_block(nd, rng, scale=1.0):
    M = rng.standard_normal((nd, nd))
    return scale * (M.T @ M + nd * np.eye(nd))


class _Sim:
    """Minimal Sim exposing exactly what the hp_multigrid wiring reads:
    ``Nnodes``, ``dim``, and ``Ktangent`` (the per-element dense tangents)."""

    def __init__(self, conn, nnodes, dim, blocks):
        self.dim = dim
        self.Nnodes = nnodes
        self.NELM, self.nverts = conn.shape
        nd = self.nverts * dim
        self.Ktangent = ti.field(ti.f64, shape=(self.NELM, nd, nd))
        self.Ktangent.from_numpy(np.ascontiguousarray(blocks, dtype=np.float64))


class _Mesh:
    def __init__(self, conn, nnodes):
        from tifem.Mesh.DomainManager import DomainManager

        nelm, _nv = conn.shape
        self.XYZnp = np.random.default_rng(0).standard_normal((nnodes, 3))
        self.domain_manager = DomainManager(
            conn_per_type={0: conn.astype(np.int32)},
            etype_id=np.zeros(nelm, dtype=np.int32),
            mat_id=np.zeros(nelm, dtype=np.int32),
            phys_id=np.zeros(nelm, dtype=np.int32),
            centroids=None,
            enable_permutation=False,
            enable_morton_sort=False,
            min_domain_size=1,
            nnodes=nnodes,
        )
        self.domain_manager.build_domains()


def _bc_context_with_mask(nnodes, dim, constrained_nodes):
    """Build a BCContext whose constraints.mask has 1=constrained on the given
    nodes (all components)."""
    from tifem.bc_loads import BCContext
    from tifem.bc_loads.constraints import DirichletNodesVector

    mask = ti.Vector.field(dim, ti.i32, shape=(nnodes,))
    xD = ti.Vector.field(dim, ti.f64, shape=(nnodes,))
    mask.fill(0)
    xD.fill(0.0)
    m_np = mask.to_numpy()
    m_np[constrained_nodes, :] = 1
    mask.from_numpy(m_np)
    constraints = DirichletNodesVector(mask, xD, name="dirichlet_test")
    return BCContext(constraints=constraints, loads=None, field_constraints=None)


@pytest.fixture
def _ti_f64():
    # Per apps/tifem/tests/conftest.py: a test that calls ti.init() must
    # ti.reset() *before* init (fine), and must NOT leave the session program
    # destroyed for the next test. Re-init to the conftest session default in
    # teardown so later Taichi-using tests in the same process don't crash at
    # ti.FieldsBuilder() (prog == nullptr).
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


def _wire(fe_operators=None, refresh=None, refresh_route=None):
    """Run the hp_multigrid wiring helper against a mocked SolverSet, returning
    (solvers, sim, mesh, constrained_nodes, conn, nnodes, dim)."""
    from types import SimpleNamespace

    from tifem.Sim_managers.factories.component_factory import (
        _wire_hp_multigrid_preconditioner,
    )
    from tisolvers.linear import LayoutSpec

    conn, nn, d = _two_hex8()
    rng = np.random.default_rng(1)
    nd = conn.shape[1] * d
    blocks = np.stack([_spd_block(nd, rng) for _ in range(conn.shape[0])])
    sim = _Sim(conn, nn, d, blocks)
    mesh = _Mesh(conn, nn)
    constrained = np.array([0, 1])  # constrain 2 nodes (6 DOFs)
    bc_context = _bc_context_with_mask(nn, d, constrained)

    mech_layout = LayoutSpec(ndim=1, dims=(nn,), kind="vector", vec_dim=d)
    config = SimpleNamespace(
        solver=SimpleNamespace(
            mechanical=SimpleNamespace(
                preconditioner="hp_multigrid",
                hp_multigrid=SimpleNamespace(
                    theta=0.08,
                    smoother_steps=2,
                    max_coarse=8,
                    num_levels=10,
                    near_nullspace=True,
                    **({"refresh": refresh} if refresh else {}),
                    **({"refresh_route": refresh_route} if refresh_route else {}),
                ),
            )
        )
    )
    solvers = SimpleNamespace(
        preconditioner="hp_multigrid_pending",
        nonlinear=SimpleNamespace(preconditioner=None),
        layouts={"mechanical": mech_layout},
    )
    _wire_hp_multigrid_preconditioner(
        config=config,
        sim=sim,
        mesh=mesh,
        solvers=solvers,
        bc_context=bc_context,
        fe_operators=fe_operators,
    )
    return solvers, sim, mesh, constrained, conn, nn, d


class TestComponentWiring:
    def test_refresh_route_is_chosen_at_wiring(self, _ti_f64):
        """The route is decided before the first solve; 'host' records why on the backend.
        Where the device route is not qualified, as on the CPU, 'auto' stays on the host too."""
        from tisolvers.linear import EngineSpGEMMNumericRefresh, TaichiRAPNumericRefresh
        from tisolvers.linear.engine_rap import refresh_path

        solvers, *_ = _wire(refresh_route="host")
        prec = solvers.preconditioner
        assert type(prec.numeric_backend) is TaichiRAPNumericRefresh
        assert prec.numeric_backend.last_fallback_reason == "hp_multigrid.refresh_route is 'host'"
        assert prec.device_fine_source is None
        solvers, *_ = _wire()
        prec = solvers.preconditioner
        path, _ = refresh_path(prec.dtype)
        if path == "native":
            assert type(prec.numeric_backend) is EngineSpGEMMNumericRefresh
            assert prec.device_fine_source is not None
        else:
            assert prec.device_fine_source is None
            assert prec.numeric_backend.last_fallback_reason
        assert not hasattr(prec, "enable_device_tangent_assembly")

    def test_revision_provider_is_the_mechanical_tangent_revision(self, _ti_f64):
        """#899: the AMG setup is keyed on the mechanical operator's tangent revision."""
        from types import SimpleNamespace

        op = SimpleNamespace(tangent_revision=0)
        solvers, *_ = _wire(fe_operators={"mechanical": op})
        prec = solvers.preconditioner
        assert prec._revision_provider() == 0 and not prec.frozen
        prec.assemble()
        prec.assemble()
        assert (prec.n_builds, prec.n_refreshes, prec.n_skipped) == (1, 0, 1)
        op.tangent_revision = 1
        prec.assemble()
        assert prec.n_builds + prec.n_refreshes == 2

    def test_no_revision_without_operator_and_frozen_option(self, _ti_f64):
        """No mechanical operator -> no revision gate (refresh every assemble); refresh: frozen -> frozen."""
        solvers, *_ = _wire()
        assert solvers.preconditioner._revision_provider is None
        solvers, *_ = _wire(refresh="frozen")
        assert solvers.preconditioner.frozen

    def test_same_instance_in_both_slots(self, _ti_f64):
        """Both SolverSet slots hold the SAME real PreconditionerBase."""
        from tisolvers.linear.base import PreconditionerBase

        solvers, *_ = _wire()
        prec = solvers.preconditioner
        assert isinstance(prec, PreconditionerBase)
        assert solvers.nonlinear.preconditioner is prec

    def test_csr_provider_returns_live_tangent_csr(self, _ti_f64):
        """The precond's csr_provider returns the live Dirichlet-constrained tangent CSR (square over nnodes*dim, identity rows on constrained DOFs)."""
        solvers, _sim, _mesh, constrained, _conn, nn, d = _wire()
        prec = solvers.preconditioner
        provider = prec._csr_provider
        assert provider is not None
        A = provider()
        A = A.tocsr() if sp.issparse(A) else A.A1_csr.tocsr()
        ndof = nn * d
        assert A.shape == (ndof, ndof)
        # Constrained DOFs are identity rows (row has a single 1.0 on diagonal).
        con_dofs = np.concatenate([constrained * d + c for c in range(d)])
        for i in con_dofs:
            row = A.getrow(int(i))
            assert row.nnz == 1
            assert row[0, int(i)] == pytest.approx(1.0)
        # Symmetric (free subspace).
        assert abs((A - A.T).max()) < 1e-9

    def test_csr_provider_reflects_updated_tangent(self, _ti_f64):
        """Mutating Sim.Ktangent changes what csr_provider returns."""
        solvers, sim, _mesh, _constrained, _conn, nn, d = _wire()
        prec = solvers.preconditioner
        A0 = prec._csr_provider().tocsr()
        kt = sim.Ktangent.to_numpy() * 2.0
        sim.Ktangent.from_numpy(np.ascontiguousarray(kt))
        A1 = prec._csr_provider().tocsr()
        assert A0.nnz == A1.nnz
        free_node = nn - 1  # last node is unconstrained
        i = free_node * d
        assert A1[i, i] == pytest.approx(2.0 * A0[i, i], rel=1e-9)

    def test_selection_threaded_and_constrained_dofs_untouched(self, _ti_f64):
        """S = 1 - mask is threaded; constrained DOFs come out zero through a V-cycle apply, and would NOT with raw mask / all-ones."""
        solvers, _sim, _mesh, constrained, _conn, nn, d = _wire()
        prec = solvers.preconditioner
        con_nodes = np.asarray(constrained, dtype=np.int64)

        # The selection field is a per-component vector field, 1=free / 0=
        # constrained (i.e. 1 - mask), shape (nnodes, dim).
        sel = prec.selection
        assert sel is not None
        sel_np = sel.to_numpy()
        assert sel_np.shape == (nn, d)
        assert np.allclose(sel_np[con_nodes, :], 0.0)  # constrained -> free off
        free_nodes = np.setdiff1d(np.arange(nn), con_nodes)
        assert np.allclose(sel_np[free_nodes, :], 1.0)  # free -> 1

        # Build the hierarchy from the wired csr_provider (this is the hook
        # NewtonKrylov drives once per Newton step before the first solve).
        prec.assemble()

        # Apply the V-cycle to a random rhs (nonzero on constrained too) and
        # check constrained DOFs are exactly zero (output mask).  The caller's
        # work vectors are ti.Vector.field(dim) over the nnodes nodes (the live
        # CG path), exercising the vector apply boundary directly.
        rng = np.random.default_rng(11)
        r = ti.Vector.field(d, ti.f64, shape=(nn,))
        z = ti.Vector.field(d, ti.f64, shape=(nn,))
        r.from_numpy(np.ascontiguousarray(rng.standard_normal((nn, d))))
        z.fill(0.0)
        prec.apply(z, r)
        z_np = z.to_numpy()
        assert np.allclose(z_np[con_nodes, :], 0.0, atol=1e-14)
        # Non-vacuity: a no-selection apply does NOT leave them at zero.
        prec.set_selection(None)
        z2 = ti.Vector.field(d, ti.f64, shape=(nn,))
        z2.fill(0.0)
        prec.apply(z2, r)
        assert not np.allclose(z2.to_numpy()[con_nodes, :], 0.0, atol=1e-12)

    def test_wiring_raises_if_layout_missing(self, _ti_f64):
        """The wiring fails loudly if the mechanical layout is missing (a wiring bug) rather than silently leaving a string sentinel."""
        from types import SimpleNamespace

        from tifem.Sim_managers.factories.component_factory import (
            _wire_hp_multigrid_preconditioner,
        )

        conn, nn, d = _two_hex8()
        rng = np.random.default_rng(2)
        nd = conn.shape[1] * d
        blocks = np.stack([_spd_block(nd, rng) for _ in range(conn.shape[0])])
        sim = _Sim(conn, nn, d, blocks)
        mesh = _Mesh(conn, nn)
        bc_context = _bc_context_with_mask(nn, d, np.array([0]))
        config = SimpleNamespace(
            solver=SimpleNamespace(
                mechanical=SimpleNamespace(
                    preconditioner="hp_multigrid",
                    hp_multigrid=SimpleNamespace(
                        theta=0.08,
                        smoother_steps=2,
                        max_coarse=8,
                        num_levels=10,
                        near_nullspace=True,
                    ),
                )
            )
        )
        solvers = SimpleNamespace(
            preconditioner="hp_multigrid_pending",
            nonlinear=SimpleNamespace(preconditioner=None),
            layouts={},  # missing mechanical layout
        )
        with pytest.raises(RuntimeError, match="mechanical"):
            _wire_hp_multigrid_preconditioner(
                config=config,
                sim=sim,
                mesh=mesh,
                solvers=solvers,
                bc_context=bc_context,
            )


# Small fixed grid for the end-to-end run: 3x3x3 HEX8 -> 64 nodes, 192 DOF
# (a real multilevel hierarchy, but a fraction of a second on CPU).
_GRID_N = 3


def _build_manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n: int):
    """Construct a hp_multigrid 00_elastic_smoke manager on the N x N x N block.

    Construction only (no ``run()`` yet): inits Taichi to CPU f64, monkeypatches
    the MeshFactory to the structured block, and builds ``UnifiedSimManager``
    from the demo config with ``preconditioner: hp_multigrid`` (which the
    wiring builds with ``use_bsr_fine=True``).
    """
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)

    monkeypatch.setattr(
        MeshFactory,
        "create",
        staticmethod(lambda _config: StructuredHex8Mesh(n=n)),
    )

    raw = smoke_raw_config(tmp_path, "hp_multigrid", integration="full")
    raw["solver"]["time"]["n_steps"] = 1
    raw["solver"]["time"]["total"] = 1.0
    raw["solver"]["time"]["dt"] = 1.0
    config = SimConfig(**raw)
    manager = UnifiedSimManager(config=config)
    return manager


def _reference_solution_diagonal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n: int
) -> np.ndarray:
    """End-to-end displacement field from the diagonal-preconditioner path.

    The reference for the "same solution" check: the SAME 00_elastic_smoke demo, same
    quasi-static step, but ``preconditioner: diagonal`` (no AMG, no BSR).  Linear
    elasticity has a unique solution, so the BSR-fine hp_multigrid solve must land
    on this field to the inner-CG tolerance.
    """
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    monkeypatch.setattr(
        MeshFactory,
        "create",
        staticmethod(lambda _config: StructuredHex8Mesh(n=n)),
    )
    raw = smoke_raw_config(tmp_path, "diagonal", integration="full")
    raw["solver"]["time"]["n_steps"] = 1
    raw["solver"]["time"]["total"] = 1.0
    raw["solver"]["time"]["dt"] = 1.0
    config = SimConfig(**raw)
    manager = UnifiedSimManager(config=config)
    manager.run()
    sim = manager.strategy.components.fe_operators["mechanical"].sim
    return sim.Displacement.to_numpy().copy()


class TestHpMultigridLiveSolve:
    """BSR emit path and use_bsr_fine wiring."""

    def test_elastic_smoke_converges_with_bsr_fine(self, tmp_path):
        """00_elastic_smoke converges end-to-end with the BSR fine op."""
        with pytest.MonkeyPatch.context() as monkeypatch:
            manager = _build_manager(tmp_path, monkeypatch, _GRID_N)
            try:
                manager.run()

                strategy = manager.strategy
                sim = strategy.components.fe_operators["mechanical"].sim
                u_bsr = sim.Displacement.to_numpy()

                assert np.all(np.isfinite(u_bsr)), (
                    "hp_multigrid+BSR-fine end-to-end solve produced non-finite "
                    "displacements (the live solve diverged)."
                )
                assert np.linalg.norm(u_bsr) > 0.0, (
                    "hp_multigrid+BSR-fine end-to-end solve left the displacement "
                    "field at zero — the NewtonKrylov step did not run."
                )

                # The wired precond is the real lib preconditioner, it was built
                # with use_bsr_fine, and its live V-cycle carries a BSR3Operator as
                # the fine-level operator (built during the solve's first apply()).
                from tisolvers.linear.base import PreconditionerBase
                from tisolvers.linear.bsr import BSR3Operator

                precond = strategy.components.solvers.preconditioner
                assert isinstance(precond, PreconditionerBase)
                assert precond.use_bsr_fine is True, (
                    "the wiring must build the elasticity hp_multigrid precond "
                    "with use_bsr_fine=True"
                )
                assert precond.levels is not None, (
                    "hp_multigrid hierarchy was never built during the live solve."
                )
                assert getattr(precond, "_vcycle", None) is not None, (
                    "the V-cycle was never materialised (apply() never fired) — the "
                    "BSR fine operator is built lazily on the first apply()."
                )
                assert isinstance(precond._vcycle.bsr_fine, BSR3Operator), (
                    "the live V-cycle's fine operator is not a BSR3Operator — the "
                    "BSR fine path was not exercised."
                )
            finally:
                restore_session_taichi()

            # --- same solution: match the diagonal-preconditioner reference ---
            u_ref = _reference_solution_diagonal(tmp_path, monkeypatch, _GRID_N)
            restore_session_taichi()

        rel = float(np.linalg.norm(u_bsr - u_ref) / max(np.linalg.norm(u_ref), 1e-30))
        assert rel < 1e-6, (
            "hp_multigrid+BSR-fine solution does not match the diagonal-precond "
            f"reference solution: rel_diff={rel:.3e} (> 1e-6). Both solve the same "
            "unique linear-elastic system; only M^-1 differs."
        )


class TestHpMultigridLiveOperator:
    """Vector-layout AMG wiring for hp_multigrid."""

    def test_two_reference_rule_live_newtonkrylov_path(self, tmp_path):
        """assembled-CSR matvec == projected_jvp on free DOFs."""
        import taichi as ti

        with pytest.MonkeyPatch.context() as monkeypatch:
            manager = _build_manager(tmp_path, monkeypatch, _GRID_N)
            try:
                # Drive the strategy through setup + the prescribed Dirichlet
                # state + ONE tangent eval at the current state — the exact
                # operators NewtonKrylov linearises. We construct projected_jvp
                # the SAME way quasi_static.py does (project_free -> apply_A ->
                # project_free), so this is the live solver operator, not a mock.
                strategy = manager.strategy
                strategy.initialize()  # populates _mech_op / _sim
                mech_op = strategy.components.fe_operators["mechanical"]
                sim = mech_op.sim
                dim = int(sim.dim)
                nnodes = int(sim.Nnodes)
                ndof = nnodes * dim

                constraints = strategy._get_constraints()
                assert constraints is not None, "expected Dirichlet constraints"
                constraints.apply_state(sim.Displacement, None)
                sim.dt = 1.0
                mech_op.update_operator(state=None)  # populate Sim.Ktangent

                # --- Reference A: the assembled CSR the AMG builds from --------
                precond = strategy.components.solvers.preconditioner
                assert precond._csr_provider is not None
                A = precond._csr_provider().tocsr()
                assert A.shape == (ndof, ndof)

                # Free-DOF set from the wired vector selection S = 1 - mask
                # (1 = free per node-component), flattened node-major x dim.
                sel = precond.selection
                assert sel is not None, "vector BC selection must be threaded"
                sel_flat = np.ascontiguousarray(sel.to_numpy()).reshape(-1)
                free = np.flatnonzero(sel_flat > 0.5)
                assert free.size > 0

                # --- Reference B: the live matrix-free projected_jvp operator ---
                # Built EXACTLY as quasi_static.py wires it for NewtonKrylov's CG.
                v = ti.Vector.field(dim, ti.f64, shape=(nnodes,))
                out = ti.Vector.field(dim, ti.f64, shape=(nnodes,))

                def projected_jvp_np(x_flat: np.ndarray) -> np.ndarray:
                    v.from_numpy(
                        np.ascontiguousarray(x_flat.reshape(nnodes, dim), dtype=np.float64)
                    )
                    constraints.project_free(v, v)
                    mech_op.apply_A(v, sim, out)
                    constraints.project_free(out, out)
                    return out.to_numpy().reshape(-1)

                # --- Two-reference rule on random free-DOF vectors -------------
                # On the free subspace the assembled CSR (identity rows on
                # constrained DOFs) and projected_jvp agree exactly: A @ x and
                # the matrix-free K*v are the SAME analytic operator. Constrained
                # entries are zeroed both ways (CSR identity rows act on the
                # zeroed input; projected_jvp zeroes them via project_free), so
                # the comparison is on the free DOFs.
                rng = np.random.default_rng(20534)
                for trial in range(5):
                    x = np.zeros(ndof, dtype=np.float64)
                    x[free] = rng.standard_normal(free.size)

                    y_csr = (A @ x).reshape(-1)
                    y_jvp = projected_jvp_np(x)

                    # The whole vectors must match (both zero on constrained
                    # DOFs), with the load-bearing assertion on the free DOFs.
                    rel = np.linalg.norm(y_csr[free] - y_jvp[free]) / max(
                        np.linalg.norm(y_csr[free]), 1.0e-300
                    )
                    assert rel < 1.0e-10, (
                        f"two-reference rule violated on trial {trial}: "
                        f"assembled-CSR matvec vs live projected_jvp differ by "
                        f"rel={rel:.2e} on the free DOFs (> 1e-10): the AMG "
                        "operator and the CG operator are no longer the same "
                        "analytic K."
                    )
                    # Constrained DOFs are zeroed by both references.
                    con = np.setdiff1d(np.arange(ndof), free)
                    assert np.allclose(y_jvp[con], 0.0, atol=1e-12)
                    assert np.allclose(y_csr[con], 0.0, atol=1e-12)
            finally:
                restore_session_taichi()


class TestDirichletReleaseRefusal:
    """hp_multigrid copies the Dirichlet mask once at setup, so a release is refused."""

    _MESSAGE = "stale constraints after the release"

    @staticmethod
    def _config(analysis_type, after_ramp, preconditioner="hp_multigrid"):
        from types import SimpleNamespace

        return SimpleNamespace(
            physics=SimpleNamespace(mechanics=SimpleNamespace(analysis_type=analysis_type)),
            solver=SimpleNamespace(mechanical=SimpleNamespace(preconditioner=preconditioner)),
            boundary_conditions=SimpleNamespace(
                dirichlet=[
                    SimpleNamespace(after_ramp="hold"),
                    SimpleNamespace(after_ramp=after_ramp),
                ]
            ),
        )

    @pytest.mark.parametrize("analysis_type", ["quasi_static", "implicit_dynamic"])
    def test_release_is_refused_on_assembled_routes(self, analysis_type):
        from tifem.Sim_managers.config.predicates import hp_multigrid_release_refusal

        reason = hp_multigrid_release_refusal(self._config(analysis_type, "release"))
        assert reason is not None and self._MESSAGE in reason

    @pytest.mark.parametrize(
        ("analysis_type", "after_ramp", "preconditioner"),
        [
            ("explicit_dynamic", "release", "hp_multigrid"),
            ("quasi_static", "hold", "hp_multigrid"),
            ("quasi_static", "release", "diagonal"),
        ],
    )
    def test_other_combinations_are_allowed(self, analysis_type, after_ramp, preconditioner):
        from tifem.Sim_managers.config.predicates import hp_multigrid_release_refusal

        config = self._config(analysis_type, after_ramp, preconditioner)
        assert hp_multigrid_release_refusal(config) is None

    def test_single_material_manager_refuses_release_with_hp_multigrid(self, tmp_path):
        import taichi as ti

        from tifem.Sim_managers.config.schema import SimConfig
        from tifem.Sim_managers.factories.mesh_factory import MeshFactory
        from tifem.Sim_managers.unified_manager import UnifiedSimManager

        raw = smoke_raw_config(tmp_path, "hp_multigrid", integration="full")
        top = raw["boundary_conditions"]["dirichlet"][1]
        assert top["region"] == "top"
        top["value"]["t_end"] = 0.5
        top["after_ramp"] = "release"
        config = SimConfig(**raw)
        assert len(config.materials) == 1

        with pytest.MonkeyPatch.context() as monkeypatch:
            gc.collect()
            ti.reset()
            ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
            monkeypatch.setattr(
                MeshFactory, "create", staticmethod(lambda _config: StructuredHex8Mesh(n=2))
            )
            try:
                # The grouped route raises the same NotImplementedError inside FEOperatorFactory,
                # which wraps it in a RuntimeError; the wiring raises it unwrapped.
                with pytest.raises(NotImplementedError, match=self._MESSAGE) as err:
                    UnifiedSimManager(config=config)
                assert "hp_multigrid" in str(err.value)
            finally:
                restore_session_taichi()
