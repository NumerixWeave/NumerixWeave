"""Block-Jacobi preconditioning: solver YAML keys, factory wiring and the integrator wrappers.

The schema parses the update frequencies and rejects a preconditioner refreshed more often than
the tangent; the factory hands one BlockJacobiPreconditioner to NewtonKrylov; all four mechanical
integrators scatter the same 3x3 nodal blocks of ``Sim.Ktangent`` into D without zeroing it.
"""

from __future__ import annotations

import gc
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from pydantic import ValidationError

from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
    MechanicalIntegrator as ElasticIntegrator,
)
from tifem.FE_integrators.FE_integrator_Disp_PF_Plastic import (
    MechanicalPFIntegrator as PFPlasticIntegrator,
)
from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
    MechanicalIntegrator as PlasticIntegrator,
)
from tifem.FE_integrators.FE_integrator_Disp_VPF import (
    MechanicalVPFIntegrator as VPFIntegrator,
)
from tifem.Sim_managers.config.schema import MechanicalSolverConfig, SimConfig
from tifem.Sim_managers.factories.solver_factory import (
    _create_nonlinear_solver,
    _create_preconditioner,
    _make_mechanical_layout,
    _make_nonlin_layout,
)
from tisolvers.linear import BlockJacobiPreconditioner
from tisolvers.nonlinear import NewtonKrylov

# ---------------------------------------------------------------------------
# Taichi init (once per module).  Schema-only tests do not touch Taichi, but
# the factory smoke tests do, and re-initialising on every test is wasteful.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def _init_taichi():
    """Initialize Taichi once per module."""
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def minimal_sim_config_dict():
    """Minimal valid SimConfig dict (mirrors test_unified_config_schema.py)."""
    return {
        "name": "block_jacobi_config_wiring",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {"analysis_type": "quasi_static"},
        },
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "bottom",
                    "components": ["x", "y", "z"],
                    "value": 0.0,
                }
            ]
        },
        "solver": {"time": {"total": 1.0, "dt": 0.001}},
    }


class _StubIntegrator:
    """Minimal integrator stub exposing `assemble_block_jacobi(D)`.

    Used to test that the precond's `set_assembler` is correctly bound.
    The callback body is a no-op — we only inspect the bound reference.
    """

    def __init__(self):
        self.calls: int = 0

    def assemble_block_jacobi(self, D):
        """No-op assembler stub (records that it was called)."""
        self.calls += 1


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------


class TestBlockJacobiPreconditionerConfigWiring:
    """Schema and factory wiring of block_jacobi and the update-frequency gates."""

    # -----------------------------------------------------------------------
    # Schema: accept paths
    # -----------------------------------------------------------------------

    def test_schema_accepts_valid_block_jacobi_config(self, minimal_sim_config_dict):
        """SimConfig accepts solver.mechanical.preconditioner='block_jacobi'."""
        cfg = dict(minimal_sim_config_dict)
        cfg["solver"] = {
            **cfg["solver"],
            "mechanical": {
                "type": "newton_krylov",
                "preconditioner": "block_jacobi",
                "tangent_update_freq": "per_newton",
                "preconditioner_update_freq": "per_newton",
            },
        }
        sim = SimConfig.model_validate(cfg)
        assert sim.solver.mechanical.preconditioner == "block_jacobi"
        assert sim.solver.mechanical.tangent_update_freq == "per_newton"
        assert sim.solver.mechanical.preconditioner_update_freq == "per_newton"

    def test_schema_parses_freq_strings_per_newton_per_step(self, minimal_sim_config_dict):
        """Schema accepts the three keyword freq forms ('per_newton' / 'per_step')."""
        for tangent, precond in (
            ("per_newton", "per_newton"),
            ("per_step", "per_step"),
            ("per_newton", "per_step"),
        ):
            cfg = dict(minimal_sim_config_dict)
            cfg["solver"] = {
                **cfg["solver"],
                "mechanical": {
                    "type": "newton_krylov",
                    "tangent_update_freq": tangent,
                    "preconditioner_update_freq": precond,
                },
            }
            sim = SimConfig.model_validate(cfg)
            assert sim.solver.mechanical.tangent_update_freq == tangent
            assert sim.solver.mechanical.preconditioner_update_freq == precond

    def test_schema_parses_freq_strings_every_N_iters(self, minimal_sim_config_dict):
        """Schema accepts 'every_N_iters:N' for both tangent and precond."""
        cfg = dict(minimal_sim_config_dict)
        cfg["solver"] = {
            **cfg["solver"],
            "mechanical": {
                "type": "newton_krylov",
                "tangent_update_freq": "every_N_iters:3",
                "preconditioner_update_freq": "every_N_iters:5",
            },
        }
        sim = SimConfig.model_validate(cfg)
        assert sim.solver.mechanical.tangent_update_freq == "every_N_iters:3"
        assert sim.solver.mechanical.preconditioner_update_freq == "every_N_iters:5"

    # -----------------------------------------------------------------------
    # Schema: reject paths
    # -----------------------------------------------------------------------

    def test_schema_rejects_finer_precond_freq_than_tangent_freq_per_step_vs_per_newton(
        self,
    ):
        """Reject tangent='per_step' + precond='per_newton' (precond finer than tangent)."""
        with pytest.raises(ValidationError) as excinfo:
            MechanicalSolverConfig(
                type="newton_krylov",
                tangent_update_freq="per_step",
                preconditioner_update_freq="per_newton",
            )
        msg = str(excinfo.value)
        # Schema's own field-name prefix is the stable contract; the inner
        # tisolvers wording ("finer"/"coarser") may evolve and is not asserted
        # to keep this test decoupled from upstream message text.
        assert "preconditioner_update_freq" in msg

    def test_schema_rejects_finer_precond_freq_than_tangent_freq_every_N_iters(self):
        """Reject tangent='every_N_iters:5' + precond='every_N_iters:3'."""
        with pytest.raises(ValidationError) as excinfo:
            MechanicalSolverConfig(
                type="newton_krylov",
                tangent_update_freq="every_N_iters:5",
                preconditioner_update_freq="every_N_iters:3",
            )
        msg = str(excinfo.value)
        assert "preconditioner_update_freq" in msg

    def test_schema_accepts_equal_freq_values(self):
        """Equal freqs are allowed (coarseness rule: precond_period >= tangent_period)."""
        m = MechanicalSolverConfig(
            type="newton_krylov",
            tangent_update_freq="every_N_iters:5",
            preconditioner_update_freq="every_N_iters:5",
        )
        assert m.tangent_update_freq == "every_N_iters:5"
        assert m.preconditioner_update_freq == "every_N_iters:5"

    # -----------------------------------------------------------------------
    # Factory: precond instantiation + assembler wiring
    # -----------------------------------------------------------------------

    def test_factory_smoke_test_block_jacobi_enabled_instantiates_preconditioner(self):
        """_create_preconditioner('block_jacobi') returns a BlockJacobiPreconditioner with B=3."""
        cfg = MechanicalSolverConfig(type="newton_krylov", preconditioner="block_jacobi")
        layout = _make_mechanical_layout(nnodes=8, dim=3)
        precond = _create_preconditioner(cfg, layout, ti_type=ti.f64)

        assert precond is not None
        assert isinstance(precond, BlockJacobiPreconditioner)
        assert precond.B == 3

        # Bind the assembler — the contract expected by ComponentFactory step 5b.
        # Note: bound methods compare by equality, not identity (each attribute
        # access creates a fresh bound-method wrapper around the same underlying
        # function + instance pair).
        integrator = _StubIntegrator()
        precond.set_assembler(integrator.assemble_block_jacobi)
        assert precond._assembler == integrator.assemble_block_jacobi
        assert precond._assembler.__self__ is integrator
        assert precond._assembler.__func__ is _StubIntegrator.assemble_block_jacobi

    def test_factory_newtonkrylov_receives_preconditioner_from_solverSet(self):
        """The preconditioner instance must reach NewtonKrylov.preconditioner."""
        cfg = MechanicalSolverConfig(type="newton_krylov", preconditioner="block_jacobi")
        mech_layout = _make_mechanical_layout(nnodes=8, dim=3)
        nonlin_layout = _make_nonlin_layout(nnodes=8, dim=3)

        precond = _create_preconditioner(cfg, mech_layout, ti_type=ti.f64)
        nk = _create_nonlinear_solver(cfg, nonlin_layout, ti_type=ti.f64, preconditioner=precond)

        assert isinstance(nk, NewtonKrylov)
        # Identity check, not just truthiness.
        assert nk.preconditioner is precond
        assert isinstance(nk.preconditioner, BlockJacobiPreconditioner)
        assert nk.preconditioner.B == 3

    def test_factory_newtonkrylov_receives_both_freq_strings(self):
        """Both tangent_update_freq and preconditioner_update_freq reach NK."""
        cfg = MechanicalSolverConfig(
            type="newton_krylov",
            preconditioner="block_jacobi",
            tangent_update_freq="per_newton",
            preconditioner_update_freq="every_N_iters:5",
        )
        mech_layout = _make_mechanical_layout(nnodes=8, dim=3)
        nonlin_layout = _make_nonlin_layout(nnodes=8, dim=3)
        precond = _create_preconditioner(cfg, mech_layout, ti_type=ti.f64)
        nk = _create_nonlinear_solver(cfg, nonlin_layout, ti_type=ti.f64, preconditioner=precond)

        assert nk.tangent_update_freq == "per_newton"
        assert nk.preconditioner_update_freq == "every_N_iters:5"

    # -----------------------------------------------------------------------
    # Factory: 'none' and back-compat paths
    # -----------------------------------------------------------------------

    def test_factory_smoke_test_preconditioner_none_yields_none_in_nk(self):
        """preconditioner='none' yields None on both SolverSet.preconditioner and NK."""
        cfg = MechanicalSolverConfig(type="newton_krylov", preconditioner="none")
        mech_layout = _make_mechanical_layout(nnodes=8, dim=3)
        nonlin_layout = _make_nonlin_layout(nnodes=8, dim=3)

        precond = _create_preconditioner(cfg, mech_layout, ti_type=ti.f64)
        assert precond is None

        nk = _create_nonlinear_solver(cfg, nonlin_layout, ti_type=ti.f64, preconditioner=precond)
        assert nk.preconditioner is None

    def test_factory_backward_compat_absent_preconditioner_key(self):
        """Absent preconditioner key → 'diagonal' default → sentinel (no real precond on NK)."""
        # No preconditioner key → defaults to "diagonal"
        cfg = MechanicalSolverConfig(type="newton_krylov")
        assert cfg.preconditioner == "diagonal"

        mech_layout = _make_mechanical_layout(nnodes=8, dim=3)
        nonlin_layout = _make_nonlin_layout(nnodes=8, dim=3)
        precond = _create_preconditioner(cfg, mech_layout, ti_type=ti.f64)
        # Sentinel preserved on SolverSet for back-compat.
        assert precond == "diagonal_pending"

        nk = _create_nonlinear_solver(cfg, nonlin_layout, ti_type=ti.f64, preconditioner=precond)
        # NK must not see the sentinel string — the integrator-internal
        # Precon_Ku path is independent of NK's PreconditionerBase slot.
        assert nk.preconditioner is None


_NELM = 2


_NVERTS = 8


_NNODES = 12


_NDOF_E = _NVERTS * 3  # 24


_ICON_NP = np.array(
    [
        [0, 1, 2, 3, 4, 5, 6, 7],
        [4, 5, 6, 7, 8, 9, 10, 11],
    ],
    dtype=np.int32,
)


def _make_sim(k_np: np.ndarray) -> SimpleNamespace:
    """Create a minimal Sim stub with Ktangent, ICON, NELM, nverts."""
    Ktangent = ti.field(dtype=ti.f64, shape=k_np.shape)
    Ktangent.from_numpy(k_np)

    ICON = ti.field(dtype=ti.i32, shape=_ICON_NP.shape)
    ICON.from_numpy(_ICON_NP)

    sim = SimpleNamespace(
        Ktangent=Ktangent,
        ICON=ICON,
        NELM=_NELM,
        nverts=_NVERTS,
        dim=3,
        default_fp=ti.f64,
    )
    return sim


def _make_k_np() -> np.ndarray:
    """Deterministic synthetic Ktangent: block (e, i) = (e+1)*(i+1)*I_3."""
    k_np = np.zeros((_NELM, _NDOF_E, _NDOF_E), dtype=np.float64)
    for e in range(_NELM):
        for i in range(_NVERTS):
            val = float((e + 1) * (i + 1))
            for c in range(3):
                k_np[e, 3 * i + c, 3 * i + c] = val
    return k_np


def _make_d_3d() -> ti.MatrixField:
    """Allocate a zero'd per-node 3×3 Matrix.field for _NNODES nodes."""
    d = ti.Matrix.field(3, 3, dtype=ti.f64, shape=(_NNODES,))
    d.fill(0.0)
    return d


def _python_reference(k_np: np.ndarray, icon_np: np.ndarray, nnodes: int) -> np.ndarray:
    """Hand-rolled Python reference: scatter 3x3 diagonal blocks.

    Returns a (nnodes, 3, 3) ndarray.
    """
    D_ref = np.zeros((nnodes, 3, 3), dtype=np.float64)
    nelm, nverts = icon_np.shape
    for e in range(nelm):
        for i in range(nverts):
            node = icon_np[e, i]
            for c1 in range(3):
                for c2 in range(3):
                    D_ref[node, c1, c2] += k_np[e, 3 * i + c1, 3 * i + c2]
    return D_ref


def _make_elastic_integrator(sim):
    return ElasticIntegrator(sim)


def _make_plastic_integrator(sim):
    return PlasticIntegrator(sim)


def _make_pf_plastic_integrator(sim):
    # PFIntegratorBase.__init__ accesses Sim.Constit.PFtype — provide a stub
    constit_stub = SimpleNamespace(PFtype="AT2")
    sim.Constit = constit_stub
    # The PF integrator binds its nodal fields and element at construction; block-Jacobi
    # never reads them.
    for name in ("Phi", "dPhi", "Force_phi", "KPF", "PF_PreC", "element"):
        setattr(sim, name, None)
    return PFPlasticIntegrator(sim)


def _make_vpf_integrator(sim):
    return VPFIntegrator(sim)


class TestIntegratorBlockJacobiWrappers:
    """assemble_block_jacobi wrappers on the four mechanical FE integrators."""

    # -----------------------------------------------------------------------
    # Caller-zeros-D contract — wrapper must NOT pre-zero D
    # -----------------------------------------------------------------------

    @pytest.mark.taichi
    def test_wrapper_does_not_pre_zero_D(self):
        """assemble_block_jacobi(D) only scatters (atomic_add) — it does NOT zero D."""
        k_np = _make_k_np()
        sim = _make_sim(k_np)
        integrator = _make_elastic_integrator(sim)

        # Sentinel: 1e6 * I_3 at every node — large enough that any silent
        # zero would be obvious; structured so the diagonal vs off-diagonal
        # contributions are independently checkable.
        sentinel_diag = 1.0e6
        D = ti.Matrix.field(3, 3, dtype=ti.f64, shape=(_NNODES,))

        @ti.kernel
        def _fill_sentinel():
            for n in range(_NNODES):
                for c1 in ti.static(range(3)):
                    for c2 in ti.static(range(3)):
                        D[n][c1, c2] = sentinel_diag if c1 == c2 else 0.0

        _fill_sentinel()

        # Call the wrapper. If it zeroes D first, the sentinel is wiped.
        integrator.assemble_block_jacobi(D)

        d_np = D.to_numpy()  # shape (NNODES, 3, 3)
        scattered = _python_reference(k_np, _ICON_NP, _NNODES)
        expected = scattered.copy()
        # Add the sentinel back on the diagonal (3 entries per node).
        for n in range(_NNODES):
            for c in range(3):
                expected[n, c, c] += sentinel_diag

        np.testing.assert_allclose(
            d_np,
            expected,
            atol=1e-9,  # 1e6 magnitude → ~1e-9 relative.
            rtol=1e-12,
            err_msg=(
                "assemble_block_jacobi must not pre-zero D. The sentinel "
                "1e6*I_3 was wiped — check that the wrapper only delegates to "
                "the scatter util and does not introduce a fill/zero step."
            ),
        )

    # -----------------------------------------------------------------------
    # Cross-integrator parity — all 4 produce identical D given same Ktangent
    # -----------------------------------------------------------------------

    @pytest.mark.taichi
    def test_all_four_integrators_produce_same_block_jacobi_given_same_ktangent(self):
        """On the same HEX8 mesh with identical Sim.Ktangent + ICON, all four mechanical integrators produce the same nodal-block diagonal when calling their respective .assemble_block_jacobi(D) methods."""
        k_np = _make_k_np()

        results = {}
        for name, factory in [
            ("elastic", _make_elastic_integrator),
            ("plastic", _make_plastic_integrator),
            ("pf_plastic", _make_pf_plastic_integrator),
            ("vpf", _make_vpf_integrator),
        ]:
            sim = _make_sim(k_np)
            integrator = factory(sim)
            D = _make_d_3d()
            integrator.assemble_block_jacobi(D)
            results[name] = D.to_numpy().copy()

        ref = results["elastic"]
        for name in ("plastic", "pf_plastic", "vpf"):
            np.testing.assert_allclose(
                results[name],
                ref,
                atol=1e-14,
                err_msg=f"{name} D differs from elastic reference",
            )

    # -----------------------------------------------------------------------
    # Parity with Python reference
    # -----------------------------------------------------------------------

    @pytest.mark.taichi
    def test_block_jacobi_parity_with_ktangent_diagonal_reference(self):
        """On a small HEX8 mesh with single material state, the assembled block-Jacobi D[node] matches the corresponding diagonal sub-blocks from the hand-rolled Python reference (dense assembly from Ktangent + ICON)."""
        # Use a dense random Ktangent so off-diagonal entries are non-zero
        # but we only read the 3x3 diagonal sub-blocks — the test is
        # designed to verify that ONLY diagonal blocks are extracted.
        rng = np.random.default_rng(2024)
        k_np = rng.random((_NELM, _NDOF_E, _NDOF_E))

        sim = _make_sim(k_np)
        integrator = _make_elastic_integrator(sim)

        D = _make_d_3d()
        integrator.assemble_block_jacobi(D)
        d_np = D.to_numpy()

        D_ref = _python_reference(k_np, _ICON_NP, _NNODES)

        np.testing.assert_allclose(
            d_np,
            D_ref,
            rtol=1e-12,
            err_msg="block_jacobi output does not match Python reference",
        )
