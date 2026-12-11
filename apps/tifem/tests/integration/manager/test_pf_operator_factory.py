"""``FEOperatorFactory`` phase-field integrators: drivers, field bindings and drive flags.

Single (spall/asb) and coupled modes build one or two PF integrators with the right field
bindings, ``_drive_*`` pairs, ``_coupled_pf`` and ``_uses_history``; per-driver residuals stay
isolated; damage_solver drives off instantaneous psi while history drives off max(psi, H).
"""

from __future__ import annotations

import gc
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tifem.Sim_managers.config.schema import (
    BCConfig,
    DamageConfig,
    DamageSolverConfig,
    ElasticParams,
    MaterialConfig,
    MechanicsConfig,
    MeshConfig,
    PhysicsConfig,
    SimConfig,
    SolverConfig,
    TimeConfig,
)
from tifem.Sim_managers.factories.operator_factory import FEOperatorFactory


# ---------------------------------------------------------------------------
# Config / sim helpers
# ---------------------------------------------------------------------------
def _base_material():
    return MaterialConfig(
        id=0,
        regions=[1],
        type="Elastic",
        Elastic=ElasticParams(E=210000, nu=0.3, rho=7850),
    )


def _make_vpf_config(
    pf_type: str = "spall",
    solver_approach: str = "history",
    initial_damage=None,
) -> SimConfig:
    """Build a vpf-routed SimConfig (explicit_dynamic + phase_field damage)."""
    mechanics = MechanicsConfig(enabled=True, analysis_type="explicit_dynamic")
    physics = PhysicsConfig(mechanics=mechanics)
    physics.damage = DamageConfig(
        enabled=True,
        model="phase_field",
        solver_approach=solver_approach,
        pf_type=pf_type,
        initial_damage=initial_damage,
    )
    solver_kwargs: dict = {}
    if solver_approach == "damage_solver":
        solver_kwargs["damage"] = DamageSolverConfig()

    return SimConfig(
        name="operator_factory_coupled",
        mesh=MeshConfig(file="test.inp", element_type="hex8"),
        physics=physics,
        materials=[_base_material()],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(time=TimeConfig(total=1.0, dt=0.01), **solver_kwargs),
    )


def _make_sim_mock() -> MagicMock:
    """Build a sim mock exposing the Taichi-field attributes the factory binds.

    Each ``sim.<Field>`` is a distinct ``MagicMock`` so identity (``is``)
    checks in the tests confirm the factory wired the correct
    triplet onto each PF integrator instance.
    """
    sim = MagicMock()
    sim.Nnodes = 100
    # Field attributes the factory reads. Using bare MagicMock instances
    # gives us a unique identity per field — perfect for ``is sim.Phi``
    # assertions. The PhaseFieldOperatorPartial constructor calls
    # ``_make_field_like_force(sim.Force_phi)`` which falls back to None
    # for non-Taichi fields, so this stays in the mock-path.
    for name in (
        "Phi",
        "dPhi",
        "Phi0",
        "Force_phi",
        "KPF",
        "PF_GlobalDiag",
        "History",
        "Phi_shear",
        "dPhi_shear",
        "Phi0_shear",
        "Force_phi_shear",
        "KPF_shear",
        "PF_GlobalDiag_shear",
        "History_shear",
    ):
        setattr(sim, name, MagicMock(name=f"sim.{name}"))
    # The factory rebuilds the integrator's PFDamageCoupling from ``sim.Constit`` and reads its
    # closure name and PF flags. A bare MagicMock would hand back mock objects for those, which
    # the real brick cannot resolve, so supply a constitutive stand-in with plain values.
    sim.Constit = SimpleNamespace(deviatoric_spall_closure="none")
    return sim


def _patch_integrators():
    """Patch _import_integrator to return a fresh-instance MagicMock class.

    Each ``cls(sim)`` call returns a distinct ``MagicMock()`` instance so
    the factory's ``pf_int_spall`` and ``pf_int_shear`` end up as distinct
    objects (mirroring real ``ViscoplasticPFIntegrator(sim)`` instances).
    Also patches ``MechanicalVPFIntegrator`` since the vpf branch imports
    it lazily inside the function.
    """
    mech_patch = patch(
        "tifem.FE_integrators.FE_integrator_Disp_VPF.MechanicalVPFIntegrator",
        side_effect=lambda sim: MagicMock(name="mech_integrator"),
    )
    pf_patch = patch(
        "tifem.Sim_managers.factories.operator_factory._import_integrator",
        return_value=MagicMock(side_effect=lambda sim: MagicMock(name="pf_integrator")),
    )
    return mech_patch, pf_patch


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestOperatorFactoryCoupled:
    """Two-PF-integrator factory build and _coupled_pf threading."""

    # =========================================================================
    # Single-mode behavior (backward compatibility)
    # =========================================================================

    # =========================================================================
    # Coupled-mode two distinct operators
    # =========================================================================

    # =========================================================================
    # mech_integrator._coupled_pf flag
    # =========================================================================

    # =========================================================================
    # _uses_history flag threading
    # =========================================================================

    @pytest.mark.parametrize(
        "solver_approach,initial_damage,expected_uses_history",
        [
            ("history", None, True),
            (
                "history",
                [
                    {
                        "type": "gaussian",
                        "centers": [[0.0, 0.0, 0.0]],
                        "decay_rates": [0.1, 0.1, 0.1],
                        "cutoff_distances": [0.5, 0.5, 0.5],
                    }
                ],
                True,
            ),
            ("damage_solver", None, False),
            (
                "damage_solver",
                [
                    {
                        "type": "gaussian",
                        "centers": [[0.0, 0.0, 0.0]],
                        "decay_rates": [0.1, 0.1, 0.1],
                        "cutoff_distances": [0.5, 0.5, 0.5],
                    }
                ],
                True,
            ),
        ],
    )
    def test_uses_history_threaded_from_solver_approach_and_initial_damage(
        self, solver_approach, initial_damage, expected_uses_history
    ):
        """``_uses_history`` follows solver_approach and initial damage."""
        config = _make_vpf_config(
            pf_type="coupled",
            solver_approach=solver_approach,
            initial_damage=initial_damage,
        )
        sim = _make_sim_mock()
        mech_patch, pf_patch = _patch_integrators()
        with mech_patch, pf_patch:
            ops = FEOperatorFactory.create(config, sim)

        spall = ops["phase_field"].integrator
        shear = ops["phase_field_shear"].integrator

        assert spall._uses_history is expected_uses_history
        assert shear._uses_history is expected_uses_history
        assert type(spall._uses_history) is bool
        assert type(shear._uses_history) is bool

        # Companion contract: _f_hist must be None when _uses_history is
        # False, never a stale stub (would JIT-crash a kernel that gates
        # only on _uses_history but still indexes _f_hist).
        if expected_uses_history:
            assert spall._f_hist is sim.History
            assert shear._f_hist is sim.History_shear
        else:
            assert spall._f_hist is None
            assert shear._f_hist is None

    # =========================================================================
    # Flag-set-before-kernel contract
    # =========================================================================

    # =========================================================================
    # Parameterized factory test
    # =========================================================================

    @pytest.mark.parametrize(
        "pf_type,solver_approach",
        [
            ("spall", "history"),
            ("spall", "damage_solver"),
            ("asb", "history"),
            ("asb", "damage_solver"),
            ("coupled", "history"),
            ("coupled", "damage_solver"),
        ],
    )
    def test_per_driver_operator_factory_parameterized_over_pf_type_and_solver(
        self, pf_type, solver_approach
    ):
        """Factory test over {pf_type, solver_approach} checking operator keys and binding."""
        config = _make_vpf_config(pf_type=pf_type, solver_approach=solver_approach)
        sim = _make_sim_mock()
        mech_patch, pf_patch = _patch_integrators()
        with mech_patch, pf_patch:
            ops = FEOperatorFactory.create(config, sim)

        expected_coupled = pf_type == "coupled"
        expected_uses_history = solver_approach == "history"

        # Operator key set.
        assert "mechanical" in ops
        assert "phase_field" in ops
        assert ("phase_field_shear" in ops) is expected_coupled

        # mech_integrator._coupled_pf threaded.
        assert ops["mechanical"].integrator._coupled_pf is expected_coupled

        # Spall PF integrator binding fingerprint.
        spall = ops["phase_field"].integrator
        assert spall._f_phi is sim.Phi
        assert spall._f_dphi is sim.dPhi
        assert spall._f_force is sim.Force_phi
        assert spall._f_kpf is sim.KPF
        assert spall._f_gdiag is sim.PF_GlobalDiag
        assert spall._uses_history is expected_uses_history
        assert spall._f_hist is (sim.History if expected_uses_history else None)
        # _drive_* flag pair depends on mode:
        #   - single (spall/asb): both True so baseline kernel branches stay live
        #   - coupled: spall integrator drives only the spall residual
        if expected_coupled:
            assert (spall._drive_spall, spall._drive_shear) == (True, False)
        else:
            assert (spall._drive_spall, spall._drive_shear) == (True, True)

        if expected_coupled:
            shear = ops["phase_field_shear"].integrator
            assert shear is not spall
            assert shear._f_phi is sim.Phi_shear
            assert shear._f_dphi is sim.dPhi_shear
            assert shear._f_force is sim.Force_phi_shear
            assert shear._f_kpf is sim.KPF_shear
            assert shear._f_gdiag is sim.PF_GlobalDiag_shear
            assert shear._uses_history is expected_uses_history
            assert shear._f_hist is (sim.History_shear if expected_uses_history else None)
            assert (shear._drive_spall, shear._drive_shear) == (False, True)

    # =========================================================================
    # Per-driver residual isolation
    # =========================================================================

    def test_per_driver_residual_isolation_under_coupled_config(self):
        """Per-driver residual isolation: spall op routes through spall integrator only."""
        config = _make_vpf_config(pf_type="coupled")
        sim = _make_sim_mock()
        mech_patch, pf_patch = _patch_integrators()
        with mech_patch, pf_patch:
            ops = FEOperatorFactory.create(config, sim)

        op_spall = ops["phase_field"]
        op_shear = ops["phase_field_shear"]
        spall_int = op_spall.integrator
        shear_int = op_shear.integrator

        # Drive each operator's assemble_residual and verify the call
        # lands on the bound integrator's PF_R — not the other one's.
        op_spall.assemble_residual(None, None, None)
        spall_int.PF_R.assert_called_once()
        shear_int.PF_R.assert_not_called()

        # Reset between calls so the second assertion is clean.
        spall_int.PF_R.reset_mock()
        shear_int.PF_R.reset_mock()

        op_shear.assemble_residual(None, None, None)
        shear_int.PF_R.assert_called_once()
        spall_int.PF_R.assert_not_called()

        # Same isolation for update_operator -> PF_K.
        spall_int.PF_K.reset_mock()
        shear_int.PF_K.reset_mock()
        op_spall.update_operator(None)
        spall_int.PF_K.assert_called_once()
        shear_int.PF_K.assert_not_called()

        spall_int.PF_K.reset_mock()
        shear_int.PF_K.reset_mock()
        op_shear.update_operator(None)
        shear_int.PF_K.assert_called_once()
        spall_int.PF_K.assert_not_called()


# ---------------------------------------------------------------------------
# Shared fixtures / builders for the residual cases
# ---------------------------------------------------------------------------
# Material moduli (consistent K, mu); kept order-1 so the driving energy and
# the geometric dissipation term are comparable in magnitude.
_K_BULK = 1.0


_MU_SHEAR = 1.0


# Deviatoric stress magnitude chosen so psi_instant is LOW relative to History.
_SIGMA_DEV = 0.2  # uniaxial-ish deviatoric component (Voigt slot 0)


_HISTORY_HIGH = 100.0


# PF model parameters. xi=1.0 selects the AT1 crack geometric function
# (xi=0 is AT2/Miehe, xi=2 is Wu PF-CZM).
_PF_PARAMS = {
    "Gc": 1.0,
    "ell": 0.1,
    "a2": 0.0,
    "kappa": 1e-6,
    "xi": 1.0,
    "m": 2.0,
    "a1": 1.0,
}


def _fresh_taichi(ti):
    """Reset+reinit Taichi so this test owns a clean field program.

    The session-scoped ``taichi_initialized`` fixture leaves materialized
    kernels/fields from prior tests; creating new fields afterwards raises
    ``Cannot create field``. Per the conftest contract, a test that needs
    fresh fields must ``ti.reset()`` then ``ti.init()`` first.
    """
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


def _build_integrator(ti, drive_off_history: bool):
    """Build a single-HEX8 PF integrator on a MockSim with a real ASB adapter.

    Returns (integrator, sim). The integrator's ``_pf_use_instant_drive`` is
    set to ``drive_off_history`` BEFORE PF_R/PF_K are JIT-compiled (first call).
    """
    from ticonstit.PFF.decomposition_adapter import ASB
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
    from ticonstit.PFF.UniPF_Frac import UniPF_Frac
    from tifem.Elements.Element_class_TL import Element
    from tifem.FE_integrators.FE_integrator_Vpf import ViscoplasticPFIntegrator
    from tifem.Ref_elements.HEX8 import Hexahedron8R

    @ti.data_oriented
    class MockSim:
        def __init__(self):
            self.dim = 3
            self.NELM = 1
            self.Nnodes = 8
            self.nverts = 8
            self.default_fp = ti.f64

            self.ref_element = Hexahedron8R(reducedI=False)
            self.element = Element(self.ref_element)
            nGP = self.element.nGP

            # Geometry: unit cube.
            coords = np.array(
                [
                    [0, 0, 0],
                    [1, 0, 0],
                    [1, 1, 0],
                    [0, 1, 0],
                    [0, 0, 1],
                    [1, 0, 1],
                    [1, 1, 1],
                    [0, 1, 1],
                ],
                dtype=np.float64,
            )
            self.Nodes_xyz_global = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Nodes_xyz_global.from_numpy(coords)

            self.ICON = ti.field(ti.i32, shape=(self.NELM, self.nverts))
            self.ICON.from_numpy(
                np.arange(self.Nnodes, dtype=np.int32).reshape(self.NELM, self.nverts)
            )

            # Phase-field fields. Phi = dPhi = 0 -> evaluate at d = 0.
            self.Phi = ti.field(ti.f64, shape=(self.Nnodes,))
            self.dPhi = ti.field(ti.f64, shape=(self.Nnodes,))
            self.Force_phi = ti.field(ti.f64, shape=(self.Nnodes,))
            self.Phi.fill(0.0)
            self.dPhi.fill(0.0)
            self.Force_phi.fill(0.0)

            # Driving-state fields.
            self.Stress = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Strain = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.History = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.Stress.fill(0.0)
            self.Strain.fill(0.0)
            # Deviatoric stress in slot 0 -> nonzero deviatoric energy.
            for e in range(self.NELM):
                for g in range(nGP):
                    self.Stress[e, g][0] = _SIGMA_DEV
                    self.History[e, g] = _HISTORY_HIGH

            self.Vol0 = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.Vol0.fill(1.0)

            # Per-material moduli; single material -> index 0.
            self.K_by_mat = ti.field(ti.f64, shape=(1,))
            self.mu_by_mat = ti.field(ti.f64, shape=(1,))
            self.K_by_mat[0] = _K_BULK
            self.mu_by_mat[0] = _MU_SHEAR
            self.mat_id_ti = ti.field(ti.i32, shape=(self.NELM,))
            self.mat_id_ti.fill(0)

            # PF stiffness scratch (needed by PF_K).
            self.KPF = ti.field(ti.f64, shape=(self.NELM, self.nverts, self.nverts))

            # Constit with a real ASB adapter (production psi_drive code).
            decomp = StrainEnergyDecomposition()
            asb_adapter = ASB(decomp)
            pf_asb = UniPF_Frac(_PF_PARAMS, asb_adapter, drive_mode="dev")

            self.Constit = SimpleNamespace(
                PFtype="AT2",
                has_asb=True,
                has_spall=False,
                PF_ASB=pf_asb,
                PF_Spall=None,
            )

        @ti.func
        def get_el_pos(self, element):
            res = ti.Matrix.zero(ti.f64, 8, 3)
            for i in range(8):
                res[i, 0] = self.Nodes_xyz_global[i][0]
                res[i, 1] = self.Nodes_xyz_global[i][1]
                res[i, 2] = self.Nodes_xyz_global[i][2]
            return res

        @ti.func
        def map_scalar_node_to_elem(self, element, field):
            res = ti.Vector.zero(ti.f64, 8)
            for i in range(8):
                res[i] = field[self.ICON[element, i]]
            return res

    sim = MockSim()
    integrator = ViscoplasticPFIntegrator(sim)
    # CRITICAL: set the compile-time flag before the first PF_R call (JIT).
    integrator._pf_use_instant_drive = drive_off_history
    return integrator, sim


def _expected_force_phi(ti, sim, H_value):
    """Recompute Force_phi independently using a *given* driving force H.

    Mirrors PF_R's assembly math (R1 = a0 + s0, R2 = k0; Phi == 0 so
    gradPhi == 0 and the R2 term vanishes) using the real phase_coeffs at
    d = 0, scattered through the element shape-function integrator. This is
    an independent oracle: it never touches psi_drive, so matching it proves
    which driving force the kernel used.
    """
    pf = sim.Constit.PF_ASB
    out = ti.field(ti.f64, shape=(sim.Nnodes,))
    H_fld = ti.field(ti.f64, shape=(1,))
    out.fill(0.0)
    H_fld[0] = float(H_value)

    @ti.kernel
    def _assemble():
        ti.loop_config(block_dim=256)
        for element in ti.ndrange(sim.NELM):
            Rpf_op = sim.element.Nvec(0.0)
            Nodes_xyz = sim.get_el_pos(element)
            PhiVec = sim.map_scalar_node_to_elem(element, sim.Phi) + sim.map_scalar_node_to_elem(
                element, sim.dPhi
            )
            H = H_fld[0]
            for GPi in ti.ndrange(sim.element.nGP):
                PhiGP = sim.element.val_at_GP(GPi, PhiVec)
                a0, k0, s0 = pf.phase_coeffs(PhiGP, H)
                R1 = a0 + s0
                gradPhi = sim.element.valGrad_at_GP(GPi, Nodes_xyz, PhiVec)
                Rpf_op += sim.element.Domain_SF_GScalar(
                    GPi, R1, sim.Vol0[element, GPi]
                ) + sim.element.Domain_Grad_GVec(GPi, k0 * gradPhi, Nodes_xyz)
            for i in range(sim.nverts):
                node = sim.ICON[element, i]
                ti.atomic_add(out[node], Rpf_op[i])

    _assemble()
    return out.to_numpy()


def _psi_instant(ti, sim):
    """Evaluate the real instantaneous deviatoric driving energy for the GP stress."""
    out = ti.field(ti.f64, shape=(1,))

    @ti.kernel
    def _eval():
        sigma = sim.Stress[0, 0]
        # Production path: ASB.psi_drive_instant(K, mu, sigma, J=1.0) returns
        # the raw deviatoric driving energy with no history max.
        out[0] = sim.Constit.PF_ASB.psi_drive_instant(_K_BULK, _MU_SHEAR, sigma, 1.0)

    _eval()
    return float(out.to_numpy()[0])


class TestPfInstantaneousPsiDrive:
    """Instantaneous-psi driving and the operator-factory flag wiring."""

    def test_damage_solver_residual_uses_instantaneous_psi(self, taichi_initialized):
        """damage_solver mode: History high but instantaneous psi low -> residual reflects low psi."""
        ti = taichi_initialized
        if ti is None:
            pytest.skip("Taichi not available")
        _fresh_taichi(ti)

        integrator, sim = _build_integrator(ti, drive_off_history=True)

        # Sanity: instantaneous psi must be well below History so the two
        # oracles are numerically distinguishable.
        psi = _psi_instant(ti, sim)
        assert psi < _HISTORY_HIGH, f"test setup broken: psi={psi} not < {_HISTORY_HIGH}"

        sim.Force_phi.fill(0.0)
        integrator.PF_R()
        got = sim.Force_phi.to_numpy()

        expected_low = _expected_force_phi(ti, sim, psi)
        expected_high = _expected_force_phi(ti, sim, _HISTORY_HIGH)

        # Residual must track the LOW instantaneous psi, NOT max(psi, History).
        assert np.allclose(got, expected_low, rtol=1e-10, atol=1e-12), (
            f"damage_solver residual did not match instantaneous-psi oracle.\n"
            f"got={got[:3]} expected_low={expected_low[:3]}"
        )
        assert not np.allclose(got, expected_high, rtol=1e-6), (
            "damage_solver residual was clamped up to History (should not be)."
        )

    def test_history_mode_residual_uses_max_psi_history(self, taichi_initialized):
        """History mode: PF residual reflects max(psi, History) (unchanged behavior)."""
        ti = taichi_initialized
        if ti is None:
            pytest.skip("Taichi not available")
        _fresh_taichi(ti)

        integrator, sim = _build_integrator(ti, drive_off_history=False)

        psi = _psi_instant(ti, sim)
        assert psi < _HISTORY_HIGH

        sim.Force_phi.fill(0.0)
        integrator.PF_R()
        got = sim.Force_phi.to_numpy()

        expected_high = _expected_force_phi(ti, sim, _HISTORY_HIGH)  # max(psi, H)=H
        expected_low = _expected_force_phi(ti, sim, psi)

        # Residual must track max(psi, History) == History (high), NOT instant psi.
        assert np.allclose(got, expected_high, rtol=1e-10, atol=1e-12), (
            f"history residual did not match max(psi, History) oracle.\n"
            f"got={got[:3]} expected_high={expected_high[:3]}"
        )
        assert not np.allclose(got, expected_low, rtol=1e-6), (
            "history residual collapsed to instantaneous psi (should be clamped to History)."
        )

    def test_operator_factory_sets_drive_off_history_flag(self):
        """operator_factory sets integrator._pf_use_instant_drive True for damage_solver PFF, False for history."""

        class _StubIntegrator:
            # Mirrors PFIntegratorBase: class-level default False.
            _pf_use_instant_drive = False

            def __init__(self, sim):
                self.sim = sim

        def _make_config(solver_approach: str) -> SimConfig:
            mechanics = MechanicsConfig(enabled=True, analysis_type="quasi_static")
            physics = PhysicsConfig(mechanics=mechanics)
            physics.damage = DamageConfig(
                enabled=True, model="phase_field", solver_approach=solver_approach
            )
            solver_kwargs: dict = {}
            if solver_approach == "damage_solver":
                # schema requires solver.damage when solver_approach=='damage_solver'
                solver_kwargs["damage"] = DamageSolverConfig()
            return SimConfig(
                name="test",
                mesh={"file": "test.inp", "element_type": "hex8"},
                physics=physics,
                materials=[
                    MaterialConfig(
                        id=0,
                        regions=[1],
                        type="Elastic",
                        Elastic=ElasticParams(E=210000, nu=0.3, rho=7850),
                    )
                ],
                boundary_conditions=BCConfig(),
                solver=SolverConfig(time=TimeConfig(total=1.0, dt=0.01), **solver_kwargs),
            )

        # The factory wraps the integrator in PhaseFieldOperatorPartial /
        # MechanicalOperatorPartial; patch those to no-ops capturing the
        # integrator so we can read the flag the factory set on it.
        captured: dict = {}

        def _capture_pf(sim, integrator, *a, **k):
            captured["pf_integrator"] = integrator
            return MagicMock()

        with (
            patch(
                "tifem.Sim_managers.factories.operator_factory._import_integrator",
                return_value=_StubIntegrator,
            ),
            patch(
                "tifem.Sim_managers.factories.operator_factory.MechanicalOperatorPartial",
                side_effect=lambda *a, **k: MagicMock(),
            ),
            patch(
                "tifem.Sim_managers.factories.operator_factory.PhaseFieldOperatorPartial",
                side_effect=_capture_pf,
            ),
        ):
            # damage_solver -> flag True
            captured.clear()
            FEOperatorFactory.create(_make_config("damage_solver"), MagicMock())
            assert captured["pf_integrator"]._pf_use_instant_drive is True

            # history -> flag False
            captured.clear()
            FEOperatorFactory.create(_make_config("history"), MagicMock())
            assert captured["pf_integrator"]._pf_use_instant_drive is False
