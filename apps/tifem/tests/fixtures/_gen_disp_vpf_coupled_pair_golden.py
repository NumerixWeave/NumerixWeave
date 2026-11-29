"""Regenerate ``disp_vpf_coupled_pair_golden.npz`` (``MechanicalVPFIntegrator`` single-mode snapshot).

Runs ``MechanicalVPFIntegrator.Calc_Inner_Force`` with the default
``_coupled_pf=False`` on a fixed single-HEX8 state and saves ``Force`` /
``Stress``; the consuming test rebuilds the same state and compares.

Fixture spec (also recorded in the .npz metadata arrays):
    - Single HEX8 unit cube, 8 nodes, 8 Gauss points (standard 2x2x2)
    - K = 80e9, mu = 30e9 (steel-like) → E = 200e9, nu = 0.25
    - Plasticity: PowerLawSimp Sy0 = 1e15 (effectively pure elastic
      predictor; the CPP exits without yielding so d_s/d_t multiply the
      degradation factor on the elastic response)
    - PF params: AT2 (xi=1.0), Gc = 2700, ell = 0.01, kappa = 1e-6
    - Damage type: coupled (so both has_asb and has_spall = True)
    - Stress0 at GP[0,:] = [100e6, -50e6, 20e6, 10e6, -5e6, 15e6] (Voigt)
    - Strain0 at GP[0,:] = [1e-3, 2e-3, 1.5e-3, 0.5e-3, -0.3e-3, 0.2e-3]
    - PEEQ / El_Temp / EPrate = 0 (no plastic history)
    - dt = 1e-7
    - Displacement = small linear ramp (so total_strain - Strain0 ≠ 0)
    - Phi = 0.1 at every node (uniform, non-trivial damage)

Small-strain formulation (the TL path needs factory-wired archives).
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import taichi as ti

from tifem.Sim_managers.time_step import SimTimeStep

# Fixture constants — keep in sync with the test recreation in
# test_disp_vpf_coupled.py.
_K_BULK = 80e9
_MU_SHEAR = 30e9
_E = 9.0 * _K_BULK * _MU_SHEAR / (3.0 * _K_BULK + _MU_SHEAR)
_NU = (3.0 * _K_BULK - 2.0 * _MU_SHEAR) / (2.0 * (3.0 * _K_BULK + _MU_SHEAR))
_STRESS0_VOIGT = np.array([100e6, -50e6, 20e6, 10e6, -5e6, 15e6], dtype=np.float64)
_STRAIN0_VOIGT = np.array([1e-3, 2e-3, 1.5e-3, 0.5e-3, -0.3e-3, 0.2e-3], dtype=np.float64)
_PHI_UNIFORM = 0.1
_DT = 1e-7
# Small linear-ramp displacement field: u_i = 1e-4 * (x_i + 0.5*y_i + 0.25*z_i)
# in each direction. Yields a non-trivial small_strain increment.
_U_SCALE = 1e-4

_PF_PARAMS_NORMALIZED = {
    "Gc": 2700.0,
    "ell": 0.01,
    "kappa": 1e-6,
    "xi": 1.0,
    "m": 2.0,
    "a1": 1.0,
    "a2": 0.0,
    "a3": 0.0,
    "eta_d": 0.0,
}


def build_mock_sim():
    """Build a single-HEX8 MockSim wired to a real EVP_Uni.constitutive_model."""
    from ticonstit.EVP_Uni import constitutive_model as EVPUni
    from ticonstit.PFF.decomposition_adapter import COUPLED
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
    from ticonstit.PFF.UniPF_Frac import UniPF_Frac
    from ticonstit.Stress_models import SM_factory
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic
    from tifem.Elements.Element_class_TL import Element
    from tifem.Ref_elements.HEX8 import Hexahedron8R

    # Build pf_models for "coupled" Damage_type per Mat_Obj_builder lines 118-150.
    decomp_asb = COUPLED(StrainEnergyDecomposition(ti_type=ti.f64), drive_mode="dev")
    decomp_spall = COUPLED(StrainEnergyDecomposition(ti_type=ti.f64), drive_mode="vol+")
    pf_asb = UniPF_Frac(
        _PF_PARAMS_NORMALIZED,
        decomp_adapter=decomp_asb,
        drive_mode="dev",
        ti_type=ti.f64,
    )
    pf_spall = UniPF_Frac(
        _PF_PARAMS_NORMALIZED,
        decomp_adapter=decomp_spall,
        drive_mode="vol+",
        ti_type=ti.f64,
    )
    pf_models = [pf_asb, pf_spall]

    # Minimal materials dict for SM_factory. Pure-elastic-via-PowerLawSimp
    # with a huge Sy0 keeps the return-mapping in the elastic branch so the
    # stress update is deterministic and dominated by the d_s/d_t-degraded
    # elastic predictor.
    material = {
        "id": 0,
        "type": "PowerLawSimp",
        "Elastic": {"E": _E, "nu": _NU, "rho": 7800.0},
        # sigma0 = 1e15 keeps the CPP in the elastic branch — yield never
        # trips on this state, so d_s/d_t multiply the elastic stress only
        # and the golden is deterministic.
        "Plastic": {"sigma0": 1e15, "K": 0.0, "n": 1.0},
        "Thermal": {"specific_heat": 477.0, "QT_factor": 0.9},
    }
    MaterialModel = SM_factory.StressModel(
        material,
        ElasticIsotropic,
        ThermalIsotropic,
        PowerLawSimp,
        PF_model=pf_models,
        EOS=None,
        ti_type=ti.f64,
    )
    constit = EVPUni(MaterialModel, is_eng=2, ti_type=ti.f64)

    @ti.data_oriented
    class MockSim(SimTimeStep):
        def __init__(self):
            self.dim = 3
            self.NELM = 1
            self.Nnodes = 8
            self.nverts = 8
            self.default_fp = ti.f64
            self.dt = _DT

            self.ref_element = Hexahedron8R(reducedI=False)
            self.element = Element(self.ref_element)
            nGP = self.element.nGP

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

            # PF nodal field
            self.Phi = ti.field(ti.f64, shape=(self.Nnodes,))
            self.Phi.fill(_PHI_UNIFORM)

            # Displacement (3-vector per node).
            self.Displacement = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            disp_np = np.zeros((self.Nnodes, 3), dtype=np.float64)
            for n in range(self.Nnodes):
                x, y, z = coords[n]
                disp_np[n, 0] = _U_SCALE * (x + 0.5 * y + 0.25 * z)
                disp_np[n, 1] = _U_SCALE * (0.5 * x + y + 0.25 * z)
                disp_np[n, 2] = _U_SCALE * (0.25 * x + 0.25 * y + z)
            self.Displacement.from_numpy(disp_np)

            # Internal force (output).
            self.Force = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Force.fill(0.0)

            # GP stress / strain / state fields.
            self.Stress = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Stress0 = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            # Effective-stress state the PF return carries (the seeded Stress0 is intact).
            self.Stress_eff = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Stress_eff0 = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Strain = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Strain0 = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.PEEQ = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.El_Temp = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.EPrate = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.Stress.fill(0.0)
            self.Strain.fill(0.0)
            self.PEEQ.fill(0.0)
            self.EPrate.fill(0.0)
            for e in range(self.NELM):
                for g in range(nGP):
                    self.Stress0[e, g] = ti.Vector(_STRESS0_VOIGT.tolist())
                    self.Stress_eff0[e, g] = ti.Vector(_STRESS0_VOIGT.tolist())
                    self.Strain0[e, g] = ti.Vector(_STRAIN0_VOIGT.tolist())
                    self.El_Temp[e, g] = 300.0

            # Reference volume per GP (unit cube => 1.0 weight-less; the
            # element's GP weight is multiplied in Domain_B_Tensor_voigt).
            self.Vol0 = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.Vol0.fill(1.0)

            # Constitutive object (real EVP_Uni instance with PF_ASB / PF_Spall).
            self.Constit = constit

        @ti.func
        def get_el_pos(self, element):
            res = ti.Matrix.zero(ti.f64, 8, 3)
            for i in range(8):
                res[i, 0] = self.Nodes_xyz_global[i][0]
                res[i, 1] = self.Nodes_xyz_global[i][1]
                res[i, 2] = self.Nodes_xyz_global[i][2]
            return res

        @ti.func
        def getU(self, element):
            res = ti.Matrix.zero(ti.f64, 8, 3)
            for i in range(8):
                for c in ti.static(range(3)):
                    res[i, c] = self.Displacement[self.ICON[element, i]][c]
            return res

        @ti.func
        def map_scalar_node_to_elem(self, element, field):
            res = ti.Vector.zero(ti.f64, 8)
            for i in range(8):
                res[i] = field[self.ICON[element, i]]
            return res

    return MockSim()


def main():
    from tifem.FE_integrators.FE_integrator_Disp_VPF import MechanicalVPFIntegrator

    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    sim = build_mock_sim()
    integrator = MechanicalVPFIntegrator(sim)
    # Confirm small-strain default.
    assert integrator._formulation == "small_strain"

    integrator.Calc_Inner_Force()

    force = sim.Force.to_numpy().copy()
    stress = sim.Stress.to_numpy().copy()
    strain = sim.Strain.to_numpy().copy()

    out = Path(__file__).parent / "disp_vpf_coupled_pair_golden.npz"
    np.savez(
        out,
        force=force,
        stress=stress,
        strain=strain,
        # Metadata arrays for self-describing fixture.
        meta_K=np.array([_K_BULK], dtype=np.float64),
        meta_mu=np.array([_MU_SHEAR], dtype=np.float64),
        meta_E=np.array([_E], dtype=np.float64),
        meta_nu=np.array([_NU], dtype=np.float64),
        meta_stress0=_STRESS0_VOIGT,
        meta_strain0=_STRAIN0_VOIGT,
        meta_phi=np.array([_PHI_UNIFORM], dtype=np.float64),
        meta_dt=np.array([_DT], dtype=np.float64),
        meta_u_scale=np.array([_U_SCALE], dtype=np.float64),
        meta_nelm=np.array([sim.NELM], dtype=np.int32),
        meta_nnodes=np.array([sim.Nnodes], dtype=np.int32),
        meta_nverts=np.array([sim.nverts], dtype=np.int32),
        meta_ngp=np.array([sim.element.nGP], dtype=np.int32),
    )
    print(f"WROTE {out}")
    print(f"  Force:  shape={force.shape}, |max|={np.abs(force).max():.6e}")
    print(f"  Stress: shape={stress.shape}, |max|={np.abs(stress).max():.6e}")
    print(f"  Strain: shape={strain.shape}, |max|={np.abs(strain).max():.6e}")


if __name__ == "__main__":
    main()
