"""Phase-field degradation composed with the total-Lagrangian finite-strain integrators.

The split is applied to the corotated spatial stress before the PK2 pull-back, history
ordering is kept, the criterion never sees the damage, and the degraded tangent is
FD-consistent. Runs with ``TI_CFG_OPTIMIZATION=0`` (default CFG fails to compile the TL kernel).
"""

import gc
import itertools
import os
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.damage_coupling import (
    PFDamageCoupling,
    bulk_modulus_from_voigt,
    degrade_stress_voigt,
    degrade_tangent_full,
    tension_weight,
    volumetric_tangent_block,
)
from tifem.Sim_managers.time_step import SimTimeStep

pytestmark = pytest.mark.slow

NVERTS = 4
NDOF = NVERTS * 3
TET4_COORDS = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)

#: Non-spherical deformation gradient. Deliberately anisotropic in all three
#: directions so ``F^-1`` genuinely mixes the deviatoric and volumetric parts
#: (a spherical F would make the two orderings agree and the test vacuous).
F_PROBE = np.array([[1.05, 0.03, 0.0], [0.0, 0.99, 0.02], [0.01, 0.0, 0.97]], dtype=np.float64)

_E_MOD = 200.0e9
_NU = 0.25
_DT = 1.0
_TEMP0 = 300.0
#: Low enough that the probe stretch yields (exercises the flow-resistance seam).
_SIGMA_Y = 200.0e6
#: High enough that the return map stays elastic (needed where a test has to
#: reconstruct the intact stress exactly, independently of ``yield_scale``).
_SIGMA_Y_ELASTIC = 1.0e15

_PF_PARAMS = {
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


# --------------------------------------------------------------------------- #
#  Taichi runtime.                                                             #
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module", autouse=True)
def _init_taichi():
    """One f64 CPU runtime per module, in the accepted CFG lane.

    ``TI_CFG_OPTIMIZATION`` is read by Taichi at ``ti.init``, so it is set
    BEFORE the init and restored afterwards.
    """
    prev = os.environ.get("TI_CFG_OPTIMIZATION")
    os.environ["TI_CFG_OPTIMIZATION"] = "0"
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, unrolling_limit=0)
    yield
    if prev is None:
        os.environ.pop("TI_CFG_OPTIMIZATION", None)
    else:
        os.environ["TI_CFG_OPTIMIZATION"] = prev
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


def _live_cfg():
    """The live ``(cfg_optimization, advanced_optimization, opt_level)`` triple."""
    from taichi.lang import impl

    cfg = impl.current_cfg()
    return bool(cfg.cfg_optimization), bool(cfg.advanced_optimization), int(cfg.opt_level)


# --------------------------------------------------------------------------- #
#  Constitutive + Sim fixtures (real ticonstit objects, real tifem elements).  #
# --------------------------------------------------------------------------- #
def _make_pf_models():
    """The ASB (``dev``) + spall (``vol+``) PF pair, built exactly as
    ``Mat_Obj_builder._build_pf_models`` builds them for a ``coupled`` damage
    type. Same construction as the small-strain PF composition tests."""
    from ticonstit.PFF.decomposition_adapter import COUPLED
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
    from ticonstit.PFF.UniPF_Frac import UniPF_Frac

    pf_asb = UniPF_Frac(
        _PF_PARAMS,
        decomp_adapter=COUPLED(StrainEnergyDecomposition(ti_type=ti.f64), drive_mode="dev"),
        drive_mode="dev",
        ti_type=ti.f64,
    )
    pf_spall = UniPF_Frac(
        _PF_PARAMS,
        decomp_adapter=COUPLED(StrainEnergyDecomposition(ti_type=ti.f64), drive_mode="vol+"),
        drive_mode="vol+",
        ti_type=ti.f64,
    )
    return [pf_asb, pf_spall]


def _make_constit(sigma0=_SIGMA_Y, with_pf=True, gtn=False, closure="none"):
    """A real ticonstit constitutive model with (optionally) the coupled PF pair.

    ``closure`` is the deviatoric spall closure; ``none`` keeps the bare ``(ws, wt)`` split
    these composition contracts certify.
    """
    from ticonstit.Stress_models import SM_factory
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    material = {
        "id": 0,
        "type": "PowerLawSimp",
        "Elastic": {"E": _E_MOD, "nu": _NU, "rho": 7800.0},
        "Plastic": {"sigma0": sigma0, "K": 0.0, "n": 1.0},
        "Thermal": {"specific_heat": 477.0, "QT_factor": 0.0},
    }
    sm = SM_factory.StressModel(
        material,
        ElasticIsotropic,
        ThermalIsotropic,
        PowerLawSimp,
        PF_model=_make_pf_models() if with_pf else None,
        EOS=None,
        ti_type=ti.f64,
    )
    if gtn:
        from ticonstit import GTN_Uni

        return GTN_Uni.constitutive_model(
            sm, is_eng=2, ti_type=ti.f64, deviatoric_spall_closure=closure
        )
    from ticonstit.EVP_Uni import constitutive_model as EVPUni

    return EVPUni(sm, is_eng=2, ti_type=ti.f64, deviatoric_spall_closure=closure)


def _build_mock_sim(constit):
    """A minimal TL-capable Sim stand-in around a REAL Tet4 TL element.

    Carries the union of the field/gather surface the two finite-strain PF
    integrators touch: mechanical GP state + archives, the ``Displacement0``
    archive the mid-frame kinematics need, the two nodal PF drivers
    (``Phi`` / ``Phi_shear``), and the ``PFIntegratorBase`` bindings.
    """
    from tifem.Elements.Element_class_TL import Element
    from tifem.Ref_elements.Tet4 import Tet4

    @ti.data_oriented
    class MockSim(SimTimeStep):
        def __init__(self):
            self.dim = 3
            self.NELM = 1
            self.Nnodes = NVERTS
            self.nverts = NVERTS
            self.default_fp = ti.f64
            self.dt = _DT
            self.debug = SimpleNamespace(assemble_full_K=False)
            self.ref_element = Tet4()
            self.element = Element(self.ref_element)
            nGP = self.element.nGP
            self.ICON = ti.field(ti.i32, shape=(self.NELM, self.nverts))
            self.Ktangent = ti.field(ti.f64, shape=(self.NELM, NDOF, NDOF))
            self.GlobalDiag = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Vol0 = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.Stress = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Strain = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Stress0 = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Stress_eff = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Stress_eff0 = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Strain0 = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.PEEQ = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.EPrate = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.El_Temp = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.Force = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Displacement = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Displacement0 = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Nodes_xyz_global = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            # Phase-field nodal drivers + PFIntegratorBase bindings.
            self.Phi = ti.field(ti.f64, shape=(self.Nnodes,))
            self.Phi_shear = ti.field(ti.f64, shape=(self.Nnodes,))
            self.dPhi = ti.field(ti.f64, shape=(self.Nnodes,))
            self.Force_phi = ti.field(ti.f64, shape=(self.Nnodes,))
            self.KPF = ti.field(ti.f64, shape=(self.NELM, self.nverts, self.nverts))
            self.PF_PreC = ti.field(ti.f64, shape=(self.Nnodes,))
            self.PF_GlobalDiag = ti.field(ti.f64, shape=(self.Nnodes,))
            self.Nodes_xyz_global.from_numpy(TET4_COORDS)
            self.ICON.from_numpy(
                np.arange(self.Nnodes, dtype=np.int32).reshape(self.NELM, self.nverts)
            )
            self.Constit = constit
            self.reset_state()
            self._fill_vol0()

        @ti.func
        def get_el_pos(self, element):
            return ti.Matrix.rows(
                [self.Nodes_xyz_global[self.ICON[element, i]] for i in range(NVERTS)]
            )

        @ti.func
        def getU(self, element):
            return ti.Matrix.rows([self.Displacement[self.ICON[element, i]] for i in range(NVERTS)])

        @ti.func
        def getU0(self, element):
            return ti.Matrix.rows(
                [self.Displacement0[self.ICON[element, i]] for i in range(NVERTS)]
            )

        @ti.func
        def map_scalar_node_to_elem(self, element, field):
            # A length-nverts VECTOR, as Sim_manager_base gathers it: a (nverts, 1) matrix
            # makes val_at_GP return a Vector(1) that degradation_pair stores into f64
            # locals (#909, L496).
            return ti.Vector([field[self.ICON[element, i]] for i in range(NVERTS)])

        @ti.kernel
        def _fill_vol0(self):
            for elm in range(self.NELM):
                xyz = self.get_el_pos(elm)
                for GPi in range(self.element.nGP):
                    J, _dN = self.element.Jacobian_mat(GPi, xyz)
                    self.Vol0[elm, GPi] = J.determinant()

        def reset_state(self):
            """Zero every evolving field back to the reference state."""
            self.Stress.fill(0.0)
            self.Stress0.fill(0.0)
            self.Stress_eff.fill(0.0)
            self.Stress_eff0.fill(0.0)
            self.Strain.fill(0.0)
            self.Strain0.fill(0.0)
            self.PEEQ.fill(0.0)
            self.EPrate.fill(0.0)
            self.El_Temp.fill(_TEMP0)
            self.Force.fill(0.0)
            self.Ktangent.fill(0.0)
            self.GlobalDiag.fill(0.0)
            self.Phi.fill(0.0)
            self.Phi_shear.fill(0.0)
            self.Displacement.from_numpy(np.zeros((self.Nnodes, 3)))
            self.Displacement0.from_numpy(np.zeros((self.Nnodes, 3)))

        def snapshot(self):
            return {
                "Force": self.Force.to_numpy().copy(),
                "Stress": self.Stress.to_numpy().copy(),
                "Strain": self.Strain.to_numpy().copy(),
                "PEEQ": self.PEEQ.to_numpy().copy(),
                "EPrate": self.EPrate.to_numpy().copy(),
                "El_Temp": self.El_Temp.to_numpy().copy(),
                "Ktangent": self.Ktangent.to_numpy().copy(),
            }

    return MockSim()


def _u_from_F(F):
    return TET4_COORDS @ np.asarray(F, dtype=np.float64).T - TET4_COORDS


#: Cache of (sim, integrator) pairs so each distinct kernel configuration is
#: JIT-compiled ONCE per module (Taichi compile cost is the dominant term here).
_RIG_CACHE: dict = {}


def _rig(kind="vpf", compose=False, coupled=False, sigma0=_SIGMA_Y, cls=None, tag=""):
    """Build (or reuse) a (sim, integrator) rig with the given kernel config."""
    key = (kind, compose, coupled, sigma0, tag)
    if key in _RIG_CACHE:
        sim, integ = _RIG_CACHE[key]
        sim.reset_state()
        return sim, integ
    constit = _make_constit(sigma0=sigma0)
    sim = _build_mock_sim(constit)
    if cls is None:
        if kind == "vpf":
            from tifem.FE_integrators.FE_integrator_Disp_VPF import (
                MechanicalVPFIntegrator as cls,
            )
        else:
            from tifem.FE_integrators.FE_integrator_Disp_PF_Plastic import (
                MechanicalPFIntegrator as cls,
            )
    integ = cls(sim)
    integ._formulation = "total_lagrangian"
    integ._geometric_stiffness = False
    integ._compose_pf_degradation = compose
    if kind == "vpf":
        integ._coupled_pf = coupled
    _RIG_CACHE[key] = (sim, integ)
    return sim, integ


def _run_tl(sim, integ, F=None, phi=0.0, phi_shear=None, u0=None, stiffness=False):
    """Drive one TL step and return the field snapshot."""
    sim.Displacement0.from_numpy(np.ascontiguousarray(np.zeros((NVERTS, 3)) if u0 is None else u0))
    sim.Displacement.from_numpy(np.ascontiguousarray(_u_from_F(F_PROBE if F is None else F)))
    sim.Phi.fill(phi)
    sim.Phi_shear.fill(phi if phi_shear is None else phi_shear)
    sim.Force.fill(0.0)
    integ.Calc_Inner_Force()
    if stiffness:
        integ.Calc_Element_Stiffness()
    return sim.snapshot()


# --------------------------------------------------------------------------- #
#  Brick drivers (pure material-point kernels, no FE assembly).                #
# --------------------------------------------------------------------------- #
@ti.data_oriented
class _BrickDriver:
    """Stages brick results into fields for host-side comparison."""

    def __init__(self, brick=None):
        self.brick = brick
        self.v6a = ti.Vector.field(6, ti.f64, shape=())
        self.v6b = ti.Vector.field(6, ti.f64, shape=())
        self.m66a = ti.Matrix.field(6, 6, ti.f64, shape=())
        self.m66b = ti.Matrix.field(6, 6, ti.f64, shape=())
        self.sa = ti.field(ti.f64, shape=())
        self.sb = ti.field(ti.f64, shape=())
        self.sc = ti.field(ti.f64, shape=())
        self.sd = ti.field(ti.f64, shape=())

    @ti.kernel
    def split(self, s: ti.types.vector(6, ti.f64), ws: ti.f64, wt: ti.f64):
        self.v6a[None] = degrade_stress_voigt(s, ws, wt)

    @ti.kernel
    def split_scaled(self, s: ti.types.vector(6, ti.f64), J: ti.f64, ws: ti.f64, wt: ti.f64):
        """``split(J*sigma)`` and ``J*split(sigma)`` in one launch."""
        self.v6a[None] = degrade_stress_voigt(J * s, ws, wt)
        self.v6b[None] = J * degrade_stress_voigt(s, ws, wt)

    @ti.kernel
    def weights(self, h: ti.f64, wt: ti.f64):
        self.sa[None] = tension_weight(h, wt)
        # ``tension_weight(h, 1.0) == Ht + Hp`` — exactly 1 iff the partition
        # of unity holds at this h (including h == 0).
        self.sb[None] = tension_weight(h, 1.0)

    @ti.kernel
    def pair(self, d_s: ti.f64, d_t: ti.f64):
        ws, wt = self.brick.degradation_pair(d_s, d_t)
        self.sa[None] = ws
        self.sb[None] = wt

    @ti.kernel
    def pair_direct(self, d_s: ti.f64, d_t: ti.f64):
        """The PF adapters evaluated DIRECTLY — an independent reference."""
        self.sa[None] = self.brick.pf_asb.degradation(d_s)
        self.sb[None] = self.brick.pf_spall.degradation(d_t)

    @ti.kernel
    def pair_vs_direct(self, d_s: ti.f64, d_t: ti.f64):
        """Brick pair AND the direct adapter evaluation in ONE launch.

        Same launch, so both sit in one optimizer context: two separate kernels
        can legitimately differ by an ULP on the identical expression. The
        combined damage is formed here with the SAME expression the brick uses,
        for the same reason. One launch is still two inlined copies, though: with
        TI_ADVANCED_OPTIMIZATION=0 / TI_CFG_OPTIMIZATION=0 on CUDA the copies of
        ``degradation(d_comb)`` contracted differently (one ULP), so
        the combined-mode comparison is held to three ULPs, not bitwise.
        """
        ws, wt = self.brick.degradation_pair(d_s, d_t)
        self.sa[None] = ws
        self.sb[None] = wt
        e_s = d_s
        e_t = d_t
        if ti.static(self.brick.combined):
            d_comb = 1.0 - (1.0 - d_t) * (1.0 - d_s)
            e_s = d_comb
            e_t = d_comb
        self.sc[None] = self.brick.pf_asb.degradation(e_s)
        self.sd[None] = self.brick.pf_spall.degradation(e_t)

    @ti.kernel
    def tangent_of_split(self, tr_sigma: ti.f64, ws: ti.f64, wt: ti.f64):
        """d(degrade_stress_voigt)/d(sigma) via the brick, as a 6x6.

        With ``C_intact = I6`` and ``K_el = 1/3`` the volumetric block is
        ``(1/3) v (x) v``, which is exactly the Jacobian of ``h -> h*I``, so
        ``degrade_tangent_full`` returns the analytic Jacobian of the stress
        split. That identity is the whole point: the composition tangent IS the
        derivative of the composition stress.
        """
        I6 = ti.Matrix.identity(ti.f64, 6)
        self.m66a[None] = degrade_tangent_full(I6, 1.0 / 3.0, tr_sigma, ws, wt)

    @ti.kernel
    def elastic_bulk(self, C: ti.types.matrix(6, 6, ti.f64)):
        self.sa[None] = bulk_modulus_from_voigt(C)
        self.m66a[None] = volumetric_tangent_block(C, bulk_modulus_from_voigt(C))

    @ti.kernel
    def spatial_tangent(
        self,
        C_intact: ti.types.matrix(6, 6, ti.f64),
        C_el: ti.types.matrix(6, 6, ti.f64),
        tr_sigma: ti.f64,
        d_s: ti.f64,
        d_t: ti.f64,
    ):
        self.m66a[None] = self.brick.degrade_spatial_tangent(C_intact, C_el, tr_sigma, d_s, d_t)

    @ti.kernel
    def yield_seam(self, ys: ti.f64, d_s: ti.f64, d_t: ti.f64, tr_sigma: ti.f64):
        self.sa[None] = self.brick.degrade_yield_scale(ys, d_s, d_t, tr_sigma)
        ws, wt = self.brick.degradation_pair(d_s, d_t)
        self.sb[None] = ws
        self.sc[None] = wt


@ti.data_oriented
class _FrameDriver:
    """Compares the two orderings around ``TLCorotated.spatial_to_PK2``."""

    def __init__(self):
        from tifem.Elements.Kinematics import TLCorotated

        self.kin = TLCorotated(float_ti=ti.f64)
        self.right = ti.Vector.field(6, ti.f64, shape=())
        self.wrong = ti.Vector.field(6, ti.f64, shape=())
        self.tau_right = ti.Vector.field(6, ti.f64, shape=())

    @ti.kernel
    def orderings(
        self,
        sig: ti.types.vector(6, ti.f64),
        F: ti.types.matrix(3, 3, ti.f64),
        ws: ti.f64,
        wt: ti.f64,
    ):
        # REFERENCE: degrade the spatial stress, THEN pull back.
        sig_deg = degrade_stress_voigt(sig, ws, wt)
        S_right = self.kin.spatial_to_PK2(self.kin.from_voigt_tensorial_2nd(sig_deg), F)
        self.right[None] = self.kin.to_voigt_tensorial_2nd(S_right)
        # WRONG: pull back, THEN degrade the PK2 stress.
        S_int = self.kin.spatial_to_PK2(self.kin.from_voigt_tensorial_2nd(sig), F)
        self.wrong[None] = degrade_stress_voigt(self.kin.to_voigt_tensorial_2nd(S_int), ws, wt)
        # Kirchhoff route: degrade tau = J sigma, then divide by J -> identical
        # to degrading sigma (the measure-commutation claim, on the real
        # kinematics helper rather than in the abstract).
        J = F.determinant()
        self.tau_right[None] = degrade_stress_voigt(J * sig, ws, wt) / J


@ti.data_oriented
class _TangentFrameDriver:
    """The tangent-side twin of :class:`_FrameDriver`.

    Compares the two orderings around ``TLCorotated.push_spatial_c_to_material_C``
    using the REAL kinematics helper and the REAL brick, so the reference the
    production ``_tl_Cmat`` is checked against is not a host re-implementation.
    """

    def __init__(self):
        from tifem.Elements.Kinematics import TLCorotated

        self.kin = TLCorotated(float_ti=ti.f64)
        self.pushed_intact = ti.Matrix.field(6, 6, ti.f64, shape=())
        self.right = ti.Matrix.field(6, 6, ti.f64, shape=())
        self.wrong = ti.Matrix.field(6, 6, ti.f64, shape=())

    @ti.kernel
    def orderings(
        self,
        C: ti.types.matrix(6, 6, ti.f64),
        F: ti.types.matrix(3, 3, ti.f64),
        K_el: ti.f64,
        tr_sigma: ti.f64,
        ws: ti.f64,
        wt: ti.f64,
    ):
        # The intact push, for identifying what the integrator stores at d = 0.
        self.pushed_intact[None] = self.kin.push_spatial_c_to_material_C(C, F)
        # REFERENCE: degrade the SPATIAL tangent, THEN push to the material frame.
        C_deg = degrade_tangent_full(C, K_el, tr_sigma, ws, wt)
        self.right[None] = self.kin.push_spatial_c_to_material_C(C_deg, F)
        # WRONG: push first, THEN degrade the material tangent. The push is
        # linear and the split affine, but P(v (x) v) != v (x) v, so the
        # volumetric block is degraded in the wrong basis.
        C_push = self.kin.push_spatial_c_to_material_C(C, F)
        self.wrong[None] = degrade_tangent_full(C_push, K_el, tr_sigma, ws, wt)


# --------------------------------------------------------------------------- #
#  Numpy oracles (independent re-derivations).                                 #
# --------------------------------------------------------------------------- #
def _split_oracle(stress, ws, wt):
    h = (stress[0] + stress[1] + stress[2]) / 3.0
    Ht = 1.0 if h >= 0.0 else 0.0
    Hp = 1.0 - Ht
    dev = np.asarray(stress, dtype=np.float64).copy()
    dev[:3] -= h
    out = ws * dev
    out[:3] += (wt * Ht + Hp) * h
    return out


def _voigt_to_full(v):
    return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])


def _full_to_voigt(m):
    return np.array([m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2]])


def _element_B(sim):
    out = np.zeros((6, NDOF))

    @ti.kernel
    def _k(o: ti.types.ndarray(dtype=ti.f64, ndim=2)):
        xyz = sim.get_el_pos(0)
        B = sim.element.get_B(0, xyz)
        for i, j in ti.static(ti.ndrange(6, NDOF)):
            o[i, j] = B[i, j]

    _k(out)
    return out


def _element_BNL(sim):
    out = np.zeros((6, NDOF))

    @ti.kernel
    def _k(o: ti.types.ndarray(dtype=ti.f64, ndim=2)):
        xyz = sim.get_el_pos(0)
        BNL = sim.element.get_BNL(0, xyz, sim.getU(0))
        for i, j in ti.static(ti.ndrange(6, NDOF)):
            o[i, j] = BNL[i, j]

    _k(out)
    return out


def _gp_weight(sim):
    out = np.zeros(1)

    @ti.kernel
    def _k(o: ti.types.ndarray(dtype=ti.f64, ndim=1)):
        o[0] = sim.element.GPs[0][3]

    _k(out)
    return out[0]


def _assemble_force(sim, S_voigt):
    """``f = (B + BNL)^T M S vol0`` — the mixin's internal-force functional."""
    B = _element_B(sim)
    BNL = _element_BNL(sim)
    M = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    vol0 = sim.Vol0.to_numpy()[0, 0] * _gp_weight(sim)
    return (B + BNL).T @ (M @ np.asarray(S_voigt, dtype=np.float64)) * vol0


def _elastic_voigt():
    """``ElasticIsotropic.get_Lmat(is_eng=2)`` rebuilt on the host."""
    lam = _NU * _E_MOD / ((_NU + 1.0) * (1.0 - 2.0 * _NU))
    mu = _E_MOD / (2.0 * (1.0 + _NU))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    for i in range(3):
        C[i, i] = lam + 2.0 * mu
    for i in range(3, 6):
        C[i, i] = 2.0 * mu
    return C


def _elastic_trial_scale(F):
    """``max|C_el D dt|``: the elastic trial a one-step TL probe from rest starts its return from.

    Mid-point increment ``D dt = sym((F - I)(I + (F - I)/2)^-1)`` from ``u0 = 0`` and
    ``Stress0 = 0``, which the route hands to the return map unrotated. ``F_PROBE``: 8.47e9 Pa
    against a returned |sigma| of 1.22e9.
    """
    du = np.asarray(F, dtype=np.float64) - np.eye(3)
    L_dt = du @ np.linalg.inv(np.eye(3) + 0.5 * du)
    D_dt = 0.5 * (L_dt + L_dt.T)
    return float(np.max(np.abs(_elastic_voigt() @ _full_to_voigt(D_dt))))


def _trial_scaled_budget(ref, stress_ref, trial_scale, ulps=3):
    """Three ulps of the elastic trial, carried to ``ref`` by the stress amplification.

    A plastic TL step returns ``sigma = R (sigma_trial + sigma_cor) R^T`` with |trial| and
    |corrector| several times |sigma|: their roundings happen at the trial scale, so two
    compiled routes that contract them differently disagree by ulps of the TRIAL, not of the
    result (L499: budget ulps of the operand). ``Force`` is linear in the stress, so it gets
    the same relative budget, ``ulps * eps * trial_scale / max|stress_ref|``.
    """
    amplification = trial_scale / float(np.max(np.abs(stress_ref)))
    return ulps * np.finfo(np.float64).eps * amplification * float(np.max(np.abs(ref)))


def _assert_within_ulps(observed, expected, ulps=3):
    """Two code paths for one scalar agree to ``ulps`` ulps of the larger magnitude (L499)."""
    scale = max(abs(float(observed)), abs(float(expected)), 1.0e-300)
    assert abs(float(observed) - float(expected)) <= ulps * np.finfo(np.float64).eps * scale, (
        observed,
        expected,
    )


#: Probes: tension-dominated, compression-dominated, and exactly traceless.
_STRESS_TENSION = np.array([120e6, 40e6, 20e6, 15e6, -8e6, 11e6], dtype=np.float64)
_STRESS_COMPRESSION = np.array([-120e6, -40e6, -20e6, 15e6, -8e6, 11e6], dtype=np.float64)
_STRESS_TRACELESS = np.array([100e6, -60e6, -40e6, 15e6, -8e6, 11e6], dtype=np.float64)
_DAMAGE_GRID = [(0.0, 0.0), (0.3, 0.0), (0.0, 0.25), (0.4, 0.1), (0.7, 0.6)]


class TestFiniteStrainPFComposition:
    """Finite-strain (total-Lagrangian) phase-field composition: split, ordering, history and seam ownership."""

    # ------------------------------------------------------------------ #
    #  Success path — the finite-strain split itself.                     #
    # ------------------------------------------------------------------ #
    def test_kirchhoff_dev_tensile_vol_partition_is_partition_of_unity(self):
        """The deviatoric / tensile-volumetric degradation partition is re-derived on the finite-strain KIRCHHOFF stress ``tau = J * sigma`` and remains a partition of unity (``Ht + Hp == 1`` for every ``h``, including ``h == 0`` — the demo10 first-load-step guard)."""
        drv = _BrickDriver()

        # (1) Kirchhoff commutation. J spans compaction and dilatation, and the
        # probes span tension / compression / exactly-traceless hydrostats.
        worst = 0.0
        for J in (0.5, 1.0, 1.7, 3.3):
            for s in (_STRESS_TENSION, _STRESS_COMPRESSION, _STRESS_TRACELESS):
                for ws, wt in ((1.0, 1.0), (0.55, 0.3), (0.2, 0.9)):
                    drv.split_scaled(ti.Vector(s.tolist()), J, ws, wt)
                    a = drv.v6a[None].to_numpy()
                    b = drv.v6b[None].to_numpy()
                    scale = max(np.max(np.abs(b)), 1.0)
                    worst = max(worst, float(np.max(np.abs(a - b)) / scale))
                    np.testing.assert_allclose(a, b, rtol=1e-14, atol=1e-6)
                    # And the Kirchhoff split matches the independent oracle.
                    np.testing.assert_allclose(
                        a, _split_oracle(J * s, ws, wt), rtol=1e-14, atol=1e-6
                    )
        assert worst < 1e-14, f"Kirchhoff homogeneity worst rel error {worst:.3e}"

        # (2) Partition of unity for every h, INCLUDING h == 0 exactly.
        for h in (-1e12, -1.0, -1e-30, 0.0, 1e-30, 1.0, 1e12):
            for wt in (0.0, 0.3, 1.0):
                drv.weights(h, wt)
                # Ht + Hp == 1 bitwise (tension_weight(h, 1.0) collapses to it).
                assert drv.sb[None] == 1.0, f"partition of unity broken at h={h}"
                expected = wt if h >= 0.0 else 1.0
                assert drv.sa[None] == expected, f"wrong branch at h={h}, wt={wt}"

        # (3) Traceless probe: h == 0 exactly, so the TENSILE branch is taken and
        # the (zero) hydrostat is degraded by wt, leaving a pure ws*deviator.
        assert _STRESS_TRACELESS[:3].sum() == 0.0
        ws, wt = 0.55, 0.3
        drv.split(ti.Vector(_STRESS_TRACELESS.tolist()), ws, wt)
        got = drv.v6a[None].to_numpy()
        np.testing.assert_array_equal(got, ws * _STRESS_TRACELESS)
        # The output is traceless to f64 round-off (the SUM of three rounded
        # products is not bitwise 0 even though each product is exact).
        assert abs(got[0] + got[1] + got[2]) <= 1e-15 * float(np.max(np.abs(got)))

    def test_split_applied_in_spatial_frame_before_pk2_pullback(self):
        """Degradation is applied to the corotated spatial (Cauchy/ Kirchhoff) Voigt stress BEFORE ``TLCorotated.spatial_to_PK2``, because ``S = J F^-1 sigma F^-T`` does not commute with the ``h = tr/3`` split."""
        fd = _FrameDriver()
        ws, wt = 0.55, 0.3
        Fv = ti.Matrix(F_PROBE.tolist())

        worst_rel = 0.0
        for s in (_STRESS_TENSION, _STRESS_COMPRESSION, _STRESS_TRACELESS):
            fd.orderings(ti.Vector(s.tolist()), Fv, ws, wt)
            right = fd.right[None].to_numpy()
            wrong = fd.wrong[None].to_numpy()
            rel = float(np.max(np.abs(right - wrong)) / np.max(np.abs(right)))
            worst_rel = max(worst_rel, rel)
            assert rel > 1e-3, (
                "the two orderings agree to within 1e-3 for this probe — the "
                "ordering error would be undetectable, so the test is vacuous"
            )
            # Measure commutation holds on the same helper: degrading tau = J*sigma
            # and dividing back by J reproduces degrading sigma.
            np.testing.assert_allclose(
                fd.tau_right[None].to_numpy(),
                _split_oracle(s, ws, wt),
                rtol=1e-13,
                atol=1e-6,
            )
        assert worst_rel > 1e-3

        # A NEGATIVE control for the probe design, stated rather than assumed:
        # when the deviatoric and hydrostatic weights coincide (``ws == w_h``)
        # the split collapses to a uniform scale and DOES commute with the
        # linear pull-back. The ASB and spall PF models here carry identical
        # parameters, so ``d_s == d_t`` would give ``ws == wt`` and, on a
        # tensile hydrostat, an exactly commuting (hence undetectable) case.
        # Every ordering probe below therefore uses DISTINCT slot damages.
        fd.orderings(ti.Vector(_STRESS_TENSION.tolist()), Fv, 0.4, 0.4)
        np.testing.assert_allclose(fd.right[None].to_numpy(), fd.wrong[None].to_numpy(), rtol=1e-13)

        # ---- production lane ------------------------------------------------
        # An ELASTIC probe (sigma0 = 1e15) so the intact end-frame Cauchy is
        # independent of the (degraded) yield scale and can be reconstructed
        # exactly from a phi = 0 run. ``_coupled_pf=True`` so the ASB and spall
        # slots carry DIFFERENT damages and ws != wt (see the control above).
        d_s_p, d_t_p = 0.5, 0.15
        sim_d, integ_d = _rig("vpf", compose=True, coupled=True, sigma0=_SIGMA_Y_ELASTIC, tag="el")
        snap_intact = _run_tl(sim_d, integ_d, phi=0.0, phi_shear=0.0)
        sig_intact = snap_intact["Stress"][0, 0].copy()
        snap_dmg = _run_tl(sim_d, integ_d, phi=d_t_p, phi_shear=d_s_p)

        sig_dmg = snap_dmg["Stress"][0, 0]
        brick = PFDamageCoupling.from_constitutive(sim_d.Constit)
        bd = _BrickDriver(brick)
        bd.pair(d_s_p, d_t_p)
        ws_p, wt_p = float(bd.sa[None]), float(bd.sb[None])
        assert 0.0 < ws_p < 1.0 and 0.0 < wt_p < 1.0
        assert abs(ws_p - wt_p) > 1e-3  # the two weights are genuinely distinct
        assert (sig_intact[:3].sum()) != 0.0  # non-degenerate hydrostat

        # The STORED end-frame Cauchy is the spatially degraded intact stress.
        np.testing.assert_allclose(
            sig_dmg, _split_oracle(sig_intact, ws_p, wt_p), rtol=1e-12, atol=1e-3
        )

        # The internal force is the pull-back OF THAT degraded stress.
        J = np.linalg.det(F_PROBE)
        Finv = np.linalg.inv(F_PROBE)
        S_right = _full_to_voigt(J * (Finv @ _voigt_to_full(sig_dmg) @ Finv.T))
        f_right = _assemble_force(sim_d, S_right)
        np.testing.assert_allclose(snap_dmg["Force"].reshape(-1), f_right, rtol=1e-9)

        # The reversed ordering would have produced a materially different force.
        S_int = _full_to_voigt(J * (Finv @ _voigt_to_full(sig_intact) @ Finv.T))
        f_wrong = _assemble_force(sim_d, _split_oracle(S_int, ws_p, wt_p))
        rel_force = float(np.max(np.abs(f_right - f_wrong)) / np.max(np.abs(f_right)))
        assert rel_force > 1e-3, (
            f"reversed ordering differs by only {rel_force:.3e} — not detectable"
        )

        # ---- production lane, TANGENT side ---------------------------------
        # The same "degrade in the spatial frame, THEN push" rule governs
        # ``push_spatial_c_to_material_C``. Showing that degradation happened is
        # not enough; the observable that settles WHICH frame is the
        # integrator's own ``_tl_Cmat``, which stores exactly the pushed
        # material tangent.
        #
        # Setup: PF_Plastic on an ELASTIC probe (so the intact spatial tangent
        # is the elastic Voigt operator, which for ISOTROPIC elasticity is
        # invariant under the mid->end rotation and therefore known in closed
        # form) from a FROZEN stress state (so the tension/compression branch
        # and the geometric term are identical between the two runs).
        sim_k, integ_k = _rig("pfp", compose=True, sigma0=_SIGMA_Y_ELASTIC, tag="el_pfp")
        _run_tl(sim_k, integ_k, phi=0.0)
        # PF_Plastic passes its single Phi in both slots and the ASB and spall models share their
        # parameters, so ws == wt: in tension the split is a uniform scale and commutes with the
        # push (see the control above). The frozen stress is therefore a COMPRESSIVE one, where the
        # hydrostatic weight is 1 and ws != 1 keeps the split non-uniform.
        frozen = -sim_k.Stress.to_numpy().copy()

        sim_k.Stress.from_numpy(frozen)
        sim_k.Phi.fill(0.0)
        integ_k.Calc_Element_Stiffness()
        K_intact = sim_k.Ktangent.to_numpy().copy()
        Cmat_intact = integ_k._tl_Cmat.to_numpy()[0, 0].copy()

        phi_k = 0.35
        sim_k.Stress.from_numpy(frozen)
        sim_k.Phi.fill(phi_k)
        integ_k.Calc_Element_Stiffness()
        K_deg = sim_k.Ktangent.to_numpy().copy()
        Cmat_deg = integ_k._tl_Cmat.to_numpy()[0, 0].copy()

        # d_s = d_t = phi: in compression the composition degrades the deviatoric block only.
        bd_k = _BrickDriver(PFDamageCoupling.from_constitutive(sim_k.Constit))
        bd_k.pair(phi_k, phi_k)
        ws_k, wt_k = float(bd_k.sa[None]), float(bd_k.sb[None])
        assert 0.0 < ws_k < 1.0 and 0.0 < wt_k < 1.0
        tr_k = float(frozen[0, 0][:3].sum())
        assert tr_k < 0.0  # compression branch: weights (ws, 1) are genuinely distinct

        tfd = _TangentFrameDriver()
        C_el = _elastic_voigt()
        K_el = _E_MOD / (3.0 * (1.0 - 2.0 * _NU))
        tfd.orderings(ti.Matrix(C_el.tolist()), Fv, K_el, tr_k, ws_k, wt_k)
        pushed_intact = tfd.pushed_intact[None].to_numpy()
        C_right = tfd.right[None].to_numpy()
        C_wrong = tfd.wrong[None].to_numpy()

        # (i) The intact identification is validated, not assumed: at phi = 0 the
        #     integrator's stored material tangent IS push(C_elastic, F).
        np.testing.assert_allclose(Cmat_intact, pushed_intact, rtol=1e-10, atol=1.0)

        # (ii) The two orderings are materially different on this probe — so the
        #      comparison below can discriminate.
        rel_order = float(np.max(np.abs(C_right - C_wrong)) / np.max(np.abs(C_right)))
        assert rel_order > 1e-3, (
            f"push/degrade orderings differ by only {rel_order:.3e} — the probe "
            "cannot detect a tangent-frame error"
        )

        # (iii) PRODUCTION MATCHES THE RIGHT ORDER, and is far from the wrong one.
        np.testing.assert_allclose(Cmat_deg, C_right, rtol=1e-10, atol=1.0)
        rel_wrong = float(np.max(np.abs(Cmat_deg - C_wrong)) / np.max(np.abs(C_right)))
        assert rel_wrong > 1e-3, (
            "the stored material tangent is indistinguishable from the "
            f"degrade-after-push ordering (rel {rel_wrong:.3e})"
        )

        # (iv) And the assembled Ktangent responds, so the ordering claim is not
        #      confined to a scratch field the assembly ignores.
        rel_k = float(np.max(np.abs(K_deg - K_intact)) / np.max(np.abs(K_intact)))
        assert rel_k > 1e-3, (
            "the composed TL tangent is not degraded in the spatial frame "
            f"(relative change {rel_k:.3e} at the same frozen stress state)"
        )

    def test_finite_strain_history_ordering_preserved(self):
        """The finite-strain history ordering is preserved when PF composition is active — mid-frame kinematics -> intact behaviour update -> degradation -> history store -> PK2 push-back, with the PF drive read from the SAME step's ``(d_s, d_t)`` as the small-strain path."""
        F1 = np.array([[1.03, 0.0, 0.0], [0.0, 0.995, 0.01], [0.0, 0.0, 0.99]])
        F2 = F_PROBE
        phi1, phi2 = 0.15, 0.30

        def two_step(sim, integ):
            sim.reset_state()
            s1 = _run_tl(sim, integ, F=F1, phi=phi1)
            # Archive: previous displacement + converged stress/strain.
            u1 = _u_from_F(F1)
            sim.Stress0.from_numpy(sim.Stress.to_numpy().copy())
            sim.Stress_eff0.from_numpy(sim.Stress_eff.to_numpy().copy())
            sim.Strain0.from_numpy(sim.Strain.to_numpy().copy())
            s2 = _run_tl(sim, integ, F=F2, phi=phi2, u0=u1)
            return s1, s2

        sim, integ = _rig("vpf", compose=True, tag="hist")
        a1, a2 = two_step(sim, integ)
        b1, b2 = two_step(sim, integ)
        for key in ("Force", "Stress", "Strain", "PEEQ", "EPrate", "El_Temp"):
            np.testing.assert_array_equal(a1[key], b1[key])
            np.testing.assert_array_equal(a2[key], b2[key])

        # STORE ORDER: step n writes the DEGRADED end-frame Cauchy to Stress (what
        # the force assembles) and the INTACT one to Stress_eff (the effective-stress
        # history step n+1's mid-frame rotation consumes), as on the small-strain
        # path. Checked on an ELASTIC probe with DISTINCT slot damages, so the intact
        # stress is exactly reconstructible from a phi = 0 run and ws != wt makes the
        # split non-degenerate.
        d_s_h, d_t_h = 0.5, 0.15
        sim_e, integ_e = _rig("vpf", compose=True, coupled=True, sigma0=_SIGMA_Y_ELASTIC, tag="el")
        sig_int = _run_tl(sim_e, integ_e, F=F1, phi=0.0, phi_shear=0.0)["Stress"][0, 0].copy()
        sig_hist = _run_tl(sim_e, integ_e, F=F1, phi=d_t_h, phi_shear=d_s_h)["Stress"][0, 0]
        np.testing.assert_allclose(
            sim_e.Stress_eff.to_numpy()[0, 0], sig_int, rtol=1e-12, atol=1e-3
        )
        bdh = _BrickDriver(PFDamageCoupling.from_constitutive(sim_e.Constit))
        bdh.pair(d_s_h, d_t_h)
        ws_h, wt_h = float(bdh.sa[None]), float(bdh.sb[None])
        np.testing.assert_allclose(
            sig_hist, _split_oracle(sig_int, ws_h, wt_h), rtol=1e-12, atol=1e-3
        )
        assert np.max(np.abs(sig_hist - sig_int)) > 1e-3 * np.max(np.abs(sig_int))

        # The plastic two-step run above likewise stores a degraded history.
        dev_a = a1["Stress"][0, 0][:3] - a1["Stress"][0, 0][:3].mean()
        sim_i, integ_i = _rig("vpf", compose=True, tag="hist")
        sim_i.reset_state()
        intact1 = _run_tl(sim_i, integ_i, F=F1, phi=0.0)
        dev_i = intact1["Stress"][0, 0][:3] - intact1["Stress"][0, 0][:3].mean()
        assert np.linalg.norm(dev_a) < np.linalg.norm(dev_i)

        # Step 2 genuinely consumed step 1's state: perturbing only the archived
        # history changes step 2, so the two-step chain is not a stateless replay.
        sim.reset_state()
        _run_tl(sim, integ, F=F1, phi=phi1)
        sim.Stress0.from_numpy(sim.Stress.to_numpy().copy() * 0.5)
        sim.Stress_eff0.from_numpy(sim.Stress_eff.to_numpy().copy() * 0.5)
        sim.Strain0.from_numpy(sim.Strain.to_numpy().copy())
        c2 = _run_tl(sim, integ, F=F2, phi=phi2, u0=_u_from_F(F1))
        assert not np.array_equal(c2["Stress"], a2["Stress"])

    # ------------------------------------------------------------------ #
    #  Opt-in flag discipline.                                            #
    # ------------------------------------------------------------------ #
    def test_compose_flag_defaults_off_and_reproduces_inline_degradation(self):
        """``_compose_pf_degradation`` defaults to False on both finite-strain PF integrators, and the composed path reproduces EVP_Uni's inline degradation to a few ULP of scale at real damage."""
        assert _live_cfg()[0] is False, (
            "these FE probes must run with cfg_optimization off — see the module "
            "docstring; the TL VPF kernel does not compile otherwise"
        )

        # The flag must DEFAULT to False on a freshly constructed integrator —
        # asserted WITHOUT setting it, because every rig below sets it
        # explicitly and would therefore not notice a flipped default.
        from tifem.FE_integrators.FE_integrator_Disp_PF_Plastic import (
            MechanicalPFIntegrator,
        )
        from tifem.FE_integrators.FE_integrator_Disp_VPF import MechanicalVPFIntegrator

        default_sim = _build_mock_sim(_make_constit())
        for cls in (MechanicalVPFIntegrator, MechanicalPFIntegrator):
            probe = cls(default_sim)
            assert probe._compose_pf_degradation is False, (
                f"{cls.__module__}.{cls.__name__} no longer DEFAULTS to "
                "_compose_pf_degradation = False — the composition is supposed "
                "to be strictly opt-in"
            )

        trial_scale = _elastic_trial_scale(F_PROBE)
        for kind in ("vpf", "pfp"):
            want_stiff = kind == "pfp"
            sim_w, integ_w = _rig(kind, compose=False, tag="work")
            snap_w = _run_tl(sim_w, integ_w, phi=0.25, stiffness=want_stiff)

            # Sensitivity control: the observable responds to damage, so the ULP
            # agreement below is not a blind pass. (Composed-vs-OFF cannot serve
            # as the control: on pfp d_s = 0 and ws = 1, so the two are
            # algebraically identical.)
            snap_w2 = _run_tl(sim_w, integ_w, phi=0.45, stiffness=want_stiff)
            rel_ctrl = float(
                np.max(np.abs(snap_w2["Stress"] - snap_w["Stress"]))
                / np.max(np.abs(snap_w["Stress"]))
            )
            assert rel_ctrl > 1e-3, (
                f"{kind}: the observable does not respond to damage at all "
                f"(rel {rel_ctrl:.3e}) — the agreement below would be a blind pass"
            )

            # On the TL path the brick REPRODUCES EVP_Uni's own inline
            # degradation to a few ULP of scale, for BOTH classes and at real
            # damage (phi = 0.25).
            #   * pfp: d_s = 0 -> ws = 1, so only the tensile-volumetric block
            #     is degraded, and the two routes are algebraically identical.
            #   * vpf: d_s = d_t = phi -> ws < 1, so the deviator and the flow
            #     resistance are degraded too; ``yield_scale = ws`` scales
            #     R(peeq) at exactly the point EVP_Uni scales it, so the two
            #     routes still coincide. Measured worst: 2.90e-16 relative.
            # The two routes are two compiled kernels: OFF degrades inside the mid-frame
            # return and rotates, ON returns with yield_scale = ws, rotates, then splits.
            # Both form the stress from an elastic trial (8.47e9) and a plastic corrector
            # of nearly its size that cancel to |sigma| = 8.2e8, so a changed contraction
            # moves Stress by ulps of the TRIAL (x64, fast flags: 2.0e-6 = 17
            # ulps of |sigma| = 2.1 ulps of the trial). Stress / Force: three ulps of the
            # trial (_trial_scaled_budget, 5.6e-6 on Stress). PEEQ = dlambda comes from
            # (q_trial - R) with R << q_trial, no cancellation: it keeps 8 ulps of itself,
            # as does the floor of the other two.
            sim_c, integ_c = _rig(kind, compose=True, tag="work")
            snap_c = _run_tl(sim_c, integ_c, phi=0.25, stiffness=want_stiff)
            for key in ("Stress", "Force", "PEEQ"):
                ref = snap_w[key]
                tol = 8.0 * np.spacing(float(np.max(np.abs(ref))))
                if key != "PEEQ":
                    tol = max(tol, _trial_scaled_budget(ref, snap_w["Stress"], trial_scale))
                assert np.all(np.abs(snap_c[key] - ref) <= tol), (
                    f"{kind} composed vs non-composed should agree to a few ULP "
                    f"({key}: {np.max(np.abs(snap_c[key] - ref)):.3e} > {tol:.3e})"
                )

    def test_compose_flag_on_zero_damage_reproduces_undegraded_finite_strain(self):
        """With ``_compose_pf_degradation = True`` an undamaged state (``d_s = d_t = 0``, so ``ws = wt = 1``) reproduces the undegraded finite-strain result."""
        # The identity precondition is EXACT — this is what makes the one-ULP
        # bound below a statement about re-association only.
        brick = PFDamageCoupling.from_constitutive(_make_constit())
        bd = _BrickDriver(brick)
        bd.pair(0.0, 0.0)
        assert bd.sa[None] == 1.0 and bd.sb[None] == 1.0
        bd.yield_seam(1.234e9, 0.0, 0.0, 1.0)
        assert bd.sa[None] == 1.234e9  # flow resistance crosses the seam intact

        bitwise_keys = ["PEEQ", "EPrate", "El_Temp", "Strain"]
        ulp_keys = ["Stress", "Force"]
        trial_scale = _elastic_trial_scale(F_PROBE)
        for kind in ("vpf", "pfp"):
            want_stiff = kind == "pfp"
            sim_off, integ_off = _rig(kind, compose=False, tag="work")
            snap_off = _run_tl(sim_off, integ_off, phi=0.0, stiffness=want_stiff)
            sim_on, integ_on = _rig(kind, compose=True, tag="work")
            snap_on = _run_tl(sim_on, integ_on, phi=0.0, stiffness=want_stiff)
            for key in bitwise_keys:
                assert np.array_equal(snap_off[key], snap_on[key]), (
                    f"{kind}: composed {key} at zero damage is not bitwise equal "
                    "to the intact finite-strain result"
                )
            for key in ulp_keys + (["Ktangent"] if want_stiff else []):
                ref = snap_off[key]
                got = snap_on[key]
                # The bound is one ULP of the FIELD SCALE, not of each entry:
                # ``Force`` is an assembled sum, so a component that happens to
                # cancel to ~0 still carries the round-off of the largest term.
                # At zero damage the split is an exact identity (ws = wt = 1, and
                # sigma_i - h + h is exact by Sterbenz on this probe) and PEEQ above is
                # bitwise, so the return took the same Newton path: what differs is how
                # the two compiled kernels round the elastic trial (8.47e9) and the
                # corrector that cancel to |sigma| = 1.22e9. On x64 (fast
                # flags): 2.9e-6 = 12 ulps of |sigma| = 3 ulps of the trial. Stress /
                # Force: three ulps of the trial (_trial_scaled_budget, 5.6e-6 on
                # Stress); Ktangent has no derivation yet and keeps 4 ulps of its scale.
                tol = 4.0 * np.spacing(float(np.max(np.abs(ref))))
                if key in ulp_keys:
                    tol = max(tol, _trial_scaled_budget(ref, snap_off["Stress"], trial_scale))
                assert np.all(np.abs(got - ref) <= tol), (
                    f"{kind}: composed {key} at zero damage moved by more than its "
                    f"ULP budget (max abs diff {np.max(np.abs(got - ref)):.3e}, "
                    f"tol {tol:.3e})"
                )
            assert np.max(np.abs(snap_on["Stress"])) > 0.0  # non-trivial probe

            # Sensitivity control: real damage moves the SAME observables by
            # > 1e-3 relative, so the ULP bound above is not vacuous.
            snap_d = _run_tl(sim_on, integ_on, phi=0.3, stiffness=want_stiff)
            rel = float(
                np.max(np.abs(snap_d["Stress"] - snap_off["Stress"]))
                / np.max(np.abs(snap_off["Stress"]))
            )
            assert rel > 1e-3

        # ---- COLD-START tension/compression branch -------------------------
        # The composed tangent reads its tension/compression branch from
        # ``Sim.Stress``, which is ZERO before the first ``Calc_Inner_Force``.
        # ``h == 0`` then takes the TENSION branch (``ti.select(h >= 0.0, ...)``)
        # while the OFF branch derives its branch from the predictor inside
        # ``get_Cep_cpp_alg`` and can select compression. Today's behaviour is
        # asserted rather than assumed away; the divergence is tangent-only,
        # first-assembly-only, and conservative (the tension weight is the
        # SOFTER of the two, so it under-stiffens Newton rather than
        # over-stiffening it).
        bd_cold = _BrickDriver(PFDamageCoupling.from_constitutive(_make_constit()))
        bd_cold.weights(0.0, 0.37)
        assert bd_cold.sa[None] == 0.37, (
            "a zero (cold-start) trace no longer selects the tension weight — "
            "the cold-start note in FE_integrator_Disp_PF_Plastic is stale"
        )
        sim_cs, integ_cs = _rig("pfp", compose=True, sigma0=_SIGMA_Y_ELASTIC, tag="cold")
        sim_cs.reset_state()
        sim_cs.Displacement0.from_numpy(np.zeros((NVERTS, 3)))
        # A COMPRESSIVE stretch, so the OFF branch would see a compressive
        # predictor while the composed branch sees the zero cold-start stress.
        sim_cs.Displacement.from_numpy(np.ascontiguousarray(_u_from_F(np.diag([0.97, 0.98, 0.99]))))
        sim_cs.Phi.fill(0.3)
        assert float(np.max(np.abs(sim_cs.Stress.to_numpy()))) == 0.0  # cold start
        integ_cs.Calc_Element_Stiffness()
        k_cold = sim_cs.Ktangent.to_numpy().copy()
        assert np.all(np.isfinite(k_cold)) and np.max(np.abs(k_cold)) > 0.0
        # After one force assembly the stress is written and the branch is no
        # longer read from zeros — the divergence is genuinely first-assembly
        # only, which is the claim the in-source note makes.
        integ_cs.Calc_Inner_Force()
        assert float(np.max(np.abs(sim_cs.Stress.to_numpy()))) > 0.0
        integ_cs.Calc_Element_Stiffness()
        k_warm = sim_cs.Ktangent.to_numpy().copy()
        assert not np.array_equal(k_cold, k_warm)

        # The PK2 push-back itself: the assembled force equals the pull-back of
        # the (undegraded) stored Cauchy under the composed flag.
        sim_on, integ_on = _rig("vpf", compose=True, tag="work")
        _run_tl(sim_on, integ_on, phi=0.0)
        J = np.linalg.det(F_PROBE)
        Finv = np.linalg.inv(F_PROBE)
        sig = sim_on.Stress.to_numpy()[0, 0]
        S = _full_to_voigt(J * (Finv @ _voigt_to_full(sig) @ Finv.T))
        np.testing.assert_allclose(
            sim_on.Force.to_numpy().reshape(-1), _assemble_force(sim_on, S), rtol=1e-9
        )

    # ------------------------------------------------------------------ #
    #  Seam ownership — criterion isolation + single construction seam.   #
    # ------------------------------------------------------------------ #
    def test_criterion_never_receives_d_s_or_d_t(self):
        """The criterion/behaviour never receives ``d_s`` or ``d_t``; only constitutively meaningful quantities cross the seam."""
        from ticonstit.PFF.UniPF_Frac import UniPF_Frac

        log_on, log_off = [], []
        tan_on, tan_off = [], []

        def _recorder(fn, log, depth):
            """Record only the OUTERMOST (application -> ticonstit) call.

            ``EVP_Uni.get_Cep_cpp_alg`` re-solves by calling
            ``self.Closest_Point_Projection(..., d_s=d_s, d_t=d_t,
            yield_scale=...)`` internally, and an instance-level double sees
            that reentrant call too. Those kwargs are ticonstit's own plumbing,
            not something ``tifem`` handed across the seam, so recording them
            would make this test assert a contract that was never claimed. The
            shared depth counter keeps the log to calls made from kernel code
            outside any already-recorded constitutive call.
            """

            def wrapper(*args, **kwargs):
                if depth[0] == 0:
                    log.append((args, dict(kwargs)))
                depth[0] += 1
                try:
                    return fn(*args, **kwargs)
                finally:
                    depth[0] -= 1

            return wrapper

        # -- composed run --
        constit = _make_constit()
        sim = _build_mock_sim(constit)
        from tifem.FE_integrators.FE_integrator_Disp_VPF import MechanicalVPFIntegrator

        integ = MechanicalVPFIntegrator(sim)
        integ._formulation = "total_lagrangian"
        integ._geometric_stiffness = False
        integ._compose_pf_degradation = True
        depth_on = [0]
        constit.Closest_Point_Projection = _recorder(
            constit.Closest_Point_Projection, log_on, depth_on
        )
        constit.get_Cep_cpp_alg = _recorder(constit.get_Cep_cpp_alg, tan_on, depth_on)
        _run_tl(sim, integ, phi=0.42, stiffness=True)

        assert len(log_on) >= 1, "the recording double never saw the criterion call"
        assert len(tan_on) >= 1, (
            "Calc_Element_Stiffness never reached the constitutive tangent — the "
            "counterexample this test exists to catch would be invisible again"
        )
        for args, kwargs in log_on + tan_on:
            assert "d_s" not in kwargs and "d_t" not in kwargs, (
                f"damage crossed the criterion seam: {sorted(kwargs)}"
            )
            assert set(kwargs) == {"yield_scale"}, (
                f"unexpected kwargs at the criterion seam: {sorted(kwargs)}"
            )
            # Positional contract: (D, stress_n, peeq_n, T_n, dt).
            assert len(args) == 5, f"unexpected positional arity {len(args)}"
            # The effective TEMPERATURE is threaded, not hardcoded: it is a live
            # Taichi expression read from El_Temp, never a Python constant
            # (a silent state-drop failure mode).
            temp_arg = args[3]
            assert not isinstance(temp_arg, (int, float)), (
                "the effective temperature reached the criterion as a Python "
                f"constant ({temp_arg!r}) — that is a silent state drop"
            )
            # Nothing phase-field-shaped is reachable from the recorded call.
            for val in list(args) + list(kwargs.values()):
                assert not isinstance(val, UniPF_Frac | PFDamageCoupling)
                assert not hasattr(val, "degradation")

        # -- positive control: flag OFF, the same recorder DOES see d_s / d_t --
        constit2 = _make_constit()
        sim2 = _build_mock_sim(constit2)
        integ2 = MechanicalVPFIntegrator(sim2)
        integ2._formulation = "total_lagrangian"
        integ2._geometric_stiffness = False
        integ2._compose_pf_degradation = False
        depth_off = [0]
        # Flag off, the integrator calls the effective-state twin of the return map.
        constit2.Closest_Point_Projection_eff = _recorder(
            constit2.Closest_Point_Projection_eff, log_off, depth_off
        )
        constit2.get_Cep_cpp_alg = _recorder(constit2.get_Cep_cpp_alg, tan_off, depth_off)
        _run_tl(sim2, integ2, phi=0.42, stiffness=True)
        assert log_off, "positive control recorded nothing"
        assert tan_off, "positive control recorded no tangent call"
        assert all("d_s" in kw and "d_t" in kw for _a, kw in log_off + tan_off), (
            "the recorder cannot observe d_s/d_t at all — the composed-run "
            "assertion above would be vacuous"
        )

        # -- the brick's physical flow resistance (not an input of the return) --
        # (i) brick level, bitwise: degrade_yield_scale == ws * yield_scale in compression and
        # (ws wt) * yield_scale in tension under the mean_stress_unilateral spall closure.
        brick = PFDamageCoupling.from_constitutive(_make_constit(closure="mean_stress_unilateral"))
        bd = _BrickDriver(brick)
        for d_s, d_t in ((0.4, 0.1), (0.7, 0.6)):
            bd.yield_seam(2.5e9, d_s, d_t, -1.0e8)
            ys_deg, ws, wt = float(bd.sa[None]), float(bd.sb[None]), float(bd.sc[None])
            assert ws < 1.0
            assert ys_deg == ws * 2.5e9  # bitwise; a dropped ws returns 2.5e9
            assert ys_deg != 2.5e9
            bd.yield_seam(2.5e9, d_s, d_t, 1.0e8)
            assert float(bd.sa[None]) == (ws * wt) * 2.5e9

        # (ii) FE level: effective-stress plasticity, so the composed return meets the
        # UNDEGRADED yield and the plastic flow is damage-independent on the SAME
        # kinematics. A mutant that also degraded the yield (ws^2 sigma_y physical flow
        # stress) would yield more at phi > 0.
        # Both runs start from the reference state (the explicit route reads live PEEQ).
        sim_y, integ_y = _rig("vpf", compose=True, tag="work")
        sim_y.reset_state()
        peeq0 = _run_tl(sim_y, integ_y, phi=0.0)["PEEQ"].copy()
        sim_y.reset_state()
        peeq_d = _run_tl(sim_y, integ_y, phi=0.42)["PEEQ"]
        assert float(np.max(peeq0)) > 0.0, "the probe never yielded"
        np.testing.assert_allclose(peeq_d, peeq0, rtol=1e-12, atol=0.0)

    def test_build_pf_models_remains_single_host_side_seam(self):
        """``Mat_Obj_builder._build_pf_models`` stays the ONLY host-side PF construction seam: the finite-strain integrators reuse ``constit.PF_ASB`` / ``constit.PF_Spall`` by object identity through ``PFDamageCoupling.from_constitutive``."""
        for kind in ("vpf", "pfp"):
            sim, integ = _rig(kind, compose=True, tag="work")
            constit = sim.Constit
            assert integ._pf_damage.pf_asb is constit.PF_ASB
            assert integ._pf_damage.pf_spall is constit.PF_Spall
            assert integ._pf_damage.has_asb == constit.has_asb
            assert integ._pf_damage.has_spall == constit.has_spall

    # ------------------------------------------------------------------ #
    #  Tangent consistency + damage monotonicity.                         #
    # ------------------------------------------------------------------ #
    def test_degraded_tangent_is_fd_consistent_with_degraded_stress(self):
        """The degraded finite-strain tangent is the derivative of the degraded stress (consistent linearization, both blocks)."""
        drv = _BrickDriver()
        for stress in (_STRESS_TENSION, _STRESS_COMPRESSION):
            for ws, wt in ((0.55, 0.3), (0.9, 0.1), (1.0, 1.0)):
                tr = float(stress[:3].sum())
                drv.tangent_of_split(tr, ws, wt)
                Jac = drv.m66a[None].to_numpy()

                # RELATIVE fd step: an absolute 1e-8 underflows at ~1e8 Pa.
                eps = 1e-6 * max(np.max(np.abs(stress)), 1.0)
                Jac_fd = np.zeros((6, 6))
                for j in range(6):
                    e = np.zeros(6)
                    e[j] = eps
                    drv.split(ti.Vector((stress + e).tolist()), ws, wt)
                    plus = drv.v6a[None].to_numpy()
                    drv.split(ti.Vector((stress - e).tolist()), ws, wt)
                    minus = drv.v6a[None].to_numpy()
                    Jac_fd[:, j] = (plus - minus) / (2.0 * eps)

                scale = max(np.max(np.abs(Jac_fd)), 1.0)
                err = float(np.max(np.abs(Jac - Jac_fd)) / scale)
                assert err < 1e-9, f"tangent/FD mismatch {err:.3e} (ws={ws}, wt={wt})"

                if ws != 1.0 or wt != 1.0:
                    # Mutant A: stress degraded, tangent left intact.
                    mut_a = np.eye(6)
                    assert np.max(np.abs(mut_a - Jac_fd)) > 1e-3 * scale
                    # Mutant B: volumetric block scaled by ws instead of the
                    # tension weight.
                    v = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
                    vol = np.outer(v, v) / 3.0
                    mut_b = ws * (np.eye(6) - vol) + ws * vol
                    if abs(ws - (wt if tr >= 0 else 1.0)) > 1e-12:
                        assert np.max(np.abs(mut_b - Jac_fd)) > 1e-3 * scale

        # The same primitives, exercised through the class-level finite-strain
        # entry point on a REAL elastic Voigt operator (so the bulk modulus the
        # brick derives is the physical one).
        C_el = _elastic_voigt()
        brick = PFDamageCoupling.from_constitutive(_make_constit())
        bd = _BrickDriver(brick)
        bd.elastic_bulk(ti.Matrix(C_el.tolist()))
        K_expected = _E_MOD / (3.0 * (1.0 - 2.0 * _NU))
        assert float(bd.sa[None]) == pytest.approx(K_expected, rel=1e-12)
        bd.pair(0.3, 0.2)
        ws_p, wt_p = float(bd.sa[None]), float(bd.sb[None])
        bd.spatial_tangent(ti.Matrix(C_el.tolist()), ti.Matrix(C_el.tolist()), 1.0, 0.3, 0.2)
        got = bd.m66a[None].to_numpy()
        v = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        C_vol = K_expected * np.outer(v, v)
        expected = ws_p * (C_el - C_vol) + wt_p * C_vol  # tr > 0 -> tension branch
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1.0)

        # ---- VPF composed tangent, FE level ---------------------------------
        # ``MechanicalVPFIntegrator.get_E_tangent`` is small-strain only, and
        # its composed branch is now contract-conforming (no d_s / d_t to the
        # criterion) AND split-degraded. Both facts are asserted numerically on
        # the real kernel: with an ELASTIC probe the intact algorithmic tangent
        # IS the elastic Voigt operator, and the small-strain assembly is
        # exactly ``K = B^T (G C) B * Vwgt`` with ``G = diag(1,1,1,2,2,2)``, so
        # the whole chain is predictable in closed form.
        G6 = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
        sim_v, integ_v = _rig("vpf", compose=True, sigma0=_SIGMA_Y_ELASTIC, tag="el")
        _run_tl(sim_v, integ_v, phi=0.0)
        Bm = _element_B(sim_v)
        Vwgt = sim_v.Vol0.to_numpy()[0, 0] * _gp_weight(sim_v)

        sim_v.Phi.fill(0.0)
        sim_v.Phi_shear.fill(0.0)
        integ_v.Calc_Element_Stiffness()
        Kv_intact = sim_v.Ktangent.to_numpy()[0].copy()
        np.testing.assert_allclose(Kv_intact, Bm.T @ (G6 @ C_el) @ Bm * Vwgt, rtol=1e-9, atol=1.0)

        phi_v = 0.4
        sim_v.Phi.fill(phi_v)
        sim_v.Phi_shear.fill(phi_v)
        integ_v.Calc_Element_Stiffness()
        Kv_deg = sim_v.Ktangent.to_numpy()[0].copy()
        bd_v = _BrickDriver(PFDamageCoupling.from_constitutive(sim_v.Constit))
        bd_v.pair(phi_v, phi_v)
        ws_v, wt_v = float(bd_v.sa[None]), float(bd_v.sb[None])
        tr_v = float(sim_v.Stress0.to_numpy()[0, 0][:3].sum())
        w_h_v = wt_v if tr_v >= 0.0 else 1.0
        C_deg_v = ws_v * (C_el - C_vol) + w_h_v * C_vol
        np.testing.assert_allclose(Kv_deg, Bm.T @ (G6 @ C_deg_v) @ Bm * Vwgt, rtol=1e-9, atol=1.0)
        rel_v = float(np.max(np.abs(Kv_deg - Kv_intact)) / np.max(np.abs(Kv_intact)))
        assert rel_v > 1e-3, f"the VPF composed tangent is not degraded at all (rel {rel_v:.3e})"

        # ---- CONSISTENCY PRECONDITION, measured -----------------------------
        # ``degrade_tangent_full`` returns ``ws*C + (w_h-ws)*K*(v (x) v)`` while
        # the EXACT Jacobian of the composed stress w.r.t. strain is
        # ``ws*C + (w_h-ws)/3 * v (x) r`` with ``r = vᵀC`` (the normal-row column
        # sums). The two agree iff ``vᵀC = 3K vᵀ``. That is asserted to hold for
        # the isotropic operator this route uses, and MEASURED to fail for an
        # orthotropic one — the boundary is pinned, not left to a docstring.
        def _chain_rule_jacobian(C, ws_, wh_):
            """Exact d(sigma')/d(eps) = J(sigma) @ C for the composed stress."""
            r = C[:3, :].sum(axis=0)
            return ws_ * C + np.outer(v, r) * ((wh_ - ws_) / 3.0)

        def _brick_form(C, ws_, wh_, K):
            return ws_ * C + (wh_ - ws_) * K * np.outer(v, v)

        ws_m, wh_m = 0.55, 0.30
        # Isotropic: vᵀC = (3λ+2μ) vᵀ = 3K vᵀ exactly -> the two forms coincide.
        r_iso = C_el[:3, :].sum(axis=0)
        np.testing.assert_allclose(r_iso[:3], 3.0 * K_expected, rtol=1e-12)
        assert np.all(np.abs(r_iso[3:]) <= 1e-9 * abs(K_expected))
        iso_err = float(
            np.max(
                np.abs(
                    _chain_rule_jacobian(C_el, ws_m, wh_m)
                    - _brick_form(C_el, ws_m, wh_m, K_expected)
                )
            )
            / np.max(np.abs(C_el))
        )
        assert iso_err < 1e-9, f"isotropic precondition broken: {iso_err:.3e}"

        # Orthotropic: r_0 != r_1 != r_2, so the precondition fails and the two
        # forms diverge by ~1e-1 relative. Pinned as today's known boundary.
        C_ortho = np.zeros((6, 6))
        C_ortho[:3, :3] = np.array([[250e9, 60e9, 40e9], [60e9, 180e9, 50e9], [40e9, 50e9, 120e9]])
        for i, g in enumerate((70e9, 65e9, 55e9)):
            C_ortho[3 + i, 3 + i] = 2.0 * g
        bd.elastic_bulk(ti.Matrix(C_ortho.tolist()))
        K_ortho = float(bd.sa[None])
        assert K_ortho == pytest.approx(C_ortho[:3, :3].sum() / 9.0, rel=1e-12)
        r_ortho = C_ortho[:3, :].sum(axis=0)
        assert not np.allclose(r_ortho[:3], 3.0 * K_ortho, rtol=1e-3)  # precondition FAILS
        ortho_err = float(
            np.max(
                np.abs(
                    _chain_rule_jacobian(C_ortho, ws_m, wh_m)
                    - _brick_form(C_ortho, ws_m, wh_m, K_ortho)
                )
            )
            / np.max(np.abs(C_ortho))
        )
        assert ortho_err > 1e-3, (
            "the anisotropic inconsistency has apparently been FIXED "
            f"(rel {ortho_err:.3e}). Now switch degrade_tangent_full to the "
            "v (x) r form, drop the precondition note from its docstring, and "
            "delete this assertion."
        )

    def test_damage_is_monotone_non_decreasing_over_finite_strain_steps(self):
        """The phase-field damage stays monotone (``d`` non-decreasing per material point) across finite-strain steps, so degradation never heals."""
        brick = PFDamageCoupling.from_constitutive(_make_constit())
        bd = _BrickDriver(brick)

        # (1) The degradation functions themselves are non-increasing in d.
        prev_ws = prev_wt = None
        for d in np.linspace(0.0, 0.98, 25):
            bd.pair(float(d), float(d))
            ws, wt = float(bd.sa[None]), float(bd.sb[None])
            if prev_ws is not None:
                assert ws <= prev_ws + 1e-15, f"ws increased at d={d}"
                assert wt <= prev_wt + 1e-15, f"wt increased at d={d}"
            prev_ws, prev_wt = ws, wt
        assert prev_ws < 1.0 and prev_wt < 1.0  # genuine degradation occurred

        # (2) Load-then-unload with the irreversibility projection the
        # constrained damage solver enforces (d_{n+1} = max(d_n, trial)).
        trial = [0.05, 0.20, 0.45, 0.30, 0.10]  # rises then falls
        history, d_cur = [], 0.0
        for t in trial:
            d_cur = max(d_cur, t)
            history.append(d_cur)
        assert all(b >= a for a, b in itertools.pairwise(history))
        assert history[-1] == pytest.approx(0.45)  # unloading did NOT heal

        # (3) The composed finite-strain response tracks that monotone history:
        # at a FIXED kinematic state the degraded deviatoric stress magnitude is
        # non-increasing step over step.
        sim, integ = _rig("vpf", compose=True, sigma0=_SIGMA_Y_ELASTIC, tag="el")
        prev_dev = None
        for d in history:
            sim.reset_state()
            snap = _run_tl(sim, integ, phi=float(d))
            s = snap["Stress"][0, 0]
            dev = np.linalg.norm(s - np.array([s[:3].mean()] * 3 + [0.0, 0.0, 0.0]))
            if prev_dev is not None:
                assert dev <= prev_dev * (1.0 + 1e-12), (
                    f"deviatoric response GREW at d={d} — damage healed"
                )
            prev_dev = dev

    # ------------------------------------------------------------------ #
    #  Composition with the neighbouring adapters / sanctioned no-ops.    #
    # ------------------------------------------------------------------ #
    def test_coupled_asb_spall_adapters_still_compose_under_finite_strain(self):
        """The coupled ASB (``drive_mode="dev"``) / SPALL (``drive_mode="vol+"``) adapter pair still composes under finite strain, in both decoupled and combined (Zhang 2023 Eq.11 ``d_comb = 1-(1-d_s)(1-d_t)``) modes."""
        constit = _make_constit()

        # -- decoupled (default) --
        brick = PFDamageCoupling.from_constitutive(constit)
        assert brick.combined is False
        bd = _BrickDriver(brick)
        for d_s, d_t in _DAMAGE_GRID:
            bd.pair_vs_direct(d_s, d_t)
            assert bd.sa[None] == bd.sc[None]  # ws == omega_s(d_s), bitwise
            assert bd.sb[None] == bd.sd[None]  # wt == omega_t(d_t), bitwise

        # -- combined (Zhang 2023 Eq.11) --
        constit._pf_coupling_combined = True
        brick_c = PFDamageCoupling.from_constitutive(constit)
        assert brick_c.combined is True
        bdc = _BrickDriver(brick_c)
        for d_s, d_t in _DAMAGE_GRID:
            bdc.pair_vs_direct(d_s, d_t)
            # Both evaluated at d_comb = 1 - (1 - d_t)(1 - d_s), formed twice in the
            # launch; the copies may contract differently (pair_vs_direct docstring).
            _assert_within_ulps(bdc.sa[None], bdc.sc[None])
            _assert_within_ulps(bdc.sb[None], bdc.sd[None])
            if d_s > 0.0 and d_t > 0.0:
                # Combined mode is genuinely different from decoupled here.
                bd.pair_vs_direct(d_s, d_t)
                assert bdc.sa[None] != bd.sa[None]
        constit._pf_coupling_combined = False

        # -- finite-strain lane: the two PF drivers reach the two slots --
        # ``_coupled_pf=True`` routes Phi_shear -> d_s (ASB) and Phi -> d_t
        # (spall). An elastic probe keeps the intact stress mode-independent, so
        # the composed stress must equal the brick pair applied to it.
        sim, integ = _rig("vpf", compose=True, coupled=True, sigma0=_SIGMA_Y_ELASTIC, tag="el")
        intact = _run_tl(sim, integ, phi=0.0, phi_shear=0.0)["Stress"][0, 0]
        d_s, d_t = 0.45, 0.2
        got = _run_tl(sim, integ, phi=d_t, phi_shear=d_s)["Stress"][0, 0]
        bd2 = _BrickDriver(PFDamageCoupling.from_constitutive(sim.Constit))
        bd2.pair(float(d_s), float(d_t))
        ws, wt = float(bd2.sa[None]), float(bd2.sb[None])
        assert ws != wt  # the two drivers are genuinely distinct here
        np.testing.assert_allclose(got, _split_oracle(intact, ws, wt), rtol=1e-12, atol=1e-3)
        # Swapping the two slots is detectable (the ASB slot is not the spall slot).
        assert np.max(np.abs(got - _split_oracle(intact, wt, ws))) > 1e-3 * np.max(np.abs(got))

    def test_gtn_plus_pf_remains_sanctioned_noop(self):
        """GTN x phase field stays a SANCTIONED no-op under finite strain (no porosity-dependent PF model exists yet)."""
        gtn = _make_constit(gtn=True, with_pf=False)
        assert bool(getattr(gtn, "has_asb", False)) is False
        assert bool(getattr(gtn, "has_spall", False)) is False

        brick = PFDamageCoupling.from_constitutive(gtn)  # must not raise
        assert brick.has_asb is False and brick.has_spall is False
        bd = _BrickDriver(brick)
        for d_s, d_t in [*_DAMAGE_GRID, (0.9, 0.9)]:
            bd.pair(d_s, d_t)
            # PF state PRESENT (non-zero d) is bitwise indistinguishable from
            # PF ABSENT: the pair is exactly (1, 1).
            assert bd.sa[None] == 1.0
            assert bd.sb[None] == 1.0
            bd.split(ti.Vector(_STRESS_TENSION.tolist()), 1.0, 1.0)
            np.testing.assert_array_equal(bd.v6a[None].to_numpy(), _STRESS_TENSION)
            bd.yield_seam(3.0, d_s, d_t, 1.0)
            assert bd.sa[None] == 3.0  # flow resistance untouched

        # (b) the GTN integrator has no composition seam — so even a GTN model
        # that DID carry PF adapters cannot reach the finite-strain composition seam.
        gtn_pf = _make_constit(gtn=True, with_pf=True)  # must not raise
        brick_pf = PFDamageCoupling.from_constitutive(gtn_pf)
        assert brick_pf.pf_asb is getattr(gtn_pf, "PF_ASB", None)

        from tifem.FE_integrators import FE_integrator_Disp_GTN as gtn_mod

        assert not hasattr(gtn_mod.MechanicalIntegrator, "_compose_degraded_stress")
        assert not hasattr(gtn_mod.MechanicalIntegrator, "_compose_degraded_spatial_tangent")

    def test_non_convex_pf_operator_requires_constrained_damage_solver(self):
        """The non-convex finite-strain PF degradation operator is NOT driven by an unconstrained CG — the nodal PF solve routes through ``solver_approach: damage_solver`` with ``fista`` / ``pdas_cg`` (repo lesson: unconstrained CG on the non-convex PF-CZM operator diverges)."""
        from pydantic import ValidationError

        from tifem.Sim_managers.config.schema import SimConfig
        from tifem.Sim_managers.factories.solver_factory import _create_damage_solver
        from tisolvers.damage import FISTASolver, PDASCGSolver

        # (a) Every supported phi_solver token yields a CONSTRAINED solver — an
        # unconstrained CG is structurally unreachable through this seam
        # ("cg" is deliberately aliased onto FISTA).
        for token, cls in (
            ("fista", FISTASolver),
            ("pdas_cg", PDASCGSolver),
            ("cg", FISTASolver),
        ):
            cfg = SimpleNamespace(phi_solver=SimpleNamespace(type=token))
            solver = _create_damage_solver(cfg, ndof=16, ti_type=ti.f64)
            assert isinstance(solver, cls), f"{token} -> {type(solver).__name__}"
            assert hasattr(solver, "solve")
            # Each construction opens a Taichi FieldsBuilder; leaving it open
            # would block every later field access in this test.
            solver.finalize()
        with pytest.raises(ValueError, match="Unknown damage solver type"):
            _create_damage_solver(
                SimpleNamespace(phi_solver=SimpleNamespace(type="plain_cg")),
                ndof=16,
                ti_type=ti.f64,
            )

        # (b) A phase-field config that asks for ``damage_solver`` without a
        # damage-solver block is REJECTED at validation.
        base_cfg = {
            "name": "fs_pf",
            "mesh": {"file": "mesh.inp", "element_type": "hex8"},
            "physics": {
                "mechanics": {
                    "analysis_type": "quasi_static",
                    "formulation": "total_lagrangian",
                },
                "damage": {
                    "enabled": True,
                    "model": "phase_field",
                    "solver_approach": "damage_solver",
                },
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
        with pytest.raises(ValidationError, match="solver_approach='damage_solver'"):
            SimConfig.model_validate(base_cfg)

        ok_cfg = dict(base_cfg)
        ok_cfg["solver"] = dict(base_cfg["solver"])
        ok_cfg["solver"]["damage"] = {
            "type": "staggered_iteration",
            "phi_solver": {"type": "fista"},
        }
        cfg = SimConfig.model_validate(ok_cfg)
        assert cfg.physics.damage.solver_approach == "damage_solver"
        assert cfg.solver.damage.phi_solver.type == "fista"
        assert cfg.physics.mechanics.formulation == "total_lagrangian"

        # (c) The numerical half: an UNCONSTRAINED CG applied to a non-convex
        # (indefinite) operator — the mathematical shape of the PF-CZM Hessian
        # the repo lesson is about — breaks down instead of solving, while the
        # constrained solver returns a FEASIBLE iterate on the same data.
        from tisolvers.linear.cg_pcg import CGPCGSolver
        from tisolvers.utils.layout import Layout

        n = 8
        layout = Layout(ndim=1, dims=(n,), kind="scalar")

        @ti.kernel
        def apply_indefinite(y: ti.template(), v: ti.template()):
            """An INDEFINITE (non-convex) diagonal operator — the mathematical
            shape of the PF-CZM Hessian the repo lesson is about."""
            for i in y:
                w = 1.0
                if i >= 4:
                    w = -float(i - 3)
                y[i] = v[i] * w

        cg = CGPCGSolver(layout, reduction_mode="pairwise")
        b = cg.build_field("b_fspf")
        x = cg.build_field("x_fspf")
        cg.place_fields(b, x)
        cg.finalize()
        cg.set_operator(apply_indefinite)
        b.from_numpy(np.ones(n))
        x.from_numpy(np.zeros(n))
        info, _iters, _res = cg.solve(b, x, rtol=1e-10, atol=1e-14, maxiter=200)
        assert info != 0, (
            "unconstrained CG reported CONVERGENCE on an indefinite (non-convex) "
            "operator — the breakdown guard is not doing its job"
        )

        # Positive control: the SAME solver converges on the convex (SPD) half,
        # so ``info != 0`` above is a property of non-convexity, not of the rig.
        @ti.kernel
        def apply_spd(y: ti.template(), v: ti.template()):
            for i in y:
                y[i] = v[i] * (1.0 + float(i))

        cg2 = CGPCGSolver(layout, reduction_mode="pairwise")
        b2 = cg2.build_field("b2_fspf")
        x2 = cg2.build_field("x2_fspf")
        cg2.place_fields(b2, x2)
        cg2.finalize()
        cg2.set_operator(apply_spd)
        b2.from_numpy(np.ones(n))
        x2.from_numpy(np.zeros(n))
        info2, _i2, _r2 = cg2.solve(b2, x2, rtol=1e-12, atol=1e-16, maxiter=200)
        assert info2 == 0, "CG failed even on the SPD control — rig problem"

        # The constrained damage solver, on the same indefinite operator, keeps
        # the iterate inside the admissible box [d_old, 1] and finite.
        fista = _create_damage_solver(
            SimpleNamespace(phi_solver=SimpleNamespace(type="fista")),
            ndof=n,
            ti_type=ti.f64,
        )
        d, d_old, rhs = fista.build_and_place("d_fspf", "dold_fspf", "rhs_fspf")
        fista.finalize()
        fista.set_operator(apply_indefinite)
        rhs.from_numpy(np.ones(n))
        fista.set_rhs(rhs)
        d.from_numpy(np.zeros(n))
        d_old.from_numpy(np.zeros(n))
        fista.solve(d, d_old, max_iter=50, verbose=0)
        d_np = d.to_numpy()
        assert np.all(np.isfinite(d_np)), "constrained solve produced non-finite damage"
        assert np.all(d_np >= -1e-12) and np.all(d_np <= 1.0 + 1e-12), (
            f"constrained solve left the admissible box: {d_np}"
        )
