"""Single-HEX8 GTN rig: the real GTN_Uni implicit return map behind a duck-typed ``Sim``.

``build_gtn_sim(allocate_committed)`` attaches the committed ``*0`` history fields only on
the implicit path; ``set_homogeneous_F`` prescribes ``u = (F - I) X``.
"""

from __future__ import annotations

import numpy as np

from tifem.Sim_managers.time_step import SimTimeStep

# Linear-hardening matrix law + GTN porosity parameters; stress nucleation is off.
_E, _NU, _RHO = 2.0e11, 0.3, 7800.0
_SIG_Y0, _HARD = 2.5e8, 1.0e9
_F0_INIT, _TEMP0 = 0.02, 300.0
_GTN_PARAMS = {"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25, "f_N": 0.0, "s_N": 0.1, "eps_N": 0.3}


def make_gtn_constit(stress_nucleation=None):
    """Build the REAL single-group implicit GTN constitutive model.

    ``stress_nucleation`` (``{"f_N_stress", "s_N_stress", "sig_N"}``, Pa) switches on the
    classical stress-nucleation law; by default it is off.

    An ``ElasticIsotropic`` + a linear-hardening matrix law wrapped in a minimal
    StressModel namespace, fed to ``GTN_Uni.constitutive_model`` with the
    ``"Implicit"`` (Aravas) return map. ``do_rate=0`` so the step depends only on
    the committed history triple (no rate-factor channel), keeping the golden a
    pure function of ``(Dv, sigv_prev, f_n, peeq_n, T_n)``.
    """
    import taichi as ti

    from ticonstit import GTN_Uni as gtn_module
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    @ti.data_oriented
    class _LinearHardening:
        def __init__(self, sig_y0, H, ti_type=ti.f64):
            self.float_ti = ti_type
            self.sig_y0 = float(sig_y0)
            self.H = float(H)

        @ti.func
        def eval_components(self, peeq, edot, T, yield_scale=1.0):
            sy0 = ti.cast(self.sig_y0, self.float_ti)
            h = ti.cast(self.H, self.float_ti)
            one = ti.cast(1.0, self.float_ti)
            zero = ti.cast(0.0, self.float_ti)
            return yield_scale * (sy0 + h * peeq), one, one, yield_scale * h, zero, zero

    class _SM:
        def __init__(self, elastic, plastic):
            self.elastic = elastic
            self.plastic = plastic
            self.eval_components = plastic.eval_components
            self.PF_model = None
            self.EOS = None
            self.thermal = None

    elastic = ElasticIsotropic({"E": _E, "nu": _NU, "rho": _RHO}, ti_type=ti.f64)
    sm = _SM(elastic, _LinearHardening(_SIG_Y0, _HARD))
    return gtn_module.constitutive_model(
        sm,
        is_eng=2,
        GTN_Update_Flag="Implicit",
        Use_Is=False,
        do_rate=0,
        ti_type=ti.f64,
        **_GTN_PARAMS,
        **(stress_nucleation or {}),
    )


def build_gtn_sim(allocate_committed: bool = True, stress_nucleation=None):
    """Single-HEX8 duck-typed ``Sim`` for the GTN integrator.

    ``allocate_committed`` controls whether the committed-history ``*0`` fields
    (``VolFrc0``/``PEEQ0``/``El_Temp0``) are attached — i.e. whether the GTN
    integrator detects the IMPLICIT path (committed reads) or the EXPLICIT path
    (live reads, contract B). All other fields ``Calc_Inner_Force`` touches are
    always present. The stress-nucleation running maximum ``SNUMX`` is always attached and
    its committed ``SNUMX0`` with the other ``*0`` fields; ``stress_nucleation`` is passed
    to :func:`make_gtn_constit`.
    """
    import taichi as ti

    from tifem.Elements.Element_class_TL import Element
    from tifem.Ref_elements.HEX8 import Hexahedron8R

    _COORDS = np.array(
        [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
        ],
        dtype=np.float64,
    )  # fmt: skip

    @ti.data_oriented
    class _GTNSim(SimTimeStep):
        def __init__(self):
            self.dim = 3
            self.NELM = 1
            self.Nnodes = 8
            self.nverts = 8
            self.default_fp = ti.f64
            self.dt = 1.0  # quasi-static contract (dt=1; D carries the increment)

            self.ref_element = Hexahedron8R(reducedI=False)
            self.element = Element(self.ref_element)
            nGP = self.element.nGP
            self.nGP = nGP

            self.position = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.position.from_numpy(_COORDS)
            self.Displacement = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Displacement0 = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Force = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Displacement.fill(0.0)
            self.Displacement0.fill(0.0)
            self.Force.fill(0.0)

            self.ICON = ti.field(ti.i32, shape=(self.NELM, self.nverts))
            self.ICON.from_numpy(
                np.arange(self.Nnodes, dtype=np.int32).reshape(self.NELM, self.nverts)
            )

            # Reference GP volume weight (det J at the undeformed unit cube = 1).
            self.Vol0 = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.Vol0.fill(1.0)

            # TL stiffness-assembly scratch read by the production
            # ``Calc_Element_Stiffness`` path (``_tl_contract_kernel`` fills the
            # ndof-wide ``Ktangent`` and the nodal ``GlobalDiag``). The tangent
            # tangent-dump kernel ``_tl_store_cmat_kernel`` runs FIRST inside that
            # path and populates ``integrator._tl_Cmat`` / ``_tl_Spk2`` — which the
            # tangent tests read — so these two fields just let the real production
            # assembly entry run end-to-end on the single-element mock.
            ndof = self.nverts * self.dim
            self.Ktangent = ti.field(ti.f64, shape=(self.NELM, ndof, ndof))
            self.GlobalDiag = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Ktangent.fill(0.0)
            self.GlobalDiag.fill(0.0)

            # Stress (Voigt-6) — live + committed (Stress0 always present: the
            # GTN integrator's Update/Calc_Inner_Force read Stress0 on BOTH paths).
            self.Stress = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Stress0 = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Strain = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Stress.fill(0.0)
            self.Stress0.fill(0.0)
            self.Strain.fill(0.0)

            # GP scalars — live state.
            self.PEEQ = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.VolFrc = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.El_Temp = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.EPrate = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.Hydro = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.IsNuc = ti.field(ti.i8, shape=(self.NELM, nGP))
            self.PEEQ.fill(0.0)
            self.VolFrc.fill(_F0_INIT)
            self.El_Temp.fill(_TEMP0)
            self.EPrate.fill(0.0)
            self.Hydro.fill(0.0)
            self.IsNuc.fill(0)
            self.SNUMX = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.SNUMX.fill(0.0)

            # Committed history (*0) — implicit path only (contract A/B).
            if allocate_committed:
                self.PEEQ0 = ti.field(ti.f64, shape=(self.NELM, nGP))
                self.VolFrc0 = ti.field(ti.f64, shape=(self.NELM, nGP))
                self.El_Temp0 = ti.field(ti.f64, shape=(self.NELM, nGP))
                self.PEEQ0.fill(0.0)
                self.VolFrc0.fill(_F0_INIT)  # seed old = current at t=0
                self.El_Temp0.fill(_TEMP0)
                self.SNUMX0 = ti.field(ti.f64, shape=(self.NELM, nGP))
                self.SNUMX0.fill(0.0)

            # V-6 (#537) element-deletion fields the GTN integrator touches.
            self.Fstar = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.is_vanished = ti.field(ti.i8, shape=(self.NELM, nGP))
            self.ramp_counter = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.Force_snapshot = ti.field(ti.f64, shape=(self.NELM, nGP, self.nverts, self.dim))
            self.Frac = ti.field(ti.i8, shape=(self.NELM,))
            self.Fstar.fill(0.0)
            self.is_vanished.fill(0)
            self.ramp_counter.fill(0.0)
            self.Force_snapshot.fill(0.0)
            self.Frac.fill(0)

        @ti.func
        def get_el_pos(self, element):
            return ti.Matrix.rows(
                [self.position[self.ICON[element, i]] for i in range(self.nverts)]
            )

        @ti.func
        def getU(self, element):
            return ti.Matrix.rows(
                [self.Displacement[self.ICON[element, i]] for i in range(self.nverts)]
            )

        @ti.func
        def getU0(self, element):
            return ti.Matrix.rows(
                [self.Displacement0[self.ICON[element, i]] for i in range(self.nverts)]
            )

    sim = _GTNSim()
    sim.Constit = make_gtn_constit(stress_nucleation)
    return sim


def set_homogeneous_F(sim, F):
    """Prescribe a homogeneous deformation gradient F: u_i = (F - I) X_i."""
    import taichi as ti

    coords = sim.position.to_numpy()
    Fmi = np.asarray(F, dtype=np.float64) - np.eye(3)
    for i in range(sim.Nnodes):
        u = Fmi @ coords[i]
        sim.Displacement[i] = ti.Vector(u.tolist())
