"""GTN mechanical integrator: selection and committed-history reads on the implicit path.

GTN configs route to the GTN integrator; on implicit paths the return map and tangent read
the committed ``VolFrc0/PEEQ0/El_Temp0/Stress0`` (no porosity compounding across Newton
iterates), while explicit paths keep live reads and allocate no ``*0`` fields.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest
from _helpers.gtn_single_element import _E, _F0_INIT, _NU, _TEMP0
from _helpers.gtn_single_element import build_gtn_sim as _build_gtn_sim
from _helpers.gtn_single_element import set_homogeneous_F as _set_homogeneous_F

from tifem.FE_integrators.FE_integrator_Disp_GTN import (
    MechanicalIntegrator as GTNMechanicalIntegrator,
)
from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
    MechanicalIntegrator as PlasticMechanicalIntegrator,
)
from tifem.Sim_managers.allocation.field_registry import (
    compute_required_fields,
    get_old_state_pairs,
)
from tifem.Sim_managers.config.predicates import has_gtn
from tifem.Sim_managers.config.schema import (
    BCConfig,
    DamageConfig,
    DamageSolverConfig,
    ElasticParams,
    MaterialConfig,
    MechanicalSolverConfig,
    MechanicsConfig,
    MeshConfig,
    OptimizationConfig,
    OutputConfig,
    PhysicsConfig,
    SimConfig,
    SolverConfig,
    TimeConfig,
)
from tifem.Sim_managers.factories.operator_factory import (
    _import_integrator,
    _select_integrator_class,
)


def _gtn_physics(analysis_type: str) -> PhysicsConfig:
    """A GTN-damage PhysicsConfig at the given mechanics analysis_type.

    GTN materials carry a ``Plastic`` block (demo-04 has both ``Plastic:`` and
    ``GTN:``), so the registry caller passes ``has_plasticity=True``; we mirror
    that here so PEEQ0/El_Temp0 follow the same implicit gate as VolFrc0.
    """
    return PhysicsConfig(
        mechanics=MechanicsConfig(enabled=True, analysis_type=analysis_type),
        damage=DamageConfig(enabled=True, model="gtn"),
    )


class TestVolFrc0RegistryGate:
    """Field registry: VolFrc0 + implicit_mechanics gate."""

    @pytest.mark.parametrize("analysis_type", ["quasi_static", "implicit_dynamic"])
    def test_old_state_pairs_emit_volfrc0(self, analysis_type):
        """get_old_state_pairs(GTN+implicit) includes ('VolFrc0','VolFrc')."""
        config = _gtn_physics(analysis_type)
        # VolFrc0 must actually allocate on the implicit path, else the pair
        # derivation could never see it.
        fields = compute_required_fields(config, has_plasticity=True)
        assert "VolFrc0" in fields, (
            f"VolFrc0 not allocated for GTN + {analysis_type} (implicit_mechanics gate)"
        )
        assert "VolFrc" in fields  # current-state counterpart present

        pairs = dict(get_old_state_pairs(config, has_plasticity=True))
        assert ("VolFrc", "VolFrc0") in set(pairs.items()), (
            f"get_old_state_pairs(GTN+{analysis_type}) missing ('VolFrc','VolFrc0'); "
            f"got VolFrc -> {pairs.get('VolFrc')!r}"
        )

    def test_volfrc0_absent_on_explicit_dynamic(self):
        """VolFrc0 is NOT allocated for a GTN + explicit_dynamic config."""
        config = _gtn_physics("explicit_dynamic")
        fields = compute_required_fields(config, has_plasticity=True)
        assert "VolFrc0" not in fields, (
            "VolFrc0 leaked into the explicit-dynamic GTN path — contract B byte-identity broken"
        )
        # The live porosity field must still be there (explicit reads it directly).
        assert "VolFrc" in fields
        # And the pair must NOT be emitted on the explicit path.
        pairs = dict(get_old_state_pairs(config, has_plasticity=True))
        assert "VolFrc" not in pairs, (
            "VolFrc->VolFrc0 swap pair emitted on the explicit-dynamic path"
        )

    @pytest.mark.parametrize("analysis_type", ["quasi_static", "implicit_dynamic"])
    def test_peeq0_eltemp0_present_on_implicit(self, analysis_type):
        """PEEQ0 and El_Temp0 allocate on the GTN+implicit path (via has_plasticity + implicit_mechanics)."""
        config = _gtn_physics(analysis_type)
        fields = compute_required_fields(config, has_plasticity=True)
        assert "PEEQ0" in fields, f"PEEQ0 absent on GTN + {analysis_type}"
        assert "El_Temp0" in fields, f"El_Temp0 absent on GTN + {analysis_type}"


# ===========================================================================
# Single-element homogeneous GTN FE harness + material-point golden.
#
# A duck-typed single-HEX8 ``Sim`` (the ``test_pf_base_refactor._build_mock_sim``
# pattern) wired with the REAL HEX8 element, the REAL ``TLCorotated`` kinematics,
# and the REAL ``ticonstit.GTN_Uni.constitutive_model`` return map, handed to the
# REAL ``FE_integrator_Disp_GTN.MechanicalIntegrator``. The test then drives the
# REAL ``Calc_Inner_Force`` kernel — the production residual entry — over several
# quasi-static homogeneous-deformation steps and compares ``Sim.VolFrc`` to a
# Python material-point golden.
#
# The golden calls the SAME lib return map (``Constit.Stress_Update``) on the
# SAME mid-frame inputs the kernel sees — those inputs (``Dv``, ``sigv_prev``)
# are EXTRACTED from the kernel's own kinematics chain by a probe kernel that
# mirrors ``Calc_Inner_Force``'s prefix verbatim (same ``element`` / ``_kinematics``
# objects, same FE state), so the golden differs from the kernel in exactly ONE
# degree of freedom: how the start-of-step porosity ``f_n`` is threaded. The
# committed-history kernel threads ``f_n = VolFrc0`` (invariant across iterates);
# the golden threads ``f_n`` <- the previous CONVERGED golden porosity. Agreement
# to rtol=1e-10 proves the kernel reads committed history (no compounding); a
# live-read (compounding) recurrence is shown to strictly exceed the golden.
# ===========================================================================


def _fresh_taichi():
    """Reset+reinit Taichi so this test owns a clean field program."""
    import taichi as ti

    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


def _make_probe(sim, integrator):
    """A probe kernel that mirrors ``Calc_Inner_Force``'s kinematics prefix for
    (element 0, GP gp) and dumps the mid-frame ``Dv`` / ``sigv_prev`` the kernel
    feeds to the lib return map. Same ``element`` / ``_kinematics`` objects and
    same FE state as the kernel, so the golden sees BYTE-IDENTICAL constitutive
    inputs — isolating the ``f_n`` threading as the only difference.
    """
    import taichi as ti

    nGP = sim.nGP
    Dv_out = ti.Vector.field(6, ti.f64, shape=(nGP,))
    sigv_out = ti.Vector.field(6, ti.f64, shape=(nGP,))
    kin = integrator._kinematics

    @ti.kernel
    def _probe():
        element = 0
        Nodes_xyz = sim.get_el_pos(element)
        D2 = sim.getU(element)
        D1 = sim.getU0(element)
        xyz_mid = Nodes_xyz + 0.5 * (D1 + D2)
        dUdt = (D2 - D1) / sim.dt
        for gp in range(nGP):
            _Jm, dN_dxyz_mid = sim.element.Jacobian_mat(gp, xyz_mid)
            _L, D, _dR, R_half = kin.kinematics_and_rotation(dUdt, dN_dxyz_mid, sim.dt)
            sigv_prev, Dv = kin.stress_to_voigt_MID(sim.Stress0[element, gp], D, R_half)
            Dv_out[gp] = Dv
            sigv_out[gp] = sigv_prev

    def probe(gp):
        _probe()
        return (
            Dv_out.to_numpy()[gp].astype(np.float64),
            sigv_out.to_numpy()[gp].astype(np.float64),
        )

    return probe


def _make_golden_step(sim):
    """A material-point golden: run the SAME lib return map ``Stress_Update`` on
    explicit (Dv, sigv_prev, f_n, peeq_n, T_n) inputs and return ``out.f`` (the
    updated porosity) plus the converged peeq / temperature, so the caller can
    thread the next step's history. Calls the EXACT constitutive object the FE
    kernel calls (no re-derived GTN formula).
    """
    import taichi as ti

    constit = sim.Constit
    # All scalar inputs/outputs staged through 0-D fields — the established
    # no-arg closure-kernel pattern in the lib GTN tests (Taichi kernel scalar
    # ARG annotations are brittle across versions; 0-D fields are not).
    Dv_in = ti.Vector.field(6, ti.f64, shape=())
    sig_in = ti.Vector.field(6, ti.f64, shape=())
    peeq_in = ti.field(ti.f64, shape=())
    f_in = ti.field(ti.f64, shape=())
    temp_in = ti.field(ti.f64, shape=())
    f_out = ti.field(ti.f64, shape=())
    peeq_out = ti.field(ti.f64, shape=())
    temp_out = ti.field(ti.f64, shape=())

    @ti.kernel
    def _step():
        inp = constit._make_input(
            Dv_in[None], sig_in[None], peeq_in[None], f_in[None], temp_in[None], sim.dt
        )
        inp.isnuc = 0
        out = constit.Stress_Update(inp)
        f_out[None] = out.f
        peeq_out[None] = out.peeq
        temp_out[None] = out.El_Temp

    def golden(Dv, sigv_prev, peeq_n, f_n, temp_n):
        Dv_in[None] = ti.Vector(Dv.tolist())
        sig_in[None] = ti.Vector(sigv_prev.tolist())
        peeq_in[None] = float(peeq_n)
        f_in[None] = float(f_n)
        temp_in[None] = float(temp_n)
        _step()
        return float(f_out[None]), float(peeq_out[None]), float(temp_out[None])

    return golden


def _archive_gtn_state(sim):
    """Commit live GTN history -> committed (*0) snapshots, as the quasi-static
    strategy's ``_archive_state`` does on a converged step (VolFrc->VolFrc0,
    PEEQ->PEEQ0, El_Temp->El_Temp0, Stress->Stress0)."""
    sim.VolFrc0.from_numpy(sim.VolFrc.to_numpy())
    sim.PEEQ0.from_numpy(sim.PEEQ.to_numpy())
    sim.El_Temp0.from_numpy(sim.El_Temp.to_numpy())
    sim.Stress0.from_numpy(sim.Stress.to_numpy())


class TestCommittedHistoryInnerForce:
    """Calc_Inner_Force committed-history reads."""

    @pytest.mark.regression
    def test_no_overshoot_material_point_golden(self):
        """Headline no-overshoot gate, with teeth: single-element homogeneous GTN ``VolFrc`` matches the committed material-point golden to rtol=1e-10 over >=2 quasi-static steps, AND stays FROZEN across a MULTI-EVAL-PER-STEP recurrence that mimics Newton iterates."""
        from tifem.FE_integrators.FE_integrator_Disp_GTN import MechanicalIntegrator

        _fresh_taichi()
        sim = _build_gtn_sim(allocate_committed=True)
        integrator = MechanicalIntegrator(sim)
        assert integrator.has_gtn_committed_history is True, (
            "implicit path: committed-history guard must be active"
        )
        probe = _make_probe(sim, integrator)
        golden = _make_golden_step(sim)

        # Monotone uniaxial stretch increments (z), volumetric-tension dominant so
        # porosity genuinely grows under the GTN void-growth law.
        stretches = [1.0 + 0.02 * k for k in range(1, 4)]  # 1.02, 1.04, 1.06
        # Newton-iterate count: >=2 evals at fixed displacement per step so a
        # live-read recurrence has room to compound. 1 eval would be toothless.
        n_newton_evals = 4

        # Per-GP golden committed history (frozen-per-step), seeded at t=0
        # (old=current). The committed triple is uniform at t=0 (homogeneous); we
        # thread it PER GP from each GP's own probe inputs so the golden makes NO
        # GP-independence assumption — each FE GP is compared to a golden built
        # from THAT GP's exact mid-frame (Dv, sigv_prev) and committed (f,peeq,T).
        nGP = sim.nGP
        g_f = [_F0_INIT] * nGP
        g_peeq = [0.0] * nGP
        g_temp = [_TEMP0] * nGP

        grew = False
        for step, s in enumerate(stretches):
            F = np.diag([1.0, 1.0, s])
            _set_homogeneous_F(sim, F)

            # Golden per GP: SAME lib return map on THIS GP's probe-extracted
            # mid-frame inputs, with committed f_n threading. Computed ONCE per
            # step — the golden is a single committed return map; the FE must match
            # it at EVERY Newton iterate (the no-compounding property).
            gold_f = np.empty(nGP, dtype=np.float64)
            for gp in range(nGP):
                Dv_gp, sig_gp = probe(gp)
                g_f[gp], g_peeq[gp], g_temp[gp] = golden(
                    Dv_gp, sig_gp, g_peeq[gp], g_f[gp], g_temp[gp]
                )
                gold_f[gp] = g_f[gp]

            # FE: drive the REAL production residual kernel MULTIPLE times at the
            # SAME fixed displacement WITHOUT archival between calls — the
            # multi-iterate Newton situation. Committed history (VolFrc0) is frozen
            # across these evals, so the trial VolFrc must NOT move from the first
            # iterate's value and must equal the committed golden every time. A
            # live-read regression would read the prior iterate's trial VolFrc and
            # compound, so the rtol=1e-10 match below would fail from iterate 2 on.
            fe_volfrc_first = None
            for it in range(n_newton_evals):
                sim.Force.fill(0.0)
                integrator.Calc_Inner_Force()
                fe_volfrc = sim.VolFrc.to_numpy()[0]

                np.testing.assert_allclose(
                    fe_volfrc,
                    gold_f,
                    rtol=1e-10,
                    atol=0.0,
                    err_msg=(
                        f"step {step}, Newton iterate {it}: FE VolFrc != "
                        "committed material-point golden — porosity compounded "
                        "across iterates (live-read regression?)"
                    ),
                )
                # Frozen across iterates: byte-identical to the first eval (no drift
                # whatsoever under committed history).
                if fe_volfrc_first is None:
                    fe_volfrc_first = fe_volfrc.copy()
                else:
                    np.testing.assert_array_equal(
                        fe_volfrc,
                        fe_volfrc_first,
                        err_msg=(
                            f"step {step}, Newton iterate {it}: FE VolFrc drifted "
                            "across fixed-displacement evals — committed history "
                            "not frozen (live-read regression?)"
                        ),
                    )
                # Homogeneous deformation ⇒ all GPs see (essentially) the same state.
                np.testing.assert_allclose(
                    fe_volfrc,
                    fe_volfrc[0],
                    rtol=1e-9,
                    atol=0.0,
                    err_msg=f"step {step}: homogeneous FE VolFrc not GP-uniform",
                )
            grew = grew or (gold_f.min() > _F0_INIT + 1e-12)

            # Commit converged state (next step reads it as committed history).
            _archive_gtn_state(sim)

        assert grew, "porosity never evolved — golden is vacuous (no void growth)"

    @pytest.mark.regression
    def test_live_read_compounding_exceeds_golden(self):
        """Negative check (gives the gate teeth)."""
        from tifem.FE_integrators.FE_integrator_Disp_GTN import MechanicalIntegrator

        _fresh_taichi()
        sim = _build_gtn_sim(allocate_committed=True)
        integrator = MechanicalIntegrator(sim)
        probe = _make_probe(sim, integrator)
        golden = _make_golden_step(sim)

        # A single fixed load step with genuine porosity growth.
        _set_homogeneous_F(sim, np.diag([1.0, 1.0, 1.06]))
        Dv0, sig0 = probe(0)

        # Committed golden = one return map from the frozen start-of-step history.
        f_committed, _, _ = golden(Dv0, sig0, 0.0, _F0_INIT, _TEMP0)
        assert f_committed > _F0_INIT + 1e-10, "fixture must grow porosity"

        n_iters = 4

        # --- Property 1: the REAL kernel freezes VolFrc across repeated evals ---
        fe_volfrc_per_iter = []
        for _ in range(n_iters):
            sim.Force.fill(0.0)
            integrator.Calc_Inner_Force()  # NO archival between calls (Newton iter)
            fe_volfrc_per_iter.append(sim.VolFrc.to_numpy()[0].copy())
        for k in range(1, n_iters):
            np.testing.assert_array_equal(
                fe_volfrc_per_iter[k],
                fe_volfrc_per_iter[0],
                err_msg="committed-history VolFrc compounded across iterates (bug!)",
            )
        # And the frozen FE value equals the committed golden.
        np.testing.assert_allclose(
            fe_volfrc_per_iter[0], np.full(sim.nGP, f_committed), rtol=1e-10, atol=0.0
        )

        # --- Property 2: a live-read recurrence compounds beyond the golden ------
        f_live = _F0_INIT
        peeq_live, temp_live = 0.0, _TEMP0
        for _ in range(n_iters):
            # f_n <- previous TRIAL porosity (the live-read bug): compounds.
            f_live, peeq_live, temp_live = golden(Dv0, sig0, peeq_live, f_live, temp_live)
        assert f_live > f_committed * (1.0 + 1e-6), (
            f"live-read recurrence did not exceed the committed golden "
            f"(live={f_live:.12e} vs committed={f_committed:.12e}) — gate toothless"
        )


# ===========================================================================
# Tangent helpers — single-element FE strain-space material-point Newton + the
# committed-vs-live tangent-gap probe, both built on the SAME single-HEX8
# ``_GTNSim`` / ``MechanicalIntegrator`` harness the inner-force tests use.
#
# The Newton's residual is the per-GP 2nd-Piola stress ``S_pk2`` that the REAL
# production residual kernel ``Calc_Inner_Force`` writes (read back from the
# integrator's ``_tl_Spk2`` scratch); its Jacobian is the per-GP material tangent
# ``_tl_Cmat`` the REAL committed-read tangent-dump kernel ``_tl_store_cmat_kernel`` writes
# (reached production-faithfully via ``Calc_Element_Stiffness`` on the TL path).
# Both live in the SAME tensorial-Voigt-6 basis (``element.to_voigt`` /
# ``green_strain_from_F`` store the bare off-diagonal — NO engineering ×2 — so
# ``S = C : E`` is convention-consistent with no factor bookkeeping), making this
# a true 6×6 Newton dS(E)=dS_star with C = dS/dE the dumped tangent.
# ===========================================================================


def _F_from_green_voigt(Evoigt):
    """Rotation-free F reproducing a tensorial-Voigt Green-Lagrange strain.

    ``E = 1/2 (FᵀF − I)`` ⇒ ``C = 2E + I`` (SPD for small strains); take the
    symmetric square root ``F = C^{1/2}`` via the numpy eigendecomposition of the
    symmetric ``C`` (no scipy dependency — tisolvers dropped scipy in P5, so the
    tifem test tree must stay scipy-free). The resulting F is symmetric ⇒ no
    spurious rotation, so the homogeneous deformation is a pure stretch and every
    GP sees the identical state (FE == single material point)."""
    e = np.asarray(Evoigt, dtype=np.float64)
    Emat = np.array(
        [[e[0], e[3], e[4]], [e[3], e[1], e[5]], [e[4], e[5], e[2]]],
        dtype=np.float64,
    )
    C = 2.0 * Emat + np.eye(3)
    w, V = np.linalg.eigh(C)  # C symmetric ⇒ orthonormal V, real w (> 0 for SPD)
    return (V * np.sqrt(w)) @ V.T


def _spk2_voigt(integrator, gp=0):
    """The per-GP PK2 stress (tensorial Voigt-6) the residual kernel produced.

    ``_tl_store_cmat_kernel`` recomputes ``S_pk2`` from the live ``Sim.Stress``
    that ``Calc_Inner_Force`` just wrote (it pushes the same end-frame Cauchy back
    to PK2), so reading ``_tl_Spk2`` after the dump returns the production residual
    stress."""
    S = integrator._tl_Spk2.to_numpy()[0, gp]  # symmetric 3×3
    return np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]])


def _elastic_Ce_voigt():
    """The isotropic elastic modulus in the SAME tensorial-Voigt basis the dump
    uses (``is_eng=2`` ⇒ shear rows scaled by 2), built from the module material
    constants ``_E``/``_NU``. Used only as the "is this state genuinely plastic?"
    guard (``||C − Ce|| > 1e-3·||Ce||``), mirroring the lib reference's elastic
    baseline (``k_cmat`` → ``get_Lmat``). Computed in numpy to avoid calling the
    ``@ti.func`` ``get_Lmat`` from Python scope."""
    lam = _NU * _E / ((1.0 + _NU) * (1.0 - 2.0 * _NU))
    mu = _E / (2.0 * (1.0 + _NU))
    l1l2 = lam + 2.0 * mu
    shear = 2.0 * mu  # is_eng = 2 (tensorial Voigt)
    Ce = np.diag([l1l2, l1l2, l1l2, shear, shear, shear]).astype(np.float64)
    Ce[0, 1] = Ce[0, 2] = Ce[1, 0] = Ce[1, 2] = Ce[2, 0] = Ce[2, 1] = lam
    return Ce


def _max_digit_ratio(res, scale, floor_rel=1.0e-14):
    """Largest single-step gain in correct digits over the decreasing, above-floor
    tail: ``max_k d_{k+1}/d_k`` with ``d_k = −log10(r_k/scale)``. Quadratic ⇒ some
    step ≳ 2 (digits double); linear ⇒ every step ≈ 1. Mirrors the lib helper
    ``test_cep_elem_per_element_per_gp.py::_nk_max_digit_ratio``."""
    floor = floor_rel * scale
    d = [-np.log10(v / scale) for v in res if floor < v < scale]
    best = 0.0
    for k in range(len(d) - 1):
        if d[k] > 0.0 and d[k + 1] > d[k]:
            best = max(best, d[k + 1] / d[k])
    return best


# Inside the quadratic basin: the validated target Green strain (a genuinely
# plastic mixed normal/shear state) and the 0.95× start that the lib reference
# (``_NK_START = 0.95 * _NK_DSTAR``) also uses. Reproduces the validated FE run
# it0 rel 4.99e-02 | it1 5.68e-05 | it2 4.97e-08 | it3 4.15e-11 (max ratio 3.26).
_P33_E_STAR = np.array([6.0e-4, -2.0e-4, -2.0e-4, 1.5e-4, 1.0e-4, 5.0e-5])
# A deeper, genuinely-plastic state where the GTN porous-plasticity channel is
# ACTIVE so the committed-vs-live history distinction MATERIALLY moves the tangent
# (at sub-yield the GTN tangent degenerates to the elastic modulus — history-inert
# — so the gap there is identically 0; this state is where the gap has teeth).
_P33_E_PLASTIC = np.array([-7.0e-4, -7.0e-4, 2.5e-3, 6.0e-5, 4.0e-5, 2.0e-5])


class TestCommittedHistoryTangent:
    """_tl_store_cmat_kernel committed reads (tangent consistency)."""

    def test_newton_quadratic_convergence_digit_doubling(self):
        """The committed-read tangent gate: the dumped GTN tangent is the EXACT derivative of the executed step, proven two complementary ways in one fixture."""
        from tifem.FE_integrators.FE_integrator_Disp_GTN import MechanicalIntegrator

        _fresh_taichi()
        sim = _build_gtn_sim(allocate_committed=True)
        integrator = MechanicalIntegrator(sim)
        assert integrator.has_gtn_committed_history is True, (
            "implicit path: committed-history guard must be active"
        )
        # TL formulation so Calc_Element_Stiffness dispatches the committed-read tangent-dump
        # kernel (_tl_store_cmat_kernel) — the production assembly entry. The mock
        # carries the Sim.* fields that path reads; the factory sets this PRE-JIT in
        # production.
        integrator._formulation = "total_lagrangian"

        def residual_and_jacobian(Evoigt, gp=0):
            """Run the REAL residual + REAL tangent dump at Green strain ``Evoigt``;
            return (S_pk2_voigt, C_mat 6×6). ``Calc_Inner_Force`` writes Sim.Stress
            (committed-history reads); ``Calc_Element_Stiffness`` →
            ``_tl_store_cmat_kernel`` dumps the consistent tangent (committed-history
            committed reads) and recomputes S_pk2 from that same Sim.Stress."""
            _set_homogeneous_F(sim, _F_from_green_voigt(Evoigt))
            sim.Force.fill(0.0)
            integrator.Calc_Inner_Force()
            integrator.Calc_Element_Stiffness()
            return _spk2_voigt(integrator, gp), integrator._tl_Cmat.to_numpy()[0, gp]

        # ---- (A) consistent-tangent strain-space Newton: digit-doubling ----------
        S_star, C_star = residual_and_jacobian(_P33_E_STAR)
        # genuinely plastic at the target (else the tangent is elastic and the test
        # is vacuous — the lib reference makes the same guard).
        Ce = _elastic_Ce_voigt()
        assert np.linalg.norm(C_star - Ce) > 1e-3 * np.linalg.norm(Ce), (
            "target state not plastic — digit-doubling gate is vacuous"
        )

        scale = float(np.linalg.norm(S_star)) + 1.0
        x = 0.95 * _P33_E_STAR  # start inside the quadratic basin
        res = []
        for _ in range(8):  # generous budget; the gate is ≤6 corrections
            S, C = residual_and_jacobian(x)
            r = S - S_star
            nr = float(np.linalg.norm(r))
            res.append(nr)
            if nr <= 1e-9 * scale:
                break
            x = x + np.linalg.solve(C, -r)

        assert all(res[i + 1] < res[i] for i in range(len(res) - 1)), (
            f"consistent-tangent residual not monotone (tangent inconsistent?): {res}"
        )
        n_to_tol = next((i for i, v in enumerate(res) if v <= 1e-9 * scale), None)
        assert n_to_tol is not None and n_to_tol <= 6, (
            f"consistent tangent did not reach rtol 1e-9 in ≤6 corrections (n={n_to_tol}): {res}"
        )
        dr = _max_digit_ratio(res, scale)
        assert dr >= 1.6, (
            f"no quadratic (digit-doubling) step — max digit ratio {dr:.2f} < 1.6 "
            f"(the dumped Jacobian is not the exact step derivative): {res}"
        )

        # ---- (B) committed-vs-live tangent gap at a genuinely-plastic state -------
        # Start-of-step committed history = live (old = current), at a plastic E.
        _set_homogeneous_F(sim, _F_from_green_voigt(_P33_E_PLASTIC))
        sim.VolFrc0.fill(_F0_INIT)
        sim.PEEQ0.fill(0.0)
        sim.El_Temp0.fill(_TEMP0)
        sim.VolFrc.fill(_F0_INIT)
        sim.PEEQ.fill(0.0)
        sim.El_Temp.fill(_TEMP0)
        sim.Stress.fill(0.0)
        sim.Stress0.fill(0.0)

        # The committed-history dump (production): reads VolFrc0/PEEQ0/El_Temp0.
        integrator.Calc_Element_Stiffness()
        C_committed = integrator._tl_Cmat.to_numpy()[0, 0].copy()
        # Genuinely plastic here too (else the gap is trivially 0 — elastic modulus).
        assert np.linalg.norm(C_committed - Ce) > 1e-3 * np.linalg.norm(Ce), (
            "plastic-state fixture is not plastic — gap assertion is vacuous"
        )

        # Now COMPOUND the LIVE fields (mimic a mid-Newton over-damaged trial) while
        # the committed *0 stays frozen at start-of-step.
        live_shape = sim.VolFrc.to_numpy().shape
        f_live = 0.14  # compounded porosity (toward coalescence)
        peeq_live = 5.0e-2  # compounded matrix plastic strain
        sim.VolFrc.from_numpy(np.full(live_shape, f_live))
        sim.PEEQ.from_numpy(np.full(live_shape, peeq_live))

        # Property 1 (the committed-read tangent contract): the dump is INVARIANT to the live
        # fields — it reads committed *0 only. A live-read regression FAILS here.
        integrator.Calc_Element_Stiffness()
        C_dump_after_live_mutation = integrator._tl_Cmat.to_numpy()[0, 0]
        np.testing.assert_array_equal(
            C_dump_after_live_mutation,
            C_committed,
            err_msg=(
                "tangent dump moved when only the LIVE VolFrc/PEEQ changed — the "
                "kernel is reading live history, not committed *0 (committed-read tangent reverted?)"
            ),
        )

        # Property 2 (the teeth): the tangent linearised about the COMPOUNDED LIVE
        # history differs materially from the committed-history dump — so reading
        # live vs committed is NOT a no-op at this state. Realise the about-live
        # tangent by moving the committed *0 onto the live/compounded values.
        sim.VolFrc0.from_numpy(np.full(live_shape, f_live))
        sim.PEEQ0.from_numpy(np.full(live_shape, peeq_live))
        integrator.Calc_Element_Stiffness()
        C_about_live = integrator._tl_Cmat.to_numpy()[0, 0]
        gap = np.linalg.norm(C_committed - C_about_live) / np.linalg.norm(C_about_live)
        assert gap >= 0.05, (
            f"committed vs about-live tangent gap {gap:.3f} < 0.05 — the "
            "committed/live history distinction is inert here, so property 1 has no "
            "teeth (pick a state where porous plasticity is active)"
        )

    def test_tangent_dump_reads_match_residual(self):
        """The tangent dump and the residual linearise about the SAME committed ``*0`` state."""
        from tifem.FE_integrators.FE_integrator_Disp_GTN import MechanicalIntegrator

        _fresh_taichi()
        sim = _build_gtn_sim(allocate_committed=True)
        integrator = MechanicalIntegrator(sim)
        integrator._formulation = "total_lagrangian"
        assert integrator.has_gtn_committed_history is True

        # A genuinely-plastic homogeneous state so the porosity history moves the
        # tangent (sub-yield it would be the elastic modulus, history-inert).
        _set_homogeneous_F(sim, _F_from_green_voigt(_P33_E_PLASTIC))
        shape = sim.VolFrc.to_numpy().shape

        # Distinct committed vs live history: committed *0 at start-of-step, live
        # fields holding a different (compounded) trial.
        f_committed, f_live = _F0_INIT, 0.14
        peeq_committed, peeq_live = 0.0, 5.0e-2
        sim.VolFrc0.fill(f_committed)
        sim.PEEQ0.fill(peeq_committed)
        sim.El_Temp0.fill(_TEMP0)
        sim.El_Temp.fill(_TEMP0)
        sim.Stress.fill(0.0)
        sim.Stress0.fill(0.0)

        # Dump A — live set to a value DIFFERENT from committed.
        sim.VolFrc.from_numpy(np.full(shape, f_live))
        sim.PEEQ.from_numpy(np.full(shape, peeq_live))
        integrator.Calc_Element_Stiffness()
        C_live_differs = integrator._tl_Cmat.to_numpy()[0, 0].copy()

        # Dump B — live set EQUAL to committed.
        sim.VolFrc.from_numpy(np.full(shape, f_committed))
        sim.PEEQ.from_numpy(np.full(shape, peeq_committed))
        integrator.Calc_Element_Stiffness()
        C_live_equals_committed = integrator._tl_Cmat.to_numpy()[0, 0].copy()

        # Reading-the-committed-source property: the dump is unchanged by the live
        # field — it linearises about VolFrc0/PEEQ0, the SAME source the residual
        # (Calc_Inner_Force) reads. So A == B exactly.
        np.testing.assert_array_equal(
            C_live_differs,
            C_live_equals_committed,
            err_msg=(
                "tangent dump depends on the LIVE VolFrc/PEEQ — it does NOT read the "
                "committed *0 history the residual reads (tangent/residual "
                "inconsistency; committed-read tangent contract broken)"
            ),
        )

        # And it DOES track the committed source: changing VolFrc0/PEEQ0 (with live
        # held fixed) DOES move the dumped tangent — confirming the committed *0 is
        # the linearisation point, not an ignored field.
        Ce = _elastic_Ce_voigt()
        assert np.linalg.norm(C_live_equals_committed - Ce) > 1e-3 * np.linalg.norm(Ce), (
            "fixture not plastic — committed-source sensitivity check is vacuous"
        )
        sim.VolFrc0.fill(f_live)
        sim.PEEQ0.fill(peeq_live)
        integrator.Calc_Element_Stiffness()
        C_committed_moved = integrator._tl_Cmat.to_numpy()[0, 0]
        moved = np.linalg.norm(C_committed_moved - C_live_equals_committed) / np.linalg.norm(
            C_live_equals_committed
        )
        assert moved >= 0.05, (
            f"changing the committed *0 history barely moved the dumped tangent "
            f"({moved:.3f}) — the dump is not actually linearising about *0"
        )

    def test_demo04_explicit_unchanged(self):
        """Explicit path takes the live-read branch; loop + mid→end rotation preserved."""
        from tifem.FE_integrators.FE_integrator_Disp_GTN import MechanicalIntegrator

        _fresh_taichi()
        sim = _build_gtn_sim(allocate_committed=False)
        # Explicit field set: the committed *0 history must be absent.
        assert not hasattr(sim, "VolFrc0")
        assert not hasattr(sim, "PEEQ0")
        assert not hasattr(sim, "El_Temp0")

        integrator = MechanicalIntegrator(sim)
        integrator._formulation = "total_lagrangian"
        assert integrator.has_gtn_committed_history is False, (
            "explicit path: committed-history guard must be OFF (live-read branch)"
        )

        # The live-read tangent dump must still compile + run (no *0 field
        # referenced), tracking the LIVE porosity that Calc_Inner_Force evolves.
        _set_homogeneous_F(sim, np.diag([1.0, 1.0, 1.06]))
        sim.Force.fill(0.0)
        integrator.Calc_Inner_Force()
        f_live_after_force = sim.VolFrc.to_numpy()[0]
        integrator.Calc_Element_Stiffness()
        C_explicit = integrator._tl_Cmat.to_numpy()[0, 0]
        assert np.all(np.isfinite(C_explicit)), (
            "explicit live-read tangent dump produced a non-finite tangent"
        )
        assert np.linalg.norm(C_explicit) > 0.0
        # The live branch read the live VolFrc (seeded _F0_INIT, evolved by the
        # update) — porosity history preserved, no committed *0 needed.
        assert np.all(f_live_after_force >= _F0_INIT - 1e-12), (
            "explicit live-read path lost porosity history"
        )

        # The dumped tangent on the live branch DOES depend on the live history,
        # confirming the live-read fallback is genuinely exercised (the implicit
        # *0 override is compiled out).
        Ce = _elastic_Ce_voigt()
        sim.VolFrc.from_numpy(np.full(sim.VolFrc.to_numpy().shape, 0.14))
        sim.PEEQ.from_numpy(np.full(sim.PEEQ.to_numpy().shape, 5.0e-2))
        integrator.Calc_Element_Stiffness()
        C_explicit_live2 = integrator._tl_Cmat.to_numpy()[0, 0]
        if np.linalg.norm(C_explicit - Ce) > 1e-3 * np.linalg.norm(Ce):
            # plastic ⇒ the live-history change must move the (live-read) tangent
            moved = np.linalg.norm(C_explicit_live2 - C_explicit) / np.linalg.norm(C_explicit)
            assert moved > 1e-9, (
                "explicit tangent dump ignored a live-history change — the "
                "live-read branch is not actually being exercised"
            )


class TestVolFrc0Archive:
    """_archive_state threads VolFrc0 (commit-once-per-step)."""

    def test_volfrc0_equals_prev_converged_volfrc(self):
        """After a converged quasi-static GTN step, VolFrc0 == the just-accepted VolFrc (committed once via swap_state_fields)."""
        from tifem.FE_integrators.FE_integrator_Disp_GTN import MechanicalIntegrator
        from tifem.Sim_managers.strategies.base import swap_state_fields

        _fresh_taichi()
        sim = _build_gtn_sim(allocate_committed=True)
        integrator = MechanicalIntegrator(sim)
        assert integrator.has_gtn_committed_history is True

        # Drive one genuine Newton iterate (porosity grows from _F0_INIT).
        _set_homogeneous_F(sim, np.diag([1.0, 1.0, 1.06]))
        sim.Force.fill(0.0)
        integrator.Calc_Inner_Force()

        # Capture the converged (trial) VolFrc that _archive_state would see.
        volfrc_converged = sim.VolFrc.to_numpy().copy()
        assert np.all(volfrc_converged > _F0_INIT + 1e-12), (
            "porosity must have grown — fixture is vacuous otherwise"
        )

        # Simulate step acceptance: call swap_state_fields exactly as _archive_state
        # does (quasi_static.py:983-988).
        config = _gtn_physics("quasi_static")
        from tifem.Sim_managers.config.predicates import has_plasticity

        pairs = get_old_state_pairs(config, has_plasticity=has_plasticity(config))
        # Confirm the VolFrc pair is present before calling swap (registry gate).
        pair_dict = dict(pairs)
        assert "VolFrc" in pair_dict and pair_dict["VolFrc"] == "VolFrc0", (
            "get_old_state_pairs did not emit ('VolFrc','VolFrc0') for GTN+quasi_static; "
            "the archive step depends on the registry gate"
        )

        swap_state_fields(sim, pairs)

        # After the archival swap, VolFrc0 must equal the converged VolFrc.
        volfrc0_after = sim.VolFrc0.to_numpy()
        np.testing.assert_array_equal(
            volfrc0_after,
            volfrc_converged,
            err_msg=(
                "VolFrc0 does not equal the just-converged VolFrc after "
                "swap_state_fields — archival machinery is broken for the GTN porosity pair"
            ),
        )

    def test_volfrc0_frozen_across_next_step_iterates(self):
        """VolFrc0 is invariant across the Newton iterates of the following step (not advanced mid-Newton)."""
        from tifem.FE_integrators.FE_integrator_Disp_GTN import MechanicalIntegrator
        from tifem.Sim_managers.strategies.base import swap_state_fields

        _fresh_taichi()
        sim = _build_gtn_sim(allocate_committed=True)
        integrator = MechanicalIntegrator(sim)
        assert integrator.has_gtn_committed_history is True

        # --- Step N: one iterate + archival ---
        _set_homogeneous_F(sim, np.diag([1.0, 1.0, 1.04]))
        sim.Force.fill(0.0)
        integrator.Calc_Inner_Force()

        config = _gtn_physics("quasi_static")
        from tifem.Sim_managers.config.predicates import has_plasticity

        pairs = get_old_state_pairs(config, has_plasticity=has_plasticity(config))
        swap_state_fields(sim, pairs)  # _archive_state on step-N convergence

        # VolFrc0 is now the step-N converged value — snapshot it.
        volfrc0_committed = sim.VolFrc0.to_numpy().copy()
        assert np.all(volfrc0_committed > _F0_INIT + 1e-12), (
            "step-N porosity must have grown — committed snapshot is vacuous"
        )

        # --- Step N+1: multiple Newton iterates at a NEW displacement, NO archival ---
        # Drive to a larger stretch so the return map genuinely updates VolFrc each call.
        _set_homogeneous_F(sim, np.diag([1.0, 1.0, 1.08]))

        n_newton_iters = 5
        for it in range(n_newton_iters):
            sim.Force.fill(0.0)
            integrator.Calc_Inner_Force()  # writes live VolFrc; must NOT touch VolFrc0

            volfrc0_now = sim.VolFrc0.to_numpy()
            np.testing.assert_array_equal(
                volfrc0_now,
                volfrc0_committed,
                err_msg=(
                    f"VolFrc0 changed at step-N+1 Newton iterate {it} "
                    "(no archival called) — committed history is not frozen across "
                    "iterates; swap_state_fields is being called mid-Newton"
                ),
            )

        # Sanity: live VolFrc DID change across iterates (else the test is vacuous —
        # it would pass trivially because porosity never updated).
        sim.Force.fill(0.0)
        integrator.Calc_Inner_Force()
        volfrc_trial_final = sim.VolFrc.to_numpy()
        assert np.all(volfrc_trial_final > volfrc0_committed + 1e-12), (
            "live VolFrc did not advance beyond the committed VolFrc0 during step N+1 "
            "— porosity not evolving; the frozen-VolFrc0 assertion is vacuous"
        )


class TestVolFrc0InitSeam:
    """The init seam seeds both VolFrc and VolFrc0 at t=0."""

    # ------------------------------------------------------------------
    # Helpers — build a minimal duck-typed sim that exposes the
    # ``config`` and Taichi fields that ``_initialize_primary_fields_from_config``
    # reads/writes.  We call the method as an unbound callable on the
    # duck-typed object (same pattern as the _GTNSim harness above) so we
    # exercise the REAL production code path without standing up the full
    # UnifiedSimManager (mesh + strategy + allocator chain).
    # ------------------------------------------------------------------

    @staticmethod
    def _make_sim_with_gtn_config(
        f0: float | tuple[float, ...], allocate_volfrc0: bool, owners: tuple[int, ...] = (0,)
    ):
        """Return a duck-typed sim whose ``_initialize_primary_fields_from_config``
        is the real UnifiedSimManager implementation and whose fields
        match the implicit or explicit GTN field set.

        ``f0`` specifies the initial porosity of each material and ``owners``
        gives the original-order material-list index of each element.
        ``allocate_volfrc0`` — True  → implicit path (VolFrc0 allocated).
                               False → explicit path (VolFrc0 absent).
        """
        from types import SimpleNamespace

        import taichi as ti

        from tifem.Sim_managers.config.schema import GTNParams, MaterialConfig
        from tifem.Sim_managers.unified_manager import UnifiedSimManager

        NELM, nGP = len(owners), 8
        porosities = f0 if isinstance(f0, tuple) else (f0,)
        materials = [
            MaterialConfig(
                id=material_id,
                regions=[material_id],
                type="GTN",
                GTN=GTNParams(fc=0.15, ff=0.25, initial_void_fraction=porosity),
            )
            for material_id, porosity in zip((7, 101)[: len(porosities)], porosities, strict=True)
        ]
        config = SimpleNamespace(
            materials=materials,
            physics=SimpleNamespace(thermal=None, damage=None),
        )

        # Duck-typed sim: carries the real method but custom fields.
        class _DuckSim:
            pass

        sim = _DuckSim()
        sim.config = config
        sim.default_fp = ti.f64
        sim.domain_manager = SimpleNamespace(mat_id_orig=np.asarray(owners, dtype=np.int32))

        # Allocate the live porosity field (always present on GTN paths).
        sim.VolFrc = ti.field(ti.f64, shape=(NELM, nGP))
        sim.VolFrc.fill(0.0)  # pre-init state (what Taichi zero-inits to)

        if allocate_volfrc0:
            sim.VolFrc0 = ti.field(ti.f64, shape=(NELM, nGP))
            sim.VolFrc0.fill(0.0)

        # Bind the real method as an instance method on the duck-typed sim.
        import types

        sim._initialize_primary_fields_from_config = types.MethodType(
            UnifiedSimManager._initialize_primary_fields_from_config, sim
        )
        return sim

    def test_volfrc0_seeded_equal_to_initial_void_fraction(self):
        """After sim init on a GTN+implicit config, VolFrc0 == VolFrc == configured initial porosity (old=current at t=0)."""
        _fresh_taichi()

        f0 = _F0_INIT  # 0.02 — the same value used by all committed-history tests
        sim = self._make_sim_with_gtn_config(f0=f0, allocate_volfrc0=True)

        # Pre-condition: both fields are zero (Taichi default) before the call.
        assert np.all(sim.VolFrc.to_numpy() == 0.0), (
            "pre-condition failed: VolFrc not zero-initialised before seam call"
        )
        assert np.all(sim.VolFrc0.to_numpy() == 0.0), (
            "pre-condition failed: VolFrc0 not zero-initialised before seam call"
        )

        sim._initialize_primary_fields_from_config()

        volfrc_after = sim.VolFrc.to_numpy()
        volfrc0_after = sim.VolFrc0.to_numpy()

        # Both fields must equal the configured f0 at every GP.
        assert np.allclose(volfrc_after, f0, rtol=0, atol=0), (
            f"VolFrc not seeded to initial_void_fraction={f0}: "
            f"got range [{volfrc_after.min()}, {volfrc_after.max()}]"
        )
        assert np.allclose(volfrc0_after, f0, rtol=0, atol=0), (
            f"VolFrc0 not seeded to initial_void_fraction={f0}: "
            f"got range [{volfrc0_after.min()}, {volfrc0_after.max()}]; "
            "old-state must equal current at t=0 (contract F)"
        )

    @pytest.mark.parametrize("reverse", [False, True], ids=["material_order", "reversed"])
    def test_interleaved_porosity_is_uploaded_in_original_order(self, reverse):
        _fresh_taichi()
        sim = self._make_sim_with_gtn_config(
            f0=(0.02, 0.07), allocate_volfrc0=True, owners=(0, 1, 0)
        )
        if reverse:
            sim.config.materials.reverse()
            sim.domain_manager.mat_id_orig = 1 - sim.domain_manager.mat_id_orig

        sim._initialize_primary_fields_from_config()

        expected = np.repeat([[0.02], [0.07], [0.02]], 8, axis=1)
        np.testing.assert_array_equal(sim.VolFrc.to_numpy(), expected)
        np.testing.assert_array_equal(sim.VolFrc0.to_numpy(), expected)

    def test_explicit_init_seeds_volfrc_without_volfrc0(self):
        """A GTN+explicit init seeds the live VolFrc to f_0 and allocates no VolFrc0 (issue #958)."""
        _fresh_taichi()

        f0 = _F0_INIT
        sim = self._make_sim_with_gtn_config(f0=f0, allocate_volfrc0=False)
        assert np.all(sim.VolFrc.to_numpy() == 0.0)

        sim._initialize_primary_fields_from_config()

        # Explicit dynamics reads the live VolFrc as f_n, so it must start at f_0, not 0.
        volfrc_after = sim.VolFrc.to_numpy()
        assert np.all(volfrc_after == f0), (
            f"VolFrc not seeded to initial_void_fraction={f0} on the explicit-dynamic path; "
            f"got range [{volfrc_after.min()}, {volfrc_after.max()}]"
        )
        assert not hasattr(sim, "VolFrc0"), (
            "_initialize_primary_fields_from_config created VolFrc0 on the explicit-dynamic path"
        )


def _base_kwargs(*, damage: DamageConfig | None, mech_solver: str):
    """Shared SimConfig kwargs for the GTN / non-GTN routing fixtures."""
    dt, n_steps = 1e-6, 10
    return {
        "mesh": MeshConfig(file=Path("test.inp"), element_type="hex8"),
        "physics": PhysicsConfig(
            mechanics=MechanicsConfig(
                enabled=True,
                analysis_type="explicit_dynamic",
                formulation="total_lagrangian",
            ),
            damage=damage,
        ),
        "materials": [
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
            )
        ],
        "boundary_conditions": BCConfig(),
        "solver": SolverConfig(
            time=TimeConfig(total=dt * n_steps, dt=dt, n_steps=n_steps),
            mechanical=MechanicalSolverConfig(type=mech_solver),
            damage=DamageSolverConfig() if damage is not None else None,
        ),
        "output": OutputConfig(directory=Path("/tmp/test_gtn_wiring")),
        "optimization": OptimizationConfig(ti_type="f64"),
    }


def make_gtn_config() -> SimConfig:
    """Explicit-dynamic + GTN config (model='gtn')."""
    return SimConfig(
        name="test_gtn_wiring",
        **_base_kwargs(
            damage=DamageConfig(enabled=True, model="gtn"),
            mech_solver="explicit_central_diff",
        ),
    )


def make_explicit_config() -> SimConfig:
    """Explicit-dynamic, no damage (non-GTN control)."""
    return SimConfig(
        name="test_nogtn_wiring",
        **_base_kwargs(damage=None, mech_solver="explicit_central_diff"),
    )


class TestGtnIntegratorWiring:
    """GTN integrator selection and GTN-owned dump kernels."""

    def test_gtn_config_selects_gtn_integrator(self):
        """A GTN config routes to the GTN integrator key + class, NOT the EVP one."""
        config = make_gtn_config()
        assert has_gtn(config) is True
        key = _select_integrator_class(config)
        assert key == "disp_gtn"
        cls = _import_integrator(key, config)
        assert cls is GTNMechanicalIntegrator
        # The GTN integrator is a subclass of the plastic one.
        assert issubclass(cls, PlasticMechanicalIntegrator)

    def test_non_gtn_config_does_not_select_gtn_integrator(self):
        """A non-GTN explicit config keeps the plastic/elastic ``disp`` route."""
        config = make_explicit_config()
        assert has_gtn(config) is False
        assert _select_integrator_class(config) == "disp"

    def test_continuum_dump_kernel_is_an_override(self):
        """The GTN dump scratch kernels are GTN-OWN overrides, not the parent's."""
        assert "_tl_store_cmat_continuum_kernel" in GTNMechanicalIntegrator.__dict__
        assert "_tl_store_cmat_kernel" in GTNMechanicalIntegrator.__dict__
