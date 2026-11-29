"""The implicit GTN tangent with stress nucleation linearises the step the residual took.

Single-HEX8 rig of ``_helpers.gtn_single_element`` (f64, Aravas return, committed history).
The committed running maximum ``SNUMX0`` puts the end-of-step driver ``u = sigma_bar + p``
below it (no nucleation), at the start-of-step value (the whole step nucleates) or between
the two (part of the step nucleates).

The tangent kernel must hand the law the same ``chi_n`` and ``isnuc`` as the residual; this
is checked directly by recording both calls. The assembled tangent is then compared with
central differences of the assembled residual, at the element (nodal force against nodal
displacement) and at the material level (PK2 against Green strain). The TL push to the
material frame symmetrises the tangent (``Kinematics.push_spatial_c_to_material_C``), and
stress nucleation makes the true Jacobian unsymmetric (porosity follows ``p``), so the
comparison is against the symmetric part of the difference Jacobian. A tangent built with a
different nucleation active set misses the nucleation channel, which is far larger than the
plateau without nucleation.
"""

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_single_element import _F0_INIT, build_gtn_sim, set_homogeneous_F

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_STRESS = {"f_N_stress": 0.04, "s_N_stress": 1.0e8, "sig_N": 4.5e8}
_E0 = np.array([-7.0e-4, -7.0e-4, 2.5e-3, 6.0e-5, 4.0e-5, 2.0e-5])
_NODAL_STEPS = 10.0 ** -np.arange(5, 10)
_STRAIN_STEPS = 10.0 ** -np.arange(6, 11)
_SIGMA_Y0, _HARD = 2.5e8, 1.0e9


def _rig(*, chi_override=None):
    """Rig with the law's step and tangent wrapped to record their nucleation inputs.

    ``chi_override`` replaces the ``chi_n`` the tangent passes to the law, to show what a
    mismatched active set looks like.
    """
    from tifem.FE_integrators.FE_integrator_Disp_GTN import MechanicalIntegrator

    sim = build_gtn_sim(True, stress_nucleation=_STRESS)
    law = sim.Constit
    assert law.stress_nucleation
    # The tangent re-solves the step with the model defaults: tighten them before the JIT so
    # the difference plateau shows the derivative, not the local residual.
    law._tol_res_default = 1e-14
    law._tol_inc_default = 1e-16
    seen = ti.field(ti.f64, shape=(4, sim.nGP))  # step chi_n, step isnuc, tangent chi_n, isnuc
    counter = ti.field(ti.i32, shape=(2,))
    step, tangent = law.Stress_Update_elem, law.get_Cep_elem
    override = chi_override is not None
    forced = float(chi_override or 0.0)

    @ti.func
    def recorded_step(inp: ti.template(), elem):
        gp = ti.atomic_add(counter[0], 1) % sim.nGP
        seen[0, gp] = inp.chi_n
        seen[1, gp] = ti.cast(inp.isnuc, ti.f64)
        return step(inp, elem)

    @ti.func
    def recorded_tangent(D, s, peeq, f, T, dt, elem, isnuc: ti.i32 = 1, chi_n=-1.0e30):
        gp = ti.atomic_add(counter[1], 1) % sim.nGP
        seen[2, gp] = chi_n
        seen[3, gp] = ti.cast(isnuc, ti.f64)
        chi = chi_n
        if ti.static(override):
            chi = forced
        return tangent(D, s, peeq, f, T, dt, elem, isnuc=isnuc, chi_n=chi)

    law.Stress_Update_elem = recorded_step
    law.get_Cep_elem = recorded_tangent
    integrator = MechanicalIntegrator(sim)
    assert integrator.has_gtn_committed_chi
    integrator._formulation = "total_lagrangian"
    return sim, integrator, seen


def _f_from_green(e):
    """Rotation-free F (symmetric square root of 2E + I) for a tensorial-Voigt Green strain."""
    E = np.array([[e[0], e[3], e[4]], [e[3], e[1], e[5]], [e[4], e[5], e[2]]])
    w, V = np.linalg.eigh(2.0 * E + np.eye(3))
    return (V * np.sqrt(w)) @ V.T


def _residual(sim, integrator, u):
    sim.Displacement.from_numpy(u.reshape(-1, 3))
    sim.Force.fill(0.0)
    integrator.Calc_Inner_Force()
    return sim.Force.to_numpy().ravel().copy()


def _element_tangent(sim, integrator, u):
    _residual(sim, integrator, u)
    integrator.Calc_Element_Stiffness()
    K = sim.Ktangent.to_numpy()[0]
    if not np.any(np.tril(K, -1)):
        K = K + np.triu(K, 1).T  # only the upper triangle is assembled
    return K


def _pk2_and_cmat(sim, integrator, e):
    set_homogeneous_F(sim, _f_from_green(e))
    sim.Force.fill(0.0)
    integrator.Calc_Inner_Force()
    integrator.Calc_Element_Stiffness()
    S = integrator._tl_Spk2.to_numpy()[0, 0]
    return (
        np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]]),
        integrator._tl_Cmat.to_numpy()[0, 0],
    )


def _sym_plateau(evaluate, x0, tangent, steps):
    """Min over steps of |sym(J_fd) - tangent| / |tangent| and the skew size |skew(J_fd)|."""
    errors, skews = [], []
    for h in steps:
        columns = []
        for j in range(x0.size):
            dx = np.zeros_like(x0)
            dx[j] = h
            columns.append((evaluate(x0 + dx) - evaluate(x0 - dx)) / (2.0 * h))
        J = np.column_stack(columns)
        errors.append(np.linalg.norm(0.5 * (J + J.T) - tangent) / np.linalg.norm(tangent))
        skews.append(np.linalg.norm(0.5 * (J - J.T)) / np.linalg.norm(tangent))
    best = int(np.argmin(errors))
    return errors[best], skews[best], errors


def _driver(sim):
    """End-of-step u = sigma_bar + p of the rig's linear-hardening matrix (Pa)."""
    peeq = float(sim.PEEQ.to_numpy().mean())
    return _SIGMA_Y0 + _HARD * peeq + float(sim.Hydro.to_numpy().mean())


def _cases(sim, integrator):
    """SNUMX0 for the three active sets of the step to _E0 from the zero state."""
    set_homogeneous_F(sim, _f_from_green(_E0))
    sim.SNUMX0.fill(1.0e12)
    sim.Force.fill(0.0)
    integrator.Calc_Inner_Force()
    u_end = _driver(sim)
    assert u_end > _SIGMA_Y0 + 1.0e8
    return {"below": u_end + 5.0e7, "at": 0.0, "above": 0.5 * (_SIGMA_Y0 + u_end)}


def _plateaus(sim, integrator, chi):
    sim.SNUMX0.fill(chi)
    set_homogeneous_F(sim, _f_from_green(_E0))
    u0 = sim.Displacement.to_numpy().ravel().copy()
    K = _element_tangent(sim, integrator, u0)
    porosity = float(sim.VolFrc.to_numpy().mean())
    element = _sym_plateau(lambda u: _residual(sim, integrator, u), u0, K, _NODAL_STEPS)
    _, cmat = _pk2_and_cmat(sim, integrator, _E0)
    material = _sym_plateau(
        lambda e: _pk2_and_cmat(sim, integrator, e)[0], _E0.copy(), cmat, _STRAIN_STEPS
    )
    return porosity, element, material


def test_tangent_and_residual_pass_the_law_the_same_nucleation_inputs():
    sim, integrator, seen = _rig()
    for chi in _cases(sim, integrator).values():
        sim.SNUMX0.fill(chi)
        set_homogeneous_F(sim, _f_from_green(_E0))
        sim.Force.fill(0.0)
        integrator.Calc_Inner_Force()
        integrator.Calc_Element_Stiffness()
        record = seen.to_numpy()
        np.testing.assert_array_equal(record[0], chi)
        np.testing.assert_array_equal(record[2], record[0])
        np.testing.assert_array_equal(record[1], 1.0)
        np.testing.assert_array_equal(record[3], record[1])


def test_tangent_matches_the_residual_below_at_and_above_the_running_maximum():
    sim, integrator, _ = _rig()
    cases = _cases(sim, integrator)
    results = {name: _plateaus(sim, integrator, chi) for name, chi in cases.items()}
    for name, (porosity, element, material) in results.items():
        print(
            f"{name}: f={porosity:.6e} element sym plateau={element[0]:.3e} "
            f"(skew {element[1]:.3e}) material sym plateau={material[0]:.3e} "
            f"(skew {material[1]:.3e})"
        )
        print("  element:", " ".join(f"{e:.2e}" for e in element[2]))
        print("  material:", " ".join(f"{e:.2e}" for e in material[2]))
    porosity = {name: value[0] for name, value in results.items()}
    # The nucleated porosity tells the three active sets apart.
    assert _F0_INIT < porosity["below"] < porosity["above"] < porosity["at"]
    assert porosity["at"] - porosity["below"] > 1.0e-3
    # Nucleation makes the true Jacobian clearly unsymmetric (skew part well above the one
    # without nucleation); its symmetric part is matched to the plateau the TL tangent
    # reaches without nucleation, which is set by the TL push, not by the law.
    floor = max(results["below"][1][0], results["below"][2][0])
    for name in ("at", "above"):
        _, element, material = results[name]
        assert material[1] > 5.0 * results["below"][2][1], (name, material)
        assert element[0] < 3.0 * floor and material[0] < 3.0 * floor, (name, results)


def test_a_mismatched_active_set_is_visible_above_the_plateau():
    """The check has teeth: a tangent told the point is below its maximum misses nucleation."""
    sim, integrator, _ = _rig(chi_override=1.0e12)
    cases = _cases(sim, integrator)
    _, element_below, material_below = _plateaus(sim, integrator, cases["below"])
    _, element_at, material_at = _plateaus(sim, integrator, cases["at"])
    print(f"mismatched: element {element_at[0]:.3e} material {material_at[0]:.3e}")
    floor = max(element_below[0], material_below[0])
    assert material_at[0] > 5.0 * floor
