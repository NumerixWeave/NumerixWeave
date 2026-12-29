"""When the classical GTN integrator takes ``tl_tangent='consistent'``, and why it does not.

The implicit corotational route with the implicit (Aravas) return and the standard hooks
arms the tangent at build. Every setting the tangent does not differentiate is refused with
its reason before any kernel compiles: another formulation, no stress terms, no committed
history (explicit analysis), the rate-tangent update (which the schema refuses first on an
implicit route), a hook whose derivatives the law does not know. The explicit GTN classes
keep refusing.
"""

import gc

import pytest
import taichi as ti
from _helpers import hw_tangent as hw


@pytest.fixture(scope="module", autouse=True)
def _release_taichi():
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _gtn_classes():
    from tifem.FE_integrators import FE_integrator_Disp_Generalized_GTN, FE_integrator_Disp_GTN

    return {
        "gtn": FE_integrator_Disp_GTN.MechanicalIntegrator,
        "grouped_gtn": FE_integrator_Disp_GTN.GroupedExplicitGTNIntegrator,
        "generalized_gtn": FE_integrator_Disp_Generalized_GTN.MechanicalIntegrator,
        "grouped_generalized_gtn": (
            FE_integrator_Disp_Generalized_GTN.GroupedExplicitGeneralizedGTNIntegrator
        ),
    }


def _raw(tmp_path, tl_tangent, **card_options):
    mesh = hw.write_hex8_cube(tmp_path / "cube.inp", 1)
    card = hw.gtn_card(0)
    card["GTN"].update(card_options)
    return hw.raw_config(
        mesh,
        tmp_path,
        tl_tangent=tl_tangent,
        linear_solver="gmres" if tl_tangent == "consistent" else "cg",
        materials=[card],
        gtn=True,
    )


def test_only_the_implicit_classical_class_declares_the_tangent():
    from tifem.FE_integrators._consistent_tl_tangent import consistent_tl_tangent_class_refusal

    classes = _gtn_classes()
    assert consistent_tl_tangent_class_refusal(classes["gtn"]) == ""
    for name in ("grouped_gtn", "generalized_gtn", "grouped_generalized_gtn"):
        assert "explicit dynamics only" in consistent_tl_tangent_class_refusal(classes[name])
    derived = type("Derived", (classes["gtn"],), {})
    assert "does not declare" in consistent_tl_tangent_class_refusal(derived)


def test_implicit_gtn_route_arms_the_tangent_at_build(tmp_path):
    step = hw.build(_raw(tmp_path, "consistent"))
    (integrator,) = step.integrators
    assert type(integrator) is _gtn_classes()["gtn"]
    assert integrator._tl_tangent_consistent is True
    assert tuple(integrator._tl_Apk1.shape) == (step.sim.NELM, step.sim.element.nGP)
    assert step.sim.Constit.implicit_update_jacobians_refusal() == ""
    del step


def test_gtn_local_return_tolerances_reach_the_bound_law(tmp_path):
    """``GTN.local_tol_res`` / ``local_tol_inc`` set the law the integrator binds before compile."""
    step = hw.build(_raw(tmp_path, "consistent"))
    (law,) = step.laws
    assert (law._tol_res_default, law._tol_inc_default) == (1e-6, 1e-10)
    del step, law
    step = hw.build(_raw(tmp_path, "consistent", local_tol_res=1e-13, local_tol_inc=1e-16))
    (law,) = step.laws
    assert (law._tol_res_default, law._tol_inc_default) == (1e-13, 1e-16)
    del step, law


def test_rate_tangent_update_is_refused_by_the_schema(tmp_path):
    """The schema refuses the rate tangent on every implicit route, before any build.

    The integrator keeps its own refusal for a law whose flag is flipped after the build (see
    ``test_gtn_integrator_reports_why_a_setting_is_not_covered``).
    """
    from tifem.Sim_managers.config.schema import SimConfig

    raw = _raw(tmp_path, "consistent", update_flag="rate_tangent")
    with pytest.raises(ValueError, match="update_flag='rate_tangent' requires"):
        SimConfig(**raw)


def test_explicit_gtn_is_refused_by_the_schema(tmp_path):
    from tifem.Sim_managers.config.schema import SimConfig

    raw = _raw(tmp_path, "consistent")
    raw["physics"]["mechanics"]["analysis_type"] = "explicit_dynamic"
    with pytest.raises(ValueError, match="explicit_dynamic"):
        SimConfig(**raw)


def test_gtn_integrator_reports_why_a_setting_is_not_covered(tmp_path):
    """Built with the default tangent, so every setting can be flipped before any kernel compiles."""
    from ticonstit.GTN import GursonGrowth, NucleationBundle

    step = hw.build(_raw(tmp_path, "symmetric"))
    (integrator,) = step.integrators
    law = step.sim.Constit
    assert type(integrator) is _gtn_classes()["gtn"]
    assert integrator._tl_tangent_consistent is False
    assert integrator.consistent_tl_tangent_refusal() == ""

    def refusal_with(owner, name, value):
        saved = getattr(owner, name)
        setattr(owner, name, value)
        try:
            reason = integrator.consistent_tl_tangent_refusal()
            with pytest.raises(NotImplementedError, match="tl_tangent='consistent'"):
                integrator.enable_consistent_tl_tangent()
        finally:
            setattr(owner, name, saved)
        assert integrator._tl_tangent_consistent is False
        return reason

    class _OtherGrowth(GursonGrowth):
        pass

    class _OtherNucleation(NucleationBundle):
        pass

    assert "corotational" in refusal_with(integrator, "_formulation", "small_strain")
    assert "geometric_stiffness" in refusal_with(integrator, "_geometric_stiffness", False)
    assert "not archived" in refusal_with(integrator, "has_gtn_committed_history", False)
    assert "implicit return map" in refusal_with(law, "GTN_Update_Flag", "Rate_Tangent")
    assert "void-growth" in refusal_with(law, "void_growth", _OtherGrowth(ti_type=ti.f64))
    other_nucleation = _OtherNucleation(law.nucleation._strain, law.nucleation._stress)
    assert "nucleation" in refusal_with(law, "nucleation", other_nucleation)
    assert "potential" in refusal_with(law, "porous_potential", object())
    assert integrator.consistent_tl_tangent_refusal() == ""
    del step
