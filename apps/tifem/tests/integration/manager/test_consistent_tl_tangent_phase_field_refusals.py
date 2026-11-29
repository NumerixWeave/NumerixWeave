"""Which integrators and laws take ``tl_tangent='consistent'``, and why the others do not.

Every integrator class states its own answer; a subclass does not inherit it. The implicit
phase-field plastic integrator accepts the tangent only on the corotational route with the
closest-point update and no equation of state, and each refusal names its reason. Routes
that are not covered (the explicit GTN routes, the dual-field explicit phase-field mechanics,
degraded elasticity) stop the build instead of falling back to another tangent.
"""

import gc

import pytest
import taichi as ti
from _helpers import hw_tangent as hw

_GTN_CARD = {
    "id": 0,
    "regions": [0],
    "type": "VoceHardening",
    "Elastic": {"E": hw.E_MOD, "nu": hw.NU, "rho": 7850.0},
    "Plastic": {
        "sigma0": 350.0e6,
        "Q_inf": 200.0e6,
        "b": 10.0,
        "m": 0.0,
        "edot0": 1.0,
        "alpha": 0.0,
        "T_ref": 293.0,
    },
    "Thermal": {"specific_heat": 460.0, "QT_factor": 0.9, "conductivity": 45.0},
    "GTN": {
        "q1": 1.5,
        "q2": 1.0,
        "fc": 0.15,
        "ff": 0.25,
        "f_N": 0.04,
        "nucleation_strain": 0.3,
        "gaussian_width": 0.1,
        "initial_void_fraction": 0.001,
    },
}


@pytest.fixture(scope="module", autouse=True)
def _release_taichi():
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _integrator_classes():
    from tifem.FE_integrators import (
        FE_integrator_Disp_Elastic,
        FE_integrator_Disp_Generalized_GTN,
        FE_integrator_Disp_GTN,
        FE_integrator_Disp_PF_Elastic,
        FE_integrator_Disp_PF_Plastic,
        FE_integrator_Disp_Plastic,
        FE_integrator_Disp_VPF,
    )

    return {
        "plastic": FE_integrator_Disp_Plastic.MechanicalIntegrator,
        "pf_plastic": FE_integrator_Disp_PF_Plastic.MechanicalPFIntegrator,
        "finite_strain": FE_integrator_Disp_Plastic.FiniteStrainMechanicalIntegrator,
        "gtn": FE_integrator_Disp_GTN.MechanicalIntegrator,
        "grouped_gtn": FE_integrator_Disp_GTN.GroupedExplicitGTNIntegrator,
        "generalized_gtn": FE_integrator_Disp_Generalized_GTN.MechanicalIntegrator,
        "grouped_generalized_gtn": (
            FE_integrator_Disp_Generalized_GTN.GroupedExplicitGeneralizedGTNIntegrator
        ),
        "vpf": FE_integrator_Disp_VPF.MechanicalVPFIntegrator,
        "elastic": FE_integrator_Disp_Elastic.MechanicalIntegrator,
        "pf_elastic": FE_integrator_Disp_PF_Elastic.MechanicalPFIntegrator,
    }


def test_each_integrator_class_states_its_own_capability():
    from tifem.FE_integrators._consistent_tl_tangent import consistent_tl_tangent_class_refusal

    classes = _integrator_classes()
    reasons = {name: consistent_tl_tangent_class_refusal(cls) for name, cls in classes.items()}
    assert reasons["plastic"] == ""
    assert reasons["pf_plastic"] == ""
    assert "finite-strain behaviour" in reasons["finite_strain"]
    assert reasons["gtn"] == ""
    for name in ("grouped_gtn", "generalized_gtn", "grouped_generalized_gtn"):
        assert "explicit dynamics only" in reasons[name], name
    assert "dual-field" in reasons["vpf"]
    assert "no corotational closest-point step" in reasons["elastic"]
    assert "no corotational closest-point step" in reasons["pf_elastic"]


def test_a_subclass_does_not_inherit_the_capability():
    from tifem.FE_integrators._consistent_tl_tangent import consistent_tl_tangent_class_refusal

    classes = _integrator_classes()
    for base in (classes["plastic"], classes["pf_plastic"]):
        derived = type("Derived", (base,), {})
        assert "does not declare" in consistent_tl_tangent_class_refusal(derived)
        declared = type("Declared", (base,), {"CONSISTENT_TL_TANGENT_REFUSAL": ""})
        assert consistent_tl_tangent_class_refusal(declared) == ""


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("grouped_gtn", "explicit dynamics only"),
        ("generalized_gtn", "explicit dynamics only"),
        ("vpf", "dual-field"),
        ("elastic", "closest-point"),
        ("pf_elastic", "closest-point"),
        ("finite_strain", "finite-strain behaviour"),
    ],
)
def test_factory_refuses_uncovered_classes_with_their_reason(name, reason):
    from tifem.Sim_managers.factories.operator_factory import _apply_consistent_tl_tangent

    cls = _integrator_classes()[name]
    with pytest.raises(NotImplementedError, match="tl_tangent='consistent'") as excinfo:
        _apply_consistent_tl_tangent(cls, None, False)
    message = str(excinfo.value)
    assert cls.__name__ in message and reason in message
    assert "FE_integrator_Disp_PF_Plastic" in message


def test_registered_finite_strain_route_is_refused_on_a_covered_class():
    from tifem.Sim_managers.factories.operator_factory import _apply_consistent_tl_tangent

    with pytest.raises(NotImplementedError, match="registered finite-strain route"):
        _apply_consistent_tl_tangent(_integrator_classes()["plastic"], None, True)
    # Class check only: nothing to arm without an instance.
    _apply_consistent_tl_tangent(_integrator_classes()["pf_plastic"], None, False)


def test_gtn_card_off_the_gtn_route_is_refused_by_the_schema(tmp_path):
    """Without ``damage.model='gtn'`` a GTN card would run on the plastic integrator; the schema
    refuses the deck before any integrator or tangent is chosen."""
    from tifem.Sim_managers.config.schema import SimConfig

    mesh = hw.write_hex8_cube(tmp_path / "cube.inp", 1)
    raw = hw.raw_config(mesh, tmp_path, tl_tangent="consistent", materials=[_GTN_CARD])
    with pytest.raises(ValueError, match=r"carry a GTN law .* physics\.damage is absent"):
        SimConfig(**raw)


def test_law_without_closest_point_jacobians_is_refused_by_the_tangent():
    """The integrator-side guard behind the schema: a law with no ``cpp_update_jacobians``
    cannot drive the consistent tangent, and the refusal names the law."""
    from tifem.FE_integrators._consistent_tl_tangent import consistent_tl_tangent_law_refusal

    class LawWithoutJacobians:
        pass

    assert consistent_tl_tangent_law_refusal(LawWithoutJacobians()) == (
        "LawWithoutJacobians does not provide the stress-update Jacobians"
    )


def test_degraded_elastic_phase_field_is_refused_at_build(tmp_path):
    mesh = hw.write_hex8_cube(tmp_path / "cube.inp", 1)
    card = hw.phase_field_card(0, "spall")
    card["type"] = "Elastic"
    del card["Plastic"]
    raw = hw.raw_config(
        mesh, tmp_path, tl_tangent="consistent", materials=[card], phase_field="spall"
    )
    with pytest.raises((NotImplementedError, RuntimeError), match="closest-point"):
        hw.build(raw)


def test_explicit_phase_field_mechanics_is_refused_by_the_schema(tmp_path):
    from tifem.Sim_managers.config.schema import SimConfig

    mesh = hw.write_hex8_cube(tmp_path / "cube.inp", 1)
    raw = hw.raw_config(
        mesh,
        tmp_path,
        tl_tangent="consistent",
        analysis_type="explicit_dynamic",
        materials=[hw.phase_field_card(0, "spall")],
        phase_field="spall",
    )
    with pytest.raises(ValueError, match="explicit_dynamic"):
        SimConfig(**raw)


def test_phase_field_plastic_integrator_reports_why_a_setting_is_not_covered(tmp_path):
    """Built with the default tangent, so every setting can be flipped before any kernel compiles."""
    mesh = hw.write_hex8_cube(tmp_path / "cube.inp", 1)
    raw = hw.raw_config(
        mesh,
        tmp_path,
        tl_tangent="symmetric",
        linear_solver="cg",
        materials=[hw.phase_field_card(0, "coupled", "mean_stress_unilateral")],
        phase_field="coupled",
    )
    step = hw.build(raw)
    (integrator,) = step.integrators
    law = step.sim.Constit
    assert type(integrator) is _integrator_classes()["pf_plastic"]
    assert integrator._tl_tangent_consistent is False
    assert integrator.consistent_tl_tangent_refusal() == ""
    # The undamaged Jacobians do not cover this law; the damaged ones do.
    assert "phase-field" in law.cpp_update_jacobians_refusal()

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

    assert "corotational" in refusal_with(integrator, "_formulation", "small_strain")
    assert "geometric_stiffness" in refusal_with(integrator, "_geometric_stiffness", False)
    assert "composed outside" in refusal_with(integrator, "_compose_pf_degradation", True)
    assert "not archived" in refusal_with(integrator, "has_plastic_archive", False)
    assert "closest-point" in refusal_with(law, "Stress_Update_Flag", "Cut_Plane_Visco")
    assert "equation of state" in refusal_with(law, "has_eos", True)
    assert "mean-stress slope" in refusal_with(law, "_dev_spall_closure_slope", None)
    assert integrator.consistent_tl_tangent_refusal() == ""
    del step
