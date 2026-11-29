"""``tl_tangent='consistent'`` is refused wherever its tangent is not implemented.

A route or law without the consistent tangent must stop the build with an error that
names it; nothing may fall back to another tangent. The stress-only element dump stays
available and must not disturb the tangent or the accepted state.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers import hw_tangent as hw

_ELASTIC_CARD = {
    "regions": [0],
    "type": "Elastic",
    "Elastic": {"E": hw.E_MOD, "nu": hw.NU, "rho": 7850.0},
}


@pytest.fixture(scope="module", autouse=True)
def _release_taichi():
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def test_elastic_route_is_refused(tmp_path):
    mesh = hw.write_hex8_cube(tmp_path / "cube.inp", 1)
    raw = hw.raw_config(
        mesh, tmp_path, tl_tangent="consistent", materials=[{"id": 0, **_ELASTIC_CARD}]
    )
    with pytest.raises((NotImplementedError, RuntimeError), match="tl_tangent='consistent'"):
        hw.build(raw)


def test_elastic_card_beside_a_plastic_one_is_covered(tmp_path):
    """In a mixed mesh the Elastic card runs the constant elastic integrator, whose
    St.-Venant-Kirchhoff tangent is already the derivative of its force, and the plastic card
    the consistent tangent on its own rows of the plastic state (the default layout stores that
    state on the plastic elements only): the assembled tangent is the derivative for both."""
    from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
        MechanicalIntegrator as ElasticIntegrator,
    )

    mesh = hw.write_hex8_cube(tmp_path / "cube.inp", 2, material_ids=(7, 101))
    materials = [hw.power_law_card(7), {"id": 101, **_ELASTIC_CARD, "regions": [101]}]
    raw = hw.raw_config(mesh, tmp_path, tl_tangent="consistent", materials=materials)
    step = hw.build(raw, local_tolerance=1e-13)
    assert step.sim.fields.metadata.mode == "compact"
    elastic = [i for i in step.integrators if isinstance(i, ElasticIntegrator)]
    plastic = [i for i in step.integrators if not isinstance(i, ElasticIntegrator)]
    assert len(elastic) == len(plastic) == 1
    assert plastic[0]._tl_tangent_consistent
    rng = np.random.default_rng(7)
    F_n = hw.rotation([0.2, -0.1, 0.3]) @ (np.eye(3) + 0.02 * rng.standard_normal((3, 3)))
    F = hw.rotation([0.05, -0.1, 0.075]) @ (F_n + 6.0e-3 * rng.standard_normal((3, 3)))
    u0 = hw.affine_displacement(step.points, F_n)
    u = hw.affine_displacement(step.points, F)
    step.set_start(u0, np.array([3.0e8, -1.0e8, 0.5e8, 1.2e8, -0.8e8, 0.6e8]), 0.0, 1.0e-3)
    step.internal_force(u)
    # Every row of the partial plastic state belongs to the plastic card.
    peeq = step.sim.PEEQ.to_numpy()
    assert peeq.shape[0] == plastic[0]._group_elem_host.size
    assert peeq.max() > 0.0
    sizes = (1e-6, 1e-7, 1e-8, 1e-9, 1e-10)
    errors = hw.directional_errors(step, u, rng.standard_normal(step.points.shape), sizes)
    assert errors.min() < 5e-9, errors
    del step


def test_law_without_update_jacobians_is_refused():
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import consistent_tl_tangent_law_refusal

    assert "does not provide" in consistent_tl_tangent_law_refusal(object())


def test_integrator_reports_why_a_route_is_not_covered(tmp_path):
    mesh = hw.write_hex8_cube(tmp_path / "cube.inp", 1)
    step = hw.build(hw.raw_config(mesh, tmp_path, tl_tangent="symmetric", linear_solver="cg"))
    (integrator,) = step.integrators
    assert integrator._tl_tangent_consistent is False
    assert integrator._tl_Apk1 is None
    assert integrator.consistent_tl_tangent_refusal() == ""

    integrator._geometric_stiffness = False
    assert "geometric_stiffness" in integrator.consistent_tl_tangent_refusal()
    with pytest.raises(NotImplementedError, match="geometric_stiffness"):
        integrator.enable_consistent_tl_tangent()
    integrator._geometric_stiffness = True
    integrator._finite_strain_state_hist = True
    assert "corotational" in integrator.consistent_tl_tangent_refusal()
    del step


def test_stress_only_dump_leaves_tangent_and_state_untouched(tmp_path):
    mesh = hw.write_hex8_cube(tmp_path / "cube.inp", 2)
    step = hw.build(hw.raw_config(mesh, tmp_path, tl_tangent="consistent"))
    (integrator,) = step.integrators
    rng = np.random.default_rng(4)
    u0 = 1.0e-5 * rng.standard_normal(step.points.shape)
    u = u0 + 1.0e-4 * rng.standard_normal(step.points.shape)
    direction = rng.standard_normal(step.points.shape)
    step.set_start(u0, np.array([2.0e8, -1.0e8, 0.5e8, 1.0e8, 0.0, 0.0]), 0.0, 1.0e-3)
    step.internal_force(u)
    step.assemble_tangent(u)
    action = step.tangent_action(direction)
    archive = step.start_state()
    scratch = integrator._tl_Apk1.to_numpy().copy()
    element_tangent = step.sim.Ktangent.to_numpy().copy()

    with pytest.raises(NotImplementedError, match="C_PK2"):
        integrator.collect_element_dump(["PK2", "C_PK2"])
    dump = integrator.collect_element_dump(["PK2"])
    assert dump["PK2"].shape == (step.sim.NELM, step.sim.element.nGP, 3, 3)

    np.testing.assert_array_equal(integrator._tl_Apk1.to_numpy(), scratch)
    np.testing.assert_array_equal(step.sim.Ktangent.to_numpy(), element_tangent)
    # K v scatters element products into the nodes with atomics, whose order is not fixed
    # on CUDA, so each application agrees with the first to round-off rather than bitwise.
    tolerance = {"rtol": 1.0e-12, "atol": 1.0e-12 * np.abs(action).max()}
    np.testing.assert_allclose(step.tangent_action(direction), action, **tolerance)
    for name, value in archive.items():
        np.testing.assert_array_equal(getattr(step.sim, name).to_numpy(), value)
    step.assemble_tangent(u)
    np.testing.assert_allclose(step.tangent_action(direction), action, **tolerance)
    del step
