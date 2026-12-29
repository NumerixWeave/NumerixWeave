"""``physics.mechanics.element_tangent: quadrature`` against the stored element tangents.

On a distorted mesh in a rotated and stretched state the action, the diagonal and the nodal 3x3
blocks equal those of the stored tangents to round-off, for every element family, law and
stabilisation the option takes, and no element matrix is allocated.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb
from _helpers.quadrature_tangent import (
    LAWS,
    action,
    build_model,
    deformed,
    direction,
    excess,
    nodal_blocks,
)

from tifem.Sim_managers.elastic_field import elastic_field_law
from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver

pytestmark = [
    pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test"),
    pytest.mark.small_models,
]

SMALL, FINITE = "small_strain", "total_lagrangian"

CASES = [
    pytest.param("hex8", SMALL, ("isotropic",), {}, id="hex8-small"),
    pytest.param("hex20", SMALL, ("isotropic",), {}, id="hex20-small"),
    pytest.param("tet4", SMALL, ("isotropic",), {}, id="tet4-small"),
    pytest.param("tet10", SMALL, ("isotropic",), {}, id="tet10-small"),
    pytest.param("hex8", SMALL, ("field",), {}, id="hex8-small-field"),
    pytest.param("hex8", SMALL, ("isotropic",), {"hourglass": True}, id="hex8-small-hourglass"),
    pytest.param("hex8", SMALL, ("isotropic", "stiff"), {}, id="hex8-small-two-cards"),
    pytest.param("hex8", FINITE, ("isotropic",), {}, id="hex8-finite"),
    pytest.param("hex20", FINITE, ("isotropic",), {}, id="hex20-finite"),
    pytest.param("tet4", FINITE, ("isotropic",), {}, id="tet4-finite"),
    pytest.param("tet10", FINITE, ("isotropic",), {}, id="tet10-finite"),
    pytest.param(
        "hex8", FINITE, ("isotropic",), {"geometric": False}, id="hex8-finite-no-geometric"
    ),
    pytest.param("hex8", FINITE, ("isotropic",), {"hourglass": True}, id="hex8-finite-hourglass"),
    pytest.param(
        "hex8",
        FINITE,
        ("isotropic",),
        {"hourglass": True, "geometric": False},
        id="hex8-finite-hourglass-no-geometric",
    ),
    pytest.param("hex8", FINITE, ("orthotropic",), {}, id="hex8-finite-orthotropic"),
    pytest.param("hex8", FINITE, ("field",), {}, id="hex8-finite-field"),
    pytest.param("tet10", FINITE, ("neo_hookean",), {}, id="tet10-finite-neo-hookean"),
    pytest.param(
        "hex8", FINITE, ("neo_hookean", "stvenant_kirchhoff"), {}, id="hex8-finite-two-cards"
    ),
]


def _linearised(op, sim, u, v):
    """Action, diagonal and nodal blocks of the tangent at ``u``."""
    sim.Displacement.from_numpy(u)
    op.update_operator(None)
    return {
        "action": action(op, v),
        "diagonal": sim.GlobalDiag.to_numpy(),
        "blocks": nodal_blocks(op, len(u)),
    }


@pytest.mark.parametrize(("family", "formulation", "laws", "options"), CASES)
def test_action_diagonal_and_blocks_equal_the_stored_tangent(
    tmp_path, family, formulation, laws, options
):
    models = [
        build_model(tmp_path / str(tangent), family, formulation, laws, tangent=tangent, **options)
        for tangent in (None, "quadrature")
    ]
    points = models[0].local.points
    u, v = deformed(points), direction(points)
    stored, quadrature = (_linearised(m.op, m.sim, u, v) for m in models)
    for name, reference in stored.items():
        assert excess(quadrature[name], reference) <= 1.0, name
    assert np.sum(v * quadrature["action"]) == pytest.approx(
        np.sum(v * stored["action"]), rel=1.0e-10
    )

    # The tangent stays that of the last update while the displacement moves. On several threads
    # and on a GPU the order of the nodal sums is not fixed, so round-off remains.
    op, sim = models[1].op, models[1].sim
    sim.Displacement.from_numpy(0.5 * u)
    assert excess(action(op, v), quadrature["action"]) <= 1.0
    if formulation == FINITE:
        op.update_operator(None)
        assert excess(action(op, v), quadrature["action"]) > 1.0e6


@pytest.mark.parametrize(
    ("formulation", "law", "values"),
    [(SMALL, "isotropic", 0), (FINITE, "isotropic", 0), (FINITE, "neo_hookean", 27)],
)
def test_no_element_matrix_is_allocated(tmp_path, formulation, law, values):
    default = build_model(tmp_path / "default", "hex8", formulation, (law,))
    assert default.manager.config.physics.mechanics.element_tangent == "stored"
    assert default.op.integrator._quadrature_tangent is False
    assert default.op.integrator._qt_displacement is None
    assert default.sim.Ktangent.to_numpy().shape == (6, 24, 24)

    model = build_model(tmp_path / "points", "hex8", formulation, (law,), tangent="quadrature")
    integrator = model.op.integrator
    assert integrator._quadrature_tangent is True
    assert getattr(model.sim, "Ktangent", None) is None
    assert model.sim.GlobalDiag.shape == (len(model.local.points),)
    if values:
        assert integrator._qt_points.to_numpy().shape == (6, 8, values)
    else:
        assert integrator._qt_points is None
    assert (integrator._qt_displacement is None) is (formulation == SMALL)


def test_the_hourglass_rotation_is_kept_from_the_update(tmp_path):
    model = build_model(tmp_path, "hex8", FINITE, tangent="quadrature", hourglass=True)
    op, sim, integrator = model.op, model.sim, model.op.integrator
    u, v = deformed(model.local.points), direction(model.local.points)
    reference = _linearised(op, sim, u, v)["action"]

    gradients = integrator._hg_gbar.to_numpy()
    F = np.eye(3) + np.einsum("eai,eaj->eij", u[sim.ICON.to_numpy()], gradients)
    left, _, right = np.linalg.svd(F)
    kept = integrator._qt_rotation.to_numpy()
    np.testing.assert_allclose(kept, left @ right, rtol=0.0, atol=1.0e-12)

    # An application reads the kept rotation and forms none.
    integrator._qt_rotation.from_numpy(np.tile(np.eye(3), (len(kept), 1, 1)))
    assert excess(action(op, v), reference) > 1.0e6


def test_the_cards_of_one_operator_copy_the_displacement_once(tmp_path):
    laws = ("neo_hookean", "stvenant_kirchhoff")
    op = build_model(tmp_path, "hex8", FINITE, laws, tangent="quadrature").op
    kept = [group.integrator._qt_displacement for group in op.group_operators]
    assert len(kept) == 2 and kept[0] is kept[1]
    with patch.object(kept[0], "copy_from", wraps=kept[0].copy_from) as copy:
        op.update_operator(None)
    assert copy.call_count == 1


def test_an_asymmetric_stiffness_field_is_refused(tmp_path):
    """The field law accepts 0.5 beside an entry of 1e10; only one triangle would be kept."""
    asymmetric = np.diag([1.0e10, 1.0, 1.0, 1.0, 1.0, 1.0])
    asymmetric[0, 1] = 0.5
    rounded = np.array(LAWS["field"]["Elastic"]["C_voigt"])
    rounded[0, 1] = np.nextafter(rounded[0, 1], np.inf)
    for tangent in ("stored", "quadrature"):
        model = build_model(tmp_path / tangent, "hex8", FINITE, ("field",), tangent=tangent)
        law = elastic_field_law(model.sim)
        law.set_C_voigt(rounded)
        model.op.update_operator(None)
        law.set_C_voigt(asymmetric)
        if tangent == "stored":
            model.op.update_operator(None)
            continue
        with pytest.raises(ValueError, match=r"C_voigt\[0, 1\] and C_voigt\[1, 0\] differ by 5\."):
            model.op.update_operator(None)


@pytest.mark.parametrize("tangent", ["stored", "quadrature"])
def test_a_refilled_field_replaces_the_tangent_an_implicit_step_holds(tmp_path, tangent):
    model = build_model(tmp_path, "hex8", SMALL, ("field",), tangent=tangent)
    op, sim, v = model.op, model.sim, direction(model.local.points)
    solver = MechanicalSubSolver(op, MagicMock(nonlinear=None), model.manager.config, sim)
    assert solver.constant_tangent
    solver._refresh_implicit_tangent()
    revision = op.tangent_revision
    product, diagonal = action(op, v), sim.GlobalDiag.to_numpy()
    solver._refresh_implicit_tangent()
    assert op.tangent_revision == revision

    law = elastic_field_law(sim)
    law.set_C_voigt(2.0 * law.get_C_voigt())
    solver._refresh_implicit_tangent()
    assert op.tangent_revision == revision + 1
    assert excess(sim.GlobalDiag.to_numpy(), 2.0 * diagonal) <= 1.0
    assert excess(action(op, v), 2.0 * product) <= 1.0


@pytest.mark.parametrize("formulation", [SMALL, FINITE])
def test_a_thermal_eigenstrain_enters_the_tangent(tmp_path, formulation):
    """Two bars 400 K above their stress-free temperature, with a large expansion."""
    X = eb.bar_nodes(2)
    u, v = deformed(X), direction(X)
    results = []
    for tangent in ("stored", "quadrature"):
        raw = eb.bar_config(
            eb.write_bar(tmp_path / tangent / "bar.inp", (0, 0)),
            tmp_path / tangent / "out",
            [eb.card(0, alpha=2.0e-4, t_sf=300.0)],
            eb.dirichlet("free", 2),
            t0=700.0,
            formulation=formulation,
        )
        raw["physics"]["mechanics"]["element_tangent"] = tangent
        raw["allow_experimental"] = tangent == "quadrature"
        # Each build starts a new Taichi program, so the results are read before the next one.
        op = eb.build(raw).components.fe_operators["mechanical"]
        assert op.integrator._eig_on
        op.sim.Temperature.from_numpy(np.full(len(X), 700.0))
        hot = _linearised(op, op.sim, u, v)
        op.sim.Temperature.from_numpy(np.full(len(X), 300.0))
        cold = _linearised(op, op.sim, u, v)
        results.append((hot, cold))
    for state, reference in zip(results[1], results[0], strict=True):
        for name in reference:
            assert excess(state[name], reference[name]) <= 1.0, name
    if formulation == FINITE:
        hot, cold = results[1]
        assert excess(hot["action"], cold["action"]) > 1.0e6


@pytest.mark.parametrize("preconditioner", ["none", "diagonal", "block_jacobi"])
def test_a_static_solve_ends_at_the_solution_of_the_stored_tangent(tmp_path, preconditioner):
    """Newton-Krylov on the held and loaded mesh at finite strain, with each preconditioner."""
    solutions = []
    for tangent in ("stored", "quadrature"):
        model = build_model(
            tmp_path / tangent, "hex8", FINITE, tangent=tangent, preconditioner=preconditioner
        )
        result = model.manager.solve_static(t=1.0)
        assert result.converged, result
        solutions.append(model.sim.Displacement.to_numpy())
    # Two Newton iterations stopped at a relative residual of 1e-12: the condition number of
    # the matrix separates them by more than round-off.
    assert excess(solutions[1], solutions[0], rtol=1.0e-8) <= 1.0


def test_routes_without_the_action_are_refused_by_the_integrator(tmp_path):
    integrator = build_model(tmp_path, "hex8", FINITE).op.integrator
    integrator._oriented_eval_pk1_hist = True
    with pytest.raises(NotImplementedError, match="finite-strain history"):
        integrator.enable_quadrature_tangent()
    integrator._oriented_eval_pk1_hist = False
    integrator._hg_factored_tangent = True
    with pytest.raises(NotImplementedError, match="factored hourglass tangent"):
        integrator.enable_quadrature_tangent()
    assert integrator._quadrature_tangent is False
