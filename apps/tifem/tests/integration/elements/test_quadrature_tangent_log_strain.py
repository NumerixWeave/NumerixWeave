"""``physics.mechanics.element_tangent: quadrature`` with ``log_strain_j2`` and ``log_strain_hill``.

Both laws carry their elastic strain and plastic strain per point and update them in a
transaction that commits every point or none. The start-of-step state is set by hand on a
distorted mesh whose elements are turned in turn. There the action, the diagonal and the nodal
3x3 blocks equal those of the stored element tangents, a rejected return leaves nothing behind,
and whole loading, unloading and reloading runs take the same Newton iterations.
"""

from unittest.mock import patch

import numpy as np
import pytest
from _helpers.quadrature_tangent import (
    STATES,
    TANGENTS,
    action,
    build_model,
    direction,
    excess,
    linearised,
    load_cycle,
    mirrored,
    nodal_blocks,
    run_cycle,
    set_log_strain_start,
)

from tifem.capabilities.authoring_data.source_inventory import find_repo_root

pytestmark = [
    pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test"),
    pytest.mark.small_models,
]

FINITE = "total_lagrangian"
J2, HILL = ("hencky_j2",), ("hencky_hill",)
HILL_PAIR = ("hencky_hill_straight", "hencky_hill_turned")
"""Two cards with one law, each with an orientation of its own."""
EXACT = {"mechanics": {"tl_tangent": "exact"}}


def _one_point(raw):
    raw["mesh"]["integration"] = "reduced"


CASES = [
    pytest.param("hex8", J2, {}, id="hex8-j2"),
    pytest.param("hex8", HILL, {}, id="hex8-hill"),
    pytest.param("tet10", HILL, {}, id="tet10-hill"),
    pytest.param("tet4", HILL, {"geometric": False}, id="tet4-hill-no-geometric"),
    pytest.param("hex8", HILL, {**EXACT, "edit": _one_point}, id="hex8-one-point-hill-exact"),
    pytest.param("hex20", J2, EXACT, id="hex20-j2-exact"),
    pytest.param("tet4", HILL, EXACT, id="tet4-hill-exact"),
    pytest.param("tet10", J2, EXACT, id="tet10-j2-exact"),
    pytest.param("tet4", HILL_PAIR, {}, id="tet4-two-hill-cards"),
]


@pytest.mark.parametrize(("family", "laws", "options"), CASES)
def test_action_diagonal_and_blocks_equal_the_stored_tangent(tmp_path, family, laws, options):
    stored, model = (
        build_model(tmp_path / tangent, family, FINITE, laws, tangent=tangent, **options)
        for tangent in TANGENTS
    )
    points = model.local.points
    v = direction(points)
    if len(laws) > 1:
        # The orientation of its own card, before the start below sets the same by hand.
        turned = np.arange(model.sim.NELM) % 2
        np.testing.assert_array_equal(model.sim.orient_id.to_numpy(), turned)
    products = {}
    for state, share_hard in STATES.items():
        results = []
        for m in (stored, model):
            u = set_log_strain_start(m.sim, points, share_hard)
            results.append(linearised(m.op, m.sim, u, v))
            results[-1]["history"] = m.sim.be_t.to_numpy()
        flowing = np.mean(model.sim.ep_t.to_numpy() > model.sim.ep_t0.to_numpy())
        assert flowing == pytest.approx(1.0 - share_hard), state
        for name, reference in results[0].items():
            assert excess(results[1][name], reference) <= 1.0, (state, name)
        products[state] = results[1]["action"]
    assert excess(products["loaded"], products["unloaded"]) > 1.0e6
    assert excess(products["loaded"], products["yielding"]) > 1.0e6

    # The tangent stays that of the last update: neither a residual at another displacement, as
    # in a line search, nor a change of anything the law reads moves it.
    model.sim.Displacement.from_numpy(u + 1.0e-3 * v)
    model.op.assemble_residual(None, None, None)
    for name in ("Displacement", "Displacement0", "be_t0", "ep_t0", "Stress"):
        getattr(model.sim, name).fill(0.0)
    assert excess(action(model.op, v), products["yielding"]) <= 1.0


@pytest.mark.parametrize(
    ("family", "options", "values"),
    [("hex8", {}, 42), ("tet10", EXACT, 81)],
    ids=["symmetric", "exact"],
)
def test_the_moduli_are_kept_once_and_the_law_runs_once_per_update(
    tmp_path, family, options, values
):
    op = build_model(
        tmp_path, family, FINITE, HILL, tangent="quadrature", preconditioner="none", **options
    ).op
    integrator, sim = op.integrator, op.sim
    sim.dt = 0.1
    v = direction(sim.position.to_numpy())
    transaction = integrator._run_oriented_hist_transaction
    with patch.object(integrator, "_run_oriented_hist_transaction", wraps=transaction) as run:
        op.assemble_residual(None, None, None)
        op.update_operator(None, {"force": True})
        assert [call.args[0] for call in run.call_args_list] == [False, True]
        action(op, v)
        assert run.call_count == 2
    assert getattr(sim, "Ktangent", None) is None
    assert integrator._tl_hist_C6 is None and integrator._tl_hist_A is None
    assert integrator._qt_points.n == values
    assert integrator._qt_points.shape == (sim.NELM, sim.element.nGP)
    assert (integrator._qt_displacement is None) is (values == 81)


def _bonded_blocks(raw):
    """Two blocks joined by a cohesive face that softens at an opening of 3e-4."""
    demo = find_repo_root() / "examples" / "fem" / "demos" / "24_cohesive_interface"
    raw["mesh"].update(
        file=str(demo / "meshes" / "two_block_cohesive.inp"), cohesive_block="COHESIVE_QUAD4"
    )
    strength = {"sigma_n": 30.0, "sigma_s": 30.0, "G_Ic": 0.03, "G_IIc": 0.03}
    raw["materials"].append(
        {
            "id": 1,
            "regions": [1],
            "type": "Cohesive",
            "Cohesive": {**strength, "K_n": 1.0e5, "K_s": 1.0e5},
        }
    )
    raw["boundary_conditions"] = {
        "dirichlet": [
            {"field": "displacement", "region": "bottom", "components": ["x", "y", "z"], "value": 0}
        ]
    }


def test_a_cohesive_interface_adds_its_part_beside_the_card(tmp_path):
    results = []
    for tangent in TANGENTS:
        model = build_model(
            tmp_path / tangent, "hex8", FINITE, HILL, tangent=tangent, edit=_bonded_blocks
        )
        op, sim = model.op, model.sim
        points = sim.position.to_numpy()
        v = direction(points)
        u = set_log_strain_start(sim, points, 0.5)
        upper = np.unique(sim.cohesive_element.connectivity.to_numpy()[:, 4:])
        u[upper] += [2.0e-4, 0.0, 8.0e-4]
        results.append(linearised(op, sim, u, v))
    for name, reference in results[0].items():
        assert excess(results[1][name], reference) <= 1.0, name
    # The interface softens, and the product holds its part.
    blocks, _ = op.cohesive_element_tangents()
    assert np.linalg.eigvalsh(0.5 * (blocks + blocks.transpose(0, 2, 1))).min() < -1.0
    op._cohesive = None
    assert excess(action(op, v), results[1]["action"]) > 1.0e6


def test_a_rejected_return_commits_nothing_and_the_next_step_runs(tmp_path):
    model = build_model(tmp_path, "tet4", FINITE, HILL, tangent="quadrature")
    op, sim, points = model.op, model.sim, model.local.points
    v = direction(points)
    u = set_log_strain_start(sim, points, 0.5)
    before = linearised(op, sim, u, v)
    history = sim.be_t.to_numpy(), sim.ep_t.to_numpy()

    # Turned inside out, no point has a logarithmic strain.
    sim.Displacement.from_numpy(mirrored(points))
    with pytest.raises(RuntimeError, match=r"Calc_Element_Stiffness.*REJECTED"):
        op.update_operator(None, {"force": True})
    np.testing.assert_array_equal(sim.be_t.to_numpy(), history[0])
    np.testing.assert_array_equal(sim.ep_t.to_numpy(), history[1])
    assert not op.integrator._qt_points.to_numpy().any()

    after = linearised(op, sim, u, v)
    for name in before:
        assert excess(after[name], before[name]) <= 1.0, name

    # A rejected residual leaves the tangent of the last update in use.
    sim.Displacement.from_numpy(mirrored(points))
    with pytest.raises(RuntimeError, match=r"Calc_Inner_Force.*REJECTED"):
        op.assemble_residual(None, None, None)
    np.testing.assert_array_equal(action(op, v), after["action"])
    np.testing.assert_array_equal(nodal_blocks(op, len(points)), after["blocks"])


def test_routes_without_the_tangent_are_refused_by_the_integrator(tmp_path):
    integrator = build_model(tmp_path, "hex8", FINITE, J2, **EXACT).op.integrator
    with pytest.raises(NotImplementedError, match=r"keep 648 values per element .* 576"):
        integrator.enable_quadrature_tangent()
    integrator._oriented_hist_transactional = False
    with pytest.raises(NotImplementedError, match="only through its staged update"):
        integrator.enable_quadrature_tangent()
    assert integrator._quadrature_tangent is False


@pytest.mark.parametrize(
    ("family", "laws", "analysis", "options"),
    [
        ("hex8", HILL, "quasi_static", {"preconditioner": "block_jacobi"}),
        ("tet4", HILL, "quasi_static", EXACT),
        ("hex8", J2, "implicit_dynamic", {}),
        ("tet10", HILL, "implicit_dynamic", {}),
    ],
    ids=["hill", "hill-exact", "dynamic-j2", "dynamic-hill"],
)
def test_a_load_cycle_takes_the_same_newton_iterations(tmp_path, family, laws, analysis, options):
    runs = []
    for tangent in TANGENTS:
        model = build_model(
            tmp_path / tangent,
            family,
            FINITE,
            laws,
            tangent=tangent,
            edit=load_cycle(analysis),
            **options,
        )
        runs.append(run_cycle(model, "Displacement", "ep_t"))
    strain = [state["ep_t"].max() for _, state in runs[0]]
    assert strain[1] > 5.0e-3 and strain[-1] > strain[1]
    assert [count for count, _ in runs[1]] == [count for count, _ in runs[0]]
    for (_, stored), (_, quadrature) in zip(*runs, strict=True):
        assert excess(quadrature["Displacement"], stored["Displacement"], rtol=1.0e-7) <= 1.0
        assert excess(quadrature["ep_t"], stored["ep_t"], rtol=1.0e-6) <= 1.0
