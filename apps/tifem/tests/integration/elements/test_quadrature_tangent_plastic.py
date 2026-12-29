"""``physics.mechanics.element_tangent: quadrature`` with rate-form plastic cards.

The start-of-step state is set by hand on a distorted mesh, so that all points, no point or
every second point yields in the step. There the action, the diagonal and the nodal 3x3 blocks
equal those of the stored element tangents to round-off, for every element family and every
``tl_tangent``. Whole loading, unloading and reloading runs take the same Newton iterations
with both forms.
"""

from unittest.mock import patch

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb
from _helpers.quadrature_tangent import (
    LAWS,
    STATES,
    TANGENTS,
    action,
    build_model,
    deformed,
    direction,
    excess,
    hard_points,
    linearised,
    load_cycle,
    run_cycle,
    step_displacement,
)

from tifem.FE_integrators import _native_stiffness
from tifem.Sim_managers.allocation.execution_storage import ExecutionStorageRegistry

pytestmark = [
    pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test"),
    pytest.mark.small_models,
]

SMALL, FINITE = "small_strain", "total_lagrangian"
EXACT, CONSISTENT = {"tl_tangent": "exact"}, {"tl_tangent": "consistent"}
PLASTIC, VISCOPLASTIC = ("plastic",), ("viscoplastic",)
MIXED, CARDS = ("plastic", "isotropic", "viscoplastic"), ("viscoplastic", "isotropic")
CASES = [
    pytest.param("hex8", SMALL, VISCOPLASTIC, {}, id="hex8-small"),
    pytest.param("hex20", SMALL, PLASTIC, {}, id="hex20-small"),
    pytest.param("tet4", SMALL, PLASTIC, {}, id="tet4-small"),
    pytest.param("tet10", SMALL, VISCOPLASTIC, {}, id="tet10-small"),
    pytest.param("hex8", SMALL, PLASTIC, {"hourglass": True}, id="hex8-small-hourglass"),
    pytest.param("hex8", SMALL, MIXED, {}, id="hex8-small-elastic-and-plastic"),
    pytest.param("hex8", FINITE, VISCOPLASTIC, {}, id="hex8-finite"),
    pytest.param("hex20", FINITE, PLASTIC, {}, id="hex20-finite"),
    pytest.param("tet4", FINITE, PLASTIC, {}, id="tet4-finite"),
    pytest.param("tet10", FINITE, VISCOPLASTIC, {}, id="tet10-finite"),
    pytest.param("hex8", FINITE, PLASTIC, {"geometric": False}, id="hex8-finite-no-geometric"),
    pytest.param("hex8", FINITE, MIXED, {}, id="hex8-finite-elastic-and-plastic"),
    pytest.param("hex8", FINITE, VISCOPLASTIC, {"mechanics": EXACT}, id="hex8-exact"),
    pytest.param("hex20", FINITE, PLASTIC, {"mechanics": EXACT}, id="hex20-exact"),
    pytest.param("tet4", FINITE, PLASTIC, {"mechanics": EXACT}, id="tet4-exact"),
    pytest.param("tet10", FINITE, CARDS, {"mechanics": EXACT}, id="tet10-exact-mixed"),
    pytest.param("hex20", FINITE, PLASTIC, {"mechanics": CONSISTENT}, id="hex20-consistent"),
    pytest.param("tet4", FINITE, PLASTIC, {"mechanics": CONSISTENT}, id="tet4-consistent"),
    pytest.param("tet10", FINITE, CARDS, {"mechanics": CONSISTENT}, id="tet10-consistent-mixed"),
]


def _set_start(op, sim, points, share_hard):
    """Set the accepted state, with a stress that differs from point to point, and return the
    displacement of the step."""
    rng = np.random.default_rng(5)
    u0, u = step_displacement(points, 2.0e-4 * rng.standard_normal(points.shape))
    sim.dt = 0.1
    sim.Displacement.from_numpy(u0)
    sim.Displacement0.from_numpy(u0)
    op.assemble_residual(None, None, None)
    sim.Strain0.copy_from(sim.Strain)
    sim.Stress0.from_numpy(0.3 * rng.standard_normal(sim.Stress0.to_numpy().shape))
    sim.PEEQ0.from_numpy(hard_points(sim.PEEQ0.shape, share_hard))
    sim.El_Temp0.fill(293.15)
    return u


@pytest.mark.parametrize(("family", "formulation", "laws", "options"), CASES)
def test_action_diagonal_and_blocks_equal_the_stored_tangent(
    tmp_path, family, formulation, laws, options
):
    stored, model = (
        build_model(tmp_path / tangent, family, formulation, laws, tangent=tangent, **options)
        for tangent in TANGENTS
    )
    points = model.local.points
    v = direction(points)
    products = {}
    for state, share_hard in STATES.items():
        results = []
        for m in (stored, model):
            u = _set_start(m.op, m.sim, points, share_hard)
            results.append(linearised(m.op, m.sim, u, v))
        yielded = np.mean(model.sim.PEEQ.to_numpy() > model.sim.PEEQ0.to_numpy())
        if "isotropic" in laws and state != "unloaded":
            assert 0.0 < yielded < 1.0
        else:
            assert yielded == pytest.approx(1.0 - share_hard), state
        for name, reference in results[0].items():
            assert excess(results[1][name], reference) <= 1.0, (state, name)
        products[state] = results[1]["action"]
    assert excess(products["loaded"], products["unloaded"]) > 1.0e6
    assert excess(products["loaded"], products["yielding"]) > 1.0e6

    # An application evaluates no law: nothing it could read moves the kept tangent. The order of
    # the nodal sums, and with it round-off, is not fixed on several threads and on a GPU.
    for name in ("Displacement", "Displacement0", "Stress", "Stress0", "Strain0", "PEEQ0"):
        getattr(model.sim, name).fill(0.0)
    assert excess(action(model.op, v), products["yielding"]) <= 1.0


@pytest.mark.parametrize(
    ("family", "formulation", "mechanics", "values"),
    [
        ("hex8", SMALL, None, 27),
        ("hex8", FINITE, None, 27),
        ("hex8", FINITE, EXACT, 42),
        ("tet10", FINITE, CONSISTENT, 81),
    ],
    ids=["small", "symmetric", "exact", "consistent"],
)
def test_only_the_point_values_are_allocated(tmp_path, family, formulation, mechanics, values):
    default = build_model(
        tmp_path / "default", family, formulation, PLASTIC, mechanics=mechanics
    ).op.integrator
    assert default._quadrature_tangent is False and default._qt_points is None
    assert default.Sim.Ktangent is not None

    op = build_model(
        tmp_path / "points", family, formulation, PLASTIC, tangent="quadrature", mechanics=mechanics
    ).op
    integrator = op.integrator
    assert getattr(op.sim, "Ktangent", None) is None
    assert not hasattr(integrator, "_tl_Cmat") and not hasattr(integrator, "_tl_Spk2")
    kept = integrator._qt_points
    assert integrator._tl_Apk1 is None
    assert kept.shape == (integrator.NELM, op.sim.element.nGP) and kept.n == values
    assert (integrator._qt_displacement is None) is (values == 81 or formulation == SMALL)

    # One launch of the law per update, none per application.
    op.sim.dt = 1.0
    with patch.object(
        integrator, "_launch_state_ranges", wraps=integrator._launch_state_ranges
    ) as launch:
        op.update_operator(None, {"force": True})
        assert launch.call_count == 1
        action(op, direction(op.sim.position.to_numpy()))
        assert launch.call_count == 1


@pytest.mark.parametrize("laws", [PLASTIC, MIXED], ids=["one-card", "elastic-and-plastic"])
def test_the_consistent_tangent_allocates_no_assembly_storage(tmp_path, laws):
    """HEX20 under the split assembly, which CUDA selects for it: neither its workspace nor the
    ``dP/dF`` of the whole mesh is allocated, and the elements of an elastic card keep nothing.
    """
    previous = _native_stiffness.set_form_override(_native_stiffness.SPLIT)
    try:
        for tangent in TANGENTS:
            op = build_model(
                tmp_path / tangent, "hex20", FINITE, laws, tangent=tangent, mechanics=CONSISTENT
            ).op
            storage = ExecutionStorageRegistry.for_simulation(op.sim)
            assert (storage._split is not None) is (tangent == "stored")
            groups = getattr(op, "group_operators", (op,))
            assert len(groups) == len(laws)
    finally:
        _native_stiffness.set_form_override(previous)
    assert storage._tl_pk1_tangent is None
    for law, group in zip(laws, groups, strict=True):
        integrator = group.integrator
        if law == "isotropic":
            assert integrator._qt_points is None
        else:
            assert integrator._tl_Apk1 is None and integrator._qt_points.n == 81
            assert integrator._qt_points.shape == (op.sim.NELM // len(laws), op.sim.element.nGP)


def test_the_consistent_tangent_is_refused_where_its_values_exceed_the_matrix(tmp_path):
    integrator = build_model(tmp_path, "hex8", FINITE, PLASTIC, mechanics=CONSISTENT).op.integrator
    with pytest.raises(NotImplementedError, match=r"keep 648 values per element .* 576"):
        integrator.enable_quadrature_tangent()
    assert integrator._quadrature_tangent is False


def test_a_subclass_with_its_own_response_is_refused():
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import MechanicalIntegrator

    class OwnResponse(MechanicalIntegrator):
        pass

    with pytest.raises(NotImplementedError, match="OwnResponse does not implement"):
        object.__new__(OwnResponse)._qt_point_form()


@pytest.mark.parametrize("formulation", [SMALL, FINITE])
def test_a_thermal_eigenstrain_enters_the_tangent(tmp_path, formulation):
    """Two bars 400 K above their stress-free temperature, with a direction-dependent expansion.

    An equal expansion in all directions changes the pressure only, and no yielding with it.
    """
    X = eb.bar_nodes(2)
    v = direction(X)
    results = []
    for tangent in TANGENTS:
        card, expansion = LAWS["plastic"], {"principal": (2.0e-4, 1.0e-4, 0.0), "t_sf": 300.0}
        raw = eb.bar_config(
            eb.write_bar(tmp_path / tangent / "bar.inp", (0, 0)),
            tmp_path / tangent / "out",
            [eb.card(0, kind=card["type"], plastic=_scaled(card), **expansion)],
            eb.dirichlet("free", 2),
            t0=700.0,
            formulation=formulation,
        )
        raw["physics"]["mechanics"]["element_tangent"] = tangent
        raw["allow_experimental"] = tangent == "quadrature"
        # Each build starts a new Taichi program, so the results are read before the next one.
        op = eb.build(raw).components.fe_operators["mechanical"]
        assert op.integrator._eig_on
        op.sim.dt = 1.0
        states = []
        for temperature in (700.0, 300.0):
            op.sim.Temperature.from_numpy(np.full(len(X), temperature))
            states.append(linearised(op, op.sim, 0.05 * deformed(X), v))
        results.append(states)
    for reference, state in zip(*results, strict=True):
        for name in reference:
            assert excess(state[name], reference[name]) <= 1.0, name
    assert excess(results[1][0]["action"], results[1][1]["action"]) > 1.0e6


def _scaled(card):
    """The hardening of ``card`` for the modulus of the bar cards."""
    ratio = eb.E_PA / card["Elastic"]["E"]
    plastic = card["Plastic"]
    return {**plastic, "sigma0": ratio * plastic["sigma0"], "K": ratio * plastic["K"]}


@pytest.mark.parametrize(
    ("family", "formulation", "laws", "analysis", "options"),
    [
        ("hex8", SMALL, VISCOPLASTIC, "quasi_static", {}),
        ("hex8", FINITE, CARDS, "quasi_static", {"preconditioner": "block_jacobi"}),
        ("hex8", FINITE, VISCOPLASTIC, "quasi_static", {"mechanics": EXACT}),
        ("tet4", FINITE, VISCOPLASTIC, "quasi_static", {"mechanics": CONSISTENT}),
        ("hex8", SMALL, CARDS, "implicit_dynamic", {}),
        ("tet10", FINITE, VISCOPLASTIC, "implicit_dynamic", {}),
    ],
    ids=["small", "mixed-cards", "exact", "consistent", "dynamic-mixed-cards", "dynamic-finite"],
)
def test_a_load_cycle_takes_the_same_newton_iterations(
    tmp_path, family, formulation, laws, analysis, options
):
    """The card is rate dependent. Without rate dependence every flowing point starts a step on
    its yield surface, where round-off decides between the elastic and the plastic tangent of
    the first iterate, and one iteration more or less says nothing about the tangent.
    """
    runs = []
    for tangent in TANGENTS:
        model = build_model(
            tmp_path / tangent,
            family,
            formulation,
            laws,
            tangent=tangent,
            edit=load_cycle(analysis),
            **options,
        )
        runs.append(run_cycle(model, "Displacement", "PEEQ"))
    peeq = [state["PEEQ"].max() for _, state in runs[0]]
    assert peeq[1] > 5.0e-3 and peeq[-1] > peeq[1]
    assert [state[0] for state in runs[1]] == [state[0] for state in runs[0]]
    for (_, stored), (_, quadrature) in zip(*runs, strict=True):
        assert excess(quadrature["Displacement"], stored["Displacement"], rtol=1.0e-7) <= 1.0
        assert excess(quadrature["PEEQ"], stored["PEEQ"], rtol=1.0e-6) <= 1.0
