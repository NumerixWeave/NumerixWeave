"""``MechanicalOperatorPartial`` on the parts of a mesh, on loopback ranks.

One, two and three ranks hold unequal parts of a distorted mesh. The residual, the diagonal, the
tangent action and a CG solve with dots over the owned rows equal those of the whole mesh, with
the stored and with the quadrature-point tangent. Every ghost row of an input starts as NaN.
A stiffness refilled on one rank makes every rank assemble, and an inverted point on one rank
is seen by all.
"""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb
from _helpers.quadrature_tangent import (
    SHIFT,
    TANGENTS,
    build_model,
    deformed,
    direction,
    excess,
    failing_program,
    global_mesh,
    inverted_program,
    mirrored,
    one_of_two_ranks,
    refill_program,
    tangent_program,
)
from _helpers.rank_launch import launch

from tidist.testing import RankFailure

pytestmark = pytest.mark.small_models

CASES = [
    pytest.param(("hex8", "total_lagrangian", "isotropic", False), id="hex8-finite"),
    pytest.param(("hex8", "total_lagrangian", "isotropic", True), id="hex8-finite-hourglass"),
    pytest.param(("hex20", "total_lagrangian", "isotropic", False), id="hex20-finite"),
    pytest.param(("tet4", "total_lagrangian", "neo_hookean", False), id="tet4-neo-hookean"),
    pytest.param(("tet10", "small_strain", "isotropic", False), id="tet10-small"),
]


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    """``launch`` with one cache of compiled kernels for the file."""
    return partial(launch, tmp_path_factory.mktemp("kernels"))


@pytest.fixture(scope="module", params=CASES)
def case(request, tmp_path_factory, ranks):
    """The case, a directory and the result of one rank."""
    directory = tmp_path_factory.mktemp("ranks")
    (serial,) = ranks(1, tangent_program, directory, *request.param)
    return SimpleNamespace(args=request.param, directory=directory, serial=serial)


def _gathered(parts, tangent, name):
    """The owned rows of every rank in global node order; each node has one owner."""
    ids = np.concatenate([part["ids"] for part in parts])
    np.testing.assert_array_equal(np.sort(ids), np.arange(len(ids)))
    rows = np.concatenate([part[tangent][name] for part in parts])
    out = np.empty_like(rows)
    out[ids] = rows
    return out


def test_one_rank_gives_the_bits_of_the_unbound_operator(case):
    for tangent in TANGENTS:
        result = case.serial[tangent]
        for name in ("residual", "diagonal", "action"):
            np.testing.assert_array_equal(result[name], result["unbound"][name])
        assert result["exchanges"] == [0, 0, 0] and result["gathers"] == 0


@pytest.mark.parametrize("count", [2, 3])
def test_ranks_reproduce_the_whole_mesh(case, ranks, count):
    family, formulation, _, _ = case.args
    parts = ranks(count, tangent_program, case.directory, *case.args)
    assert len({part["elements"] for part in parts}) == count
    assert sum(part["ghosts"] for part in parts) > 0

    v = direction(global_mesh(family).points)
    K = case.serial["matrix"]
    solution = np.linalg.solve(K + SHIFT * np.eye(len(K)), v.ravel()).reshape(v.shape)
    for tangent in TANGENTS:
        for part in parts:
            # Per call: the refresh before and the assembly after; the action gathers nothing.
            assert part[tangent]["exchanges"] == [2, 2, 2]
            assert part[tangent]["gathers"] == 0
        for name in ("load", "residual", "diagonal", "action"):
            whole = _gathered([case.serial], tangent, name)
            assert excess(_gathered(parts, tangent, name), whole) <= 1.0, (tangent, name)
        product = _gathered(parts, tangent, "action")
        assert excess(product, (K @ v.ravel()).reshape(v.shape)) <= 1.0, tangent
        if formulation == "total_lagrangian":
            # Central difference of the force with step 1e-6: truncation and cancellation are
            # both below 1e-7 of the product.
            quotient = _gathered(parts, tangent, "quotient")
            assert excess(quotient, product, rtol=1.0e-7) <= 1.0, tangent

        assert {part[tangent]["info"] for part in parts} == {0}
        assert len({part[tangent]["iterations"] for part in parts}) == 1
        assert excess(_gathered(parts, tangent, "solution"), solution) <= 1.0, tangent


def test_a_field_refilled_on_one_rank_is_assembled_by_all(tmp_path, ranks):
    (whole,) = ranks(1, refill_program, tmp_path)
    parts = ranks(2, refill_program, tmp_path)
    for tangent in TANGENTS:
        # The first update follows the binding, the second the refill; the third has no reason.
        assert [part[tangent]["exchanges"] for part in parts] == [[2, 2, 0], [2, 2, 0]]
        expected = _gathered([whole], tangent, "diagonal")
        value = _gathered(parts, tangent, "diagonal")
        for update in range(3):
            assert excess(value[:, update], expected[:, update]) <= 1.0, (tangent, update)
        assert excess(expected[:, 1], expected[:, 0]) > 1.0e6


def test_an_inverted_point_on_one_rank_is_agreed_on(tmp_path, ranks):
    first, second = ranks(2, inverted_program, tmp_path)
    assert first["raised"] == [0, 0, 0]
    assert second["raised"] == [0, 1, 0]
    assert first["norms"] == second["norms"]
    before, failed, after = first["norms"]
    assert failed is None
    assert before == after and before > 0.0


@pytest.mark.parametrize(
    ("family", "law", "options"),
    [
        pytest.param("hex8", "isotropic", {}, id="isotropic"),
        pytest.param("hex8", "isotropic", {"hourglass": True}, id="hourglass"),
        pytest.param("hex8", "orthotropic", {}, id="orthotropic"),
        pytest.param("hex8", "field", {}, id="field"),
        pytest.param("tet10", "neo_hookean", {}, id="neo-hookean"),
    ],
)
@pytest.mark.parametrize("tangent", TANGENTS)
def test_a_bound_operator_flags_inverted_points(
    tmp_path, fresh_taichi_cpu_runtime_per_test, family, law, options, tangent
):
    """The flag rises at ``F = diag(-1, 1, 1)``, and the checks leave valid points alone."""
    results = []
    for bound in (False, True):
        model = build_model(
            tmp_path / str(bound), family, "total_lagrangian", (law,), tangent=tangent, **options
        )
        op, sim, points = model.op, model.sim, model.local.points
        assert "kinematic_failure" not in op.trial_state_fields()
        if bound:
            op.bind_exchange(one_of_two_ranks())
        sim.Displacement.from_numpy(deformed(points))
        op.assemble_residual(None, None, None)
        op.update_operator(None)
        results.append((sim.Force.to_numpy(), sim.GlobalDiag.to_numpy()))
    for value, reference in zip(results[1], results[0], strict=True):
        assert excess(value, reference) <= 1.0

    flag = op.trial_state_fields()["kinematic_failure"]
    assert flag[None] == 0
    sim.Displacement.from_numpy(mirrored(points))
    op.assemble_residual(None, None, None)
    assert flag[None] == 1
    if law != "isotropic":
        # The constant-stiffness route checks its force only.
        flag[None] = 0
        op.update_operator(None)
        assert flag[None] == 1


def test_a_refused_binding_leaves_the_operator_as_it_was(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    op = build_model(tmp_path / "finite", "hex8", "total_lagrangian").op
    op.update_operator(None)
    with pytest.raises(RuntimeError, match="before its first residual or tangent"):
        op.bind_exchange(one_of_two_ranks())
    assert op._nodes is None
    assert "kinematic_failure" not in op.trial_state_fields()

    op = build_model(tmp_path / "small", "hex8", "small_strain").op
    op._cohesive = object()
    with pytest.raises(NotImplementedError, match="a cohesive interface"):
        op.bind_exchange(one_of_two_ranks())
    assert op._nodes is None


def test_a_thermal_eigenstrain_is_refused_on_ranks(tmp_path, fresh_taichi_cpu_runtime_per_test):
    raw = eb.bar_config(
        eb.write_bar(tmp_path / "bar.inp", (0, 0)),
        tmp_path / "out",
        [eb.card(0)],
        eb.dirichlet("free", 2),
    )
    op = eb.build(raw).components.fe_operators["mechanical"]
    assert op.integrator._eig_on
    with pytest.raises(NotImplementedError, match="a thermal eigenstrain"):
        op.bind_exchange(one_of_two_ranks())
    assert op._nodes is None


def test_a_failure_between_the_exchanges_ends_the_job(tmp_path, ranks):
    with pytest.raises(RankFailure) as failure:
        ranks(2, failing_program, tmp_path)
    assert "exited with code 1" in failure.value.tracebacks[1]


def test_what_would_use_partial_sums_is_refused(tmp_path, fresh_taichi_cpu_runtime_per_test):
    op = build_model(tmp_path, "hex8", "small_strain").op
    two = SimpleNamespace(transport=SimpleNamespace(size=lambda: 2))
    op.bind_exchange(two)
    for name, call in {
        "block Jacobi without the schedule of nodal blocks": lambda: op.assemble_block_jacobi(None),
        "the residual scale": op.enable_residual_scale,
    }.items():
        with pytest.raises(NotImplementedError, match=f"{name} is not implemented on several"):
            call()
    op.bc_context = SimpleNamespace(loads=[SimpleNamespace(contributes_tangent=lambda: True)])
    with pytest.raises(NotImplementedError, match="a load with a tangent"):
        op.update_operator(None)
    op._cohesive = object()
    with pytest.raises(NotImplementedError, match="a cohesive interface"):
        op.bind_exchange(two)
    op.integrator = object()
    with pytest.raises(NotImplementedError, match="with the stateless laws of the elastic"):
        op.bind_exchange(two)


def test_a_plastic_operator_agrees_on_its_failed_returns(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """The flag stays that of the law, and the report counts the points of both ranks. A law
    without a flag could fail on one rank unseen, so it is refused."""
    op = build_model(tmp_path, "hex8", "total_lagrangian", ("plastic",)).op
    law = op.integrator._constit
    fields = tuple(op.trial_state_fields())
    op.bind_exchange(one_of_two_ranks())
    assert tuple(op.trial_state_fields()) == fields and fields[0] == "return_map_failure"
    law.failed_point_count[None] = 3
    law.failed_point_residual[None] = 0.5
    # The stand-in for the peer returns the values of this rank.
    assert op.local_failure_report().startswith("6 local return(s) did not converge")
    assert not op.accepted_return_failed()

    op.integrator._constit = object()
    with pytest.raises(NotImplementedError, match="with J2 plasticity"):
        op.bind_exchange(one_of_two_ranks())
