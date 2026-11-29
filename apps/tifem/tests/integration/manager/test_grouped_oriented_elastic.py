"""Two concrete oriented anisotropic laws through the full HEX8 YAML route."""

import json
import sys
from dataclasses import replace

import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.tiny_hex8_mesh import hex8_box
from scipy.optimize import root
from taichi.lang import impl
from taichi.lang.field import ScalarField
from taichi.lang.matrix import MatrixField

from tifem.Sim_managers.config.loader import ConfigError
from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator
from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_OWNERS = (7, 101, 7)
_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_STIFFNESS = {
    7: 1e5 * np.diag([3.0, 1.8, 2.4, 0.7, 0.5, 0.9]),
    101: 1e5 * np.diag([6.2, 3.1, 4.5, 1.3, 1.7, 1.1]),
}
_DENSITY = {7: 4900.0, 101: 8400.0}
# Owners listed here are isotropic Elastic cards with (E, nu) instead of the table above.
_ISOTROPIC: dict[int, tuple[float, float]] = {}
_FORCE, _END = 14.0, 0.006
_RTOL, _ATOL = 1e-10, 1e-12


def _rotation(axis, theta):
    c, s = np.cos(theta), np.sin(theta)
    a, b = [i for i in range(3) if i != axis]
    r = np.eye(3)
    r[a, a] = r[b, b] = c
    r[a, b], r[b, a] = -s, s
    return r


_ROTATIONS = {
    7: _rotation(1, 0.39) @ _rotation(2, 0.22),
    101: _rotation(0, -0.47) @ _rotation(1, 0.31),
}


def _write_model(
    directory,
    *,
    reverse=False,
    same_stiffness=False,
    invalid_owner=False,
    conflicting_orientation=False,
    geometric=True,
    uncovered=False,
    single_rotation=False,
    mechanical=None,
):
    directory.mkdir()
    mesh = hex8_box((1, 1, 3), (1.0, 1.0, 3.0), {})
    path = directory / "bar.inp"
    lines = ["*NODE"]
    lines.extend(f"{i}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(mesh.XYZnp, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for i, conn in enumerate(mesh.get_connectivity_per_type()[0], 1):
        lines.append(", ".join(map(str, (i, *(conn + 1)))))
    lines.extend(
        (
            "*ELSET, ELSET=7",
            "1, 3",
            "*ELSET, ELSET=101",
            "2",
            "*ELSET, ELSET=70",
            "1",
            "*ELSET, ELSET=71",
            "1, 3",
        )
    )
    for level in range(4):
        nodes = np.flatnonzero(mesh.XYZnp[:, 2] == level) + 1
        lines.extend((f"*NSET, NSET=z{level}", ", ".join(map(str, nodes))))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cards = []
    for mid in _STIFFNESS:
        stiffness = _STIFFNESS[7 if same_stiffness else mid]
        cards.append(
            {
                "id": mid,
                "regions": [mid],
                "type": "Elastic",
                "Elastic": {
                    "model": "anisotropic",
                    "C_voigt": stiffness.tolist(),
                    "rho": _DENSITY[mid],
                },
                "orientation": {
                    "palette": [
                        {"input_form": "explicit_R", "R": np.eye(3).tolist()},
                        {"input_form": "explicit_R", "R": _ROTATIONS[mid].tolist()},
                    ],
                    "assignments": [{"orient_id": 1, "regions": [101 if invalid_owner else mid]}],
                },
            }
        )
    if not invalid_owner:
        first = cards[0]["orientation"]
        first["palette"].append(first["palette"][1])
        first["assignments"] = [
            {"orient_id": 1, "regions": [70]},
            {"orient_id": 0 if conflicting_orientation else 2, "regions": [71]},
        ]
    if uncovered:
        cards[0].pop("orientation")
        if single_rotation:
            second = cards[1]["orientation"]
            second["palette"] = second["palette"][1:]
            second["assignments"][0]["orient_id"] = 0
    for index, card in enumerate(cards):
        if card["id"] in _ISOTROPIC:
            young, poisson = _ISOTROPIC[card["id"]]
            cards[index] = {
                "id": card["id"],
                "regions": card["regions"],
                "type": "Elastic",
                "Elastic": {"E": young, "nu": poisson, "rho": _DENSITY[card["id"]]},
            }
    if reverse:
        cards.reverse()
    raw = {
        "name": "grouped_oriented_elastic",
        "mesh": {"file": str(path), "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {
                "analysis_type": "quasi_static",
                "formulation": "total_lagrangian",
                "geometric_stiffness": geometric,
            }
        },
        "materials": cards,
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
                {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
                {
                    "field": "displacement",
                    "region": "z3",
                    "components": ["z"],
                    "value": {
                        "type": "ramp",
                        "start": 0.0,
                        "end": _END,
                        "t_start": 0.0,
                        "t_end": 1.0,
                    },
                },
            ],
            "loads": [{"type": "traction", "region": "z1", "value": [0.0, 0.0, _FORCE]}],
        },
        "solver": {
            "time": {"total": 1.0, "dt": 1.0, "cutback": {"enabled": True}},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "load_predictor": "tangent",
                "atol": 1e-10,
                "rtol": 1e-10,
                "maxiter": 20,
                **(mechanical or {}),
            },
        },
        "optimization": {
            "field_allocation": "adaptive" if reverse else "global",
            "enable_permutation": reverse,
            "enable_morton_sort": reverse,
        },
        "output": {"directory": str(directory / "out"), "format": "npz"},
    }
    config = directory / "bar.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return config


def _rotated_tensor(mid):
    if mid in _ISOTROPIC:
        young, poisson = _ISOTROPIC[mid]
        lame = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
        shear = young / (2 * (1 + poisson))
        eye = np.eye(3)
        return lame * np.einsum("ij,kl->ijkl", eye, eye) + shear * (
            np.einsum("ik,jl->ijkl", eye, eye) + np.einsum("il,jk->ijkl", eye, eye)
        )
    pairs = {tuple(sorted(pair)): k for k, pair in enumerate(_VOIGT)}
    index = np.array([[pairs[tuple(sorted((i, j)))] for j in range(3)] for i in range(3)])
    local = _STIFFNESS[mid][index[:, :, None, None], index[None, None, :, :]]
    rotation = _ROTATIONS[mid]
    return np.einsum("ia,jb,kc,ld,abcd->ijkl", rotation, rotation, rotation, rotation, local)


def _quadrature(x, conn, points):
    c4 = [_rotated_tensor(mid) for mid in _OWNERS]
    for e, nodes in enumerate(conn):
        xyz = x[nodes]
        signs = 2 * (xyz - xyz.mean(axis=0))
        for g, point in enumerate(points):
            factors = 1.0 + signs * point[:3]
            natural = np.column_stack(
                [signs[:, i] * np.prod(np.delete(factors, i, axis=1), axis=1) / 8 for i in range(3)]
            )
            jacobian = xyz.T @ natural
            grad = natural @ np.linalg.inv(jacobian)
            yield e, g, nodes, grad, point[3] * np.linalg.det(jacobian), c4[e]


def _reference(u, quadrature):
    force = np.zeros_like(u)
    tangent = np.zeros((u.size, u.size))
    stress = np.empty((3, 8, 6))
    strain = np.empty_like(stress)
    for e, g, nodes, grad, volume, c4 in quadrature:
        f = np.eye(3) + u[nodes].T @ grad
        green = (f.T @ f - np.eye(3)) / 2
        pk2 = np.einsum("ijkl,kl->ij", c4, green)
        pk1 = f @ pk2
        cauchy = (pk1 @ f.T) / np.linalg.det(f)
        stress[e, g] = [cauchy[i, j] for i, j in _VOIGT]
        strain[e, g] = [green[i, j] for i, j in _VOIGT]
        force[nodes] += volume * grad @ pk1.T
        delta_f = np.einsum("ij,ak->aijk", np.eye(3), grad)
        fd = np.einsum("ji,abjk->abik", f, delta_f)
        delta_green = (fd + fd.swapaxes(-1, -2)) / 2
        delta_pk2 = np.einsum("ijkl,abkl->abij", c4, delta_green)
        delta_pk1 = delta_f @ pk2 + f @ delta_pk2
        local = volume * np.einsum("cl,abil->ciab", grad, delta_pk1).reshape(24, 24)
        dofs = (3 * nodes[:, None] + np.arange(3)).ravel()
        tangent[np.ix_(dofs, dofs)] += local
    return force, tangent, stress, strain


def _assert_scaled(actual, expected):
    scale = max(1.0, np.max(np.abs(expected)))
    np.testing.assert_allclose(actual / scale, expected / scale, atol=_ATOL, rtol=_RTOL)


@pytest.mark.parametrize("reverse", [False, True], ids=["original_order", "reversed_permuted"])
def test_grouped_oriented_elastic_matches_loaded_hex8_oracle(
    tmp_path, monkeypatch, record_property, reverse
):
    directory = tmp_path / "model"
    sim = UnifiedSimManager(config_path=_write_model(directory, reverse=reverse))
    op = sim.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    assert not op.trial_state_fields() and sim._execution_storage._tl_scratch is None
    assert sim.fields.metadata.mode == "global"
    assert len(sim.domain_bindings) == (2 if reverse else 3)
    np.testing.assert_array_equal(sim.domain_manager.perm2orig, [0, 2, 1] if reverse else [0, 1, 2])
    owners = [sim.config.materials[index].id for index in sim.domain_manager.mat_id_orig]
    assert tuple(owners) == _OWNERS
    rotations = sim.R_palette.to_numpy()[sim.orient_id.to_numpy()]
    np.testing.assert_array_equal(rotations, [_ROTATIONS[mid] for mid in owners])
    for sub in op.group_operators:
        ids = sub.integrator._group_elem.to_numpy()
        mid = owners[ids[0]]
        assert sub.integrator._group_constit is sim._materials[mid]
        np.testing.assert_array_equal(ids, np.flatnonzero(np.asarray(owners) == mid))

    strategy = sim.strategy
    monkeypatch.setattr(strategy.output_manager, "should_write", lambda *_: False)
    if reverse:
        step = strategy._step
        attempts = []
        accepted = {}
        names = ("Displacement", "Displacement0", "Stress", "Stress0", "Strain", "Strain0")

        def reject_once():
            attempts.append(strategy._step_end_time())
            if len(attempts) == 1:
                accepted.update((name, getattr(sim, name).to_numpy()) for name in names)
                result = step()
                assert result.converged and np.any(sim.Stress.to_numpy() != accepted["Stress"])
                return replace(result, converged=False, solver_failed=True)
            if len(attempts) == 2:
                for name, value in accepted.items():
                    np.testing.assert_array_equal(
                        getattr(sim, name).to_numpy(), value, err_msg=name
                    )
            return step()

        monkeypatch.setattr(strategy, "_step", reject_once)
    sim.run()
    assert strategy.time == 1.0
    if reverse:
        assert attempts == [1.0, 0.5, 1.0]

    x, conn = sim.position.to_numpy(), sim.ICON.to_numpy()
    points = sim.element.GPs.to_numpy()
    np.testing.assert_allclose(np.abs(points[:, :3]), 1 / np.sqrt(3), atol=_ATOL, rtol=_RTOL)
    quadrature = tuple(_quadrature(x, conn, points))
    z = x[:, 2].astype(int)
    target = np.zeros_like(x)
    target[z == 3, 2] = _END
    free = 3 * np.flatnonzero((z == 1) | (z == 2)) + 2
    loads = np.zeros_like(x)
    loads[z == 1, 2] = _FORCE

    def reference_at(values):
        u = target.copy()
        u.flat[free] = values
        return _reference(u, quadrature)

    def residual(values):
        return (reference_at(values)[0] - loads).ravel()[free]

    def jacobian(values):
        return reference_at(values)[1][np.ix_(free, free)]

    solution = root(
        residual, z[np.flatnonzero((z == 1) | (z == 2))] * _END / 3, jac=jacobian, tol=1e-12
    )
    assert solution.success
    target.flat[free] = solution.x
    accepted = sim.Displacement.to_numpy()
    _assert_scaled(accepted, target)
    force, tangent, stress, strain = _reference(accepted, quadrature)
    _assert_scaled(sim.Stress.to_numpy(), stress)
    _assert_scaled(sim.Strain.to_numpy(), strain)
    assert np.max(np.abs(stress[..., 3:])) > 1.0

    direction = np.zeros_like(x)
    direction.flat[free] = np.linspace(-0.9, 0.7, free.size)
    v = ti.Vector.field(3, ti.f64, shape=sim.Nnodes)
    v.from_numpy(direction)
    action = ti.Vector.field(3, ti.f64, shape=sim.Nnodes)
    op.update_operator(sim)
    op.assemble_residual(None, sim, None)
    op.apply_A(v, sim, action)
    _assert_scaled(sim.Force.to_numpy(), force - loads)
    _assert_scaled(action.to_numpy().ravel(), tangent @ direction.ravel())
    _assert_scaled(sim.GlobalDiag.to_numpy().ravel(), np.diag(tangent))

    runtime = impl.get_runtime()
    trees = runtime.prog.get_snode_tree_size()
    compiled = runtime.get_num_compiled_functions()

    def forbid_host_access(*args, **kwargs):
        pytest.fail("Warmed oriented elastic assembly accessed host field data or synchronized")

    with monkeypatch.context() as patch:
        for cls in (ScalarField, MatrixField):
            for method in ("to_numpy", "from_numpy", "__getitem__", "__setitem__"):
                patch.setattr(cls, method, forbid_host_access)
        patch.setattr(type(runtime), "sync", forbid_host_access)
        for _ in range(3):
            op.update_operator(sim)
            op.assemble_residual(None, sim, None)
            op.apply_A(v, sim, action)
    assert runtime.prog.get_snode_tree_size() == trees
    assert runtime.get_num_compiled_functions() == compiled
    record_property("warmed_snode_trees", trees)
    record_property("warmed_compiled_functions", compiled)

    reference_action = (tangent @ direction.ravel())[free]
    errors = []
    for h in (1e-3, 1e-4, 1e-5):
        residuals = []
        for sign in (1.0, -1.0):
            sim.Displacement.from_numpy(accepted + sign * h * direction)
            op.assemble_residual(None, sim, None)
            residuals.append(sim.Force.to_numpy().ravel()[free])
        finite_difference = (residuals[0] - residuals[1]) / (2 * h)
        errors.append(
            np.linalg.norm(finite_difference - reference_action) / np.linalg.norm(reference_action)
        )
    assert errors[2] < errors[1] / 50 < errors[0] / 2500
    record_property("centered_fd_relative_errors", json.dumps(errors))
    sim.Displacement.from_numpy(accepted)
    op.assemble_residual(None, sim, None)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"invalid_owner": True}, "orientation assigns region 101"),
        ({"conflicting_orientation": True}, "conflicting orientation assignments"),
    ],
)
def test_ineligible_oriented_elastic_does_not_use_first_law(tmp_path, options, message):
    with pytest.raises(RuntimeError, match=message):
        UnifiedSimManager(config_path=_write_model(tmp_path / "model", **options))


def _implicit_dynamic(raw):
    raw["physics"]["mechanics"]["analysis_type"] = "implicit_dynamic"


def _single_precision(raw):
    raw["optimization"]["ti_type"] = "f32"


def _release(raw):
    raw["boundary_conditions"]["dirichlet"][2]["after_ramp"] = "release"


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        (_implicit_dynamic, "quasi_static or explicit_dynamic analyses only"),
        (_single_precision, "checked in f64 only"),
        (_release, "released constraints are not checked"),
    ],
    ids=["implicit_dynamic", "f32", "release"],
)
def test_grouped_oriented_elastic_refuses_unchecked_variants(tmp_path, override, reason):
    config = _write_model(tmp_path / "model")
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    override(raw)
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(RuntimeError, match=reason):
        UnifiedSimManager(config_path=config)


def test_grouped_oriented_elastic_refuses_energy_minimiser(tmp_path):
    config = _write_model(
        tmp_path / "model", mechanical={"type": "lbfgs", "load_predictor": "none"}
    )
    with pytest.raises(ConfigError, match="not available in tifem: it minimises an energy"):
        UnifiedSimManager(config_path=config)


@pytest.mark.parametrize(
    "single_rotation", [True, False], ids=["implicit_identity", "explicit_identity"]
)
def test_uncovered_anisotropic_owner_uses_identity(tmp_path, single_rotation):
    sim = UnifiedSimManager(
        config_path=_write_model(
            tmp_path / "model", uncovered=True, single_rotation=single_rotation
        )
    )
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    rotations = sim.R_palette.to_numpy()[sim.orient_id.to_numpy()]
    np.testing.assert_array_equal(rotations, [np.eye(3), _ROTATIONS[101], np.eye(3)])


@pytest.mark.parametrize(
    "options",
    [
        {"geometric": False, "mechanical": {"maxiter": 60}},
        {
            "mechanical": {
                "linear_solver": "gmres",
                "preconditioner": "none",
                "load_predictor": "none",
            }
        },
    ],
    ids=["no_geometric_stiffness", "gmres_unpreconditioned"],
)
def test_grouped_oriented_elastic_variants_match_oracle(tmp_path, monkeypatch, options):
    sim = UnifiedSimManager(config_path=_write_model(tmp_path / "model", **options))
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    monkeypatch.setattr(sim.strategy.output_manager, "should_write", lambda *_: False)
    sim.run()
    assert sim.strategy.time == 1.0
    x, conn = sim.position.to_numpy(), sim.ICON.to_numpy()
    quadrature = tuple(_quadrature(x, conn, sim.element.GPs.to_numpy()))
    z = x[:, 2].astype(int)
    target = np.zeros_like(x)
    target[z == 3, 2] = _END
    free = 3 * np.flatnonzero((z == 1) | (z == 2)) + 2
    loads = np.zeros_like(x)
    loads[z == 1, 2] = _FORCE

    def reference_at(values):
        u = target.copy()
        u.flat[free] = values
        return _reference(u, quadrature)

    solution = root(
        lambda values: (reference_at(values)[0] - loads).ravel()[free],
        z[free // 3] * _END / 3,
        jac=lambda values: reference_at(values)[1][np.ix_(free, free)],
        tol=1e-12,
    )
    assert solution.success
    target.flat[free] = solution.x
    accepted = sim.Displacement.to_numpy()
    _assert_scaled(accepted, target)
    _, _, stress, _ = _reference(accepted, quadrature)
    _assert_scaled(sim.Stress.to_numpy(), stress)


@pytest.mark.parametrize("reverse", [False, True], ids=["original_order", "reversed_permuted"])
def test_isotropic_and_anisotropic_cards_match_owner_oracle(tmp_path, monkeypatch, reverse):
    """An isotropic card beside an oriented anisotropic card, each on its own TL stress path.

    The reference evaluates St.-Venant–Kirchhoff with the isotropic tensor of card 101 on the
    middle element and the rotated anisotropic tensor of card 7 on the outer elements; the same
    column with the owners exchanged must not match.
    """
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "_ISOTROPIC", {101: (4.1e5, 0.27)})
    sim = UnifiedSimManager(config_path=_write_model(tmp_path / "model", reverse=reverse))
    op = sim.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    owners = [sim.config.materials[index].id for index in sim.domain_manager.mat_id_orig]
    assert tuple(owners) == _OWNERS
    paths = {}
    for sub in op.group_operators:
        ids = sub.integrator._group_elem.to_numpy()
        mid = owners[ids[0]]
        assert sub.integrator._group_constit is sim._materials[mid]
        paths[mid] = sub.integrator._oriented_eval_pk2
    assert paths == {7: True, 101: False}
    monkeypatch.setattr(sim.strategy.output_manager, "should_write", lambda *_: False)
    sim.run()
    assert sim.strategy.time == 1.0

    x, conn = sim.position.to_numpy(), sim.ICON.to_numpy()
    points = sim.element.GPs.to_numpy()
    z = x[:, 2].astype(int)
    free = 3 * np.flatnonzero((z == 1) | (z == 2)) + 2
    loads = np.zeros_like(x)
    loads[z == 1, 2] = _FORCE

    def solve(quadrature):
        target = np.zeros_like(x)
        target[z == 3, 2] = _END

        def reference_at(values):
            u = target.copy()
            u.flat[free] = values
            return _reference(u, quadrature)

        solution = root(
            lambda values: (reference_at(values)[0] - loads).ravel()[free],
            z[free // 3] * _END / 3,
            jac=lambda values: reference_at(values)[1][np.ix_(free, free)],
            tol=1e-12,
        )
        assert solution.success
        target.flat[free] = solution.x
        return target

    quadrature = tuple(_quadrature(x, conn, points))
    expected = solve(quadrature)
    accepted = sim.Displacement.to_numpy()
    _assert_scaled(accepted, expected)
    force, tangent, stress, strain = _reference(accepted, quadrature)
    _assert_scaled(sim.Stress.to_numpy(), stress)
    _assert_scaled(sim.Strain.to_numpy(), strain)
    op.update_operator(sim)
    op.assemble_residual(None, sim, None)
    _assert_scaled(sim.Force.to_numpy(), force - loads)
    _assert_scaled(sim.GlobalDiag.to_numpy().ravel(), np.diag(tangent))

    monkeypatch.setattr(module, "_OWNERS", (101, 7, 101))
    swapped = solve(tuple(_quadrature(x, conn, points)))
    scale = np.abs(expected).max()
    assert np.abs(accepted - swapped).max() > 1e-4 * scale


def _explicit_velocity_model(directory, top_speed, dt, steps):
    config = _write_model(directory)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["physics"]["mechanics"].update(analysis_type="explicit_dynamic", geometric_stiffness=False)
    bc = raw["boundary_conditions"]
    bc["loads"] = []
    bc["dirichlet"][2] = {
        "field": "velocity",
        "region": "z3",
        "components": ["z"],
        "value": top_speed,
    }
    raw["solver"]["time"] = {"total": dt * steps, "dt": dt, "cfl_factor": 0.8}
    raw["solver"]["mechanical"] = {"type": "explicit_central_diff"}
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return config


def _central_difference(x, conn, points, top_speed, dt, steps):
    """Central difference of the 3-D column with the oracle's TL internal force.

    Lateral DOFs and the base are held, the top plane moves at ``top_speed`` along z; the
    lumped mass is ``rho V / 8`` per element node. The scheme matches the manager: zero
    initial acceleration, ``u += dt v + dt^2 a / 2``, ``a = -f / m`` on the free DOFs,
    ``v += dt (a_old + a) / 2``, prescribed velocities written last.
    """
    z = np.rint(x[:, 2]).astype(int)
    quadrature = tuple(_quadrature(x, conn, points))
    mass = np.zeros(len(x))
    for e, nodes in enumerate(conn):
        mass[nodes] += _DENSITY[_OWNERS[e]] / 8
    free = np.zeros_like(x, dtype=bool)
    free[(z == 1) | (z == 2), 2] = True
    u, v, a = np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
    v[z == 3, 2] = top_speed
    history = []
    for _ in range(steps):
        u = u + dt * v + 0.5 * dt**2 * a
        force = _reference(u, quadrature)[0]
        a_new = np.where(free, -force / mass[:, None], 0.0)
        v = v + 0.5 * dt * (a + a_new)
        v[~free] = 0.0
        v[z == 3, 2] = top_speed
        a = a_new
        history.append((u.copy(), v.copy()))
    return history


def test_grouped_oriented_elastic_velocity_driven_explicit_matches_central_difference(
    tmp_path, monkeypatch
):
    """Two oriented anisotropic owners under explicit dynamics with a velocity Dirichlet top.

    The rotated tensors couple axial and shear response, so each level's nodes move apart in
    z; the reference integrates the 3-D oracle force. The history with the owners exchanged
    must differ by more than 1e-3 of the displacement scale.
    """
    dt, steps, top_speed = 0.01, 20, 0.03
    sim = UnifiedSimManager(
        config_path=_explicit_velocity_model(tmp_path / "model", top_speed, dt, steps)
    )
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    strategy = sim.strategy
    strategy.initialize()
    assert strategy.dt == pytest.approx(dt, rel=1e-12)
    x, conn, points = sim.position.to_numpy(), sim.ICON.to_numpy(), sim.element.GPs.to_numpy()
    reference = _central_difference(x, conn, points, top_speed, dt, steps)
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "_OWNERS", (101, 7, 101))
    swapped = _central_difference(x, conn, points, top_speed, dt, steps)
    worst_swap = 0.0
    for (u_ref, v_ref), (u_swap, _) in zip(reference, swapped, strict=True):
        result = strategy._advance()
        assert result.converged and result.dt == pytest.approx(dt, rel=1e-12)
        strategy._time = result.time
        scale = np.abs(u_ref).max()
        np.testing.assert_allclose(
            sim.Displacement.to_numpy() / scale, u_ref / scale, rtol=0, atol=1e-10
        )
        scale_v = np.abs(v_ref).max()
        np.testing.assert_allclose(
            sim.Velocity.to_numpy() / scale_v, v_ref / scale_v, rtol=0, atol=1e-10
        )
        worst_swap = max(worst_swap, np.abs(u_ref - u_swap).max() / scale)
    assert worst_swap > 1e-3
