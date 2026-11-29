"""Concrete Neo-Hookean and St.-Venant–Kirchhoff owners through the YAML manager."""

import json
import sys
import warnings
from functools import partial
from pathlib import Path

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
from tifem.Sim_managers.strategies._initial_state import InconsistentImplicitStartWarning
from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted
from tifem.Sim_managers.unified_manager import UnifiedSimManager
from tisolvers.utils.partials import InvalidResidual

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_OWNERS = (7, 101, 7)
_LAWS = {7: ("neo_hookean", 40.0, 96.0), 101: ("stvenant_kirchhoff", 61.0, 143.0)}
_DENSITY = {7: 1.3, 101: 2.1}
_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_TRACTION, _END = 1.1, 0.035
_RTOL, _ATOL = 1e-10, 1e-12


def _write_model(
    directory,
    *,
    reverse=False,
    predictor="none",
    restart=None,
    second_law=None,
    total=1.0,
    geometric=True,
    mechanical=None,
    analysis="quasi_static",
    density=None,
    traction=_TRACTION,
    ramp="ramp",
):
    directory.mkdir()
    mesh = hex8_box((1, 1, 3), (1.0, 1.0, 3.0), {})
    path = directory / "bar.inp"
    lines = ["*NODE"]
    lines.extend(f"{i}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(mesh.XYZnp, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for i, conn in enumerate(mesh.get_connectivity_per_type()[0], 1):
        lines.append(", ".join(map(str, (i, *(conn + 1)))))
    for owner in dict.fromkeys(_OWNERS):
        members = (str(e) for e, actual in enumerate(_OWNERS, 1) if actual == owner)
        lines.extend((f"*ELSET, ELSET={owner}", ", ".join(members)))
    for level in range(4):
        nodes = np.flatnonzero(mesh.XYZnp[:, 2] == level) + 1
        lines.extend((f"*NSET, NSET=z{level}", ", ".join(map(str, nodes))))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cards = []
    for mid in _LAWS:
        model, mu, bulk = second_law if mid == 101 and second_law is not None else _LAWS[mid]
        cards.append(
            {
                "id": mid,
                "regions": [mid],
                "type": "HyperElastic",
                "Physical": {"rho": (density or _DENSITY)[mid]},
                "HyperElastic": {
                    "model": model,
                    "mu": mu,
                    "kappa" if model == "neo_hookean" else "K": bulk,
                },
            }
        )
    if reverse:
        cards.reverse()
    raw = {
        "name": "grouped_stateless_hyperelastic",
        "mesh": {"file": str(path), "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {
                "analysis_type": analysis,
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
                        "type": ramp,
                        "start": 0.0,
                        "end": _END,
                        "t_start": 0.0,
                        "t_end": total,
                    },
                },
            ],
            "loads": [{"type": "traction", "region": "z1", "value": [0.0, 0.0, traction]}],
        },
        "solver": {
            "time": {"total": total, "dt": 0.5, "cutback": {"enabled": True, "max_cuts": 1}},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "load_predictor": predictor,
                "atol": 1e-12,
                "rtol": 1e-11,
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
    if restart is not None:
        raw["restart"] = restart
    config = directory / "bar.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return config


def _pk1(mid, f, df, laws=_LAWS):
    """Reference PK1 and directional derivative from the two energy densities."""
    model, mu, bulk = laws[mid]
    if model == "stvenant_kirchhoff":
        lam = bulk - 2 * mu / 3
        e = (f.T @ f - np.eye(3)) / 2
        de = (f.T @ df + df.swapaxes(-1, -2) @ f) / 2
        s = lam * np.trace(e) * np.eye(3) + 2 * mu * e
        ds = lam * np.trace(de, axis1=-2, axis2=-1)[..., None, None] * np.eye(3) + 2 * mu * de
        return f @ s, df @ s + f @ ds

    j = np.linalg.det(f)
    finvt = np.linalg.inv(f).T
    i1 = np.sum(f * f)
    iso = f - i1 * finvt / 3
    dj = j * np.sum(finvt * df, axis=(-2, -1), keepdims=True)
    di1 = 2 * np.sum(f * df, axis=(-2, -1), keepdims=True)
    dfinvt = -finvt @ df.swapaxes(-1, -2) @ finvt
    diso = df - (di1 * finvt + i1 * dfinvt) / 3
    p = mu * j ** (-2 / 3) * iso + bulk * j * (j - 1) * finvt
    dp = mu * j ** (-2 / 3) * (diso - 2 * dj / (3 * j) * iso) + bulk * (
        (2 * j - 1) * dj * finvt + j * (j - 1) * dfinvt
    )
    return p, dp


def _quadrature(x, conn, points):
    for e, nodes in enumerate(conn):
        xyz = x[nodes]
        signs = 2 * (xyz - xyz.mean(axis=0))
        for g, point in enumerate(points):
            factors = 1.0 + signs * point[:3]
            natural = np.column_stack(
                [signs[:, i] * np.prod(np.delete(factors, i, axis=1), axis=1) / 8 for i in range(3)]
            )
            jac = xyz.T @ natural
            yield e, g, nodes, natural @ np.linalg.inv(jac), point[3] * np.linalg.det(jac)


def _reference(u, quadrature, laws=_LAWS):
    force = np.zeros_like(u)
    tangent = np.zeros((u.size, u.size))
    stress = np.empty((3, 8, 6))
    strain = np.empty_like(stress)
    for e, g, nodes, grad, volume in quadrature:
        f = np.eye(3) + u[nodes].T @ grad
        df = np.einsum("ij,ak->aijk", np.eye(3), grad)
        p, dp = _pk1(_OWNERS[e], f, df, laws)
        sigma = p @ f.T / np.linalg.det(f)
        green = (f.T @ f - np.eye(3)) / 2
        stress[e, g] = [sigma[i, j] for i, j in _VOIGT]
        strain[e, g] = [green[i, j] for i, j in _VOIGT]
        force[nodes] += volume * grad @ p.T
        local = volume * np.einsum("cl,abil->ciab", grad, dp).reshape(24, 24)
        dofs = (3 * nodes[:, None] + np.arange(3)).ravel()
        tangent[np.ix_(dofs, dofs)] += local
    return force, tangent, stress, strain


def _assert_scaled(actual, expected):
    scale = max(1.0, np.max(np.abs(expected)))
    np.testing.assert_allclose(actual / scale, expected / scale, rtol=_RTOL, atol=_ATOL)


@pytest.mark.parametrize("reverse", [False, True], ids=["original_order", "reversed_permuted"])
def test_grouped_stateless_hyperelastic_matches_loaded_hex8_oracle(
    tmp_path,
    monkeypatch,
    record_property,
    reverse,
):
    directory = tmp_path / "model"
    sim = UnifiedSimManager(config_path=_write_model(directory, reverse=reverse))
    op = sim.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    assert sim.fields.metadata.mode == "global"
    assert len(sim.domain_bindings) == (2 if reverse else 3)
    assert sim._execution_storage._tl_scratch is None
    (status,) = op.trial_state_fields().values()
    np.testing.assert_array_equal(sim.domain_manager.perm2orig, [0, 2, 1] if reverse else [0, 1, 2])
    owners = [sim.config.materials[index].id for index in sim.domain_manager.mat_id_orig]
    assert tuple(owners) == _OWNERS
    for sub in op.group_operators:
        ids = sub.integrator._group_elem.to_numpy()
        mid = owners[ids[0]]
        assert sub.integrator._group_constit is sim._materials[mid]
        assert sub.integrator._tl_kinematic_status is status
        np.testing.assert_array_equal(ids, np.flatnonzero(np.asarray(owners) == mid))

    strategy = sim.strategy
    monkeypatch.setattr(strategy.output_manager, "should_write", lambda *_: False)
    sim.run()
    assert strategy.time == 1.0
    x, conn, points = sim.position.to_numpy(), sim.ICON.to_numpy(), sim.element.GPs.to_numpy()
    np.testing.assert_allclose(np.abs(points[:, :3]), 1 / np.sqrt(3), atol=_ATOL, rtol=_RTOL)
    quadrature = tuple(_quadrature(x, conn, points))
    z = x[:, 2]
    free = 3 * np.flatnonzero((z == 1) | (z == 2)) + 2
    target = np.zeros_like(x)
    target[z == 3, 2] = _END
    loads = np.zeros_like(x)
    loads[z == 1, 2] = _TRACTION

    def reference_at(values):
        u = target.copy()
        u.flat[free] = values
        return _reference(u, quadrature)

    solution = root(
        lambda values: (reference_at(values)[0] - loads).ravel()[free],
        z[free // 3] * _END / 3,
        jac=lambda values: reference_at(values)[1][np.ix_(free, free)],
        tol=1e-11,
    )
    assert solution.success
    target.flat[free] = solution.x
    accepted = sim.Displacement.to_numpy()
    _assert_scaled(accepted, target)
    force, tangent, stress, strain = _reference(accepted, quadrature)
    _assert_scaled(sim.Stress.to_numpy(), stress)
    _assert_scaled(sim.Strain.to_numpy(), strain)
    output = strategy._get_output_fields()
    _assert_scaled(output["stress"], stress)
    _assert_scaled(output["strain"], strain)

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
        pytest.fail("Warmed stateless TL assembly accessed host field data or synchronized")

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


def _assert_matches_oracle(sim, laws, traction=_TRACTION):
    """Solve the oracle equilibrium for ``laws`` and compare the accepted state."""
    x, conn, points = sim.position.to_numpy(), sim.ICON.to_numpy(), sim.element.GPs.to_numpy()
    quadrature = tuple(_quadrature(x, conn, points))
    z = x[:, 2]
    free = 3 * np.flatnonzero((z == 1) | (z == 2)) + 2
    target = np.zeros_like(x)
    target[z == 3, 2] = _END
    loads = np.zeros_like(x)
    loads[z == 1, 2] = traction

    def reference_at(values):
        u = target.copy()
        u.flat[free] = values
        return _reference(u, quadrature, laws)

    solution = root(
        lambda values: (reference_at(values)[0] - loads).ravel()[free],
        z[free // 3] * _END / 3,
        jac=lambda values: reference_at(values)[1][np.ix_(free, free)],
        tol=1e-11,
    )
    assert solution.success
    target.flat[free] = solution.x
    accepted = sim.Displacement.to_numpy()
    _assert_scaled(accepted, target)
    _, _, stress, strain = _reference(accepted, quadrature, laws)
    _assert_scaled(sim.Stress.to_numpy(), stress)
    _assert_scaled(sim.Strain.to_numpy(), strain)


_SOFT_NEO_HOOKE = ("neo_hookean", 61.0, 143.0)


@pytest.mark.parametrize(
    ("options", "laws"),
    [
        ({"second_law": _SOFT_NEO_HOOKE}, {7: _LAWS[7], 101: _SOFT_NEO_HOOKE}),
        ({"predictor": "tangent"}, _LAWS),
        ({"geometric": False, "mechanical": {"maxiter": 60}}, _LAWS),
        ({"mechanical": {"linear_solver": "gmres", "preconditioner": "block_jacobi"}}, _LAWS),
        # Implicit dynamics starts from a0 = M^-1 (f_ext(0) - f_int(u0)), so a body at rest
        # under the step traction would start at a0 = f / m ~ 3e12 and its Newmark predictor
        # would invert the elements. A static limit needs a start from rest: no traction (it
        # cannot vary in time) and a cosine ramp whose rate and the body's start velocity are
        # both zero, so InconsistentImplicitStartWarning stays silent.
        (
            {
                "analysis": "implicit_dynamic",
                "density": {7: 1e-12, 101: 2e-12},
                "mechanical": {"atol": 1e-10},
                "traction": 0.0,
                "ramp": "cosine_ramp",
            },
            _LAWS,
        ),
    ],
    ids=[
        "two_neo_hooke",
        "tangent_predictor",
        "no_geometric_stiffness",
        "gmres_block_jacobi",
        "implicit_dynamic_static_limit",
    ],
)
def test_grouped_stateless_hyperelastic_variants_match_oracle(tmp_path, monkeypatch, options, laws):
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentImplicitStartWarning)
        sim = UnifiedSimManager(config_path=_write_model(tmp_path / "model", **options))
        assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
        monkeypatch.setattr(sim.strategy.output_manager, "should_write", lambda *_: False)
        sim.run()
    assert sim.strategy.time == 1.0
    _assert_matches_oracle(sim, laws, options.get("traction", _TRACTION))


def _nominal_stress(law, stretch):
    """P33 of a uniaxial-strain stretch F = diag(1, 1, stretch), from the energy densities."""
    model, mu, bulk = law
    if model == "stvenant_kirchhoff":
        green = (stretch**2 - 1) / 2
        return stretch * (bulk + 4 * mu / 3) * green
    i1 = 2 + stretch**2
    return mu * stretch ** (-2 / 3) * (stretch - i1 / (3 * stretch)) + bulk * (stretch - 1)


def _newmark_column(laws, density, owners, times, top, beta=0.25, gamma=0.5):
    """Average-acceleration history of the column with one DOF per level (lumped mass).

    Lateral DOFs are held, so each level moves as one and each element carries a uniform
    uniaxial-strain stretch; the HEX8 row-sum mass is rho V / 8 per node. The scheme matches
    the manager: zero initial acceleration, Newmark predictor, corrected a and v.
    """
    mass = np.zeros(4)
    for element, owner in enumerate(owners):
        mass[element : element + 2] += density[owner] / 2
    u, v, a = np.zeros(4), np.zeros(4), np.zeros(4)
    history = []
    previous = 0.0
    for time, end in zip(times, top, strict=True):
        dt = time - previous
        previous = time
        u_pred = u + dt * v + 0.5 * (1 - 2 * beta) * dt**2 * a

        def residual(free, u_pred=u_pred, end=end, dt=dt):
            levels = np.array([0.0, free[0], free[1], end])
            stress = [
                _nominal_stress(laws[owner], 1 + levels[e + 1] - levels[e])
                for e, owner in enumerate(owners)
            ]
            internal = np.array([stress[0] - stress[1], stress[1] - stress[2]])
            inertia = mass[1:3] * (levels[1:3] - u_pred[1:3]) / (beta * dt**2)
            return inertia + internal

        solution = root(residual, u_pred[1:3], tol=1e-13)
        assert np.abs(residual(solution.x)).max() < 1e-10
        new = np.array([0.0, *solution.x, end])
        a_new = (new - u_pred) / (beta * dt**2)
        v = v + (1 - gamma) * dt * a + gamma * dt * a_new
        u, a = new, a_new
        history.append((u.copy(), v.copy()))
    return history


def test_grouped_hyperelastic_implicit_dynamics_matches_newmark_column(tmp_path, monkeypatch):
    """Neo-Hookean and St.-Venant–Kirchhoff owners with inertia against a Newmark column.

    The stretch reaches about 5 % with a ramp shorter than the period, so the laws' nonlinear
    response, the owners' densities and the Newmark update all shape the history; swapping
    the owners moves it far outside the tolerance.
    """
    dt, total, ramp_end, end = 0.05, 1.0, 0.3, 0.15
    config = _write_model(
        tmp_path / "model",
        analysis="implicit_dynamic",
        mechanical={"atol": 1e-12, "rtol": 1e-12},
    )
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["boundary_conditions"]["loads"] = []
    raw["boundary_conditions"]["dirichlet"][2]["value"].update(end=end, t_end=ramp_end)
    raw["solver"]["time"].update(total=total, dt=dt)
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    sim = UnifiedSimManager(config_path=config)
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    strategy = sim.strategy
    advance = strategy._advance
    observed = []

    def record():
        result = advance()
        assert result.converged
        observed.append(
            (result.time, sim.Displacement.to_numpy().copy(), sim.Velocity.to_numpy().copy())
        )
        return result

    monkeypatch.setattr(strategy, "_advance", record)
    monkeypatch.setattr(strategy.output_manager, "should_write", lambda *_: False)
    sim.run()
    times = np.array([entry[0] for entry in observed])
    np.testing.assert_allclose(times, dt * np.arange(1, round(total / dt) + 1), rtol=1e-12)
    top = end * np.minimum(times / ramp_end, 1.0)
    reference = _newmark_column(_LAWS, _DENSITY, _OWNERS, times, top)
    swapped_laws = {7: _LAWS[101], 101: _LAWS[7]}
    swapped_density = {7: _DENSITY[101], 101: _DENSITY[7]}
    swapped = _newmark_column(swapped_laws, swapped_density, _OWNERS, times, top)
    z = sim.position.to_numpy()[:, 2].astype(int)
    free = (z == 1) | (z == 2)
    scale_v = max(np.abs(v[1:3]).max() for _, v in reference)
    worst_swap = 0.0
    for (_, u, v), (u_ref, v_ref), (u_swap, _) in zip(observed, reference, swapped, strict=True):
        np.testing.assert_allclose(u[:, 2] / end, u_ref[z] / end, rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            v[free, 2] / scale_v, v_ref[z[free]] / scale_v, rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(u[:, :2], 0.0, atol=1e-12)
        worst_swap = max(worst_swap, np.abs(u_swap - u_ref).max() / end)
    assert worst_swap > 1e-3


def _explicit_column(laws, density, owners, dt, steps, speed, top_speed=None):
    """Central difference of the column with one DOF per level (lumped mass, fixed base).

    The initial axial velocity grows linearly with height; the scheme matches the manager:
    zero initial acceleration, u += dt v + dt^2 a / 2, a = -f / m, v += dt (a_old + a) / 2.
    With ``top_speed`` the top level moves at that constant velocity from ``t = 0`` with zero
    acceleration.
    """
    mass = np.zeros(4)
    for element, owner in enumerate(owners):
        mass[element : element + 2] += density[owner] / 8
    u = np.zeros(4)
    v = speed * np.arange(4) / 3
    if top_speed is not None:
        v[3] = top_speed
    a = np.zeros(4)
    history = []
    for _ in range(steps):
        u = u + dt * v + 0.5 * dt**2 * a
        nominal = np.array(
            [_nominal_stress(laws[owner], 1 + u[e + 1] - u[e]) for e, owner in enumerate(owners)]
        )
        force = np.zeros(4)
        force[1:] += nominal / 4
        force[:-1] -= nominal / 4
        a_new = -force / mass
        a_new[0] = 0.0
        if top_speed is not None:
            a_new[3] = 0.0
        v = v + 0.5 * dt * (a + a_new)
        if top_speed is not None:
            v[3] = top_speed
        a = a_new
        history.append((u.copy(), v.copy(), nominal))
    return history


def _explicit_model(directory, *, reverse=False, speed=0.4, top_speed=None):
    config = _write_model(directory, reverse=reverse, analysis="explicit_dynamic")
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    bc = raw["boundary_conditions"]
    bc["loads"] = []
    bc["dirichlet"] = bc["dirichlet"][:2]
    if top_speed is not None:
        bc["dirichlet"].append(
            {"field": "velocity", "region": "z3", "components": ["z"], "value": top_speed}
        )
    bc["initial_velocity"] = [
        {"region": f"z{level}", "components": ["z"], "value": speed * level / 3}
        for level in range(1, 4)
    ]
    raw["solver"]["time"] = {"total": 0.4, "dt": 0.02, "cfl_factor": 0.8}
    raw["solver"]["mechanical"] = {"type": "explicit_central_diff"}
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return config


@pytest.mark.parametrize("reverse", [False, True], ids=["original_order", "reversed_permuted"])
def test_grouped_hyperelastic_explicit_dynamics_matches_central_difference_column(
    tmp_path, reverse
):
    """Neo-Hookean and St.-Venant–Kirchhoff owners under explicit central difference.

    The column stretches by several per cent, so the nonlinear laws, the owners' densities
    and the per-owner wave speeds shape the history; the column with the owners exchanged
    must not match.
    """
    dt, steps, speed = 0.02, 20, 0.4
    sim = UnifiedSimManager(config_path=_explicit_model(tmp_path / "model", reverse=reverse))
    op = sim.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    assert op.kinematic_status is not None and not op.explicit_failure_flags
    strategy = sim.strategy
    speeds = {}
    for card in sim.config.materials:
        _model, mu, bulk = _LAWS[card.id]
        speeds[card.id] = strategy._estimate_material_wave_speed(
            sim._materials[card.id], physical_rho=_DENSITY[card.id]
        )
        assert speeds[card.id] == pytest.approx(
            np.sqrt((bulk + 4 * mu / 3) / _DENSITY[card.id]), rel=1e-12
        )
    strategy.initialize()
    assert strategy.dt == pytest.approx(dt, rel=1e-12)
    z = np.rint(sim.position.to_numpy()[:, 2]).astype(int)
    reference = _explicit_column(_LAWS, _DENSITY, _OWNERS, dt, steps, speed)
    swapped = _explicit_column(
        {7: _LAWS[101], 101: _LAWS[7]},
        {7: _DENSITY[101], 101: _DENSITY[7]},
        _OWNERS,
        dt,
        steps,
        speed,
    )
    for u_ref, v_ref, _ in reference:
        result = strategy._advance()
        assert result.converged and result.dt == pytest.approx(dt, rel=1e-12)
        strategy._time = result.time
        u = sim.Displacement.to_numpy()
        scale = np.abs(u_ref).max()
        np.testing.assert_allclose(u[:, 2] / scale, u_ref[z] / scale, rtol=0, atol=1e-10)
        np.testing.assert_allclose(u[:, :2], 0.0, atol=1e-14)
        v = sim.Velocity.to_numpy()[:, 2]
        scale_v = np.abs(v_ref).max()
        np.testing.assert_allclose(v / scale_v, v_ref[z] / scale_v, rtol=0, atol=1e-10)
    stretch = 1 + np.diff(reference[-1][0])
    assert np.abs(stretch - 1).max() > 0.02
    assert np.abs(reference[-1][0] - swapped[-1][0]).max() > 1e-3 * np.abs(reference[-1][0]).max()
    # Under uniaxial strain the axial Cauchy stress equals the nominal stress (J = F_zz).
    stress = sim.fields.to_original_numpy("Stress")[..., 2]
    nominal = reference[-1][2]
    np.testing.assert_allclose(
        stress / np.abs(nominal).max(),
        np.broadcast_to(nominal[:, None], stress.shape) / np.abs(nominal).max(),
        rtol=0,
        atol=1e-10,
    )


def test_grouped_hyperelastic_velocity_driven_explicit_matches_column(tmp_path):
    """A velocity Dirichlet top on Neo-Hookean and St.-Venant–Kirchhoff owners.

    The top plane moves at three times the initial top speed; the column with the owners'
    laws and densities exchanged must differ by more than 1e-3 of the displacement scale.
    """
    dt, steps, speed = 0.02, 20, 0.4
    top_speed = 3.0 * speed
    sim = UnifiedSimManager(
        config_path=_explicit_model(tmp_path / "model", speed=speed, top_speed=top_speed)
    )
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    strategy = sim.strategy
    strategy.initialize()
    assert strategy.dt == pytest.approx(dt, rel=1e-12)
    z = np.rint(sim.position.to_numpy()[:, 2]).astype(int)
    reference = _explicit_column(_LAWS, _DENSITY, _OWNERS, dt, steps, speed, top_speed)
    swapped = _explicit_column(
        {7: _LAWS[101], 101: _LAWS[7]},
        {7: _DENSITY[101], 101: _DENSITY[7]},
        _OWNERS,
        dt,
        steps,
        speed,
        top_speed,
    )
    worst_swap = 0.0
    for step, ((u_ref, v_ref, _), (u_swap, _, _)) in enumerate(
        zip(reference, swapped, strict=True)
    ):
        result = strategy._advance()
        assert result.converged and result.dt == pytest.approx(dt, rel=1e-12)
        strategy._time = result.time
        assert u_ref[3] == pytest.approx(top_speed * dt * (step + 1), rel=1e-12)
        u = sim.Displacement.to_numpy()
        scale = np.abs(u_ref).max()
        np.testing.assert_allclose(u[:, 2] / scale, u_ref[z] / scale, rtol=0, atol=1e-10)
        v = sim.Velocity.to_numpy()[:, 2]
        scale_v = np.abs(v_ref).max()
        np.testing.assert_allclose(v / scale_v, v_ref[z] / scale_v, rtol=0, atol=1e-10)
        worst_swap = max(worst_swap, np.abs(u_ref - u_swap).max() / scale)
    assert worst_swap > 1e-3


def test_grouped_hyperelastic_explicit_stops_on_inverted_element(tmp_path):
    """A compressive initial velocity that inverts an element ends the run with the shared flag."""
    sim = UnifiedSimManager(config_path=_explicit_model(tmp_path / "model", speed=-200.0))
    with pytest.raises(RuntimeError, match="invalid kinematics or nonfinite response"):
        sim.run()


@pytest.mark.parametrize(
    ("path", "value", "reason"),
    [
        (("optimization", "ti_type"), "f32", "checked in f64 only"),
        (
            ("boundary_conditions", "dirichlet", 2, "after_ramp"),
            "release",
            "released constraints are not checked",
        ),
    ],
    ids=["f32", "release"],
)
def test_grouped_hyperelastic_refuses_unchecked_variants(tmp_path, path, value, reason):
    config = _write_model(tmp_path / "model")
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    target = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(RuntimeError, match=reason):
        UnifiedSimManager(config_path=config)


def test_grouped_hyperelastic_refuses_energy_minimiser(tmp_path):
    config = _write_model(tmp_path / "model", mechanical={"type": "fr_ncg"})
    with pytest.raises(ConfigError, match="not available in tifem: it minimises an energy"):
        UnifiedSimManager(config_path=config)


def test_three_grouped_hyperelastic_cards_match_oracle(tmp_path, monkeypatch):
    module = sys.modules[__name__]
    laws = {**_LAWS, 205: ("neo_hookean", 52.0, 120.0)}
    monkeypatch.setattr(module, "_LAWS", laws)
    monkeypatch.setattr(module, "_DENSITY", {**_DENSITY, 205: 1.7})
    monkeypatch.setattr(module, "_OWNERS", (205, 7, 101))
    sim = UnifiedSimManager(config_path=_write_model(tmp_path / "model"))
    operator = sim.components.fe_operators["mechanical"]
    assert isinstance(operator, GroupedMechanicalOperator)
    assert len(operator.group_operators) == 3
    monkeypatch.setattr(sim.strategy.output_manager, "should_write", lambda *_: False)
    sim.run()
    assert sim.strategy.time == 1.0
    _assert_matches_oracle(sim, laws)


def test_grouped_hyperelastic_refuses_oriented_cards(tmp_path):
    config = _write_model(tmp_path / "model")
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["materials"][0]["orientation"] = {
        "palette": [{"input_form": "explicit_R", "R": np.eye(3).tolist()}],
        "assignments": [{"orient_id": 0, "regions": [raw["materials"][0]["id"]]}],
    }
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(RuntimeError, match="without orientation"):
        UnifiedSimManager(config_path=config)


def test_equal_hyperelastic_laws_keep_the_legacy_route(tmp_path):
    sim = UnifiedSimManager(config_path=_write_model(tmp_path / "model", second_law=_LAWS[7]))
    operator = sim.components.fe_operators["mechanical"]
    assert not isinstance(operator, GroupedMechanicalOperator)
    assert sim.config.materials[0].Physical.rho != sim.config.materials[1].Physical.rho


def test_grouped_stateless_hyperelastic_rolls_back_inversion_and_restarts(
    tmp_path,
    monkeypatch,
    record_property,
):
    checkpoint_dir = str(tmp_path / "checkpoints")
    first = UnifiedSimManager(
        config_path=_write_model(
            tmp_path / "first",
            total=1.5,
            restart={
                "checkpoint_frequency": 1,
                "checkpoint_directory": checkpoint_dir,
                "keep_last": 4,
            },
        )
    )
    strategy = first.strategy
    monkeypatch.setattr(strategy.output_manager, "should_write", lambda *_: False)
    heights = first.position.to_numpy()[:, 2]
    end_nodes = heights == 3
    free_node = np.flatnonzero(heights == 1)[0]
    constraints = strategy.components.fe_operators["mechanical"].bc_context.get_constraints(
        "displacement"
    )
    step = strategy._step
    update_bcs = strategy._update_bcs
    attempts = []
    failures = []
    fields = ("Displacement", "Displacement0", "Stress", "Stress0", "Strain", "Strain0", "Force")
    accepted = {}

    def observe_attempt():
        attempts.append(strategy._step_end_time())
        if len(attempts) == 1:
            accepted.update((name, getattr(first, name).to_numpy()) for name in fields)
            accepted["xD"] = constraints.xD.to_numpy()
        if len(attempts) == 2:
            for name in fields:
                np.testing.assert_array_equal(getattr(first, name).to_numpy(), accepted[name])
            np.testing.assert_array_equal(constraints.xD.to_numpy(), accepted["xD"])
        try:
            return step()
        except InvalidResidual as error:
            failures.append(error.flag_index)
            raise

    def invert(time):
        update_bcs(time)
        values = constraints.xD.to_numpy()
        values[end_nodes, 2] = -1.25
        constraints.xD.from_numpy(values)

    def invert_first_attempt(time):
        if len(attempts) == 1:
            invert(time)
        else:
            update_bcs(time)

    with monkeypatch.context() as fault:
        fault.setattr(strategy, "_step", observe_attempt)
        fault.setattr(strategy, "_update_bcs", invert_first_attempt)
        first.run()
    assert failures == [0]
    assert attempts[:3] == [0.5, 0.25, 0.5]

    resumed = UnifiedSimManager(
        config_path=_write_model(
            tmp_path / "resumed",
            reverse=True,
            total=1.5,
            restart={"restart_from": checkpoint_dir, "restart_step": 1},
        )
    )
    assert not np.array_equal(first.domain_manager.orig2perm, resumed.domain_manager.orig2perm)
    monkeypatch.setattr(resumed.strategy.output_manager, "should_write", lambda *_: False)
    load_checkpoint = resumed.strategy._checkpoint_load

    def verify_restored_checkpoint():
        loaded = load_checkpoint()
        assert loaded[:2] == (1, 1.0)
        with np.load(Path(checkpoint_dir) / "step_00000001" / "fields.npz") as saved:
            for name in fields:
                np.testing.assert_array_equal(
                    resumed.fields.to_original_numpy(name), saved[name], err_msg=name
                )
        return loaded

    monkeypatch.setattr(resumed.strategy, "_checkpoint_load", verify_restored_checkpoint)
    resumed.run()
    assert resumed.strategy.time == first.strategy.time == 1.5
    for name in fields[:-1]:
        np.testing.assert_array_equal(
            resumed.fields.to_original_numpy(name),
            first.fields.to_original_numpy(name),
            err_msg=name,
        )

    final = {name: getattr(first, name).to_numpy() for name in fields}
    final_xd = constraints.xD.to_numpy()

    def nonfinite_displacement(time, *, value):
        update_bcs(time)
        trial = first.Displacement.to_numpy()
        trial[free_node, 2] = value
        first.Displacement.from_numpy(trial)

    for corrupt in (
        invert,
        *(partial(nonfinite_displacement, value=v) for v in (np.nan, np.inf, -np.inf)),
    ):
        with monkeypatch.context() as fault:
            fault.setattr(strategy, "_update_bcs", corrupt)
            with pytest.raises(
                CutbackBudgetExhausted,
                match="stateless total-Lagrangian trial had invalid kinematics or nonfinite response",
            ):
                strategy._advance()
        for name, value in final.items():
            np.testing.assert_array_equal(getattr(first, name).to_numpy(), value, err_msg=name)
        np.testing.assert_array_equal(constraints.xD.to_numpy(), final_xd)
    record_property("terminal_invalid_trials", "negative determinant, NaN, +inf, -inf")
