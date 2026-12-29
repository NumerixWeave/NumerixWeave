"""Two concrete elastic and AT2 spall laws on one shared phase field."""

import sys

import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.tiny_hex8_mesh import hex8_box
from taichi.lang import impl
from taichi.lang.field import ScalarField
from taichi.lang.matrix import MatrixField

from tifem.Sim_managers.config.loader import ConfigError
from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator
from tifem.Sim_managers.strategies._pf_helper import PhaseFieldSolveError
from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted
from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_OWNERS = (7, 101, 7)
# E, nu, Gc, ell, kappa
_CARDS = {7: (110.0, 0.23, 0.4, 0.35, 0.01), 101: (190.0, 0.31, 0.55, 0.55, 0.15)}
_TRACTION, _END = 0.05, 0.035
_STAGGER_TOL = 1e-12
_RTOL, _ATOL = 1e-10, 1e-12
_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _write_model(
    directory,
    *,
    reverse=False,
    phi_preconditioner="none",
    total=1.0,
    restart=None,
    unload=False,
    mechanical=None,
    cutback=True,
    third_card=None,
):
    directory.mkdir()
    mesh = hex8_box((1, 1, 3), (1.0, 1.0, 3.0), {})
    mesh_path = directory / "bar.inp"
    lines = ["*NODE"]
    lines.extend(f"{i}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(mesh.XYZnp, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for i, conn in enumerate(mesh.get_connectivity_per_type()[0], 1):
        lines.append(", ".join(map(str, (i, *(conn + 1)))))
    if third_card is None:
        lines.extend(("*ELSET, ELSET=7", "1, 3", "*ELSET, ELSET=101", "2"))
    else:
        lines.extend(("*ELSET, ELSET=7", "1", "*ELSET, ELSET=101", "2"))
        lines.extend((f"*ELSET, ELSET={third_card}", "3"))
    for level in range(4):
        nodes = np.flatnonzero(mesh.XYZnp[:, 2] == level) + 1
        lines.extend((f"*NSET, NSET=z{level}", ", ".join(map(str, nodes))))
    mesh_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cards = []
    for mid, (young, nu, gc, ell, kappa) in _CARDS.items():
        cards.append(
            {
                "id": mid,
                "regions": [mid],
                "type": "Elastic",
                "Elastic": {"E": young, "nu": nu, "rho": 1.0},
                "PF_model": {
                    "pf_type": "spall",
                    "params": {
                        "Gc": gc,
                        "ell": ell,
                        "kappa": kappa,
                        "xi": 0.0,
                        "m": 2.0,
                        "a1": 2.0,
                        "a2": -0.5,
                        "a3": 0.0,
                        "eta_d": 0.0,
                        "c_alpha": 2.0,
                    },
                },
            }
        )
    if reverse:
        cards.reverse()
    raw = {
        "name": "grouped_spall_history",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {"analysis_type": "quasi_static", "formulation": "small_strain"},
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "spall",
                "solver_approach": "history",
            },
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
                        "t_end": total,
                    },
                },
            ],
            "loads": [{"type": "traction", "region": "z1", "value": [0.0, 0.0, _TRACTION]}],
        },
        "solver": {
            "time": {"total": total, "dt": 0.5, "cutback": {"enabled": cutback, "max_cuts": 1}},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "load_predictor": "none",
                "atol": 1e-12,
                "rtol": 1e-11,
                "maxiter": 20,
                **(mechanical or {}),
            },
            "damage": {
                "type": "staggered_iteration",
                "on_stagger_failure": "raise",
                "max_stagger": 20,
                "stagger_tol": _STAGGER_TOL,
                "phi_solver": {"type": "cg", "preconditioner": phi_preconditioner, "rtol": 1e-12},
            },
        },
        "optimization": {
            "field_allocation": "adaptive" if reverse else "global",
            "enable_permutation": reverse,
            "enable_morton_sort": reverse,
        },
        "output": {"directory": str(directory / "out"), "format": "npz"},
    }
    if unload:
        raw["boundary_conditions"]["dirichlet"][-1]["value"] = {
            "type": "tabular",
            "table": [[0.0, 0.0], [0.5, 0.5 * _END], [1.0, _END], [total, 0.25 * _END]],
        }
    if restart is not None:
        raw["restart"] = restart
    path = directory / "bar.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _quadrature(x, conn, points):
    for element, nodes in enumerate(conn):
        xyz = x[nodes]
        signs = 2 * (xyz - xyz.mean(axis=0))
        young, nu, gc, ell, kappa = _CARDS[_OWNERS[element]]
        mu = young / (2 * (1 + nu))
        bulk = young / (3 * (1 - 2 * nu))
        lam = bulk - 2 * mu / 3
        for point in points:
            factors = 1.0 + signs * point
            shape = np.prod(factors, axis=1) / 8
            natural = np.column_stack(
                [signs[:, j] * np.prod(np.delete(factors, j, axis=1), axis=1) / 8 for j in range(3)]
            )
            jac = xyz.T @ natural
            grad = natural @ np.linalg.inv(jac)
            b = np.einsum("aj,ik->aikj", grad, np.eye(3)).reshape(24, 3, 3)
            b = (b + b.swapaxes(-1, -2)) / 2
            traces = np.trace(b, axis1=-2, axis2=-1)
            elastic = lam * np.outer(traces, traces) + 2 * mu * np.einsum("aij,bij->ab", b, b)
            yield (
                element,
                nodes,
                shape,
                grad,
                elastic,
                b,
                np.linalg.det(jac),
                (bulk, mu, gc, ell, kappa),
            )


def _elastic_matrix(phi, quadrature):
    k = np.zeros((3 * len(phi), 3 * len(phi)))
    for _, nodes, shape, _, elastic, _, volume, (_, _, _, _, kappa) in quadrature:
        damage = shape @ phi[nodes]
        degrade = kappa + (1 - kappa) * (1 - damage) ** 2
        indices = (3 * nodes[:, None] + np.arange(3)).ravel()
        k[np.ix_(indices, indices)] += degrade * elastic * volume
    return k


def _phase_system(u, phi, old_history, quadrature):
    history = np.empty_like(old_history)
    counts = np.zeros(len(_OWNERS), dtype=int)
    matrix = np.zeros((len(phi), len(phi)))
    rhs = np.zeros_like(phi)
    stress, strain = np.zeros((3, 8, 6)), np.zeros((3, 8, 6))
    for el, nodes, shape, grad, _, b, volume, (bulk, mu, gc, ell, kappa) in quadrature:
        gp = counts[el]
        counts[el] += 1
        eps = np.einsum("a,aij->ij", u[nodes].ravel(), b)
        trace = np.trace(eps)
        h = max(old_history[el, gp], bulk * max(trace, 0) ** 2 / 2)
        history[el, gp] = h
        reaction = 2 * (1 - kappa) * h
        matrix[np.ix_(nodes, nodes)] += volume * (
            (gc / ell + reaction) * np.outer(shape, shape) + gc * ell * grad @ grad.T
        )
        rhs[nodes] += volume * reaction * shape
        damage = shape @ phi[nodes]
        degrade = kappa + (1 - kappa) * (1 - damage) ** 2
        sig = degrade * ((bulk - 2 * mu / 3) * trace * np.eye(3) + 2 * mu * eps)
        stress[el, gp] = [sig[i, j] for i, j in _VOIGT]
        strain[el, gp] = [eps[i, j] for i, j in _VOIGT]
    return matrix, rhs, history, stress, strain


def _stagger_reference(x, quadrature):
    z = x[:, 2]
    free = 3 * np.flatnonzero((z == 1) | (z == 2)) + 2
    u = np.zeros_like(x)
    force = np.zeros_like(x)
    force[z == 1, 2] = _TRACTION
    phi = np.zeros(len(x))
    history = np.zeros((3, 8))
    for displacement in (0.5 * _END, _END, 0.25 * _END):
        phi0 = phi.copy()
        # Committed history of the last accepted step: every pass recomputes max(H0, drive), so
        # only the converged pass of the step enters the irreversible maximum.
        history0 = history.copy()
        u[z == 3, 2] = displacement
        for _ in range(20):
            k = _elastic_matrix(phi, quadrature)
            u.flat[free] = 0.0
            u.flat[free] = np.linalg.solve(
                k[np.ix_(free, free)], (force.ravel() - k @ u.ravel())[free]
            )
            a, rhs, history, _, _ = _phase_system(u, phi, history0, quadrature)
            update = np.linalg.solve(a, rhs)
            change = np.max(np.abs(update - phi))
            phi = np.maximum(phi0, update)
            if change < _STAGGER_TOL:
                break
        else:
            pytest.fail("Independent reference did not converge")
    return u, phi, history, force


def _assert_scaled(actual, expected):
    scale = max(1.0, np.max(np.abs(expected)))
    np.testing.assert_allclose(actual / scale, expected / scale, rtol=_RTOL, atol=_ATOL)


def _assert_normalized_config(sim):
    normalized = sim.config.model_dump(mode="json")
    assert type(sim.config).model_validate(normalized).model_dump(mode="json") == normalized


@pytest.mark.parametrize("reverse", [False, True], ids=["original_order", "reversed_permuted"])
def test_grouped_spall_history_matches_loaded_hex8_oracle(
    tmp_path, monkeypatch, record_property, reverse
):
    _check_loaded_hex8_oracle(tmp_path, monkeypatch, record_property, reverse, "none")


@pytest.mark.parametrize("reverse", [False], ids=["original_order"])
def test_grouped_spall_history_diagonal_matches_loaded_hex8_oracle(
    tmp_path, monkeypatch, record_property, reverse
):
    _check_loaded_hex8_oracle(tmp_path, monkeypatch, record_property, reverse, "diagonal")


def _check_loaded_hex8_oracle(tmp_path, monkeypatch, record_property, reverse, preconditioner):
    directory = tmp_path / "model"
    sim = UnifiedSimManager(
        config_path=_write_model(
            directory,
            reverse=reverse,
            total=1.5,
            unload=True,
            phi_preconditioner=preconditioner,
        )
    )
    mechanics = sim.components.fe_operators["mechanical"]
    phase = sim.components.fe_operators["phase_field"]
    assert isinstance(mechanics, GroupedMechanicalOperator)
    assert phase.requires_converged_history
    assert phase.bc_context is None
    assert mechanics.bc_context.get_constraints("displacement") is not None
    assert sim.fields.metadata.mode == "global"
    assert len(sim.domain_bindings) == (2 if reverse else 3)
    owners = [sim.config.materials[index].id for index in sim.domain_manager.mat_id_orig]
    assert tuple(owners) == _OWNERS
    np.testing.assert_array_equal(sim.domain_manager.perm2orig, [0, 2, 1] if reverse else [0, 1, 2])
    for mechanical, integrator in zip(
        mechanics.group_operators, phase._assembly_integrators, strict=True
    ):
        assert mechanical.integrator is integrator
        ids = integrator._owned_ids.to_numpy()
        assert integrator._constitutive is sim._materials[owners[ids[0]]]
        np.testing.assert_array_equal(ids, np.flatnonzero(np.asarray(owners) == owners[ids[0]]))
        assert integrator._f_hist is sim.History and integrator._f_kpf is sim.KPF
    _assert_normalized_config(sim)

    strategy = sim.strategy
    monkeypatch.setattr(strategy.output_manager, "should_write", lambda *_: False)
    advance = strategy._advance
    peak = {}

    def observe_peak():
        result = advance()
        if result.time == 1.0:
            peak["Phi"] = sim.Phi.to_numpy()
            peak["History"] = sim.History.to_numpy()
        return result

    solvers = sim.components.solvers
    solve = solvers.damage.solve
    calls = []

    def observe_solve(*args, **kwargs):
        assert kwargs.get("precond") is solvers.damage_preconditioner
        result = solve(*args, **kwargs)
        calls.append(result[1])
        return result

    if preconditioner == "diagonal":
        assert solvers.damage.z is not None
        assert solvers.damage_preconditioner is phase.integrator._tis_precond
        assert solvers.damage_preconditioner.diag is sim.PF_GlobalDiag
    else:
        assert solvers.damage.z is None and solvers.damage_preconditioner is None
    monkeypatch.setattr(solvers.damage, "solve", observe_solve)
    monkeypatch.setattr(strategy, "_advance", observe_peak)
    sim.run()
    assert max(calls) > 0
    assert strategy.time == 1.5
    np.testing.assert_array_equal(sim.Phi.to_numpy(), peak["Phi"])
    np.testing.assert_array_equal(sim.History.to_numpy(), peak["History"])
    x, conn = sim.position.to_numpy(), sim.ICON.to_numpy()
    points = sim.element.GPs.to_numpy()[:, :3]
    assert np.unique(points, axis=0).shape == (8, 3)
    np.testing.assert_allclose(np.abs(points), 1 / np.sqrt(3), atol=_ATOL, rtol=_RTOL)
    quad = tuple(_quadrature(x, conn, points))
    u, phi, history, load = _stagger_reference(x, quad)
    _assert_scaled(sim.Displacement.to_numpy(), u)
    _assert_scaled(sim.Phi.to_numpy(), phi)
    output = strategy._get_output_fields()
    _assert_scaled(output["history"], history)
    assert np.ptp(phi) > 1e-4
    np.testing.assert_array_equal(sim.Phi.to_numpy(), sim.Phi0.to_numpy())

    # Evaluate every assembled action at the same accepted fields.
    actual_u = sim.Displacement.to_numpy()
    actual_phi = sim.Phi.to_numpy()
    actual_h = sim.History.to_numpy()
    pmat, rhs, _, stress, strain = _phase_system(actual_u, actual_phi, actual_h, quad)
    umat = _elastic_matrix(actual_phi, quad)
    sim.dPhi.fill(0)
    mechanics.update_operator(None)
    mechanics.assemble_residual(None, sim, None)
    phase.update_operator(None)
    phase.assemble_residual(None, sim, None)
    _assert_scaled(sim.Stress.to_numpy(), stress)
    _assert_scaled(sim.Strain.to_numpy(), strain)
    _assert_scaled(sim.Force.to_numpy().ravel(), umat @ actual_u.ravel() - load.ravel())
    _assert_scaled(sim.Force_phi.to_numpy(), pmat @ actual_phi - rhs)
    _assert_scaled(sim.GlobalDiag.to_numpy().ravel(), np.diag(umat))
    _assert_scaled(sim.PF_GlobalDiag.to_numpy(), np.diag(pmat))
    with_traction = sim.Force.to_numpy()
    phase_at_fixed_state = sim.Force_phi.to_numpy()
    with monkeypatch.context() as loads:
        loads.setattr(mechanics.bc_context, "loads", [])
        mechanics.assemble_residual(None, sim, None)
        phase.assemble_residual(None, sim, None)
        _assert_scaled(sim.Force.to_numpy() - with_traction, load)
        _assert_scaled(sim.Force_phi.to_numpy(), phase_at_fixed_state)

    direction = np.linspace(-0.7, 0.9, sim.Nnodes)
    v = ti.field(ti.f64, shape=sim.Nnodes)
    a = ti.field(ti.f64, shape=sim.Nnodes)
    v.from_numpy(direction)
    phase.assemble_residual_free(None, sim, a)
    _assert_scaled(a.to_numpy(), phase_at_fixed_state)
    phase.apply_A_free(v, None, a)
    _assert_scaled(a.to_numpy(), pmat @ direction)
    phase.apply_precond(v, None, a)
    _assert_scaled(a.to_numpy(), direction / np.diag(pmat))
    assert (
        sum(integrator._tis_precond is not None for integrator in phase._assembly_integrators) == 1
    )

    phase.update_history()
    runtime = impl.get_runtime()
    trees = runtime.prog.get_snode_tree_size()
    compiled = runtime.get_num_compiled_functions()

    def forbid_host_access(*args, **kwargs):
        pytest.fail("Warmed grouped PF assembly accessed host fields or synchronized")

    with monkeypatch.context() as patch:
        for cls in (ScalarField, MatrixField):
            for method in ("to_numpy", "from_numpy", "__getitem__", "__setitem__"):
                patch.setattr(cls, method, forbid_host_access)
        patch.setattr(type(runtime), "sync", forbid_host_access)
        for _ in range(3):
            mechanics.update_operator(None)
            mechanics.assemble_residual(None, sim, None)
            phase.update_operator(None)
            phase.assemble_residual(None, sim, None)
            phase.apply_A(v, None, a)
            phase.apply_precond(v, None, a)
            phase.update_history()
    assert runtime.prog.get_snode_tree_size() == trees
    assert runtime.get_num_compiled_functions() == compiled
    record_property("warmed_snode_trees", trees)


@pytest.mark.parametrize(
    "options",
    [
        {"mechanical": {"linear_solver": "gmres", "preconditioner": "none", "maxiter": 40}},
        {"mechanical": {"load_predictor": "tangent"}},
        {"third_card": 205},
        {"mechanical": {"preconditioner": "block_jacobi"}},
        {"mechanical": {"preconditioner": "hp_multigrid", "hp_multigrid": {}}},
    ],
    ids=["mechanics_gmres", "tangent_predictor", "three_cards", "block_jacobi", "hp_multigrid"],
)
def test_grouped_spall_history_variants_match_stagger_oracle(tmp_path, monkeypatch, options):
    if options.get("third_card") is not None:
        monkeypatch.setattr(
            sys.modules[__name__], "_CARDS", {**_CARDS, 205: (150.0, 0.27, 0.48, 0.45, 0.05)}
        )
        monkeypatch.setattr(sys.modules[__name__], "_OWNERS", (7, 101, 205))
    sim = UnifiedSimManager(
        config_path=_write_model(tmp_path / "model", total=1.5, unload=True, **options)
    )
    mechanics = sim.components.fe_operators["mechanical"]
    assert isinstance(mechanics, GroupedMechanicalOperator)
    assert len(mechanics.group_operators) == len(set(_OWNERS))
    monkeypatch.setattr(sim.strategy.output_manager, "should_write", lambda *_: False)
    sim.run()
    assert sim.strategy.time == 1.5
    x, conn = sim.position.to_numpy(), sim.ICON.to_numpy()
    quad = tuple(_quadrature(x, conn, sim.element.GPs.to_numpy()[:, :3]))
    u, phi, _, _ = _stagger_reference(x, quad)
    scale_u, scale_phi = max(1.0, np.abs(u).max()), max(1.0, np.abs(phi).max())
    np.testing.assert_allclose(sim.Displacement.to_numpy() / scale_u, u / scale_u, atol=1e-10)
    np.testing.assert_allclose(sim.Phi.to_numpy() / scale_phi, phi / scale_phi, atol=1e-10)
    assert np.ptp(phi) > 1e-4
    # The oracle with the owners of the first two elements exchanged must not match the run.
    swapped_owners = (_OWNERS[1], _OWNERS[0], *_OWNERS[2:])
    monkeypatch.setattr(sys.modules[__name__], "_OWNERS", swapped_owners)
    swapped_quad = tuple(_quadrature(x, conn, sim.element.GPs.to_numpy()[:, :3]))
    swapped_u, swapped_phi, _, _ = _stagger_reference(x, swapped_quad)
    assert np.abs(sim.Displacement.to_numpy() - swapped_u).max() / scale_u > 1e-4
    assert np.abs(sim.Phi.to_numpy() - swapped_phi).max() / scale_phi > 1e-4


def test_grouped_spall_history_refuses_cutback_off(tmp_path):
    config = _write_model(tmp_path / "model", cutback=False)
    with pytest.raises(RuntimeError, match=r"cutback\.enabled=true") as err:
        UnifiedSimManager(config_path=config)
    assert isinstance(err.value.__cause__, NotImplementedError)


@pytest.mark.parametrize("solver_type", ["lbfgs", "fr_ncg"])
def test_grouped_spall_history_refuses_energy_minimisers(tmp_path, solver_type):
    config = _write_model(tmp_path / "model", mechanical={"type": solver_type})
    with pytest.raises(ConfigError, match="not available in tifem: it minimises an energy"):
        UnifiedSimManager(config_path=config)


def test_grouped_spall_history_refuses_additive_schwarz_mechanics(tmp_path):
    config = _write_model(
        tmp_path / "model",
        mechanical={
            "preconditioner": "additive_schwarz",
            "additive_schwarz": {"mode": "weighted", "local_solver": "block_diagonal"},
        },
    )
    with pytest.raises(RuntimeError, match="Distinct elastic phase-field laws") as err:
        UnifiedSimManager(config_path=config)
    # Only the mesh tells which cards own elements, so the message names the card fields.
    assert "materials[].Elastic or materials[].PF_model" in str(err.value)


def test_distinct_spall_refuses_unverified_phase_preconditioner(tmp_path):
    config = _write_model(tmp_path / "model", phi_preconditioner="diagonal")
    raw = yaml.safe_load(config.read_bytes())
    raw["solver"]["damage"]["phi_solver"]["reduction_mode"] = "pairwise"
    config.write_text(yaml.safe_dump(raw))
    with pytest.raises(RuntimeError, match="Distinct elastic phase-field laws"):
        UnifiedSimManager(config_path=config)


def test_grouped_spall_binds_held_phase_field_dirichlet(tmp_path):
    """A held phase_field entry stays on the grouped spall route; the phase solve applies it
    (checked against the discrete column in ``pff/test_prescribed_phase.py``)."""
    from tifem.Sim_managers.strategies._prescribed_phase import prescribed_phase_of

    config = _write_model(tmp_path / "model")
    raw = yaml.safe_load(config.read_bytes())
    raw["boundary_conditions"]["dirichlet"].append(
        {"field": "phase_field", "region": "z0", "value": 0.1}
    )
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    manager = UnifiedSimManager(config_path=config)
    assert prescribed_phase_of(manager.components.fe_operators["phase_field"]) is not None


def test_config_has_no_phase_field_load_channel(tmp_path):
    config = _write_model(tmp_path / "model")
    raw = yaml.safe_load(config.read_bytes())
    raw["boundary_conditions"]["loads"].append(
        {"type": "phase_field", "region": "z0", "value": 0.1}
    )
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="loads -> 1 -> type"):
        UnifiedSimManager(config_path=config)


@pytest.mark.parametrize("preconditioner", ["none", "diagonal"])
def test_grouped_spall_history_retries_and_restarts(tmp_path, monkeypatch, preconditioner):
    checkpoints = tmp_path / "checkpoints"
    first = UnifiedSimManager(
        config_path=_write_model(
            tmp_path / "first",
            phi_preconditioner=preconditioner,
            total=1.5,
            restart={
                "checkpoint_frequency": 1,
                "checkpoint_directory": str(checkpoints),
                "keep_last": 4,
            },
        )
    )
    strategy = first.strategy
    monkeypatch.setattr(strategy.output_manager, "should_write", lambda *_: False)
    mech = first.components.fe_operators["mechanical"]
    constraints = mech.bc_context.get_constraints("displacement")
    op = first.components.fe_operators["phase_field"]
    second = op._assembly_integrators[1]
    update = second.update_history
    steps = []
    fields = (
        "Displacement",
        "Displacement0",
        "Stress",
        "Stress0",
        "Strain",
        "Strain0",
        "Force",
        "Phi",
        "Phi0",
        "History",
        "Force_phi",
        "dPhi",
    )
    accepted = {}
    step = strategy._step
    injected = False

    def observe_attempt():
        steps.append(strategy._step_end_time())
        if len(steps) == 1:
            accepted.update((name, getattr(first, name).to_numpy()) for name in fields)
            accepted["xD"] = constraints.xD.to_numpy()
        elif len(steps) == 2:
            for name in fields:
                np.testing.assert_array_equal(getattr(first, name).to_numpy(), accepted[name])
            np.testing.assert_array_equal(constraints.xD.to_numpy(), accepted["xD"])
        return step()

    def fail_second_history_update():
        nonlocal injected
        update()
        if not injected:
            ids = second._owned_ids.to_numpy()
            assert np.all(first.History.to_numpy()[ids] > 0.0)
            injected = True
            raise PhaseFieldSolveError("injected failure after second owner history update")

    with monkeypatch.context() as fault:
        fault.setattr(second, "update_history", fail_second_history_update)
        fault.setattr(strategy, "_step", observe_attempt)
        first.run()
    assert injected
    assert steps[:3] == [0.5, 0.25, 0.5]

    resumed = UnifiedSimManager(
        config_path=_write_model(
            tmp_path / "resumed",
            phi_preconditioner=preconditioner,
            total=1.5,
            reverse=True,
            restart={"restart_from": str(checkpoints), "restart_step": 1},
        )
    )
    assert not np.array_equal(first.domain_manager.orig2perm, resumed.domain_manager.orig2perm)
    monkeypatch.setattr(resumed.strategy.output_manager, "should_write", lambda *_: False)
    load_checkpoint = resumed.strategy._checkpoint_load

    def verify_restored_checkpoint():
        loaded = load_checkpoint()
        assert loaded[:2] == (1, 1.0)
        with np.load(checkpoints / "step_00000001" / "fields.npz") as saved:
            for name in fields:
                np.testing.assert_array_equal(
                    resumed.fields.to_original_numpy(name), saved[name], err_msg=name
                )
        return loaded

    monkeypatch.setattr(resumed.strategy, "_checkpoint_load", verify_restored_checkpoint)
    resumed.run()
    assert resumed.strategy.time == first.strategy.time == 1.5
    for name in (
        "Displacement",
        "Displacement0",
        "Stress",
        "Stress0",
        "Strain",
        "Strain0",
        "Phi",
        "Phi0",
        "History",
    ):
        np.testing.assert_array_equal(
            resumed.fields.to_original_numpy(name),
            first.fields.to_original_numpy(name),
            err_msg=name,
        )

    final = {name: getattr(first, name).to_numpy() for name in fields}
    final_xd = constraints.xD.to_numpy()
    solver = first.components.solvers.damage
    solve = solver.solve

    def report_nonconvergence(*args, **kwargs):
        info, iterations, residual = solve(*args, **kwargs)
        assert info == 0
        return 1, iterations, residual

    with monkeypatch.context() as fault:
        fault.setattr(solver, "solve", report_nonconvergence)
        with pytest.raises(CutbackBudgetExhausted, match="Phi history CG did not converge"):
            strategy._advance()
    for name, value in final.items():
        np.testing.assert_array_equal(getattr(first, name).to_numpy(), value, err_msg=name)
    np.testing.assert_array_equal(constraints.xD.to_numpy(), final_xd)

    if preconditioner == "diagonal":
        runtime = impl.get_runtime()
        trees = runtime.prog.get_snode_tree_size()
        diagonal = first.components.solvers.damage_preconditioner
        workspace = (solver.z, solver._pcg_rho, solver._pcg_next_rho)
        failures = []

        def fail_after_solve(rhs, increment, **kwargs):
            result = solve(rhs, increment, **kwargs)
            assert result[0] == 0
            assert kwargs["precond"] is diagonal
            increment.fill(0.25)
            failures.append(result)
            raise TypeError("injected after the phase solver mutated its increment")

        for _ in range(2):
            with monkeypatch.context() as fault:
                fault.setattr(solver, "solve", fail_after_solve)
                with pytest.raises(TypeError, match="injected after the phase solver"):
                    strategy._advance()
            for name, value in final.items():
                np.testing.assert_array_equal(getattr(first, name).to_numpy(), value, err_msg=name)
            np.testing.assert_array_equal(constraints.xD.to_numpy(), final_xd)
        assert len(failures) == 2
        assert workspace == (solver.z, solver._pcg_rho, solver._pcg_next_rho)
        assert first.components.solvers.damage_preconditioner is diagonal
        assert runtime.prog.get_snode_tree_size() == trees
