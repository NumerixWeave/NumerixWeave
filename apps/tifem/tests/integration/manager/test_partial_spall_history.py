"""Loaded manager tests for one compact phase field shared by two material owners."""

import json

import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.tiny_hex8_mesh import hex8_box
from taichi.lang import impl
from taichi.lang.field import ScalarField
from taichi.lang.matrix import MatrixField

from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
    MechanicalIntegrator as ElasticIntegrator,
)
from tifem.Sim_managers.strategies._pf_helper import PhaseFieldSolveError
from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted
from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_OWNERS = (7, 509, 101, 7)
_ELASTIC = {7: (110.0, 0.23), 101: (190.0, 0.31), 509: (155.0, 0.27)}
_SPALL = {7: (0.4, 0.35, 0.01), 101: (0.55, 0.55, 0.15)}
_END = 0.048
_TRACTION = 0.05
_TOL = 1e-12
_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _write_model(
    directory, *, reverse=False, restart=None, total=1.5, unload=True, preconditioner="none"
):
    directory.mkdir()
    mesh = hex8_box((1, 1, 4), (1.0, 1.0, 4.0), {})
    mesh_path = directory / "bar.inp"
    lines = ["*NODE"]
    lines.extend(f"{i}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(mesh.XYZnp, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    connectivity = mesh.get_connectivity_per_type()[0][[0, 3, 1, 2]]
    for i, conn in enumerate(connectivity, 1):
        lines.append(", ".join(map(str, (i, *(conn + 1)))))
    lines.extend(("*ELSET, ELSET=7", "1, 4", "*ELSET, ELSET=509", "2", "*ELSET, ELSET=101", "3"))
    for level in range(5):
        nodes = np.flatnonzero(mesh.XYZnp[:, 2] == level) + 1
        lines.extend((f"*NSET, NSET=z{level}", ", ".join(map(str, nodes))))
    mesh_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cards = []
    for material in (7, 101, 509):
        young, nu = _ELASTIC[material]
        card = {
            "id": material,
            "type": "Elastic",
            "regions": [material],
            "Elastic": {"E": young, "nu": nu, "rho": 1.0},
        }
        if material in _SPALL:
            gc, ell, kappa = _SPALL[material]
            card["PF_model"] = {
                "pf_type": "spall",
                "params": {
                    "model": "canonical",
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
            }
        cards.append(card)
    if reverse:
        cards.reverse()
    boundary_value = (
        {
            "type": "tabular",
            "table": [[0.0, 0.0], [0.5, 0.5 * _END], [1.0, _END], [total, 0.25 * _END]],
        }
        if unload
        else {"type": "ramp", "start": 0.0, "end": _END, "t_start": 0.0, "t_end": total}
    )
    raw = {
        "name": "partial_spall_history",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {"analysis_type": "quasi_static", "formulation": "small_strain"},
            "damage": {
                "enabled": True,
                "model": "auto",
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
                    "region": "z4",
                    "components": ["z"],
                    "value": boundary_value,
                },
            ],
            "loads": [{"type": "traction", "region": "z1", "value": [0.0, 0.0, _TRACTION]}],
        },
        "solver": {
            "time": {"total": total, "dt": 0.5, "cutback": {"enabled": True, "max_cuts": 1}},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "load_predictor": "none",
                "atol": 1e-12,
                "rtol": 1e-11,
                "maxiter": 20,
            },
            "damage": {
                "type": "staggered_iteration",
                "on_stagger_failure": "raise",
                "max_stagger": 20,
                "stagger_tol": _TOL,
                "phi_solver": {"type": "cg", "preconditioner": preconditioner, "rtol": 1e-12},
            },
        },
        "optimization": {
            "field_allocation": "adaptive" if reverse else "global",
            "enable_permutation": reverse,
            "enable_morton_sort": reverse,
        },
        "output": {
            "directory": str(directory / "out"),
            "format": "npz",
            "fields": ["phi", "history", "displacement", "stress"],
        },
    }
    if restart is not None:
        raw["restart"] = restart
    path = directory / "bar.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _quadrature(position, connectivity, points):
    for element, nodes in enumerate(connectivity):
        xyz = position[nodes]
        signs = 2 * (xyz - xyz.mean(axis=0))
        owner = _OWNERS[element]
        young, nu = _ELASTIC[owner]
        mu = young / (2 * (1 + nu))
        bulk = young / (3 * (1 - 2 * nu))
        lam = bulk - 2 * mu / 3
        for gp, point in enumerate(points):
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
            stiffness = lam * np.outer(traces, traces) + 2 * mu * np.einsum("aij,bij->ab", b, b)
            yield element, gp, nodes, shape, grad, b, stiffness, np.linalg.det(jac), bulk, mu


def _assemble(quadrature, displacement, phi, old_history):
    ndof = len(phi)
    mechanical = np.zeros((3 * ndof, 3 * ndof))
    phase = np.zeros((ndof, ndof))
    gradient = np.zeros_like(phase)
    rhs = np.zeros(ndof)
    history = np.zeros_like(old_history)
    stress, strain = np.zeros((4, 8, 6)), np.zeros((4, 8, 6))
    for element, gp, nodes, shape, grad, b, stiffness, volume, bulk, mu in quadrature:
        indices = (3 * nodes[:, None] + np.arange(3)).ravel()
        eps = np.einsum("a,aij->ij", displacement[nodes].ravel(), b)
        trace = np.trace(eps)
        degrade = 1.0
        coefficients = _SPALL.get(_OWNERS[element])
        if coefficients is not None:
            gc, ell, kappa = coefficients
            damage = shape @ phi[nodes]
            degrade = kappa + (1 - kappa) * (1 - damage) ** 2
            h = max(old_history[element, gp], bulk * max(trace, 0) ** 2 / 2)
            history[element, gp] = h
            reaction = 2 * (1 - kappa) * h
            smooth = volume * gc * ell * (grad @ grad.T)
            gradient[np.ix_(nodes, nodes)] += smooth
            phase[np.ix_(nodes, nodes)] += (
                volume * (gc / ell + reaction) * np.outer(shape, shape) + smooth
            )
            rhs[nodes] += volume * reaction * shape
        mechanical[np.ix_(indices, indices)] += degrade * stiffness * volume
        sig = degrade * ((bulk - 2 * mu / 3) * trace * np.eye(3) + 2 * mu * eps)
        stress[element, gp] = [sig[i, j] for i, j in _VOIGT]
        strain[element, gp] = [eps[i, j] for i, j in _VOIGT]
    return mechanical, phase, gradient, rhs, history, stress, strain


def _reference(position, quadrature, active):
    z = position[:, 2]
    free = 3 * np.flatnonzero((z > 0) & (z < 4)) + 2
    u = np.zeros_like(position)
    force = np.zeros_like(position)
    force[z == 1, 2] = _TRACTION
    phi = np.zeros(len(position))
    history = np.zeros((4, 8))
    for displacement in (0.5 * _END, _END, 0.25 * _END):
        phi0 = phi.copy()
        # Committed history of the last accepted step: every pass recomputes max(H0, drive), so
        # only the converged pass of the step enters the irreversible maximum.
        history0 = history.copy()
        u[z == 4, 2] = displacement
        for _ in range(20):
            stiffness, *_ = _assemble(quadrature, u, phi, history0)
            u.flat[free] = 0.0
            u.flat[free] = np.linalg.solve(
                stiffness[np.ix_(free, free)], (force.ravel() - stiffness @ u.ravel())[free]
            )
            _, phase, _, rhs, history, _, _ = _assemble(quadrature, u, phi, history0)
            trial = np.linalg.solve(phase[np.ix_(active, active)], rhs[active])
            delta = np.max(np.abs(trial - phi[active]))
            phi[active] = np.maximum(trial, phi0[active])
            if delta < _TOL:
                break
        else:
            pytest.fail("Independent partial spall reference did not converge")
    return u, phi, history, force


def _assert_scaled(actual, expected):
    scale = max(1.0, np.max(np.abs(expected)))
    np.testing.assert_allclose(actual / scale, expected / scale, atol=1e-12, rtol=1e-10)


def _assert_normalized_config(sim):
    normalized = sim.config.model_dump(mode="json")
    assert normalized["physics"]["damage"]["model"] == "auto"
    assert type(sim.config).model_validate(normalized).model_dump(mode="json") == normalized


@pytest.mark.parametrize("reverse", [False, True], ids=["original_order", "reversed_permuted"])
def test_partial_spall_history_matches_loaded_hex8_oracle(tmp_path, monkeypatch, reverse):
    _check_loaded_hex8_oracle(tmp_path, monkeypatch, reverse, "none")


@pytest.mark.parametrize("reverse", [False, True], ids=["original_order", "reversed_permuted"])
def test_partial_spall_history_diagonal_matches_loaded_hex8_oracle(tmp_path, monkeypatch, reverse):
    _check_loaded_hex8_oracle(tmp_path, monkeypatch, reverse, "diagonal")


def _check_loaded_hex8_oracle(tmp_path, monkeypatch, reverse, preconditioner):
    directory = tmp_path / "model"
    sim = UnifiedSimManager(
        config_path=_write_model(directory, reverse=reverse, preconditioner=preconditioner)
    )
    support = sim.fields.phase_support
    mechanics, phase = (sim.components.fe_operators[name] for name in ("mechanical", "phase_field"))
    assert mechanics.ndof() == sim.Nnodes
    assert phase.bc_context is None and phase.requires_converged_history
    assert phase.ndof() == support.dofs.ndof == 16
    assert sim.Nnodes == 20
    assert (
        sim.Phi.shape == sim.Phi0.shape == sim.Force_phi.shape == sim.PF_GlobalDiag.shape == (16,)
    )
    assert sim.dPhi.shape == (16,)
    assert sim.History.shape == (3, 8) and sim.KPF.shape == (3, 8, 8)
    assert not sim.fields.has_field("Stress_eff")
    assert sim.components.solvers.damage.layout.dims == (16,)
    assert sim.fields.metadata.mode == "global"
    owners = tuple(sim.config.materials[row].id for row in sim.domain_manager.mat_id_orig)
    assert owners == _OWNERS
    np.testing.assert_array_equal(
        support.storage_original_element_ids, [0, 3, 2] if reverse else [0, 2, 3]
    )
    inactive = [
        op.integrator
        for op in mechanics.group_operators
        if isinstance(op.integrator, ElasticIntegrator)
    ]
    assert len(inactive) == 1
    assert inactive[0]._group_constit is sim._materials[509]
    if reverse:
        assert sim.Constit is sim._materials[509]
    assert {id(item._constitutive) for item in phase._assembly_integrators} == {
        id(sim._materials[7]),
        id(sim._materials[101]),
    }
    assert all(
        item._f_hist is sim.History and item._f_kpf is sim.KPF
        for item in phase._assembly_integrators
    )
    _assert_normalized_config(sim)

    strategy = sim.strategy
    solvers = sim.components.solvers
    diagonal = solvers.damage_preconditioner
    linear = solvers.damage
    if preconditioner == "diagonal":
        assert diagonal is phase.integrator._tis_precond
        assert diagonal.diag is sim.PF_GlobalDiag
        assert linear.z.shape == (16,)
    else:
        assert linear.z is None and diagonal is None
    solve = linear.solve
    iterations = []

    def observe_solve(rhs, increment, **kwargs):
        assert kwargs.get("precond") is diagonal
        result = solve(rhs, increment, **kwargs)
        iterations.append(result[1])
        return result

    monkeypatch.setattr(linear, "solve", observe_solve)
    sim.run()
    assert max(iterations) > 0
    assert strategy.time == 1.5
    position, connectivity = sim.position.to_numpy(), sim.ICON.to_numpy()
    active = np.unique(connectivity[[0, 2, 3]])
    points = sim.element.GPs.to_numpy()[:, :3]
    np.testing.assert_allclose(np.abs(points), 1 / np.sqrt(3), rtol=1e-10, atol=1e-12)
    quadrature = tuple(_quadrature(position, connectivity, points))
    expected_u, expected_phi, expected_history, load = _reference(position, quadrature, active)
    u, phi, history = (
        sim.Displacement.to_numpy(),
        sim.fields.to_original_numpy("Phi"),
        sim.fields.to_original_numpy("History"),
    )
    _assert_scaled(u, expected_u)
    _assert_scaled(phi, expected_phi)
    _assert_scaled(history, expected_history)
    np.testing.assert_array_equal(support.dofs.dof2node, active)
    np.testing.assert_array_equal(sim.Phi.to_numpy(), sim.Phi0.to_numpy())

    final = directory / "out" / "step_00000002"
    with np.load(final / "metadata.npz") as saved:
        assert saved["time"] == strategy.time
    node_mask = np.zeros(sim.Nnodes, dtype=int)
    node_mask[active] = 1
    gp_mask = np.ones((4, 8), dtype=int)
    gp_mask[1] = 0
    np.testing.assert_array_equal(np.load(final / "phase_field_active_node.npy"), node_mask)
    np.testing.assert_array_equal(np.load(final / "phase_field_active_gp.npy"), gp_mask)
    np.testing.assert_array_equal(np.load(final / "phi.npy"), phi)
    np.testing.assert_array_equal(np.load(final / "history.npy"), history)
    assert np.any(phi[connectivity[1]] > 0.0)
    np.testing.assert_array_equal(history[1], 0.0)

    k_u, k_phi, gradient, rhs, _, stress, strain = _assemble(quadrature, u, phi, history)
    sim.dPhi.fill(0)
    mechanics.update_operator(None)
    mechanics.assemble_residual(None, sim, None)
    phase.update_operator(None)
    phase.assemble_residual(None, sim, None)
    _assert_scaled(sim.Force.to_numpy().ravel(), k_u @ u.ravel() - load.ravel())
    _assert_scaled(sim.GlobalDiag.to_numpy().ravel(), np.diag(k_u))
    _assert_scaled(sim.Force_phi.to_numpy(), (k_phi @ phi - rhs)[active])
    _assert_scaled(sim.PF_GlobalDiag.to_numpy(), np.diag(k_phi)[active])
    _assert_scaled(sim.Stress.to_numpy(), stress)
    _assert_scaled(sim.Strain.to_numpy(), strain)
    _assert_scaled(gradient.sum(axis=0), np.zeros(sim.Nnodes))
    _assert_scaled(gradient @ phi, (gradient @ phi) * node_mask)
    np.testing.assert_array_equal(k_phi[node_mask == 0], 0.0)
    direction = np.linspace(-0.7, 0.9, len(active))
    v = ti.field(ti.f64, shape=len(active))
    a = ti.field(ti.f64, shape=len(active))
    v.from_numpy(direction)
    phase.apply_A_free(v, None, a)
    _assert_scaled(a.to_numpy(), k_phi[np.ix_(active, active)] @ direction)
    phase.apply_precond(v, None, a)
    _assert_scaled(a.to_numpy(), direction / np.diag(k_phi)[active])

    before = sim.Stress.to_numpy()
    sim.Phi.fill(0.5)
    mechanics.assemble_residual(None, sim, None)
    after = sim.Stress.to_numpy()
    np.testing.assert_array_equal(after[1], before[1])
    assert np.max(np.abs(after[[0, 2, 3]] - before[[0, 2, 3]])) > 1e-3
    phase.update_history()
    runtime = impl.get_runtime()
    trees = runtime.prog.get_snode_tree_size()
    compiled = runtime.get_num_compiled_functions()

    def forbid_host_access(*args, **kwargs):
        pytest.fail("Warmed compact phase assembly accessed host fields or synchronized")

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
            phase.apply_A_free(v, None, a)
            phase.apply_precond(v, None, a)
            phase.update_history()
    assert runtime.prog.get_snode_tree_size() == trees
    assert runtime.get_num_compiled_functions() == compiled


@pytest.mark.parametrize("preconditioner", ["none", "diagonal"])
def test_partial_spall_retries_restarts_and_refuses_missing_history(
    tmp_path, monkeypatch, preconditioner
):
    checkpoints = tmp_path / "checkpoints"
    first = UnifiedSimManager(
        config_path=_write_model(
            tmp_path / "first",
            unload=False,
            preconditioner=preconditioner,
            restart={"checkpoint_frequency": 1, "checkpoint_directory": str(checkpoints)},
        )
    )
    strategy = first.strategy
    monkeypatch.setattr(strategy.output_manager, "should_write", lambda *_: False)
    mechanics = first.components.fe_operators["mechanical"]
    phase = first.components.fe_operators["phase_field"]
    constraints = mechanics.bc_context.get_constraints("displacement")
    nonfirst = phase._assembly_integrators[1]
    update = nonfirst.update_history
    step = strategy._step
    names = (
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
        "History0",
        "Force_phi",
        "dPhi",
    )
    accepted = {}
    attempts = []
    injected = False

    def observe_attempt():
        attempts.append(strategy._step_end_time())
        if len(attempts) == 1:
            accepted.update((name, getattr(first, name).to_numpy()) for name in names)
            accepted["xD"] = constraints.xD.to_numpy()
        if len(attempts) == 2:
            for name in names:
                np.testing.assert_array_equal(getattr(first, name).to_numpy(), accepted[name])
            np.testing.assert_array_equal(constraints.xD.to_numpy(), accepted["xD"])
        return step()

    def reject_nonfirst_history():
        nonlocal injected
        update()
        if not injected:
            elements = nonfirst._owned_ids.to_numpy()
            history = first.fields.to_original_numpy("History")
            assert np.all(history[elements] > 0.0)
            injected = True
            raise PhaseFieldSolveError("injected failure after a nonfirst active owner")

    with monkeypatch.context() as trial:
        trial.setattr(strategy, "_step", observe_attempt)
        trial.setattr(nonfirst, "update_history", reject_nonfirst_history)
        first.run()
    assert injected and attempts[:3] == [0.5, 0.25, 0.5]

    def make_restart(directory, checkpoint_directory):
        return UnifiedSimManager(
            config_path=_write_model(
                directory,
                reverse=True,
                unload=False,
                preconditioner=preconditioner,
                restart={"restart_from": str(checkpoint_directory), "restart_step": 1},
            )
        )

    resumed = make_restart(tmp_path / "resumed", checkpoints)
    monkeypatch.setattr(resumed.strategy.output_manager, "should_write", lambda *_: False)
    support = resumed.fields.phase_support
    assert not np.array_equal(
        first.fields.phase_support.storage_original_element_ids,
        support.storage_original_element_ids,
    )
    checkpoint = checkpoints / "step_00000001"
    metadata = json.loads((checkpoint / "metadata.json").read_bytes())
    from tifem.Sim_managers.strategies.checkpoint import identity_array_digest

    layout_support = resumed.strategy._checkpoint_mgr._layout.identity["phase_field_support"]
    assert layout_support["original_element_ids"] == [0, 2, 3]
    assert len(layout_support["original_node_ids"]) == 16
    saved_support = metadata["identity"]["phase_field_support"]
    assert saved_support["original_element_ids"] == identity_array_digest([0, 2, 3])
    assert saved_support["original_node_ids"] == identity_array_digest(
        layout_support["original_node_ids"]
    )
    restore = resumed.strategy._checkpoint_load

    def check_restore():
        loaded = restore()
        assert loaded[:2] == (1, 1.0)
        with np.load(checkpoint / "fields.npz") as saved:
            assert saved["Phi"].shape == (16,) and saved["History"].shape == (3, 8)
            assert saved["History0"].shape == (3, 8)
            assert saved["KPF"].shape == (3, 8, 8)
            for name in (*names, "KPF"):
                field = getattr(resumed, name).to_numpy()
                if name in {"History", "History0", "KPF"}:
                    field = field[support.storage_to_checkpoint]
                np.testing.assert_array_equal(field, saved[name], err_msg=name)
        return loaded

    monkeypatch.setattr(resumed.strategy, "_checkpoint_load", check_restore)
    resumed.run()
    assert resumed.strategy.time == first.strategy.time == 1.5
    for name in ("Displacement", "Stress", "Strain", "Phi", "Phi0", "History"):
        np.testing.assert_array_equal(
            resumed.fields.to_original_numpy(name),
            first.fields.to_original_numpy(name),
            err_msg=name,
        )

    if preconditioner == "diagonal":
        solvers = resumed.components.solvers
        solve = solvers.damage.solve
        diag = solvers.damage_preconditioner
        workspace = (solvers.damage.z, diag, diag.diag)
        old_state = {name: getattr(resumed, name).to_numpy() for name in names}
        runtime = impl.get_runtime()
        trees = runtime.prog.get_snode_tree_size()
        attempts = []

        def reject_after_solve(rhs, increment, **kwargs):
            assert kwargs["precond"] is diag
            assert solve(rhs, increment, **kwargs)[0] == 0
            increment.fill(0.25)
            attempts.append(None)
            raise TypeError("injected after writing the compact phase increment")

        with monkeypatch.context() as fault:
            fault.setattr(solvers.damage, "solve", reject_after_solve)
            for _ in range(2):
                with pytest.raises(TypeError, match="writing the compact phase increment"):
                    resumed.strategy._advance()
                for name in names:
                    np.testing.assert_array_equal(
                        getattr(resumed, name).to_numpy(), old_state[name]
                    )
        assert len(attempts) == 2
        assert workspace == (solvers.damage.z, solvers.damage_preconditioner, resumed.PF_GlobalDiag)
        assert runtime.prog.get_snode_tree_size() == trees

    corrupted = tmp_path / "corrupted" / checkpoint.name
    corrupted.mkdir(parents=True)
    with np.load(checkpoint / "fields.npz") as saved:
        np.savez(
            corrupted / "fields.npz", **{name: saved[name] for name in saved if name != "History"}
        )
    metadata["field_names"].remove("History")
    metadata["n_fields"] -= 1
    (corrupted / "metadata.json").write_text(json.dumps(metadata))
    rejected = make_restart(tmp_path / "rejected", corrupted.parent)
    rejected.Phi.fill(0.7)
    rejected.History.fill(3.0)
    before = {name: getattr(rejected, name).to_numpy() for name in names}
    with pytest.raises(ValueError, match="missing=\\['History'\\]"):
        rejected.strategy._checkpoint_load()
    for name, values in before.items():
        np.testing.assert_array_equal(getattr(rejected, name).to_numpy(), values, err_msg=name)

    # A checkpoint written before the committed history existed lacks History0: refused.
    legacy = tmp_path / "legacy" / checkpoint.name
    legacy.mkdir(parents=True)
    with np.load(checkpoint / "fields.npz") as saved:
        np.savez(
            legacy / "fields.npz", **{name: saved[name] for name in saved if name != "History0"}
        )
    legacy_metadata = json.loads((checkpoint / "metadata.json").read_bytes())
    legacy_metadata["field_names"].remove("History0")
    legacy_metadata["n_fields"] -= 1
    del legacy_metadata["field_schema"]["History0"]
    (legacy / "metadata.json").write_text(json.dumps(legacy_metadata))
    with pytest.raises(ValueError, match="missing=\\['History0'\\]"):
        make_restart(tmp_path / "legacy_run", legacy.parent).strategy._checkpoint_load()


@pytest.mark.parametrize("change", ["explicit_phase_field", "diagonal_pairwise", "pairwise"])
def test_partial_spall_refuses_out_of_envelope_input(tmp_path, change):
    path = _write_model(tmp_path / "model")
    raw = yaml.safe_load(path.read_bytes())
    if change == "explicit_phase_field":
        raw["physics"]["damage"]["model"] = "phase_field"
        match = "requires a phase-field law on every"
    else:
        phi = raw["solver"]["damage"]["phi_solver"]
        phi["reduction_mode"] = "pairwise"
        if change == "diagonal_pairwise":
            phi["preconditioner"] = "diagonal"
        match = "requires two distinct isotropic Elastic"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(NotImplementedError, match=match):
        UnifiedSimManager(config_path=path)


def test_partial_spall_binds_held_phase_dirichlet(tmp_path):
    """A held phase_field entry stays on the partial spall route; the phase solve applies it
    (checked against the discrete column in ``pff/test_prescribed_phase.py``)."""
    from tifem.Sim_managers.strategies._prescribed_phase import prescribed_phase_of

    path = _write_model(tmp_path / "model")
    raw = yaml.safe_load(path.read_bytes())
    raw["boundary_conditions"]["dirichlet"].append(
        {"field": "phase_field", "region": "z0", "value": 0.0}
    )
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    manager = UnifiedSimManager(config_path=path)
    assert prescribed_phase_of(manager.components.fe_operators["phase_field"]) is not None


def test_partial_spall_rejects_invalid_assembled_diagonal(tmp_path, monkeypatch):
    sim = UnifiedSimManager(
        config_path=_write_model(tmp_path / "model", preconditioner="diagonal", unload=False)
    )
    strategy = sim.strategy
    strategy.initialize()
    solvers = sim.components.solvers
    diag = solvers.damage_preconditioner
    assert diag.diag is sim.PF_GlobalDiag
    constraints = sim.components.fe_operators["mechanical"].bc_context.get_constraints(
        "displacement"
    )
    fields = {
        name: getattr(sim, name)
        for name in (
            "Displacement",
            "Stress",
            "Strain",
            "Phi",
            "Phi0",
            "History",
            "Force_phi",
            "dPhi",
        )
    }
    fields["xD"] = constraints.xD
    initial = {name: field.to_numpy() for name, field in fields.items()}
    solve = solvers.damage.solve
    read = ScalarField.__getitem__
    attempts = []
    reads = []

    def observe(field, key):
        if field is solvers.damage.dot_acc:
            reads.append(field)
        return read(field, key)

    def inject_invalid_diagonal(rhs, increment, **kwargs):
        assert kwargs["precond"] is diag
        diag.diag.fill(0.0)
        with monkeypatch.context() as counts:
            counts.setattr(ScalarField, "__getitem__", observe)
            result = solve(rhs, increment, **kwargs)
        attempts.append(result)
        return result

    monkeypatch.setattr(solvers.damage, "solve", inject_invalid_diagonal)
    with pytest.raises(CutbackBudgetExhausted, match="history CG did not converge"):
        strategy._advance()
    assert strategy.time == 0.0
    assert len(attempts) == 2 and len(reads) == 3 * len(attempts)
    assert all(info == 2 and iters == 0 and residual > 0 for info, iters, residual in attempts)
    for name, field in fields.items():
        np.testing.assert_array_equal(field.to_numpy(), initial[name], err_msg=name)
