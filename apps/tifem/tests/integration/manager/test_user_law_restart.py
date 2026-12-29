"""Checkpoints, restarts and explicit step retries of a ``type: Law`` card, through the real
manager and strategies.

Restart: a run stopped at a checkpoint and restarted ends with the bytes of the
uninterrupted run, in the nodal fields, the point stress and strain, and the law's committed
and trial state; right after the load every restored field has the bytes it had at the save.

* explicit and quasi-static Chaboche on a cyclic path, the checkpoint inside plastic flow
  after a reversal; restarted twice in a row, and from an older checkpoint
  (``restart.restart_step``);
* an installed law with its own local equations (``local_residual/1``), both routes;
* the HEX8 read from an element table, and 6-node wedges under a follower pressure, explicit
  and quasi-static;
* a quasi-static checkpoint written while the cut-back holds a shorter step;
* a law that declares rate dependence (explicit only; quasi-statics refuses it);
* prescribed motion that varies in time (displacement tables, a velocity ramp whose steps land
  on its ends, ``after_ramp: release``), checkpoints inside the ramp and after a step whose dt
  differs from the next one;
* time-interval output: the restarted run writes at the steps of the uninterrupted one;
* a checkpoint of another law, another version of it, another state layout, a changed file of
  an installed law, a changed parameter, a nonfinite state, a missing state field, layout
  version 1 or a node set with other members under the same name is refused by name before
  anything is loaded; another nw-ticonstit version only warns;
* no checkpoint is written with rows changed by ``set_rows`` or with a nonfinite state, and
  the earlier checkpoints stay.

Retry: with ``solver.time.cutback.enabled``, an explicit step whose failed points all report
status 1 is repeated from its start with ``dt * factor``. A test law reports status 1 above a
strain increment or a step size: the run equals a run that took the short steps from the start, release masks
and event landings included; the budget (``max_cuts``, ``dt_min``) is kept and the message
names element and point; status 2 and 3 stop at once, also beside points of status 1, as does
status 1 without cut-back. A repeated first step starts from the values a constant condition
after a ramp gave the DOFs. Two releasing conditions that share a mask copy it once. A run
without a failed step has the same bits with and without cut-back.
"""

from __future__ import annotations

import json
import logging
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from _helpers import wedge_mesh as wm
from _helpers.law_package import (
    CHABOCHE_RESIDUAL_LAW,
    HEX8_TABLE,
    install_chaboche_residual,
    install_elements,
    law_packages,
)

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

H = 1.0e-3  # element edge [m]
RHO = 7850.0
E_YOUNG = 200.0e9
NU = 0.3
LAW = {
    "name": "Chaboche",
    "params": {
        "sigma0": 200.0e6,
        "Q": 100.0e6,
        "b": 10.0,
        "backstress": [{"C": 60.0e9, "gamma": 600.0}, {"C": 2.0e9, "gamma": 10.0}],
    },
}
# Homogeneous strain direction (tensorial shear), scaled by the amplitude of the path.
E_DIR = np.array([[1.0, 0.3, 0.0], [0.3, -0.4, 0.2], [0.0, 0.2, -0.3]]) * 4.0e-3
DT = 1.0e-9
SEGMENT = 40  # explicit steps per leg of the cyclic path
NODAL = ("Displacement", "Displacement0", "Velocity", "Velocity0", "Acceleration", "Force")


# -- meshes and configurations --------------------------------------------------------------


def _write_mesh(path, nodes, elements, nsets=()):
    lines = ["*NODE"] + [
        f"{i + 1}, {float(x)!r}, {float(y)!r}, {float(z)!r}" for i, (x, y, z) in enumerate(nodes)
    ]
    lines.append("*ELEMENT, TYPE=C3D8")
    lines += [f"{e + 1}, " + ", ".join(str(n + 1) for n in conn) for e, conn in enumerate(elements)]
    lines += ["*ELSET, ELSET=0", ", ".join(str(e + 1) for e in range(len(elements)))]
    lines += ["*NSET, NSET=all_n", ", ".join(str(i + 1) for i in range(len(nodes)))]
    for name, ids in nsets:
        lines += [f"*NSET, NSET={name}", ", ".join(str(int(i) + 1) for i in ids)]
    path.write_text("\n".join(lines) + "\n")
    return path


def _grid(nx, ny, nz, perturb=0.0, seed=0):
    """Structured HEX8 grid and its ``(i, j, k)`` node labels; with ``perturb`` every node
    moves by up to ``perturb * H``."""
    rng = np.random.default_rng(seed)
    index, nodes, labels = {}, [], []
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                x = np.array([i, j, k], float) * H
                if perturb:
                    x += rng.uniform(-perturb, perturb, 3) * H
                index[(i, j, k)] = len(nodes)
                nodes.append(tuple(x))
                labels.append((i, j, k))
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    corners += [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    elements = [
        [index[(i + a, j + b, k + c)] for a, b, c in corners]
        for k in range(nz)
        for j in range(ny)
        for i in range(nx)
    ]
    return np.array(nodes), elements, np.array(labels)


def _card(law=None):
    return {
        "type": "Law",
        "Physical": {"rho": RHO},
        "Elastic": {"E": E_YOUNG, "nu": NU},
        "Law": deepcopy(law or LAW),
    }


def _fixed(region, comp):
    return {"field": "displacement", "region": region, "components": [comp], "value": 0.0}


def _table(region, comp, table, field="displacement", **extra):
    value = {"type": "tabular", "table": [[float(t), float(v)] for t, v in table]}
    return {"field": field, "region": region, "components": [comp], "value": value, **extra}


def _explicit(tmp_path, *, card=None, dirichlet=(), loads=(), total, mesh, table=None):
    raw = {
        "name": "user_law_restart_explicit",
        "allow_experimental": True,
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "explicit_dynamic",
                "geometric_stiffness": False,
            }
        },
        "materials": [{"id": 0, "regions": [0], **(card or _card())}],
        "boundary_conditions": {
            "dirichlet": list(dirichlet),
            "initial_velocity": [],
            "loads": list(loads),
        },
        "solver": {
            "time": {"total": total, "dt": DT, "cfl_factor": 0.8},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": str(tmp_path / "out"), "frequency": 10_000_000, "fields": []},
        "optimization": {"ti_type": "f64"},
    }
    if table is not None:
        raw["mesh"]["table_element"] = table
    return raw


def _cyclic_cube(tmp_path, card=None, path=((1.0, 1.0), (2.0, -1.0), (3.0, 1.0)), table=None):
    """One cube, every node prescribed on ``u = a(t) E_DIR x``; ``path`` lists ``(t / (SEGMENT
    DT), a)`` after ``(0, 0)``."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    nodes, elements, _ = _grid(1, 1, 1)
    nsets = [(f"n{i}", [i]) for i in range(len(nodes))]
    mesh = _write_mesh(tmp_path / "cube.inp", nodes, elements, nsets)
    times = [0.0] + [s * SEGMENT * DT for s, _ in path]
    amplitude = [0.0] + [a for _, a in path]
    dirichlet = [
        _table(f"n{i}", comp, [(t, a * (E_DIR @ x)[c]) for t, a in zip(times, amplitude)])
        for i, x in enumerate(nodes)
        for c, comp in enumerate("xyz")
    ]
    total = times[-1] + 10 * DT
    return _explicit(tmp_path, card=card, dirichlet=dirichlet, total=total, mesh=mesh, table=table)


def _column(tmp_path, top, card=None, total=None):
    """Two cubes stacked along z, the bottom face held; ``top`` lists the boundary
    conditions of the top face (region ``top``)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    nodes, elements, labels = _grid(1, 1, 2)
    nsets = [
        ("bottom", np.flatnonzero(labels[:, 2] == 0)),
        ("top", np.flatnonzero(labels[:, 2] == 2)),
    ]
    mesh = _write_mesh(tmp_path / "column.inp", nodes, elements, nsets)
    dirichlet = [_fixed("bottom", c) for c in "xyz"] + [_fixed("top", c) for c in "xy"]
    return _explicit(
        tmp_path, card=card, dirichlet=[*dirichlet, *top], total=total or 160 * DT, mesh=mesh
    )


# Top face of the distorted block on quasi-statics: tension along z, back through zero to
# compression, then shear along x with the compression held.
CYCLE = {
    "z": [(0.0, 0.0), (1.0, 3.0e-3), (2.0, -3.0e-3), (3.0, -3.0e-3)],
    "x": [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 3.0e-3)],
}


NEWTON_KRYLOV = {
    "type": "newton_krylov",
    "linear_solver": "gmres",
    "preconditioner": "diagonal",
    "rtol": 1.0e-11,
    "atol": 1.0e-9,
    "nk_krylov_maxiter": 400,
}


def _quasi_static(tmp_path, card=None, n_steps=12, table=None):
    """2 x 2 x 2 distorted elements, bottom fixed, top moved on ``CYCLE``."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    nodes, elements, labels = _grid(2, 2, 2, perturb=0.15, seed=3)
    nsets = [
        ("bottom", np.flatnonzero(labels[:, 2] == 0)),
        ("top", np.flatnonzero(labels[:, 2] == 2)),
    ]
    mesh = _write_mesh(tmp_path / "block.inp", nodes, elements, nsets)
    height = 2 * H
    dirichlet = [_fixed("bottom", c) for c in "xyz"]
    dirichlet += [_table("top", c, [(t, e * height) for t, e in CYCLE[c]]) for c in "xz"]
    dirichlet.append(_fixed("top", "y"))
    raw = {
        "name": "user_law_restart_quasi_static",
        "allow_experimental": True,
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            }
        },
        "materials": [{"id": 0, "regions": [0], **(card or _card())}],
        "boundary_conditions": {"dirichlet": dirichlet, "loads": []},
        "solver": {
            "time": {"total": 3.0, "dt": 3.0 / n_steps, "n_steps": n_steps},
            "mechanical": deepcopy(NEWTON_KRYLOV),
        },
        "output": {"directory": str(tmp_path / "out"), "frequency": 10_000_000, "fields": []},
        "optimization": {"ti_type": "f64"},
    }
    if table is not None:
        raw["mesh"]["table_element"] = table
    return raw


WEDGES = (2, 2, 2)


def _wedge_faces(side):
    """Triangles of the top (``z+``) face of ``wedge_grid``, counter-clockwise from outside."""
    nx, ny, nz = WEDGES

    def n(i, j, k):
        return i + (nx + 1) * (j + (ny + 1) * k)

    faces = []
    for j in range(ny):
        for i in range(nx):
            q = [n(i, j, nz), n(i + 1, j, nz), n(i + 1, j + 1, nz), n(i, j + 1, nz)]
            faces += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    return faces


def _wedge_block(tmp_path):
    """Distorted 6-node wedges on three symmetry planes under a pressure on their top face that
    ramps up past yield: plastic flow under a load that follows the deformation."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    nodes, wedges, labels = wm.wedge_grid(*WEDGES, h=H, perturb=0.2, seed=5)
    for axis in range(3):
        nodes[labels[:, axis] == 0, axis] = 0.0
    nodes[labels[:, 2] == WEDGES[2], 2] = WEDGES[2] * H
    nsets = {f"{c}0": np.flatnonzero(labels[:, a] == 0) for a, c in enumerate("xyz")}
    mesh = wm.write_inp(
        tmp_path / "wedges.inp", nodes, wedges, nsets=nsets, surfaces={"top": _wedge_faces("z+")}
    )
    ramp = {"type": "tabular", "table": [[0.0, 0.0], [1.6e-6, 9.0e8], [1.0, 9.0e8]]}
    raw = _explicit(
        tmp_path,
        dirichlet=[_fixed(f"{c}0", c) for c in "xyz"],
        loads=[{"type": "pressure", "region": "top", "value": ramp}],
        total=2.0e-6,
        mesh=mesh,
        table="wedge6",
    )
    raw["mesh"]["element_type"] = "wedge6"
    raw["solver"]["time"]["dt"] = 1.0e-6  # the stable step governs
    return raw


# -- running --------------------------------------------------------------------------------


def _manager(raw):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**raw))


def _integrator(manager):
    return manager.components.fe_operators["mechanical"].integrator


def _run(raw, name, prepare=None, **restart):
    """Run ``raw`` with output in its own folder and the given ``restart`` settings;
    ``prepare(manager)`` runs before the run."""
    raw = deepcopy(raw)
    raw["output"]["directory"] = str(raw["output"]["directory"]) + f"_{name}"
    if restart:
        raw["restart"] = {"keep_last": 100_000, **restart}
    manager = _manager(raw)
    if prepare is not None:
        prepare(manager)
    manager.run()
    return manager


def _state(manager):
    """The run's end state: nodal fields, point stress and strain, the law's values, time."""
    strategy = manager.strategy
    sim = strategy._get_sim()
    law = _integrator(manager)
    names = [*(n for n in NODAL if hasattr(sim, n)), "Stress", "Strain"]
    state = {name: getattr(sim, name).to_numpy() for name in names}
    state.update(
        state_committed=law.state_committed.to_numpy(),
        stress_committed=law.stress_committed.to_numpy(),
        strain_committed=law.strain_committed.to_numpy(),
        state_trial=law.state_trial.to_numpy(),
        status_trial=law.status_trial.to_numpy(),
        failure_flag=np.array(law.failure_flag[None]),
    )
    return state, strategy.time, strategy.step_count


def _assert_same(expected, actual):
    """The same time, step count and bytes of every field (``array_equal`` would take ``-0.0``
    for ``0.0``)."""
    (fields_a, time_a, steps_a), (fields_b, time_b, steps_b) = expected, actual
    assert (time_a, steps_a) == (time_b, steps_b)
    assert fields_a.keys() == fields_b.keys()
    for name in fields_a:
        _assert_bytes(fields_a[name], fields_b[name], name)


def _assert_bytes(a, b, name):
    a, b = np.asarray(a), np.asarray(b)
    assert (a.dtype, a.shape) == (b.dtype, b.shape), name
    assert a.tobytes() == b.tobytes(), name


def _checkpoint(folder, step):
    path = folder / f"step_{step:08d}"
    with np.load(path / "fields.npz") as data:
        arrays = {name: data[name] for name in data.files}
    return arrays, json.loads((path / "metadata.json").read_text())


def _p(folder, step):
    return _checkpoint(folder, step)[0]["user_law_state"][..., 0]


# -- restart --------------------------------------------------------------------------------


def test_an_explicit_restart_inside_plastic_flow_after_a_reversal_ends_bitwise_equal(tmp_path):
    raw = _cyclic_cube(tmp_path)
    folder = tmp_path / "every_step"
    full = _state(_run(raw, "full", checkpoint_frequency=1, checkpoint_directory=folder))
    reversal = SEGMENT
    # elastic unloading right after the reversal, plastic flow again later
    assert np.array_equal(_p(folder, reversal + 2), _p(folder, reversal + 1))
    step = reversal + SEGMENT // 2 + 3
    assert np.all(_p(folder, step) > _p(folder, step - 1))
    arrays, metadata = _checkpoint(folder, step)
    identity = metadata["identity"]["user_law"]
    assert (identity["name"], identity["version"], identity["dtype"]) == ("Chaboche", "1", "f64")
    assert [v["name"] for v in identity["state_layout"]] == ["p", "X1", "X2"]
    assert {"user_law_state", "user_law_stress", "user_law_strain"} <= arrays.keys()

    restarted = _run(raw, "restart", restart_from=folder, restart_step=step)
    _assert_same(full, _state(restarted))


def test_two_explicit_restarts_in_a_row_end_bitwise_equal(tmp_path):
    raw = _cyclic_cube(tmp_path)
    full = _state(_run(raw, "full"))
    first = tmp_path / "first"
    _run(raw, "a", checkpoint_frequency=SEGMENT // 2 + 5, checkpoint_directory=first)
    # the older of two checkpoints, then the latest written by the restarted run
    second = tmp_path / "second"
    _run(
        raw,
        "b",
        restart_from=first,
        restart_step=SEGMENT // 2 + 5,
        checkpoint_frequency=SEGMENT + 7,
        checkpoint_directory=second,
    )
    latest = max(int(p.name.removeprefix("step_")) for p in second.iterdir())
    assert latest > SEGMENT + 7
    _assert_same(full, _state(_run(raw, "c", restart_from=second)))


def test_a_quasi_static_restart_inside_plastic_flow_after_a_reversal_ends_bitwise_equal(
    tmp_path,
):
    raw = _quasi_static(tmp_path)
    folder = tmp_path / "every_step"
    full = _state(_run(raw, "full", checkpoint_frequency=1, checkpoint_directory=folder))
    # the reversal is at step 4 of 12; step 6 flows again in compression
    step = 6
    assert np.any(_p(folder, step) > _p(folder, step - 1))
    restarted = _run(raw, "restart", restart_from=folder, restart_step=step)
    _assert_same(full, _state(restarted))
    second = _run(raw, "again", restart_from=folder, restart_step=9)
    _assert_same(full, _state(second))


@pytest.mark.parametrize("route", ["explicit", "quasi_static"])
def test_an_installed_law_with_local_equations_restarts_bitwise_equal(tmp_path, monkeypatch, route):
    install_chaboche_residual(tmp_path / "site", monkeypatch)
    card = _card(CHABOCHE_RESIDUAL_LAW)
    if route == "explicit":
        raw, step = _cyclic_cube(tmp_path, card=card), SEGMENT + SEGMENT // 2 + 3
    else:
        raw, step = _quasi_static(tmp_path, card=card), 6
    folder = tmp_path / "every_step"
    full = _state(_run(raw, "full", checkpoint_frequency=1, checkpoint_directory=folder))
    assert np.any(_p(folder, step) > _p(folder, step - 1))
    package = _checkpoint(folder, step)[1]["identity"]["user_law"]["package"]
    assert package["distribution"] == "nw-example-chaboche"
    assert "nw_target.json" in package["files"]
    _assert_same(full, _state(_run(raw, "restart", restart_from=folder, restart_step=step)))


@pytest.mark.parametrize("route", ["explicit", "quasi_static"])
def test_the_hex8_of_an_element_table_restarts_bitwise_equal(tmp_path, monkeypatch, route):
    install_elements(tmp_path / "site", monkeypatch)
    if route == "explicit":
        raw, step = _cyclic_cube(tmp_path, table=HEX8_TABLE), SEGMENT + SEGMENT // 2 + 3
    else:
        raw, step = _quasi_static(tmp_path, table=HEX8_TABLE), 6
    folder = tmp_path / "every_step"
    full = _state(_run(raw, "full", checkpoint_frequency=1, checkpoint_directory=folder))
    assert _checkpoint(folder, step)[1]["identity"]["quadrature"]["table_element"]
    _assert_same(full, _state(_run(raw, "restart", restart_from=folder, restart_step=step)))


def test_wedges_under_a_follower_pressure_restart_bitwise_equal(tmp_path, monkeypatch):
    install_elements(tmp_path / "site", monkeypatch)
    raw = _wedge_block(tmp_path)
    folder = tmp_path / "every_step"
    manager = _run(raw, "full", checkpoint_frequency=1, checkpoint_directory=folder)
    full = _state(manager)
    steps = sorted(int(p.name.removeprefix("step_")) for p in folder.iterdir())
    assert full[2] > 20
    # inside the ramp of the pressure, the body flowing plastically
    step = 2 * full[2] // 3
    assert step in steps
    assert np.any(_p(folder, step) > _p(folder, step - 1))
    _assert_same(full, _state(_run(raw, "restart", restart_from=folder, restart_step=step)))


@pytest.fixture
def test_laws():
    """Chaboche under other names, for the tests: ``ChabocheLimited`` reports a status
    (``law.code``, 1 by default) at every point whose largest strain increment component
    exceeds ``law.limit`` (1, never, by default) or whose dt exceeds ``law.dt_limit`` (1 s,
    never, by default), and ``law.code2`` (2) where it exceeds ``law.limit2`` (1, never);
    ``ChabocheViscous`` declares rate dependence
    and adds ``eta * d_eps / dt`` to the stress it returns (``law.eta``); ``ChabocheCopy`` is
    Chaboche under another name."""
    import taichi as ti

    from ticonstit import registry
    from ticonstit.user_law.device import UserLaw

    base = registry.get_law("Chaboche")

    @ti.data_oriented
    class Wrapped(UserLaw):
        def __init__(self, inner, eta):
            super().__init__(inner.state_size, inner.law_row_size)
            self.inner = inner
            self.limit = ti.field(ti.f64, shape=())
            self.dt_limit = ti.field(ti.f64, shape=())
            self.code = ti.field(ti.i32, shape=())
            self.eta = ti.field(ti.f64, shape=())
            self.limit2 = ti.field(ti.f64, shape=())
            self.code2 = ti.field(ti.i32, shape=())
            self.limit[None], self.code[None], self.eta[None] = 1.0, 1, eta
            self.dt_limit[None] = 1.0
            self.limit2[None], self.code2[None] = 1.0, 2

        @ti.func
        def update(self, inp, state_n, elastic_row, law_row):
            result, state = self.inner.update(inp, state_n, elastic_row, law_row)
            largest = ti.f64(0.0)
            for k in ti.static(range(6)):
                largest = ti.max(largest, ti.abs(inp.d_eps[k]))
            if largest > self.limit2[None]:
                result.status = self.code2[None]
                result.sigma = inp.sigma_n
                state = state_n
            elif largest > self.limit[None] or inp.dt > self.dt_limit[None]:
                result.status = self.code[None]
                result.sigma = inp.sigma_n
                state = state_n
            elif self.eta[None] != ti.f64(0.0):
                result.sigma += self.eta[None] * inp.d_eps / inp.dt
            return result, state

    class Spec:
        contract = "UserLaw_v1"
        version = "1"

        def __init__(self, name, eta=0.0, **capabilities):
            self.name, self.eta, self.capabilities = name, eta, capabilities

        def resolve(self, *args, **kwargs):
            resolved = base.resolve(*args, **kwargs)
            capabilities = replace(resolved.capabilities, **self.capabilities)
            structure = (self.name, *resolved.structure[1:])
            return replace(resolved, name=self.name, structure=structure, capabilities=capabilities)

        def build(self, resolved, ti_type):
            inner = replace(resolved, name="Chaboche", structure=("Chaboche",))
            if self.name == "ChabocheCopy":
                return base.build(inner, ti_type).bind(resolved)
            return Wrapped(base.build(inner, ti_type), self.eta).bind(resolved)

    saved = registry.snapshot_registry_for_tests()
    registry.register_law(Spec("ChabocheLimited"))
    registry.register_law(Spec("ChabocheViscous", eta=5.0e-3, rate_dependent=True))
    registry.register_law(Spec("ChabocheCopy"))
    try:
        yield
    finally:
        registry.restore_registry_for_tests(saved)


@pytest.mark.usefixtures("test_laws")
def test_a_rate_dependent_law_restarts_bitwise_equal(tmp_path):
    card = _card({"name": "ChabocheViscous", "params": LAW["params"]})
    raw = _cyclic_cube(tmp_path, card=card)
    folder = tmp_path / "every_step"
    full = _state(_run(raw, "full", checkpoint_frequency=1, checkpoint_directory=folder))
    step = SEGMENT + SEGMENT // 2 + 3
    assert np.all(_p(folder, step) > _p(folder, step - 1))
    _assert_same(full, _state(_run(raw, "restart", restart_from=folder, restart_step=step)))


# Start and end of the velocity ramp [s]: the steps that land on them are shorter than DT.
RAMP = (20.4 * DT, 80.7 * DT)


def _ramp_column(tmp_path):
    """The top of the column pulled by a velocity ramp in z, then released: ramp windows
    shorten and land steps on the ramp's ends, the release frees the top in z."""
    ramp = {"type": "ramp", "start": 0.0, "end": 100.0, "t_start": RAMP[0], "t_end": RAMP[1]}
    top = [
        {
            "field": "velocity",
            "region": "top",
            "components": ["z"],
            "value": ramp,
            "after_ramp": "release",
        }
    ]
    return _column(tmp_path, top, total=1.6e-7)


def test_restarts_inside_a_velocity_ramp_and_after_its_release_end_bitwise_equal(tmp_path):
    raw = _ramp_column(tmp_path)
    folder = tmp_path / "every_step"
    manager = _run(raw, "full", checkpoint_frequency=1, checkpoint_directory=folder)
    full = _state(manager)
    mask = manager.components.bc_context.get_constraints("velocity").mask.to_numpy()
    assert not mask.any()  # released
    dt, time = {}, {}
    for path in folder.iterdir():
        metadata = _checkpoint(folder, int(path.name.removeprefix("step_")))[1]
        dt[metadata["step"]], time[metadata["step"]] = metadata["dt"], metadata["time"]
    # the steps that land on the ramp's start and end: shorter than the step after them
    start = next(s for s in dt if time[s] == RAMP[0])
    end = next(s for s in dt if time[s] == RAMP[1])
    for landing in (start, end):
        assert dt[landing] < 0.8 * DT and dt[landing + 1] == DT
    inside = end - 3  # inside the ramp, the top element flowing plastically
    assert np.any(_p(folder, inside) > _p(folder, inside - 1))
    for step in (start, inside, end, end + 2):
        restarted = _run(raw, f"restart_{step}", restart_from=folder, restart_step=step)
        _assert_same(full, _state(restarted))
        velocity = restarted.components.bc_context.get_constraints("velocity")
        assert np.array_equal(velocity.mask.to_numpy(), mask)


def test_the_first_step_after_a_restart_moves_prescribed_nodes_as_the_uninterrupted_run(
    tmp_path,
):
    """The step after the restart gives the prescribed nodes the velocity of the table's
    increment over that step, as the uninterrupted run did: previous values left at their
    start values would move them from zero."""
    raw = _cyclic_cube(tmp_path)
    folder = tmp_path / "every_step"
    _run(raw, "full", checkpoint_frequency=1, checkpoint_directory=folder)
    step = SEGMENT // 2
    restart = {"restart_from": str(folder), "restart_step": step}
    manager = _manager(dict(deepcopy(raw), restart=restart))
    strategy = manager.strategy
    strategy.initialize()
    _, strategy._time, strategy._dt = strategy._checkpoint_load()
    strategy._step_count = step + 1
    strategy._step()
    expected = _checkpoint(folder, step + 1)[0]["Velocity"]
    assert np.abs(expected).max() > 0.0
    assert np.array_equal(strategy._get_sim().Velocity.to_numpy(), expected)


def _all_state(manager):
    """Every field a checkpoint of ``manager`` restores, and the law's trial values and
    diagnostics, as host copies."""
    strategy = manager.strategy
    checkpoint = strategy._checkpoint_mgr
    registry = checkpoint._state_registry(strategy._checkpoint_fields)
    state = {name: field.to_numpy().copy() for name, field in registry.fields.items()}
    law = _integrator(manager)
    sim = strategy._get_sim()
    for name, field in (
        ("state_trial", law.state_trial),
        ("Stress", sim.Stress),
        ("Strain", sim.Strain),
        ("status_trial", law.status_trial),
    ):
        state[name] = field.to_numpy().copy()
    state["failure_flag"] = np.array(law.failure_flag[None])
    return state


def test_right_after_a_load_every_state_field_equals_its_value_at_the_save(tmp_path):
    raw = _cyclic_cube(tmp_path)
    folder = tmp_path / "ck"
    step = SEGMENT + SEGMENT // 2 + 3
    saved = {}

    def prepare(manager):
        strategy = manager.strategy
        save = strategy._checkpoint_save

        def watched(at):
            save(at)
            if at == step:
                saved.update(_all_state(manager), time=strategy.time, dt=strategy.dt)

        strategy._checkpoint_save = watched

    _run(raw, "full", prepare, checkpoint_frequency=step, checkpoint_directory=folder)
    assert saved
    restart = {"restart_from": str(folder), "restart_step": step}
    manager = _manager(dict(deepcopy(raw), restart=restart))
    strategy = manager.strategy
    strategy.initialize()
    assert strategy._checkpoint_load() == (step, saved.pop("time"), saved.pop("dt"))
    loaded = _all_state(manager)
    assert {"user_law_state", "user_law_stress", "user_law_strain", "Displacement"} <= set(loaded)
    assert loaded.keys() == saved.keys()
    for name in saved:
        _assert_bytes(saved[name], loaded[name], name)
    law = _integrator(manager)
    assert not law.iterations_trial.to_numpy().any()
    assert not law.residual_trial.to_numpy().any()


def _capped(dp_max):
    """A ``prepare`` that replaces the bound law by one reporting retry where a step's plastic
    increment exceeds ``dp_max`` (before any kernel compiles)."""
    import taichi as ti

    from ticonstit.user_law import STATUS_CONVERGED, STATUS_RETRY

    @ti.data_oriented
    class CappedLaw:
        def __init__(self, inner):
            self.inner = inner
            self.resolved = inner.resolved

        @ti.func
        def _cap(self, inp, state_n, result, state):
            if result.status == STATUS_CONVERGED and result.delta_p > ti.f64(dp_max):
                result.status = STATUS_RETRY
                result.sigma = inp.sigma_n
                result.delta_p = ti.f64(0.0)
                result.d_eps_p = ti.Vector.zero(ti.f64, 6)
                result.plastic_work = ti.f64(0.0)
                state = state_n
            return result, state

        @ti.func
        def update(self, inp, state_n, elastic_row, law_row):
            result, state = self.inner.update(inp, state_n, elastic_row, law_row)
            return self._cap(inp, state_n, result, state)

        @ti.func
        def update_with_tangent(self, inp, state_n, elastic_row, law_row):
            result, state, C_alg = self.inner.update_with_tangent(
                inp, state_n, elastic_row, law_row
            )
            result, state = self._cap(inp, state_n, result, state)
            return result, state, C_alg

    def prepare(manager):
        integrator = _integrator(manager)
        integrator.law = CappedLaw(integrator.law)

    return prepare


def test_a_quasi_static_restart_while_the_cutback_is_active_ends_bitwise_equal(tmp_path):
    """The plastic increments of the full steps reach 1.7e-3 in compression: capped at 1.2e-3,
    a step is cut, and the cut-back keeps the shorter step (``grow_after`` is never reached).
    A checkpoint written while the cut is active restarts with it."""
    raw = _quasi_static(tmp_path)
    raw["solver"]["time"]["cutback"] = {
        "enabled": True,
        "factor": 0.5,
        "max_cuts": 4,
        "grow_after": 1000,
    }
    folder = tmp_path / "every_step"
    prepare = _capped(1.2e-3)
    full = _state(_run(raw, "full", prepare, checkpoint_frequency=1, checkpoint_directory=folder))
    steps = sorted(int(p.name.removeprefix("step_")) for p in folder.iterdir())
    controls = {step: _checkpoint(folder, step)[1]["controls"] for step in steps}
    active = [step for step in steps if controls[step]["_cutback_dt"] is not None]
    assert active and active[0] > 1 and active[-1] == steps[-1]
    step = active[0] + 1
    assert step < steps[-1]
    assert controls[step]["_cutback_dt"] == pytest.approx(0.125)
    assert np.any(_p(folder, step) > _p(folder, step - 1))
    restarted = _run(raw, "restart", prepare, restart_from=folder, restart_step=step)
    _assert_same(full, _state(restarted))


@pytest.mark.parametrize(("n_steps", "left"), [(24, 12), (7, 4)])
def test_a_quasi_static_restart_on_another_grid_ends_on_the_end_time(tmp_path, n_steps, left):
    """Restarted at 1.5 of 3.0, after 6 of 12 steps. The seven-step grid has no time there: the
    first step left is shorter and ends on it."""
    folder = tmp_path / "ck"
    _run(_quasi_static(tmp_path), "full", checkpoint_frequency=5, checkpoint_directory=folder)
    raw = _quasi_static(tmp_path, n_steps=n_steps)
    ends = []

    def prepare(manager):
        advance = manager.strategy._advance_execution_step

        def recorded(index):
            result = advance(index)
            ends.append(result.time)
            return result

        manager.strategy._advance_execution_step = recorded

    resumed = _run(raw, "resumed", prepare, restart_from=folder, restart_step=5)
    grid = [3.0 * k / n_steps for k in range(n_steps - left + 1, n_steps + 1)]
    assert ends == pytest.approx(grid, rel=1e-12)
    assert resumed.strategy.time == 3.0 and resumed.strategy.step_count == 6 + left


def test_quasi_static_wedges_under_a_follower_pressure_restart_bitwise_equal(tmp_path, monkeypatch):
    install_elements(tmp_path / "site", monkeypatch)
    raw = _wedge_block(tmp_path)
    raw["physics"]["mechanics"] = {
        "enabled": True,
        "formulation": "small_strain",
        "analysis_type": "quasi_static",
    }
    # past yield (2e8 Pa) and below the stress the hardening saturates at (6e8 Pa)
    ramp = {"type": "tabular", "table": [[0.0, 0.0], [1.0, 4.5e8]]}
    raw["boundary_conditions"]["loads"][0]["value"] = ramp
    raw["solver"] = {
        "time": {"total": 1.0, "dt": 0.125, "n_steps": 8},
        "mechanical": deepcopy(NEWTON_KRYLOV),
    }
    folder = tmp_path / "every_step"
    full = _state(_run(raw, "full", checkpoint_frequency=1, checkpoint_directory=folder))
    step = 5
    assert np.any(_p(folder, step) > _p(folder, step - 1))
    _assert_same(full, _state(_run(raw, "restart", restart_from=folder, restart_step=step)))


def _written_steps(manager):
    out = manager.strategy._output_mgr.directory
    return sorted(int(p.name.removeprefix("step_")) for p in out.iterdir() if p.is_dir())


def test_a_restarted_run_writes_at_the_output_times_of_the_uninterrupted_run(tmp_path):
    """``output.mode: time_interval``: the restarted run writes at the steps the uninterrupted
    run wrote after the checkpoint, not at once and then on a schedule shifted by it."""
    raw = _cyclic_cube(tmp_path)
    raw["output"].update(
        mode="time_interval", time_interval=7.3 * DT, fields=["displacement"], format="npz"
    )
    folder = tmp_path / "ck"
    step = SEGMENT + 3
    full = _run(raw, "full", checkpoint_frequency=step, checkpoint_directory=folder)
    restarted = _run(raw, "restart", restart_from=folder, restart_step=step)
    after = [written for written in _written_steps(full) if written > step]
    assert len(after) > 5
    assert _written_steps(restarted) == after


# -- refusals -------------------------------------------------------------------------------


def _write_checkpoint(raw, folder, step=3):
    raw = deepcopy(raw)
    raw["solver"]["time"]["total"] = (step + 1) * DT
    _run(raw, "writer", checkpoint_frequency=step, checkpoint_directory=folder)
    return folder / f"step_{step:08d}"


def _live(manager):
    law = _integrator(manager)
    sim = manager.strategy._get_sim()
    fields = [*law.checkpoint_state_fields().values(), law.state_trial, sim.Stress, sim.Strain]
    fields += [getattr(sim, n) for n in NODAL if hasattr(sim, n)]
    return [f.to_numpy() for f in fields]


def _refused_restart(raw, folder):
    """Load the checkpoint in ``folder`` into a run of ``raw``: the error text, with the live
    state checked unchanged."""
    manager = _manager(dict(deepcopy(raw), restart={"restart_from": str(folder)}))
    before = _live(manager)
    with pytest.raises(ValueError) as info:
        manager.strategy._checkpoint_load()
    for old, new in zip(before, _live(manager), strict=True):
        assert np.array_equal(old, new)
    return str(info.value)


def _changed_card(raw, law):
    raw = deepcopy(raw)
    raw["materials"][0]["Law"] = deepcopy(law)
    return raw


@pytest.mark.usefixtures("test_laws")
@pytest.mark.parametrize(
    ("defect", "named"),
    [
        ("law", "the law is 'Chaboche' version '1' in the checkpoint, 'ChabocheCopy' version"),
        ("version", "law 'Chaboche' has version '1' in the checkpoint, '2' now"),
        ("layout", "the state layout is [p (scalar, shape (), invariant, none), X1 (sym_tensor"),
        ("parameter", "Checkpoint layout mismatch for constitutive_hash"),
        ("nonfinite", "Checkpoint user_law_state must contain finite state"),
        ("missing", "missing=['user_law_state']"),
        ("layout version 1", "restores only from a checkpoint with layout version 2"),
    ],
)
def test_a_checkpoint_the_law_cannot_continue_from_is_refused_by_name(
    tmp_path, monkeypatch, defect, named
):
    raw = _cyclic_cube(tmp_path)
    step_dir = _write_checkpoint(raw, tmp_path / "ck")
    if defect == "law":
        raw = _changed_card(raw, {"name": "ChabocheCopy", "params": LAW["params"]})
    elif defect == "version":
        from ticonstit import registry

        monkeypatch.setattr(registry.get_law("Chaboche"), "version", "2")
    elif defect == "layout":
        params = deepcopy(LAW["params"])
        params["backstress"] = params["backstress"][:1]
        raw = _changed_card(raw, {"name": "Chaboche", "params": params})
    elif defect == "parameter":
        params = deepcopy(LAW["params"])
        params["sigma0"] = 210.0e6
        raw = _changed_card(raw, {"name": "Chaboche", "params": params})
    elif defect == "layout version 1":
        # a checkpoint without layout version and identity, as version 1 wrote them
        metadata = json.loads((step_dir / "metadata.json").read_text())
        for key in ("layout_version", "identity", "field_schema", "aliases", "controls"):
            del metadata[key]
        metadata["config_hash"] = ""
        (step_dir / "metadata.json").write_text(json.dumps(metadata))
    else:
        with np.load(step_dir / "fields.npz") as data:
            arrays = {name: data[name] for name in data.files}
        if defect == "nonfinite":
            arrays["user_law_state"][0, 3, 1] = np.nan
        else:
            del arrays["user_law_state"]
        np.savez_compressed(step_dir / "fields.npz", **arrays)
    text = _refused_restart(raw, tmp_path / "ck")
    print(text)
    assert named in text, text


def test_a_changed_file_of_an_installed_law_is_refused_by_name(tmp_path, monkeypatch):
    from ticonstit.user_law import packages

    install_chaboche_residual(tmp_path / "site", monkeypatch)
    raw = _cyclic_cube(tmp_path, card=_card(CHABOCHE_RESIDUAL_LAW))
    _write_checkpoint(raw, tmp_path / "ck")

    # the same package with one more comment line in its specification
    project = tmp_path / "changed_project"
    import shutil

    shutil.copytree(law_packages.CHABOCHE_PROJECT, project)
    root = law_packages.root_of(project)
    spec = root / "spec" / "chaboche.yaml"
    spec.write_text(spec.read_text() + "# changed\n")
    law_packages.edit_manifest(root, lambda manifest: None)
    law_packages.install_wheel(tmp_path / "site2", project)
    law_packages.use_site(monkeypatch, tmp_path / "site2")
    packages.refresh()
    text = _refused_restart(raw, tmp_path / "ck")
    print(text)
    assert "package file 'spec/chaboche.yaml' has changed (sha256" in text, text
    assert "package file 'nw_target.json' has changed" in text, text


def _plate(tmp_path, kind, drop=False):
    """2 x 2 x 1 elements, the bottom held; ``kind`` is a prescribed displacement of the top
    face in z, or a pressure on it. With ``drop`` the node set ``top`` lacks a corner node:
    the same mesh, one node fewer in the condition (three of the four faces under pressure)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    nodes, elements, labels = _grid(2, 2, 1)
    top = np.flatnonzero(labels[:, 2] == 1)
    nsets = [("bottom", np.flatnonzero(labels[:, 2] == 0)), ("top", top[1:] if drop else top)]
    mesh = _write_mesh(tmp_path / "plate.inp", nodes, elements, nsets)
    dirichlet = [_fixed("bottom", c) for c in "xyz"]
    loads = []
    if kind == "displacement":
        dirichlet.append(_table("top", "z", [(0.0, 0.0), (1.0e-6, 1.0e-6)]))
    else:
        loads.append({"type": "pressure", "region": "top", "value": 1.0e8})
    return _explicit(tmp_path, dirichlet=dirichlet, loads=loads, total=1.0e-6, mesh=mesh)


@pytest.mark.parametrize(
    ("kind", "named"),
    [
        ("displacement", "the nodes of boundary_conditions.dirichlet[3] (displacement, region"),
        ("pressure", "the faces of boundary_conditions.loads[0] (pressure, region 'top') differ"),
    ],
)
def test_a_node_set_with_other_members_under_the_same_name_is_refused_by_name(
    tmp_path, kind, named
):
    raw = _plate(tmp_path, kind)
    step_dir = _write_checkpoint(raw, tmp_path / "ck")
    bindings = _checkpoint(step_dir.parent, 3)[1]["identity"]["boundary_bindings"]
    assert [row["condition"] for row in bindings][-1] == (
        "dirichlet[3]" if kind == "displacement" else "loads[0]"
    )
    _plate(tmp_path, kind, drop=True)  # the same file, one node fewer in ``top``
    text = _refused_restart(raw, tmp_path / "ck")
    print(text)
    assert "Checkpoint boundary nodes differ from this run's" in text, text
    assert named in text, text


@pytest.mark.parametrize("row", ["law row", "density"])
def test_rows_changed_by_set_rows_refuse_the_checkpoint(tmp_path, row):
    raw = _cyclic_cube(tmp_path)
    raw["solver"]["time"]["total"] = 6 * DT
    folder = tmp_path / "ck"
    built = {}

    def prepare(manager):
        integrator = _integrator(manager)
        built.update(integrator=integrator, configured=integrator.resolved)
        configured = integrator.resolved
        if row == "law row":
            changed = replace(configured, law_row=tuple(1.5 * v for v in configured.law_row))
        else:
            changed = replace(configured, rho=2.0 * configured.rho)
        integrator.set_rows(changed)  # before the initialization, so any value is accepted

    with pytest.raises(ValueError) as info:
        _run(raw, "changed", prepare, checkpoint_frequency=2, checkpoint_directory=folder)
    message = str(info.value)
    print(message)
    assert f"Checkpoint of step 2 is not written: set_rows changed the {row} of law" in message
    assert not folder.exists() or not list(folder.iterdir())
    integrator = built["integrator"]
    assert row in integrator.checkpoint_rows_problem()
    if row == "law row":  # the hardening may change after the initialization, and back
        integrator.set_rows(built["configured"])
        assert integrator.checkpoint_rows_problem() is None


def test_a_nonfinite_state_is_not_saved_and_the_earlier_checkpoints_stay(tmp_path):
    raw = _cyclic_cube(tmp_path)
    folder = tmp_path / "ck"
    raw["restart"] = {
        "checkpoint_frequency": 1,
        "checkpoint_directory": str(folder),
        "keep_last": 2,
    }
    manager = _manager(raw)
    _steps(manager, 3)
    strategy = manager.strategy
    for step in (1, 2, 3):
        strategy._checkpoint_save(step)

    def contents():
        return {p.name: {f.name: f.read_bytes() for f in p.iterdir()} for p in folder.iterdir()}

    before = contents()
    assert sorted(before) == ["step_00000002", "step_00000003"]
    law = _integrator(manager)
    state = law.state_committed.to_numpy()
    state[0, 3, 1] = np.nan
    law.state_committed.from_numpy(state)
    with pytest.raises(ValueError, match="step 4 is not written: user_law_state holds nonfinite"):
        strategy._checkpoint_save(4)
    assert contents() == before


def test_another_ticonstit_version_is_named_in_a_warning_and_the_restart_goes_on(
    tmp_path, caplog, monkeypatch
):
    from tifem.Sim_managers.strategies import checkpoint

    monkeypatch.setattr(checkpoint, "_ticonstit_version", lambda: "9.8.7")

    raw = _cyclic_cube(tmp_path)
    step_dir = _write_checkpoint(raw, tmp_path / "ck")
    metadata = json.loads((step_dir / "metadata.json").read_text())
    assert metadata["provenance"] == {"nw-ticonstit": "9.8.7"}
    assert "provenance" not in metadata["identity"]
    metadata["provenance"]["nw-ticonstit"] = "0.0.1"
    (step_dir / "metadata.json").write_text(json.dumps(metadata))
    manager = _manager(dict(deepcopy(raw), restart={"restart_from": str(tmp_path / "ck")}))
    manager.strategy.initialize()
    with caplog.at_level(logging.WARNING):
        assert manager.strategy._checkpoint_load()[0] == 3
    assert "written with nw-ticonstit 0.0.1, this run has 9.8.7" in caplog.text


@pytest.mark.parametrize("row", ["elastic row", "law row", "density"])
def test_rows_changed_before_the_load_refuse_the_restart(tmp_path, row):
    raw = _cyclic_cube(tmp_path)
    _write_checkpoint(raw, tmp_path / "ck")
    manager = _manager(dict(deepcopy(raw), restart={"restart_from": str(tmp_path / "ck")}))
    integrator = _integrator(manager)
    configured = integrator.resolved
    change = {
        "elastic row": {"elastic_row": tuple(0.5 * v for v in configured.elastic_row)},
        "law row": {"law_row": tuple(1.5 * v for v in configured.law_row)},
        "density": {"rho": 2.0 * configured.rho},
    }[row]
    integrator.set_rows(replace(configured, **change))
    manager.strategy.initialize()
    before = integrator.state_committed.to_numpy().tobytes()
    with pytest.raises(ValueError, match=f"is not loaded: set_rows changed the {row} of law"):
        manager.strategy._checkpoint_load()
    assert integrator.state_committed.to_numpy().tobytes() == before


def test_only_a_run_with_checkpoints_keeps_the_nodes_of_its_conditions(tmp_path):
    raw = _cyclic_cube(tmp_path)
    assert _manager(deepcopy(raw)).strategy.components.bc_context.bindings is None
    raw["restart"] = {"checkpoint_frequency": 2, "checkpoint_directory": str(tmp_path / "ck")}
    assert _manager(raw).strategy.components.bc_context.bindings


# -- explicit retry -------------------------------------------------------------------------


def _limited_card():
    return _card({"name": "ChabocheLimited", "params": LAW["params"]})


def _steps(manager, n, before=None):
    """Run ``n`` steps through the strategy; ``before(step, strategy)`` runs before each.
    Returns the dt and end time of each."""
    strategy = manager.strategy
    strategy.initialize()
    taken = []
    for step in range(1, n + 1):
        if before is not None:
            before(step, strategy)
        strategy._step_count = step
        result = strategy._step()
        strategy._time = result.time
        taken.append((result.dt, result.time))
    return taken


def _replay(raw, taken):
    """Run ``raw`` (the limited law never failing) with the dt of every step in ``taken``."""
    manager = _manager(raw)

    def before(step, strategy):
        strategy._dt_base = taken[step - 1][0]

    replayed = _steps(manager, len(taken), before)
    assert replayed == taken
    return manager


def _increments(manager, n):
    """The largest strain increment component and the end time of every step of a run
    without failures."""
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    largest, ends, strain = [], [], sim.Strain.to_numpy()
    for step in range(1, n + 1):
        strategy._step_count = step
        result = strategy._step()
        strategy._time = result.time
        new = sim.Strain.to_numpy()
        largest.append(np.abs(new - strain).max())
        ends.append(result.time)
        strain = new
    return largest, ends


def test_a_run_without_a_failed_step_is_the_same_with_and_without_cutback(tmp_path):
    """Cut-back only acts on a failed step: a velocity ramp with landings on its ends and a
    release, plastic throughout, ends with the same bits either way."""
    on = _ramp_column(tmp_path / "on")
    off = _ramp_column(tmp_path / "off")
    off["solver"]["time"]["cutback"] = {"enabled": False}
    manager = _run(on, "on")
    assert manager.config.solver.time.cutback.enabled
    assert _integrator(manager).state_committed.to_numpy()[..., 0].max() > 0.0
    _assert_same(_state(_run(off, "off")), _state(manager))


@pytest.mark.usefixtures("test_laws")
def test_steps_the_law_asks_to_retry_equal_the_short_steps_taken_from_the_start(tmp_path, caplog):
    # a = 1 at 40 steps, back to 0 at 60 and -1 at 100: the middle leg moves twice as fast
    path = ((1.0, 1.0), (1.5, 0.0), (2.5, -1.0))
    raw = _cyclic_cube(tmp_path, card=_limited_card(), path=path)
    manager = _manager(raw)
    law = _integrator(manager).law
    slow = np.abs(E_DIR).max() / SEGMENT  # increment of a full step on the slow legs
    law.limit[None] = 1.5 * slow
    with caplog.at_level(logging.WARNING):
        taken = _steps(manager, 120)
    retried = [r.getMessage() for r in caplog.records if "retried with" in r.getMessage()]
    dts = [dt for dt, _ in taken]
    assert set(dts) == {DT, DT / 2}
    first, last = dts.index(DT / 2), len(dts) - 1 - dts[::-1].index(DT / 2)
    # every step of the fast leg is cut once, and the full step returns after it
    assert last - first + 1 == 2 * (SEGMENT // 2) and len(retried) == last - first + 1
    assert set(dts[first : last + 1]) == {DT / 2} and dts[last + 1] == DT
    assert "failed at element 0 (0-based, mesh file order), point 0: status 1 (retry)" in retried[0]
    expected = _state(_replay(_cyclic_cube(tmp_path, card=_limited_card(), path=path), taken))
    _assert_same(expected, _state(manager))
    assert not _state(manager)[0]["status_trial"].any()


def _release_column(tmp_path):
    """The top of the column pulled by a displacement ramp in z and released at a time inside
    a step."""
    ramp = {"type": "ramp", "start": 0.0, "end": 6.0e-6, "t_start": 0.0, "t_end": 30.5 * DT}
    top = [
        {
            "field": "displacement",
            "region": "top",
            "components": ["z"],
            "value": ramp,
            "after_ramp": "release",
        }
    ]
    return _column(tmp_path, top, card=_limited_card(), total=60 * DT)


def _ramp_column_limited(tmp_path):
    raw = _ramp_column(tmp_path)
    raw["materials"][0]["Law"] = _limited_card()["Law"]
    return raw


@pytest.mark.usefixtures("test_laws")
@pytest.mark.parametrize("case", ["release_inside_a_step", "landing_on_ramp_ends"])
def test_a_retried_step_leaves_no_release_or_landing_behind(tmp_path, case):
    """The attempts that fail cross a release time the short step does not reach, or land on
    a ramp end the short step does not reach; the run equals the one that took the short
    steps without failing, masks and prescribed values included."""
    build = _release_column if case == "release_inside_a_step" else _ramp_column_limited
    n = 70 if case == "release_inside_a_step" else 100
    _, ends = _increments(_manager(build(tmp_path / "reference")), n)
    if case == "release_inside_a_step":
        failing = [31]  # from 30 DT to 31 DT, across the release at 30.5 DT
    else:
        start, end = ends.index(RAMP[0]) + 1, ends.index(RAMP[1]) + 1
        failing = [start, end, end + 1]  # landing on both ends, the release after the end
    manager = _manager(build(tmp_path / "retried"))
    law = _integrator(manager).law

    def before(step, strategy):
        # by dt: nothing moves in the step that lands on the start of the ramp
        dt = ends[step - 1] - (ends[step - 2] if step > 1 else 0.0)
        law.dt_limit[None] = 0.75 * dt if step in failing else 1.0

    taken = _steps(manager, n, before)
    for step in failing:
        assert taken[step - 1][1] != ends[step - 1]  # a shorter step, ending elsewhere
    replay = _replay(build(tmp_path / "replay"), taken)
    _assert_same(_state(replay), _state(manager))
    for name in ("displacement", "velocity"):
        mine = manager.components.bc_context.get_constraints(name)
        theirs = replay.components.bc_context.get_constraints(name)
        if mine is not None:
            _assert_bytes(mine.mask.to_numpy(), theirs.mask.to_numpy(), name)
            _assert_bytes(mine.xD.to_numpy(), theirs.xD.to_numpy(), name)


@pytest.mark.usefixtures("test_laws")
@pytest.mark.parametrize(
    ("cutback", "attempts"),
    [({"max_cuts": 2}, 3), ({"max_cuts": 6, "dt_min": 0.3 * DT}, 2)],
)
def test_the_retry_budget_is_kept_and_the_message_names_element_and_point(
    tmp_path, caplog, cutback, attempts
):
    from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted

    raw = _cyclic_cube(tmp_path, card=_limited_card())
    raw["solver"]["time"]["cutback"] = {"enabled": True, **cutback}
    manager = _manager(raw)
    law = _integrator(manager)
    taken = _steps(manager, 5)
    committed = [f.to_numpy() for f in law.law_committed_fields()]
    law.law.limit[None] = -1.0  # every point of every attempt asks for a retry
    with caplog.at_level(logging.WARNING), pytest.raises(CutbackBudgetExhausted) as info:
        _steps_more(manager, taken)
    message = str(info.value)
    print(message)
    retried = [r for r in caplog.records if "retried with" in r.getMessage()]
    assert len(retried) == attempts - 1
    assert "failed at element 0 (0-based, mesh file order), point 0: status 1 (retry)" in message
    assert f"max_cuts={cutback['max_cuts']}" in message and "the run stops" in message
    for before, field in zip(committed, law.law_committed_fields(), strict=True):
        assert np.array_equal(before, field.to_numpy())


def _steps_more(manager, taken):
    strategy = manager.strategy
    strategy._step_count = len(taken) + 1
    strategy._step()


@pytest.mark.usefixtures("test_laws")
@pytest.mark.parametrize(
    ("code", "enabled", "named"),
    [
        (2, True, "status 2 (domain error)"),
        (3, True, "status 3 (nonfinite)"),
        (1, False, "status 1"),
    ],
)
def test_a_status_that_is_not_a_retry_or_no_cutback_stops_at_once(
    tmp_path, caplog, code, enabled, named
):
    from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted

    raw = _cyclic_cube(tmp_path, card=_limited_card())
    raw["solver"]["time"]["cutback"] = {"enabled": enabled}
    manager = _manager(raw)
    law = _integrator(manager)
    taken = _steps(manager, 5)
    committed = [f.to_numpy() for f in law.law_committed_fields()]
    law.law.limit[None], law.law.code[None] = -1.0, code
    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError) as info:
        _steps_more(manager, taken)
    assert not isinstance(info.value, CutbackBudgetExhausted)
    assert not [r for r in caplog.records if "retried with" in r.getMessage()]
    message = str(info.value)
    print(message)
    assert f"failed at element 0 (0-based, mesh file order), point 0: {named}" in message
    for before, field in zip(committed, law.law_committed_fields(), strict=True):
        assert np.array_equal(before, field.to_numpy())


def _overlapping_column(tmp_path, field):
    """The top of the column in z under a ramp of ``field`` and, later in the configuration,
    a constant of the same field: the constant holds the DOFs at the start, the ramp from the
    first step on."""
    if field == "displacement":
        ramp = {"type": "ramp", "start": 0.0, "end": 6.0e-6, "t_start": 0.0, "t_end": 30 * DT}
        constant = 5.0e-7
    else:
        ramp = {"type": "ramp", "start": 0.0, "end": 100.0, "t_start": 0.0, "t_end": 30 * DT}
        constant = 20.0
    top = [
        {"field": field, "region": "top", "components": ["z"], "value": ramp},
        {"field": field, "region": "top", "components": ["z"], "value": constant},
    ]
    return _column(tmp_path, top, card=_limited_card(), total=10 * DT)


@pytest.mark.usefixtures("test_laws")
@pytest.mark.parametrize("field", ["displacement", "velocity"])
def test_a_retried_first_step_starts_from_the_values_the_step_started_with(tmp_path, field):
    """The first attempt fails, the retry starts from the constant's values as the step did
    (evaluating the ramp at the start would replace them); the run equals the one that took
    the short first step without failing, right after that step (the prescribed DOFs move with
    the rate of their values over it) and five steps later."""
    manager = _manager(_overlapping_column(tmp_path / "retried", field))
    law = _integrator(manager).law

    def before(step, strategy):
        law.dt_limit[None] = 0.75 * DT

    taken = _steps(manager, 1, before)
    assert taken == [(DT / 2, DT / 2)]
    replay = _replay(_overlapping_column(tmp_path / "replay", field), taken)
    _assert_same(_state(replay), _state(manager))
    law.dt_limit[None] = 1.0
    replay.strategy._dt_base = DT
    for run in (manager, replay):
        strategy = run.strategy
        for step in range(2, 7):
            strategy._step_count = step
            strategy._time = strategy._step().time
    _assert_same(_state(replay), _state(manager))
    mine = manager.components.bc_context.get_constraints(field)
    theirs = replay.components.bc_context.get_constraints(field)
    _assert_bytes(mine.xD.to_numpy(), theirs.xD.to_numpy(), field)


@pytest.mark.usefixtures("test_laws")
def test_a_retry_mixed_with_a_terminal_status_stops_at_once(tmp_path, caplog):
    """In the first step only the top element of the column strains: its points report status
    2 (their increment is above ``limit2``), those of the bottom element status 1 (the dt is
    above ``dt_limit``). The run stops without a retry and names a point of status 2."""
    from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted

    manager = _manager(_release_column(tmp_path))
    integrator = _integrator(manager)
    committed = []

    def before(step, strategy):
        integrator.law.dt_limit[None], integrator.law.limit2[None] = 0.75 * DT, 0.0
        committed.extend(f.to_numpy() for f in integrator.law_committed_fields())

    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError) as info:
        _steps(manager, 1, before)
    assert not isinstance(info.value, CutbackBudgetExhausted)
    assert not [r for r in caplog.records if "retried with" in r.getMessage()]
    status = integrator.status_trial.to_numpy()
    assert set(np.unique(status[0])) == {1} and set(np.unique(status[1])) == {2}
    message = str(info.value)
    print(message)
    assert "failed at element 1 (0-based, mesh file order), point 0: status 2" in message
    for old, field in zip(committed, integrator.law_committed_fields(), strict=True):
        _assert_bytes(old, field.to_numpy(), "committed")


def test_updaters_that_share_a_mask_copy_it_once(tmp_path, monkeypatch):
    """Two velocity ramps released after their end (top and middle of the column) share the
    constraint mask of the velocity; a step that may cross their release copies it once."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    nodes, elements, labels = _grid(1, 1, 2)
    nsets = [
        (name, np.flatnonzero(labels[:, 2] == k))
        for k, name in enumerate(("bottom", "middle", "top"))
    ]
    mesh = _write_mesh(tmp_path / "column.inp", nodes, elements, nsets)
    ramp = {"type": "ramp", "start": 0.0, "end": 10.0, "t_start": 0.0, "t_end": 5 * DT}
    moved = [
        {"field": "velocity", "region": region, "components": ["z"], "value": ramp}
        for region in ("middle", "top")
    ]
    for condition in moved:
        condition["after_ramp"] = "release"
    dirichlet = [_fixed("bottom", c) for c in "xyz"] + moved
    manager = _manager(_explicit(tmp_path, dirichlet=dirichlet, total=10 * DT, mesh=mesh))
    strategy = manager.strategy
    strategy.initialize()
    mask = manager.components.bc_context.get_constraints("velocity").mask
    copies = []
    to_numpy = mask.to_numpy

    def counted(*args, **kwargs):
        copies.append(1)
        return to_numpy(*args, **kwargs)

    monkeypatch.setattr(mask, "to_numpy", counted)
    updaters, latches, masks = strategy._release_state(6 * DT)
    assert len(updaters) == 2 and latches == [False, False]
    assert len(masks) == 1 and masks[0][0] is mask
    assert len(copies) == 1
