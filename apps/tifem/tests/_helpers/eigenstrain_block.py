"""HEX8 bars and configs for the thermal-eigenstrain route tests.

``write_bar`` writes an ``nx x 1 x 1`` bar of unit cubes (scale 1, metres) as an Abaqus deck
with one ELSET per owner card and the node sets ``all``, ``x0``, ``x1``, ``y0``, ``z0``.
``bar_config`` builds the raw ``SimConfig`` dict of a staggered thermo-mechanical run: uniform
initial temperature, insulated thermal problem (so the temperature stays uniform unless
``temperature_ramp`` prescribes it on every node), displacement conditions by name.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

E_PA, NU = 200.0e9, 0.3
RHO, CP, K_TH = 7800.0, 460.0, 45.0
BULK = E_PA / (3.0 * (1.0 - 2.0 * NU))


def bar_nodes(nx: int) -> np.ndarray:
    """Node coordinates of ``write_bar`` in file order (node ``n`` is NSET ``n{n}``)."""
    return np.array([(i, j, k) for i in range(nx + 1) for j in range(2) for k in range(2)], float)


def write_bar(
    path: Path,
    owners: tuple[int, ...],
    *,
    node_sets: bool = False,
    planes: np.ndarray | None = None,
) -> Path:
    """``len(owners)`` unit HEX8 along x; element ``e`` belongs to ELSET ``owners[e]``.

    ``node_sets`` adds one NSET ``n{n}`` per node (0-based, ``bar_nodes`` order), for
    prescribing a motion node by node. ``planes`` gives the ``len(owners) + 1`` x coordinates
    of the node planes instead of 0, 1, 2, ...
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    nx = len(owners)
    planes = [float(p) for p in (range(nx + 1) if planes is None else planes)]
    idx = {}
    nodes = []
    for i in range(nx + 1):
        for j in range(2):
            for k in range(2):
                idx[(i, j, k)] = len(nodes) + 1
                nodes.append((planes[i], float(j), float(k)))
    lines = ["*HEADING", "eigenstrain bar", "*NODE"]
    lines += [f"{n}, {x!r}, {y!r}, {z!r}" for n, (x, y, z) in enumerate(nodes, 1)]
    lines.append("*ELEMENT, TYPE=C3D8")
    for e in range(nx):
        conn = [
            idx[(e, 0, 0)],
            idx[(e + 1, 0, 0)],
            idx[(e + 1, 1, 0)],
            idx[(e, 1, 0)],
            idx[(e, 0, 1)],
            idx[(e + 1, 0, 1)],
            idx[(e + 1, 1, 1)],
            idx[(e, 1, 1)],
        ]
        lines.append(f"{e + 1}, " + ", ".join(map(str, conn)))
    for owner in sorted(set(owners)):
        members = [str(e + 1) for e in range(nx) if owners[e] == owner]
        lines += [f"*ELSET, ELSET={owner}", ", ".join(members)]
    xyz = np.array(nodes)
    sets = {
        "all": np.arange(len(nodes)),
        "x0": np.flatnonzero(xyz[:, 0] == planes[0]),
        "x1": np.flatnonzero(xyz[:, 0] == planes[-1]),
        "y0": np.flatnonzero(xyz[:, 1] == 0.0),
        "z0": np.flatnonzero(xyz[:, 2] == 0.0),
    }
    if node_sets:
        sets.update({f"n{n}": np.array([n]) for n in range(len(nodes))})
    for name, ids in sets.items():
        lines += [f"*NSET, NSET={name}", ", ".join(str(i + 1) for i in ids)]
    path.write_text("\n".join(lines) + "\n")
    return path


def motion_dirichlet(nx: int, times, deformation_gradients) -> list[dict]:
    """Prescribe ``u = (F(t) - I) X`` on every node of a ``write_bar(..., node_sets=True)`` bar.

    ``times`` and ``deformation_gradients`` are the table points (``F(0) = I`` first); the
    displacement is linear in time between them.
    """
    X = bar_nodes(nx)
    out = []
    for n, x in enumerate(X):
        for c, name in enumerate(("x", "y", "z")):
            table = [
                [float(t), float(((F - np.eye(3)) @ x)[c])]
                for t, F in zip(times, deformation_gradients, strict=True)
            ]
            out.append(
                {
                    "field": "displacement",
                    "region": f"n{n}",
                    "components": [name],
                    "value": {"type": "tabular", "table": table},
                }
            )
    return out


def card(
    mid: int,
    *,
    alpha=1.2e-5,
    t_sf: float | None = 300.0,
    kind: str = "Elastic",
    young: float = E_PA,
    nu: float = NU,
    principal=None,
    initial_temperature: float | None = None,
    eos: dict | None = None,
    plastic: dict | None = None,
    pf: dict | None = None,
    hyper: dict | None = None,
    orientation: dict | None = None,
) -> dict:
    """One material card; ``alpha`` scalar or ``principal`` triple, ``t_sf`` the stress-free T."""
    thermal = {
        "thermal_expansion": 0.0 if principal is not None else alpha,
        "specific_heat": CP,
        "conductivity": K_TH,
    }
    if principal is not None:
        thermal["thermal_expansion_principal"] = list(principal)
    if t_sf is not None:
        thermal["stress_free_temperature"] = t_sf
    if initial_temperature is not None:
        thermal["initial_temperature"] = initial_temperature
    out = {
        "id": mid,
        "regions": [mid],
        "type": kind,
        "Elastic": {"E": young, "nu": nu, "rho": RHO},
        "Thermal": thermal,
    }
    for key, value in (
        ("EOS", eos),
        ("Plastic", plastic),
        ("PF_model", pf),
        ("HyperElastic", hyper),
        ("orientation", orientation),
    ):
        if value is not None:
            out[key] = value
    return out


def dirichlet(case: str, nx: int, *, end: float = 0.0) -> list[dict]:
    """Displacement conditions: ``free`` (symmetry planes), ``clamped``, ``uniaxial`` (u_x = 0)."""
    sym = [
        {"field": "displacement", "region": "x0", "components": ["x"], "value": 0.0},
        {"field": "displacement", "region": "y0", "components": ["y"], "value": 0.0},
        {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
    ]
    if case == "free":
        return sym
    if case == "clamped":
        return [
            {"field": "displacement", "region": "all", "components": ["x", "y", "z"], "value": 0.0}
        ]
    if case == "uniaxial":
        return [*sym, {"field": "displacement", "region": "all", "components": ["x"], "value": 0.0}]
    if case == "pulled":
        return [*sym, {"field": "displacement", "region": "x1", "components": ["x"], "value": end}]
    raise KeyError(case)


def bar_config(
    mesh: Path,
    out: Path,
    cards: list[dict],
    bcs: list[dict],
    *,
    eigenstrains=("thermal",),
    t0: float = 400.0,
    formulation: str = "small_strain",
    analysis: str = "quasi_static",
    steps: int = 1,
    temperature_ramp: tuple[float, float] | None = None,
    damage: dict | None = None,
    linear_solver: str = "cg",
) -> dict:
    """Raw config of a staggered thermo-mechanical bar run (``steps`` steps of 1 s)."""
    dirichlet_bcs = list(bcs)
    if temperature_ramp is not None:
        dirichlet_bcs.append(
            {
                "field": "temperature",
                "region": "all",
                "value": {
                    "type": "ramp",
                    "start": temperature_ramp[0],
                    "end": temperature_ramp[1],
                    "t_start": 0.0,
                    "t_end": float(steps),
                },
            }
        )
    solver = {
        "time": {"total": float(steps), "dt": 1.0},
        "mechanical": {
            "type": "newton_krylov",
            "linear_solver": linear_solver,
            "preconditioner": "diagonal",
            "rtol": 1e-12,
            "atol": 1e-6,
            "maxiter": 50,
            # Relative displacement change between stagger passes; the bars move less than
            # 1 cm in norm, so this is at most the former absolute 1e-12 m.
            "stagger_tol": 1e-10,
        },
        "thermal": {
            "type": "implicit",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1e-13,
            "maxiter": 2000,
        },
        "damage": {"max_stagger": 20, "stagger_tol": 1e-12},
    }
    if analysis == "implicit_dynamic":
        solver["time"]["integrator"] = {"type": "newmark_average_accel"}
        solver.pop("damage")
    physics = {
        "mechanics": {
            "enabled": True,
            "formulation": formulation,
            "analysis_type": analysis,
        },
        "thermal": {"enabled": True, "coupling": "staggered", "initial_temperature": t0},
    }
    if eigenstrains:
        physics["mechanics"]["eigenstrains"] = list(eigenstrains)
    if damage is not None:
        physics["damage"] = damage
    return {
        "name": "eigenstrain_bar",
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3, "integration": "full"},
        "physics": physics,
        "materials": cards,
        "boundary_conditions": {"dirichlet": dirichlet_bcs},
        "solver": solver,
        "output": {"directory": str(out), "frequency": 10_000, "fields": ["temperature"]},
    }


def build(raw: dict, *, arch=None):
    """Build the manager on a fresh f64 runtime (not run); ``arch`` defaults to the CPU."""
    import gc

    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cpu if arch is None else arch, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN
    )
    return UnifiedSimManager(config=SimConfig(**raw))


def run(raw: dict):
    """Build the manager on a fresh f64 CPU runtime, run it and return it."""
    mgr = build(raw)
    mgr.run()
    return mgr


def rotated_orientation(ax: float, ay: float, az: float) -> dict:
    """Card orientation block: palette (identity, R(ax, ay, az)), region 0 on entry 1."""
    return {
        "palette": [
            {"input_form": "euler_xyz", "ax": 0.0, "ay": 0.0, "az": 0.0},
            {"input_form": "euler_xyz", "ax": ax, "ay": ay, "az": az},
        ],
        "assignments": [{"orient_id": 1, "regions": [0]}],
    }


def isotropic_c6(young: float = E_PA, nu: float = NU) -> np.ndarray:
    """Pattern-2 isotropic stiffness (raw tensorial Voigt, shear columns doubled)."""
    lam = young * nu / ((1 + nu) * (1 - 2 * nu))
    mu = young / (2 * (1 + nu))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[np.arange(3), np.arange(3)] += 2 * mu
    C[np.arange(3, 6), np.arange(3, 6)] = 2 * mu
    return C


_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def voigt(A) -> np.ndarray:
    return np.array([A[i, j] for i, j in _PAIRS])


def sym(v) -> np.ndarray:
    return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])


def mech_sim(mgr):
    """The simulation object the mechanical operator assembles on."""
    return mgr.components.fe_operators["mechanical"].sim


def record_mechanical_steps(monkeypatch) -> dict:
    """Record ``(Displacement, Stress, position)`` after every converged mechanical step.

    Patches ``MechanicalSubSolver.step`` through ``monkeypatch``. The record is keyed by the
    step index ``round(t / dt)`` (``t`` the time the solver reports for the step) and fills
    while the manager runs.
    """
    from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver

    record = {}
    original = MechanicalSubSolver.step

    def step(self, t, dt):
        result = original(self, t, dt)
        if result.converged:
            sim = self._sim
            record[round(t / dt) if dt > 0 else t] = (
                sim.Displacement.to_numpy().copy(),
                sim.Stress.to_numpy().copy(),
                sim.position.to_numpy().copy(),
            )
        return result

    monkeypatch.setattr(MechanicalSubSolver, "step", step)
    return record
