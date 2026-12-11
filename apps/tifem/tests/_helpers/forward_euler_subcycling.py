"""Small forward-Euler phase-field runs for the damage-subcycling comparisons.

Two problems, both built from shipped demo inputs:

* ``spall_column_raw``: the demo fem/25 plate-impact column (OFHC flyer onto a target, PF-CZM
  spall, Mie-Grueneisen EOS) at h = 8 um, with the spall viscosity raised tenfold so a run to
  0.45 us takes ~1.2e3 unsubcycled steps. The mechanical limit (~1e-9 s) is then about 7 times
  the damage limit during spall.
* ``coupled_plate_raw``: the demo fem/21 coupled spall + shear plate on a 2 x 2 x 4 HEX8 box
  with the CI-scale thresholds of its regression test.

``run_recorded`` runs one input with ``UnifiedSimManager.run`` and records, per accepted step,
the time, dt, free-face velocity, damage maxima and the subcycling controller state, plus the
final fields and the crack surface energy of each damage field.
"""

from __future__ import annotations

import gc
import importlib.util
import os
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from _helpers.tiny_hex8_mesh import hex8_box

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEMO25 = _REPO_ROOT / "examples" / "fem" / "demos" / "25_zhang2023_plate_impact_spall"
_DEMO21 = _REPO_ROOT / "examples" / "fem" / "demos" / "21_expanding_shell_coupled" / "config.yaml"

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230).
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

SPALL_ETA = 3.33e-8  # 10 x the demo's eta_t [s]
SPALL_T_END = 0.45e-6  # [s] spall onset ~0.31 us, damage ~0.85 at the end
COUPLED_T_END = 3.9e-6  # [s] spall onset ~3.86 us


def spall_column_raw(
    tmp: Path, *, dt: float | str = "auto", subcycling: dict | None = None
) -> dict[str, Any]:
    """Raw config of the coarse plate-impact column (see the module docstring)."""
    spec = importlib.util.spec_from_file_location("demo25_gen_mesh", _DEMO25 / "gen_mesh.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tmp.mkdir(parents=True, exist_ok=True)
    mesh = tmp / "column_h8um.inp"
    module.write(mesh, 8.0e-6)
    raw = yaml.safe_load((_DEMO25 / "config.yaml").read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(mesh)
    raw["physics"]["damage"]["pf_viscosity"] = SPALL_ETA
    raw["solver"]["time"]["total"] = SPALL_T_END
    raw["solver"]["time"]["dt"] = dt
    if subcycling is not None:
        raw["solver"]["time"]["damage_subcycling"] = subcycling
    raw["output"]["directory"] = str(tmp / "out")
    raw["output"]["time_interval"] = 1.0  # no frame inside the window
    return raw


def coupled_plate_raw(
    tmp: Path, *, dt: float | str = "auto", subcycling: dict | None = None
) -> dict[str, Any]:
    """Raw config of the coarse coupled plate: demo fem/21 at CI-scale thresholds."""
    raw = yaml.safe_load(_DEMO21.read_text(encoding="utf-8"))
    tmp.mkdir(parents=True, exist_ok=True)
    raw["mesh"]["file"] = str(tmp / "tiny_plate.inp")  # replaced by the in-memory box
    time_cfg = raw["solver"]["time"]
    time_cfg.pop("n_steps", None)
    time_cfg.update(dt=dt, cfl_factor=0.5, total=COUPLED_T_END)
    if subcycling is not None:
        time_cfg["damage_subcycling"] = subcycling
    rollers = [
        {"field": "displacement", "region": region, "components": [axis], "value": 0.0}
        for region, axis in (("x_min", "x"), ("x_max", "x"), ("y_min", "y"), ("y_max", "y"))
    ]
    raw["boundary_conditions"] = {
        "initial_velocity": [{"region": "all", "components": ["z"], "value": -200.0}],
        "dirichlet": [
            {
                "field": "velocity",
                "region": "impact_face",
                "components": ["z"],
                "value": {
                    "type": "cosine_ramp",
                    "start": -200.0,
                    "end": 0.0,
                    "t_start": 0.0,
                    "t_end": 1.0e-7,
                },
            },
            *rollers,
        ],
    }
    pf = raw["materials"][0]["PF_model"]["params"]
    pf["spall"].update(ft=0.1e9, Gf=50.0, b=5.0e-4)
    raw["allow_pfczm_nonconvex_onset"] = True  # b = 5e-4 is above the onset-convexity limit
    pf["asb"].update(Gc=500.0, ell=5.0e-4)
    raw["output"].update(
        directory=str(tmp / "out"), mode="time_interval", time_interval=1.0, format="npz"
    )
    raw.pop("debug", None)
    return raw


def coupled_plate_mesh() -> Any:
    """The 2 x 2 x 4 HEX8 box of ``coupled_plate_raw`` (5 x 5 x 10 mm)."""
    return hex8_box(
        (2, 2, 4),
        (5.0e-3, 5.0e-3, 10.0e-3),
        {
            "impact_face": "z-",
            "free_face": "z+",
            "x_min": "x-",
            "x_max": "x+",
            "y_min": "y-",
            "y_max": "y+",
        },
    )


def _alpha(d: np.ndarray, xi: float) -> np.ndarray:
    return xi * d + (1.0 - xi) * d * d


def crack_energy(sim: Any, phi: np.ndarray, model: Any) -> float:
    """``int Gc / (c_alpha ell) (alpha(d) + ell^2 |grad d|^2) dV`` on the reference HEX8 mesh.

    The functional whose derivative ``PF_R`` assembles (crack term ``Gc/(c_alpha ell)
    alpha'``, gradient coefficient ``2 Gc ell / c_alpha``), with ``alpha = xi d + (1 - xi) d^2``,
    integrated with 2 x 2 x 2 Gauss points.
    """
    params = model.Params
    gc_, ell, c_alpha, xi = (
        float(params.Gc),
        float(params.ell),
        float(params.c_alpha),
        float(params.xi),
    )
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    conn = np.asarray(sim.ICON.to_numpy(), dtype=np.int64)
    corners = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        dtype=np.float64,
    )
    g = 1.0 / np.sqrt(3.0)
    energy = 0.0
    xe = X[conn]  # (ne, 8, 3) reference node positions
    de = phi.reshape(-1)[conn]  # (ne, 8) nodal damage
    for point in ((a, b, c) for a in (-g, g) for b in (-g, g) for c in (-g, g)):
        q = np.asarray(point)
        factors = 1.0 + corners * q  # (8, 3)
        N = np.prod(factors, axis=1) / 8.0
        dN = np.stack(
            [
                corners[:, k] * np.prod(np.delete(factors, k, axis=1), axis=1) / 8.0
                for k in range(3)
            ],
            axis=1,
        )  # (8, 3) dN/dxi
        J = np.einsum("eni,nj->eij", xe, dN)  # dx_i / dxi_j
        det = np.linalg.det(J)
        assert np.all(det > 0.0), "HEX8 node order is not the C3D8 one"
        grad = np.linalg.solve(np.transpose(J, (0, 2, 1)), (de @ dN)[..., None])[..., 0]
        d = de @ N
        energy += float(np.sum(det * (_alpha(d, xi) + ell * ell * np.sum(grad * grad, axis=1))))
    return gc_ / (c_alpha * ell) * energy


def run_recorded(raw: dict[str, Any], mesh: Any = None, **init_kwargs) -> dict[str, Any]:
    """Run ``raw`` from a fresh CPU f64 program; return the per-step record and final state."""
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    # Free the previous program's cyclic garbage before the reset (see lesson L507).
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN, **init_kwargs)
    config = SimConfig(**raw)
    if mesh is None:
        manager = UnifiedSimManager(config=config)
    else:
        original = MeshFactory.create
        MeshFactory.create = staticmethod(lambda _config: mesh)
        try:
            manager = UnifiedSimManager(config=config)
        finally:
            MeshFactory.create = original
    strategy = manager.strategy
    z = manager.position.to_numpy()[:, 2]
    probe = np.flatnonzero(z > z.max() - 1.0e-12 * max(abs(z.max()), 1.0))
    shear = getattr(manager, "Phi_shear", None)
    rec: dict[str, list] = {
        k: [] for k in ("t", "dt", "v", "phi", "phi_shear", "n_sub", "cap", "increase")
    }
    step = strategy._step

    def recording_step():
        result = step()
        rec["t"].append(result.time)
        rec["dt"].append(result.dt)
        rec["v"].append(float(manager.Velocity.to_numpy()[probe, 2].mean()))
        rec["phi"].append(float(manager.Phi.to_numpy().max()))
        rec["phi_shear"].append(0.0 if shear is None else float(shear.to_numpy().max()))
        last = strategy._last_subcycle
        rec["n_sub"].append(1 if last is None else last[0])
        rec["cap"].append(strategy._subcycle_dt_cap)
        rec["increase"].append(strategy._last_damage_increase)
        return result

    strategy._step = recording_step
    manager.run()
    out: dict[str, Any] = {
        k: np.asarray(v, dtype=float if k != "cap" else object) for k, v in rec.items()
    }
    for name in ("Phi", "Phi_shear", "Displacement", "Velocity", "Stress"):
        field = getattr(manager, name, None)
        if field is not None:
            out[name] = field.to_numpy().copy()
    sim = strategy._sim
    out["crack_energy"] = crack_energy(sim, out["Phi"], sim.Constit.PF_Spall)
    if shear is not None:
        out["crack_energy_shear"] = crack_energy(sim, out["Phi_shear"], sim.Constit.PF_ASB)
    out["redos"] = strategy._subcycle_redos
    out["bounds_line"] = strategy._dt_bounds_line(strategy._step_count, strategy._dt)
    erosion = strategy._erosion_assembly() if strategy._erosion is not None else None
    out["eroded"] = 0 if erosion is None else int(np.sum(erosion.erosion_deleted_mask()))
    out["start_step"] = int(strategy._step_count) - len(rec["t"])
    return out


def onset_time(run: dict[str, Any], threshold: float, key: str = "phi") -> float:
    """First recorded time at which the damage maximum exceeds ``threshold`` (nan if never)."""
    above = np.flatnonzero(run[key] > threshold)
    return float(run["t"][above[0]]) if above.size else float("nan")


def velocity_difference(a: dict[str, Any], b: dict[str, Any], n: int = 900) -> tuple[float, float]:
    """``(rms, max)`` of the free-face velocity difference on a common time grid [m/s]."""
    grid = np.linspace(0.0, min(a["t"][-1], b["t"][-1]), n)
    diff = np.interp(grid, a["t"], a["v"]) - np.interp(grid, b["t"], b["v"])
    return float(np.sqrt(np.mean(diff * diff))), float(np.abs(diff).max())
