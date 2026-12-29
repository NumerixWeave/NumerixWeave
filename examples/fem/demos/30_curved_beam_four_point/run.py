"""Demo 30: delamination of a curved laminate (elbow) in 4-point bending (ASTM D6415 style).

A unidirectional laminate bent through 90 degrees (one orthotropic elastic card whose
material frame follows the bend, one cohesive card for the ply interfaces) is opened by
four rigid frictionless rollers: two loading rollers on the outer face of the legs, driven
by the load parameter, and two fixed supports under the inner face. The bend between the
loading rollers is in pure bending, which pulls the plies apart radially. The load path is
followed by arc length (``solver.path: arc_length``) with the mean opening of the ply
interfaces over the bend as the starting measure. The intact beam traces the load drop.
The pre-cracked beam uses a refined track through support transfers.

Three configs: ``config.yaml`` (intact interfaces) and ``config_precrack.yaml`` (one
interface starts delaminated around the apex, ``mesh.precrack_block``), with dissipation
control (``control.type: dissipation``) and the direct solve, and ``config_indirect.yaml``
(intact, the indirect control alone).

``--control`` selects one of the three arc-length controls of ``controls.yaml``:
``roller_travel`` (roller displacement control, stops at the peak), ``point`` (thickness
change at the apex) or ``interface_mean`` (mean interface opening over the bend, the control
the configs are written with). Another control than ``interface_mean`` writes to
``<output>_<control>``. On a config with ``control.type: dissipation`` the block becomes the
start control (``control.start``): the path starts with it and switches to the dissipated
energy.

Besides the VTU frames and tifem's ``roller_history.csv`` the run records, at every accepted
step, the displacement field, the interface damage, the reactions of the Dirichlet node
sets and the work of the step (arc length, cut-backs, corrector iterations, tangent
products, wall time) into ``<output>/path_history.npz``. ``postprocess.py`` computes the
checks from these files and is run at the end, also when a step failed.

Usage::

    uv run python run.py                        # config.yaml, CPU
    TI_CPU_MAX_NUM_THREADS=2 uv run python run.py config_precrack.yaml   # pre-existing delamination in the bend
    uv run python run.py --no-checks            # skip the checks at the end
    uv run python run.py --control roller_travel
    uv run python run.py --control point --max-steps 5
    uv run python postprocess.py                # checks of the last config.yaml run
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

DEMO_DIR = Path(__file__).resolve().parent
# Default mesh of each shipped config, built on first run: name -> gen_mesh.write kwargs.
# The pre-crack covers the three sectors on either side of the apex (16.875 degrees).
DEFAULT_MESHES = {
    "elbow_intact.inp": {},
    "elbow_precrack.inp": {"precrack_half_angle": 3.0 * np.pi / 32.0},
    "elbow_precrack_s4.inp": {"precrack_half_angle": 3.0 * np.pi / 32.0, "support_subdivisions": 4},
}
CONTROLS_FILE = DEMO_DIR / "controls.yaml"
CONTROLS = ("roller_travel", "point", "interface_mean")
DEFAULT_CONTROL = "interface_mean"  # the control the shipped configs are written with
# Keys of a dissipation control that stay when --control replaces its start control.
DISSIPATION_KEYS = ("enter_ratio", "exit_ratio", "energy_floor_factor", "max_energy_dlam")
HISTORY_FILE = "path_history.npz"
RUN_INFO_FILE = "run_info.json"


def _module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, DEMO_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    # Registered before it runs: dataclasses look their module up in sys.modules.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _mesh_version(mesh_path: Path) -> int | None:
    """``mesh_version`` of the files of a mesh; None when a file or the number is missing."""
    meta_path = mesh_path.with_suffix(".meta.npz")
    if not (mesh_path.exists() and meta_path.exists()):
        return None
    with np.load(meta_path) as meta:
        return int(meta["mesh_version"]) if "mesh_version" in meta.files else None


def ensure_mesh(raw: dict, config_dir: Path) -> None:
    """Pin the mesh path absolute; build a default mesh that is missing or out of date.

    A mesh is out of date when its ``.meta.npz`` does not carry the ``MESH_VERSION`` of
    ``gen_mesh.py``: its node sets may then differ from the ones the config names.
    """
    mesh_path = Path(raw["mesh"]["file"])
    if not mesh_path.is_absolute():
        mesh_path = config_dir / mesh_path
    raw["mesh"]["file"] = str(mesh_path)
    gen_mesh = _module("gen_mesh_30", "gen_mesh.py")
    options = DEFAULT_MESHES.get(mesh_path.name, {})
    tracks = gen_mesh.deck_tracks(raw)
    if _mesh_version(mesh_path) == gen_mesh.MESH_VERSION:
        if not options.get("support_subdivisions"):
            return
        with np.load(mesh_path.with_suffix(".meta.npz")) as meta:
            if np.array_equal(meta["support_track_m"], tracks["support"]) and np.isclose(
                meta["support_element_m"], meta["leg_element_m"] / options["support_subdivisions"]
            ):
                return
    if mesh_path.name not in DEFAULT_MESHES:
        raise FileNotFoundError(
            f"mesh {mesh_path} is missing or was written by another version of gen_mesh.py; "
            "build it with gen_mesh.py"
        )
    print(gen_mesh.write(mesh_path, tracks=tracks, **options))


def check_orientations(config, region_ids: np.ndarray, region_angle_rad: np.ndarray) -> None:
    """Raise unless the bulk card rotates each mesh region about ``+y`` by the mesh's angle.

    The mesh generator fixes the fibre direction of every region; the config repeats it in
    the orientation palette. A mismatch would run without an error and give a laminate
    whose fibres do not follow the bend.
    """
    card = next((c for c in config.materials if c.orientation is not None), None)
    if card is None:
        raise ValueError("the bulk material card has no orientation block")
    rotation_of_region = {}
    for assignment in card.orientation.assignments:
        for region in assignment.regions:
            rotation_of_region[int(region)] = card.orientation.palette[assignment.orient_id].to_R()
    for region, angle in zip(region_ids.tolist(), region_angle_rad.tolist(), strict=True):
        c, s = np.cos(angle), np.sin(angle)
        expected = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        actual = rotation_of_region.get(region)
        if actual is None or not np.allclose(actual, expected, rtol=0.0, atol=1e-9):
            raise ValueError(
                f"region {region}: the orientation palette must rotate the material frame "
                f"by {angle:.16g} rad about +y (see gen_mesh.region_angle)"
            )


def apply_control(raw: dict, name: str) -> None:
    """Replace the arc-length control, ``dlam0`` and ``ds_max_factor`` by a block of
    ``controls.yaml``. Under ``control.type: dissipation`` the block becomes the start
    control (``control.start``) and the dissipation keys of the config stay. Another
    control than the default writes to a directory of its own."""
    blocks = yaml.safe_load(CONTROLS_FILE.read_text(encoding="utf-8"))
    if name not in blocks:
        raise ValueError(f"{CONTROLS_FILE.name} has no control {name!r}; it has {list(blocks)}")
    block = dict(blocks[name])
    old = raw["solver"]["arc_length"].get("control", {})
    if old.get("type") == "dissipation":
        new = dict(block["control"])
        kept = {k: v for k, v in old.items() if k in DISSIPATION_KEYS}
        block["control"] = {**kept, "type": "dissipation", "start": new.pop("type"), **new}
    raw["solver"]["arc_length"].update(block)
    if name != DEFAULT_CONTROL:
        raw["name"] = f"{raw['name']}_{name}"
        raw["output"]["directory"] = f"{raw['output']['directory']}_{name}"


def attach_recorder(manager, node_sets: dict[str, np.ndarray], out_file: Path):
    """Record the state of every accepted path step; returns the callable that writes it.

    Per step: the load parameter, the actuator load [N], the nodal displacement [m], the
    committed damage of every cohesive integration point, and for each set of ``node_sets``
    the sum of the unprojected residual ``f_int - f_ext`` [N] over its nodes, which on a
    constrained component is the force of the constraint on the specimen. The residual is
    evaluated once more at the accepted state for this; it changes no accepted quantity.

    The work of the step is recorded beside it: the arc length used, the cut-backs, the
    corrector iterations, the running count of tangent-times-vector products of the path
    solver (its Krylov work, failed attempts included) and the wall time since the start.
    """
    strategy = manager.strategy
    sim = manager.components.fe_operators["mechanical"].sim
    path_solver = getattr(getattr(manager.components, "solvers", None), "path", None)
    cohesive = sim.cohesive_element
    start_damage = np.asarray(cohesive.damage.to_numpy(), dtype=np.float64).copy()
    connectivity = np.asarray(cohesive.connectivity.to_numpy(), dtype=np.int64).copy()
    lam, load, displacement, damage = [], [], [], []
    work: dict[str, list[float]] = {
        "ds": [],
        "cutbacks": [],
        "corrector_iters": [],
        "residual_norm": [],
        "attempt_dt": [],
        "jvp_calls": [],
        "wall_time_s": [],
    }
    reactions: dict[str, list[np.ndarray]] = {name: [] for name in node_sets}
    original = strategy._step
    started = time.perf_counter()

    def step():
        result = original()
        arc = result.metadata["arc_length"]
        work["ds"].append(float(arc["ds"]))
        work["cutbacks"].append(float(arc["cutbacks"]))
        work["corrector_iters"].append(float(result.iterations))
        work["residual_norm"].append(float(result.residual_norm))
        work["attempt_dt"].append(float(arc["attempt_dt"]))
        work["jvp_calls"].append(float(getattr(path_solver, "jvp_calls", -1)))
        work["wall_time_s"].append(time.perf_counter() - started)
        _, eval_residual, _ = strategy._newton_callbacks(None)
        eval_residual()
        residual = np.asarray(sim.Force.to_numpy(), dtype=np.float64)
        lam.append(float(result.metadata["lam"]))
        load.append(float("nan") if arc["load"] is None else float(arc["load"]))
        displacement.append(np.asarray(sim.Displacement.to_numpy(), dtype=np.float64).copy())
        damage.append(np.asarray(cohesive.damage.to_numpy(), dtype=np.float64).copy())
        for name, nodes in node_sets.items():
            reactions[name].append(residual[nodes].sum(axis=0))
        return result

    strategy._step = step

    def write() -> int:
        n = len(lam)
        n_nodes = int(sim.Displacement.shape[0])
        out_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_file,
            lam=np.asarray(lam),
            load=np.asarray(load),
            displacement=np.asarray(displacement).reshape(n, n_nodes, 3),
            damage=np.asarray(damage).reshape(n, *start_damage.shape),
            start_damage=start_damage,
            cohesive_connectivity=connectivity,
            **{f"step_{name}": np.asarray(values) for name, values in work.items()},
            **{
                f"reaction_{name}": np.asarray(rows).reshape(n, 3)
                for name, rows in reactions.items()
            },
        )
        return n

    return write


def main(
    config_path: Path | None = None,
    checks: bool = True,
    control: str | None = None,
    max_steps: int | None = None,
) -> int:
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    backend = {"cpu": ti.cpu, "cuda": ti.cuda, "metal": ti.metal, "vulkan": ti.vulkan}.get(
        os.environ.get("TI_BACKEND", "cpu").lower(), ti.cpu
    )
    ti.init(arch=backend, default_fp=ti.f64, log_level=ti.CRITICAL)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config_path = Path(config_path or DEMO_DIR / "config.yaml").resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_mesh(raw, config_path.parent)
    if control is not None:
        apply_control(raw, control)
    if max_steps is not None:
        raw["solver"]["arc_length"]["max_steps"] = int(max_steps)
    out_dir = Path(raw["output"]["directory"])
    if not out_dir.is_absolute():
        out_dir = DEMO_DIR / out_dir
        raw["output"]["directory"] = str(out_dir)
    config = SimConfig(**raw)

    meta_path = Path(raw["mesh"]["file"]).with_suffix(".meta.npz")
    with np.load(meta_path) as meta:
        check_orientations(config, meta["region_ids"], meta["region_angle_rad"])
        node_sets = {
            entry["region"]: np.asarray(meta[f"set_{entry['region']}"], dtype=np.int64)
            for entry in raw["boundary_conditions"]["dirichlet"]
        }

    manager = UnifiedSimManager(config=config)
    write_history = attach_recorder(manager, node_sets, out_dir / HISTORY_FILE)
    # The arc-length block as run, so that postprocess.py sees a --control override.
    info = {
        "config": str(config_path),
        "mesh_meta": str(meta_path),
        "control": control or DEFAULT_CONTROL,
        "arc_length": raw["solver"]["arc_length"],
        "completed": False,
    }
    started = time.perf_counter()
    try:
        manager.run()
        info["completed"] = True
    except Exception as error:
        # The accepted part of the path is still written and checked below.
        info["error"] = f"{type(error).__name__}: {error}"
        traceback.print_exc()
    finally:
        info["wall_time_s"] = time.perf_counter() - started
        info["steps"] = write_history()
        follower = getattr(manager.strategy, "_path_follower", None)
        if follower is not None:
            info["failed_attempts"] = follower.failed_attempts
            info["residual_evaluations"] = follower.arc.residual_evaluations
        (out_dir / RUN_INFO_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(
            f"path history: {out_dir / HISTORY_FILE} ({info['steps']} accepted steps, "
            f"{info['wall_time_s']:.1f} s wall)"
        )
    code = 0
    if checks:
        code = _module("postprocess_30", "postprocess.py").report(out_dir)
    return code if info["completed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", nargs="?", type=Path, default=None)
    parser.add_argument("--no-checks", action="store_true", help="do not run postprocess.py")
    parser.add_argument(
        "--control",
        choices=CONTROLS,
        default=None,
        help="arc-length control from controls.yaml (default: the config's, interface_mean)",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="override max_steps")
    args = parser.parse_args()
    cfg = args.config
    if cfg is not None and not cfg.is_absolute() and not cfg.exists():
        cfg = DEMO_DIR / cfg
    raise SystemExit(
        main(cfg, checks=not args.no_checks, control=args.control, max_steps=args.max_steps)
    )
