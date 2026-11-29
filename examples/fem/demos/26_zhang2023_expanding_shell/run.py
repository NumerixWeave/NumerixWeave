"""Demo 26: Zhang et al. (2023) sec. 4.3 expanding SS304L shell, coupled spall + ASB.

Two-stage square-wave inner pressure (Fig. 8) on a quarter ring, Mie-Grueneisen EOS + Johnson-
Cook, two phase fields (spall d_t, ASB d_s) coupled through d = 1 - (1 - d_t)(1 - d_s),
explicit dynamics with forward-Euler damage. Besides the VTU frames the run records, every
``--probe-every`` steps, the radial velocity of five seeded outer-surface points (the paper's
"five randomly selected points", Fig. 13) and the damage maxima into
``<output>/outer_surface_velocity.csv``; ``postprocess.py`` plots them and maps the cracks.

Usage::

    uv run python run.py                       # config.yaml: quick 2-D (h = 25 um), CPU
    TI_BACKEND=cuda uv run python run.py config_2d.yaml   # 2-D at the paper's h = 5 um
    TI_BACKEND=cuda uv run python run.py config_3d.yaml   # 3-D, 1 mm high, 4 us
    uv run python postprocess.py results/demo26_zhang2023_shell_quick
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import logging
import os
from pathlib import Path

import numpy as np
import yaml

DEMO_DIR = Path(__file__).resolve().parent
# Default mesh of each shipped config, built on first run: name -> gen_mesh.write kwargs.
DEFAULT_MESHES = {
    "shell_2d_h25um.inp": {"h": 25.0e-6, "nz": 1},
    "shell_2d_h5um.inp": {"h": 5.0e-6, "nz": 1},
    "shell_3d_h10um.inp": {"h": 10.0e-6, "nz": None, "height": 1.0e-3},
}
PROBE_CSV = "outer_surface_velocity.csv"
N_PROBES = 5
PROBE_SEED = 5


def _gen_mesh():
    spec = importlib.util.spec_from_file_location("gen_mesh_26", DEMO_DIR / "gen_mesh.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_mesh(raw: dict, config_dir: Path) -> None:
    """Pin the mesh path absolute and build a default mesh with ``gen_mesh.py`` if missing."""
    mesh_path = Path(raw["mesh"]["file"])
    if not mesh_path.is_absolute():
        mesh_path = config_dir / mesh_path
    raw["mesh"]["file"] = str(mesh_path)
    if mesh_path.exists():
        return
    if mesh_path.name not in DEFAULT_MESHES:
        raise FileNotFoundError(f"mesh {mesh_path} not found; build it with gen_mesh.py")
    print(_gen_mesh().write(mesh_path, **DEFAULT_MESHES[mesh_path.name]))


def probe_nodes(points: np.ndarray, outer: np.ndarray) -> np.ndarray:
    """Five seeded outer-surface nodes at the axial mid-plane (or the slab's lower face)."""
    z = points[outer, 2]
    z_mid = z[np.argmin(np.abs(z - 0.5 * (z.min() + z.max())))]
    layer = outer[np.isclose(z, z_mid)]
    rng = np.random.default_rng(PROBE_SEED)
    return np.sort(rng.choice(layer, size=min(N_PROBES, layer.size), replace=False))


def attach_probe(manager, points: np.ndarray, nodes: np.ndarray, out_csv: Path, every: int):
    """Record ``t``, the radial velocity at ``nodes`` and the damage maxima; returns the CSV writer."""
    strategy = manager.strategy
    X = points[nodes]
    rows: list[list[float]] = []
    original = strategy._step
    total = float(manager.config.solver.time.total)

    def step():
        result = original()
        if result.step % every == 0 or result.time >= total * (1.0 - 1e-12):
            # Only the probe nodes cross to the host: a whole-field to_numpy would copy the
            # 3 M-node displacement and velocity off the GPU at every probe.
            u = np.array([manager.Displacement[int(n)].to_numpy() for n in nodes])
            v = np.array([manager.Velocity[int(n)].to_numpy() for n in nodes])
            x = X + u
            radial = (x[:, :2] * v[:, :2]).sum(axis=1) / np.linalg.norm(x[:, :2], axis=1)
            d_t = manager.Phi.to_numpy()
            d_s = manager.Phi_shear.to_numpy()
            d = 1.0 - (1.0 - d_t) * (1.0 - d_s)
            rows.append(
                [result.time, *radial.tolist(), float(d_t.max()), float(d_s.max()), float(d.max())]
            )
        return result

    strategy._step = step

    def write():
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s", *[f"v_r_node{n}_m_s" for n in nodes], "d_t_max", "d_s_max", "d_max"])
            w.writerows(rows)
        print(f"outer-surface velocity trace: {out_csv} ({len(rows)} samples)")

    return write


def main(config_path: Path | None = None, probe_every: int = 20) -> None:
    import meshio
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    backend = {"cpu": ti.cpu, "cuda": ti.cuda, "metal": ti.metal, "vulkan": ti.vulkan}.get(
        os.environ.get("TI_BACKEND", "cpu").lower(), ti.cpu
    )
    ti.init(arch=backend, default_fp=ti.f64, log_level=ti.CRITICAL, fast_math=False)
    # tifem's INFO lines: the chosen dt and the run loop's progress line (step, t, dt, wall),
    # once a minute; without them a long run logs nothing between setup and the summary.
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s: %(message)s")
    logging.getLogger("tifem").setLevel(logging.INFO)

    config_path = Path(config_path or DEMO_DIR / "config.yaml").resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_mesh(raw, config_path.parent)
    out_dir = Path(raw["output"]["directory"])
    if not out_dir.is_absolute():
        out_dir = DEMO_DIR / out_dir
        raw["output"]["directory"] = str(out_dir)
    config = SimConfig(**raw)

    mesh = meshio.read(raw["mesh"]["file"])
    nodes = probe_nodes(mesh.points, np.asarray(mesh.point_sets["outer"], dtype=np.int64))
    manager = UnifiedSimManager(config=config)
    write_probe = attach_probe(manager, mesh.points, nodes, out_dir / PROBE_CSV, probe_every)
    try:
        manager.run()
    finally:
        write_probe()
    # summary.json (no plots: the 3-D frame is large); postprocess.py adds the crack map.
    spec = importlib.util.spec_from_file_location("post_26", DEMO_DIR / "postprocess.py")
    post = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(post)
    post.summarize(out_dir, plots=False)
    print(f"summary: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", nargs="?", type=Path, default=None)
    parser.add_argument("--probe-every", type=int, default=20, help="probe stride [steps]")
    args = parser.parse_args()
    cfg = args.config
    if cfg is not None and not cfg.is_absolute() and not cfg.exists():
        cfg = DEMO_DIR / cfg
    main(cfg, args.probe_every)
