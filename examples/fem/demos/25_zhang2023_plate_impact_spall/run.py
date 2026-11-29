"""Demo 25: Zhang et al. (2023) Fig. 6 plate-impact spall verification (OFHC copper, A3).

Mie-Grueneisen EOS + Johnson-Cook (no thermal softening) + Zhang PF-CZM spall phase field
(``eos_energy: full``) on a flyer + target column in uniaxial strain, explicit dynamics with
the forward-Euler damage sweep. Besides the VTU frames the run records the free-surface
velocity every ``--probe-every`` steps into ``<output>/free_surface_velocity.csv``; the
``postprocess.py`` script plots it against the paper's characteristic values.

Usage::

    uv run python run.py                          # config.yaml, CPU
    uv run python run.py config_ss304l.yaml       # Table 1 SS304L in the same configuration
    TI_BACKEND=cuda uv run python run.py          # GPU
    uv run python postprocess.py                  # plot + summary of the recorded trace
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
from pathlib import Path

import numpy as np
import yaml

DEMO_DIR = Path(__file__).resolve().parent
# Default mesh of each shipped config, built on first run: name -> gen_mesh.write kwargs.
DEFAULT_MESHES = {
    "a3_h2um.inp": {"h": 2.0e-6},
    "a3_h4um.inp": {"h": 4.0e-6},
}
PROBE_CSV = "free_surface_velocity.csv"


def _gen_mesh():
    spec = importlib.util.spec_from_file_location("gen_mesh_25", DEMO_DIR / "gen_mesh.py")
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


def attach_probe(manager, free: np.ndarray, out_csv: Path, every: int):
    """Record ``t, v_fs, phi_max, z(phi_max)`` every ``every`` steps (and the last step).

    ``free`` are the free-face node ids; returns the callable that writes the CSV.
    """
    strategy = manager.strategy
    z0 = None
    rows: list[tuple[float, float, float, float]] = []
    original = strategy._step
    total = float(manager.config.solver.time.total)

    def step():
        nonlocal z0
        result = original()
        if result.step % every == 0 or result.time >= total * (1.0 - 1e-12):
            if z0 is None:
                z0 = manager.position.to_numpy()[:, 2]
            v = manager.Velocity.to_numpy()
            phi = manager.Phi.to_numpy()
            k = int(np.argmax(phi))
            rows.append((result.time, float(v[free, 2].mean()), float(phi[k]), float(z0[k])))
        return result

    strategy._step = step

    def write():
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s", "v_free_surface_m_s", "phi_max", "z_phi_max_m"])
            w.writerows(rows)
        print(f"free-surface velocity trace: {out_csv} ({len(rows)} samples)")

    return write


def main(config_path: Path | None = None, probe_every: int = 10) -> None:
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    backend = {"cpu": ti.cpu, "cuda": ti.cuda, "metal": ti.metal, "vulkan": ti.vulkan}.get(
        os.environ.get("TI_BACKEND", "cpu").lower(), ti.cpu
    )
    ti.init(arch=backend, default_fp=ti.f64, log_level=ti.CRITICAL, fast_math=False)

    config_path = Path(config_path or DEMO_DIR / "config.yaml").resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_mesh(raw, config_path.parent)
    out_dir = Path(raw["output"]["directory"])
    if not out_dir.is_absolute():
        out_dir = DEMO_DIR / out_dir
        raw["output"]["directory"] = str(out_dir)
    config = SimConfig(**raw)

    import meshio

    free = np.asarray(meshio.read(raw["mesh"]["file"]).point_sets["free_face"], dtype=np.int64)
    manager = UnifiedSimManager(config=config)
    write_probe = attach_probe(manager, free, out_dir / PROBE_CSV, probe_every)
    try:
        manager.run()
    finally:
        write_probe()
    # summary.json against the 1-D symmetric-impact references of this config's material.
    spec = importlib.util.spec_from_file_location("post_25", DEMO_DIR / "postprocess.py")
    post = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(post)
    mat = raw["materials"][0]
    flyer = next(
        iv for iv in raw["boundary_conditions"]["initial_velocity"] if iv["region"] == "flyer"
    )
    post.summarize(
        out_dir,
        rho0=float(mat["Physical"]["rho"]),
        c0=float(mat["EOS"]["C0"]),
        s1=float(mat["EOS"]["S1"]),
        v=float(flyer["value"]),
        t_flyer=_gen_mesh().T_FLYER,
        l_target=_gen_mesh().L_TARGET,
        spall_strength=float(mat["PF_model"]["params"]["ft"]),
    )
    print(f"summary: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", nargs="?", type=Path, default=None)
    parser.add_argument("--probe-every", type=int, default=10, help="probe stride [steps]")
    args = parser.parse_args()
    cfg = args.config
    if cfg is not None and not cfg.is_absolute() and not cfg.exists():
        cfg = DEMO_DIR / cfg
    main(cfg, args.probe_every)
