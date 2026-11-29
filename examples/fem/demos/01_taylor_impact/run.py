"""Demo 01: Taylor Impact — JC + Grüneisen EOS + spall phase-field fracture.

OFE copper cylinder (Ø6 x 25 mm) impacts a rigid wall at 300 m/s. The
phase field uses the spall (volumetric-tensile) driver, so damage grows where
the reflected waves put the rod in hydrostatic tension.

Two modes:
  (a) Pristine cylinder:   python run.py
  (b) Pre-seeded crack:    python run.py --seeded
      adds a penny-shaped damage disc (phi ~ 1, radius 1.5 mm, normal +z)
      on the rod axis on the axial node layer 14.83 mm from the impact face, through
      ``physics.damage.initial_damage`` (tiprpo PF-AT1 pattern seeder, also
      seeding the history field so the crack is irreversible from t = 0).
      Results go to ``<output.directory>_seeded``.

Usage:
    python run.py [--seeded] [config.yaml]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import yaml

GEN_ALL_MESHES = Path(__file__).resolve().parents[4] / "tools" / "gen_all_meshes.py"


def ensure_mesh(config_path: Path) -> None:
    """Build the config's mesh with ``tools/gen_all_meshes.py`` if it is missing.

    The demo meshes are generated, not committed (``examples/meshes.json``).
    """
    spec = importlib.util.spec_from_file_location("gen_all_meshes", GEN_ALL_MESHES)
    gen = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("gen_all_meshes", gen)
    spec.loader.exec_module(gen)
    gen.ensure_for_config(Path(config_path))


# Seeded disc, in metres (mesh coordinates are mm, scaled by 1e-3).
# The mesh has 59 uniform axial layers over 25 mm (h_z = 0.4237 mm). A Gaussian band of
# ell0 = 0.5 mm centred midway between two layers is sampled at most at
# exp(-(h_z / (2 ell0))^2) = 0.84 of d0, and z = 15 mm (0.17 mm off a layer) reached
# 0.873 d0. The disc therefore sits on node layer 35, the one nearest 15 mm.
SEED_Z = 35 * 25.0e-3 / 59  # 14.83 mm from the impact face (z = 0)
SEED_RADIUS = 1.5e-3  # half the rod radius


def seeded_damage_block(raw: dict) -> dict:
    """Penny-crack seed for ``physics.damage.initial_damage``, in the material's AT1 family."""
    material = raw["materials"][0]
    pf = material["PF_model"]["params"]
    ell0 = float(pf["ell"])
    return {
        "type": "pattern",
        "pattern": "penny",
        "family": "at1",  # canonical PF params, xi = 1 (AT1)
        "center": [0.0, 0.0, SEED_Z],
        "normal": [0.0, 0.0, 1.0],
        "radius": SEED_RADIUS,
        "d0": 0.999,
        "profile": "gaussian",
        "ell0": ell0,
        "Gf": float(pf["Gc"]),
        "ft": 1.0e9,  # schema field; AT1 ignores it
        "E0": float(material["Elastic"]["E"]),
        "grid_size": [64, 64, 64],
        "spacing": ell0 / 3.0,
        "residual_tol": 1.0e-5,
        "use_laplacian_history": True,
    }


def apply_seeded_variant(raw: dict) -> dict:
    """Add the seeded disc and send output to a separate directory."""
    raw["physics"]["damage"]["initial_damage"] = [seeded_damage_block(raw)]
    raw["output"]["directory"] = raw["output"]["directory"].rstrip("/") + "_seeded"
    return raw


def main() -> None:
    """Load config, optionally seed damage, and run."""
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    parser = argparse.ArgumentParser(description="Taylor impact demo")
    parser.add_argument(
        "config",
        nargs="?",
        default=str(Path(__file__).parent / "config.yaml"),
        help="Path to config YAML",
    )
    parser.add_argument(
        "--seeded",
        action="store_true",
        help="Pre-seed a penny crack (phi ~ 1, R = 1.5 mm) 14.83 mm from the impact face",
    )
    args = parser.parse_args()

    ti.init(arch=ti.cpu, default_fp=ti.f64)

    ensure_mesh(args.config)
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.seeded:
        raw = apply_seeded_variant(raw)
    config = SimConfig(**raw)

    # The 300 m/s impact velocity comes from boundary_conditions.initial_velocity
    # in config.yaml, and any initial damage is seeded when the manager is built;
    # both are in place before the first step.
    manager = UnifiedSimManager(config=config)
    manager.run()


if __name__ == "__main__":
    main()
