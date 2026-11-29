"""Sim 2 driver: implicit dynamic TL EVP + thermo-mechanical coupling + radiation.

Radiation is NOT exposed in the YAML schema (see
``src/tifem/Sim_managers/factories/bc_factory.py`` — only displacement
Dirichlet and traction/body-force loads are wired from YAML). A
``RadiationBC`` object is instantiated here and attached to the thermal
FE operator's ``BCContext`` AFTER ``UnifiedSimManager`` has built its
component set.

The access path ``manager.components.fe_operators["thermal"]`` mirrors
``ComponentFactory.build`` in
``src/tifem/Sim_managers/factories/component_factory.py``. If the attribute
names drift, update the `_get_thermal_operator` helper below.

Usage:
    uv run python run.py
    TI_BACKEND=cuda uv run python run.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import yaml

GEN_ALL_MESHES = Path(__file__).resolve().parents[4] / "tools" / "gen_all_meshes.py"


def ensure_mesh(config_path: Path) -> Path | None:
    """Build the config's mesh with ``tools/gen_all_meshes.py`` if it is missing.

    The demo meshes are generated, not committed (``examples/meshes.json``).
    Returns the mesh path resolved against the config's folder (None when the
    config names no mesh). tifem reads a relative ``mesh.file`` against the
    working directory, so ``main`` passes this path on and the demo runs from
    any directory.
    """
    spec = importlib.util.spec_from_file_location("gen_all_meshes", GEN_ALL_MESHES)
    gen = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("gen_all_meshes", gen)
    spec.loader.exec_module(gen)
    return gen.ensure_for_config(Path(config_path))


# ------------------------- helpers ------------------------------------------


def _get_thermal_operator(manager: Any) -> Any:
    """Locate the thermal FE operator on a built UnifiedSimManager.

    Tries a few plausible access paths so the script keeps working if the
    ComponentSet surface changes.
    """
    components = getattr(manager, "components", None)
    if components is None:
        raise RuntimeError("Manager has no .components — UnifiedSimManager changed?")

    # Preferred: components.fe_operators["thermal"]
    for attr in ("fe_operators", "operators", "physics_operators"):
        ops = getattr(components, attr, None)
        if isinstance(ops, dict) and "thermal" in ops:
            return ops["thermal"]

    if hasattr(components, "thermal_operator"):
        return components.thermal_operator

    raise RuntimeError(
        "Could not locate the thermal operator on the manager. Inspect "
        "`manager.components` and adjust `_get_thermal_operator` accordingly."
    )


def _n_faces_on_surface(mesh: Any, name: str) -> int:
    """Count boundary faces belonging to a named surface on the mesh."""
    surfaces = getattr(mesh, "surfaces", None)
    if isinstance(surfaces, dict) and name in surfaces:
        faces = surfaces[name]
        shape = getattr(faces, "shape", None)
        if shape is not None and len(shape) >= 1:
            return int(shape[0])
    # Fallback: ask the mesh
    if hasattr(mesh, "get_faces_by_region"):
        arr = mesh.get_faces_by_region(name)
        if arr is not None:
            return int(arr.shape[0])
    raise RuntimeError(
        f"Surface '{name}' not found on mesh. Make sure your mesh file "
        f"defines a face group with that name."
    )


# ------------------------- driver -------------------------------------------


def main(config_path: Path | None = None) -> None:
    import taichi as ti

    from tifem.bc_loads import BCContext, RadiationBC
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    backend_name = os.environ.get("TI_BACKEND", "cpu").lower()
    backend = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "metal": ti.metal,
        "vulkan": ti.vulkan,
    }.get(backend_name, ti.cpu)
    ti.init(
        arch=backend,
        default_fp=ti.f64,
        log_level=ti.CRITICAL,
        fast_math=False,
        kernel_profiler=True,
        offline_cache=True,
    )

    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    mesh_path = ensure_mesh(config_path)
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if mesh_path is not None:
        raw["mesh"]["file"] = str(mesh_path)
    config = SimConfig(**raw)

    manager = UnifiedSimManager(config=config)

    # -------------------------------------------------------------------
    # Attach Stefan-Boltzmann radiation BC to the thermal operator.
    # Emissivity 0.8, ambient 293.15 K, view factor 1.0 (full hemisphere).
    # The surface name must match a face group in the mesh file.
    # -------------------------------------------------------------------
    mesh = manager.components.mesh
    thermal_op = _get_thermal_operator(manager)
    surface_name = "outer_surface"

    n_faces = _n_faces_on_surface(mesh, surface_name)
    rad_bc = RadiationBC(n_faces=n_faces, dtype=ti.f64)
    rad_bc.set_bc_from_surface(
        mesh,
        surface_name,
        emissivity=0.8,
        T_ambient=293.15,
        view_factor=1.0,
    )
    # Face areas from the reference node positions (the per-face default is 1 m^2).
    rad_bc.compute_face_areas(thermal_op.sim.position)

    # Merge into the existing thermal BCContext so any Dirichlet-T constraints
    # already built by the factory are preserved.
    existing: BCContext | None = getattr(thermal_op, "bc_context", None)
    if existing is None:
        thermal_op.bc_context = BCContext(loads=[rad_bc])
    else:
        loads = list(existing.loads) if existing.loads else []
        loads.append(rad_bc)
        thermal_op.bc_context = BCContext(
            constraints=existing.constraints,
            loads=loads,
        )

    manager.run()
    ti.profiler.print_scoped_profiler_info()
    # ti.profiler.print_kernel_profiler_info('trace')


if __name__ == "__main__":
    cfg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(cfg)
