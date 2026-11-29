"""demo_RMT driver -- Johnson-Cook bar pulled at a constant nominal strain rate.

Why a custom driver: the YAML schema's InitialVelocityConfig.value is a
single float (constant per region), but the demo requires a spatially-
varying initial velocity v_x(x) = ε̇·(x - x_c) along the length. So we
construct UnifiedSimManager (no config sets initial_velocity), then
overwrite Velocity / Velocity0 node-wise with the linear ramp before
calling manager.run().

ε̇ is read from the YAML's own end-face velocity Dirichlet entries,
ε̇ = (v_x(end_x_pos) - v_x(end_x_neg)) / L, so the start ramp always
matches the prescribed end velocities (±45 m/s -> 7500 /s for every
shipped config). An optional ``demo_RMT.epsdot`` must agree with them.

Usage:
    uv run python run.py                                   # adiabatic (default)
    uv run python run.py config_thermal.yaml               # Fourier conduction
    uv run python run.py config_implicit.yaml              # implicit dynamics
    TI_BACKEND=cuda uv run python run.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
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


def _linear_velocity_profile(
    XYZ_m: np.ndarray, *, epsdot: float, L_m: float, x_c_m: float
) -> np.ndarray:
    """v_x(x) = epsdot · (x - x_c), zero in y and z. Match sim.Velocity shape."""
    v = np.zeros_like(XYZ_m, dtype=np.float64)
    v[:, 0] = epsdot * (XYZ_m[:, 0] - x_c_m)
    return v


def _end_face_rate(raw: dict, L_m: float) -> float:
    """Nominal strain rate (v_x(end_x_pos) - v_x(end_x_neg)) / L from the YAML's Dirichlet list.

    The start ramp must match the end-face velocities, otherwise the bar starts with a velocity
    jump at its ends; reading both from the same entries keeps them consistent.
    """
    ends = {}
    for bc in raw.get("boundary_conditions", {}).get("dirichlet", []):
        if bc.get("field") == "velocity" and "x" in bc.get("components", []):
            ends[bc.get("region")] = float(bc["value"])
    if not {"end_x_neg", "end_x_pos"} <= ends.keys():
        raise ValueError("demo_RMT needs x-velocity Dirichlet entries on end_x_neg and end_x_pos")
    return (ends["end_x_pos"] - ends["end_x_neg"]) / L_m


def main(config_path: Path | None = None) -> None:
    import taichi as ti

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
        config_path = Path(__file__).parent / "config_adiabatic.yaml"
    ensure_mesh(config_path)
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))

    # Pop the demo-side metadata block before SimConfig validation
    # (SimConfig has extra='forbid'). The block carries the kinematic
    # parameters that drive the linear v_x(x) initial condition: the
    # YAML schema's InitialVelocityConfig is scalar-only, so the spatial
    # profile is set numerically here in run.py.
    demo_meta = raw.pop("demo_RMT", {}) or {}
    config = SimConfig(**raw)

    manager = UnifiedSimManager(config=config)

    # ----- Linear initial v_x(x) injection -------------------------------
    # The mesh is in mm and the manager scales to metres at load time, so
    # the node coords on the live sim are in SI metres. The bar is centered
    # on its length midpoint x_c = L/2 (defaults to 6 mm = 6e-3 m for the
    # 12 mm bar); epsdot comes from the end-face velocity entries (see
    # _end_face_rate), so a strain-rate sweep only edits those two values.
    L_M = float(demo_meta.get("bar_length_m", 12.0e-3))
    X_C_M = float(demo_meta.get("bar_center_m", 0.5 * L_M))
    EPSDOT = _end_face_rate(raw, L_M)  # [1/s]
    if "epsdot" in demo_meta and not np.isclose(float(demo_meta["epsdot"]), EPSDOT):
        raise ValueError(
            f"demo_RMT.epsdot = {demo_meta['epsdot']} 1/s disagrees with the end-face "
            f"velocities, which give {EPSDOT} 1/s over L = {L_M} m"
        )

    # Pull node coordinates off the mesh. tifem stores them as `XYZnp` on
    # the Mesh attached to the components container.
    mesh = manager.components.mesh
    XYZnp = getattr(mesh, "XYZnp", None)
    if XYZnp is None:
        raise RuntimeError(
            "demo_RMT run.py: mesh has no XYZnp attribute -- check the "
            "tifem version / Mesh_base implementation."
        )
    XYZ_m = np.asarray(XYZnp, dtype=np.float64)
    nnodes = XYZ_m.shape[0]

    v0 = _linear_velocity_profile(XYZ_m, epsdot=EPSDOT, L_m=L_M, x_c_m=X_C_M)
    # UnifiedSimManager.__getattr__ proxies nodal field access directly
    # (Velocity / Velocity0 / Acceleration are registered NODAL VECTOR3
    # fields on the manager itself -- no `.sim` indirection).
    manager.Velocity.from_numpy(v0)
    manager.Velocity0.from_numpy(v0.copy())
    # Zero out acceleration so step 0 doesn't see a phantom dv/dt.
    if hasattr(manager, "Acceleration") and hasattr(manager.Acceleration, "from_numpy"):
        a0 = np.zeros_like(v0)
        manager.Acceleration.from_numpy(a0)

    print(
        f"[demo_RMT] linear v_x init applied to {nnodes:,} nodes: "
        f"v_x ∈ [{v0[:, 0].min():+.3f}, {v0[:, 0].max():+.3f}] m/s "
        f"(target ±{EPSDOT * L_M / 2:.1f} m/s)"
    )
    print(f"[demo_RMT] running config: {config.name}  ({config_path.name})")

    manager.run()
    ti.profiler.print_scoped_profiler_info()
    ti.profiler.print_kernel_profiler_info("trace")


if __name__ == "__main__":
    cfg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(cfg)
