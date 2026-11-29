"""Step-1 runtime regression test for demos 10-13.

Unlike ``test_demo_smoke.py`` (phase-1/2 only), this test drives each demo
all the way through ``manager.run()`` for exactly one time step. It is
parametrized over the four demos (10-13); each must complete the step.

Every demo starts from ``reset_taichi``, which collects the previous demo's
objects before ``ti.reset()``; without it demo 13 segfaulted after 10-12 (#961).

Usage:
    # Run as pytest:
    uv run pytest examples/tests/test_demos_10_13_step1.py -v

    # Run as standalone script (verbose per-sim report):
    uv run python examples/tests/test_demos_10_13_step1.py
"""

from __future__ import annotations

import gc
import sys
import tempfile
import traceback
import weakref
from dataclasses import dataclass
from pathlib import Path

import meshio
import numpy as np
import pytest
import yaml

# ---------------------------------------------------------------------------
# Mock mesh construction
# ---------------------------------------------------------------------------


def create_mock_hex8_mesh(path: Path) -> Path:
    """Build a 2x2x2 HEX8 unit cube with every point_set referenced by sims 10-13.

    Nodes: 27, elements: 8. Point sets cover all BC regions used by the four
    demos (``sym_x/y/z``, ``bottom``, ``top``, ``top_face``, ``impact_face``,
    ``free_face``) plus ``outer_surface`` (all boundary nodes) for sim 11's
    radiation BC attachment path.
    """
    nx = ny = nz = 2
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    zs = np.linspace(0.0, 1.0, nz + 1)
    nodes = np.array([[x, y, z] for z in zs for y in ys for x in xs])

    hexes: list[list[int]] = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                n0 = i + j * (nx + 1) + k * (nx + 1) * (ny + 1)
                n1 = n0 + 1
                n2 = n0 + (nx + 1) + 1
                n3 = n0 + (nx + 1)
                n4 = n0 + (nx + 1) * (ny + 1)
                n5 = n4 + 1
                n6 = n4 + (nx + 1) + 1
                n7 = n4 + (nx + 1)
                hexes.append([n0, n1, n2, n3, n4, n5, n6, n7])
    hexes_arr = np.array(hexes, dtype=np.int64)

    tol = 1e-10
    X, Y, Z = nodes[:, 0], nodes[:, 1], nodes[:, 2]
    point_sets = {
        "sym_x": np.where(tol > X)[0].astype(np.int32),
        "sym_y": np.where(tol > Y)[0].astype(np.int32),
        "sym_z": np.where(tol > Z)[0].astype(np.int32),
        "bottom": np.where(tol > Z)[0].astype(np.int32),
        "top": np.where(1.0 - tol < Z)[0].astype(np.int32),
        "top_face": np.where(1.0 - tol < Z)[0].astype(np.int32),
        "impact_face": np.where(tol > Z)[0].astype(np.int32),
        "free_face": np.where(1.0 - tol < Z)[0].astype(np.int32),
        "outer_surface": np.where(
            (tol > X) | (1.0 - tol < X) | (tol > Y) | (1.0 - tol < Y) | (tol > Z) | (1.0 - tol < Z)
        )[0].astype(np.int32),
    }

    # Tag every element with physical region "0" so the P3-2 mat_phys_id
    # builder (landed after the DomainManager wiring task) can assign
    # materials whose config says ``regions: [0]`` — the convention the
    # demo 10/11/12/13 configs use.  Without this, every element reads as
    # "unassigned" and ``ComponentFactory`` aborts before any integrator
    # can run.
    cell_sets = {"0": [np.arange(hexes_arr.shape[0], dtype=np.int32)]}

    mesh = meshio.Mesh(
        points=nodes,
        cells=[("hexahedron", hexes_arr)],
        point_sets=point_sets,
        cell_sets=cell_sets,
    )
    mesh_path = path / "mock_hex8.inp"
    mesh.write(str(mesh_path))
    return mesh_path


# ---------------------------------------------------------------------------
# Config patching
# ---------------------------------------------------------------------------


def patch_config_for_step1(raw: dict, mesh_path: Path) -> dict:
    """Point the config at the mock mesh and force exactly 1 time step."""
    raw = dict(raw)
    raw["mesh"] = dict(raw["mesh"])
    raw["mesh"]["file"] = str(mesh_path)
    raw["mesh"]["scale_factor"] = 1.0

    raw["solver"] = dict(raw["solver"])
    raw["solver"]["time"] = dict(raw["solver"]["time"])
    time_cfg = raw["solver"]["time"]
    time_cfg["n_steps"] = 1
    if isinstance(time_cfg.get("dt"), (int, float)):
        time_cfg["total"] = float(time_cfg["dt"])
    elif time_cfg.get("dt") == "auto":
        time_cfg["total"] = 1.0e-7
    else:
        total = time_cfg.get("total", 1.0)
        time_cfg["total"] = total
        time_cfg["dt"] = total

    # Cap Newton and stagger iterations so step-1 tests finish in seconds,
    # not minutes.  The test checks that the pipeline *runs*, not that the
    # solver converges to a tight tolerance.
    if "mechanical" in raw["solver"]:
        raw["solver"]["mechanical"] = dict(raw["solver"]["mechanical"])
        raw["solver"]["mechanical"]["maxiter"] = 20
    if "damage" in raw["solver"]:
        raw["solver"]["damage"] = dict(raw["solver"]["damage"])
        raw["solver"]["damage"]["max_stagger"] = 2

    if "output" in raw:
        raw["output"] = dict(raw["output"])
        raw["output"]["frequency"] = 1_000_000  # effectively "never"
    return raw


# ---------------------------------------------------------------------------
# Per-case runner
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    case: str
    phase: str
    strategy: str | None
    nelm: int | None
    nnodes: int | None
    step_ok: bool
    error: str | None
    traceback: str | None


def run_demo_one_step(case_name: str, config_path: Path, mesh_path: Path) -> RunResult:
    """Load, patch, construct, and step a single demo once.

    Returns a RunResult with the furthest phase reached and any error. Never
    raises — always returns a populated RunResult so tests can inspect it.
    """
    import taichi as ti  # noqa: F401 (used via manager kernels)

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    result = RunResult(
        case=case_name,
        phase="init",
        strategy=None,
        nelm=None,
        nnodes=None,
        step_ok=False,
        error=None,
        traceback=None,
    )

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        raw = patch_config_for_step1(raw, mesh_path)
        result.phase = "simconfig"
        config = SimConfig(**raw)

        result.phase = "manager_init"
        manager = UnifiedSimManager(config=config)
        result.strategy = type(manager.strategy).__name__
        result.nelm = int(manager.NELM)
        result.nnodes = int(manager.Nnodes)

        result.phase = "manager_run"
        manager.run()
        result.step_ok = True
        result.phase = "done"
    except Exception as e:
        result.error = f"{type(e).__name__}: {e}"
        result.traceback = traceback.format_exc()
    return result


def reset_taichi(default_fp) -> None:
    """Free the previous demo's objects, then ``ti.reset()`` + ``ti.init()`` for the next one.

    Each demo leaves its manager, fields and solvers in reference cycles. Unless they are
    collected while their program is still alive, the cyclic collector frees them in the
    middle of the next demo's run and corrupts the new program (segfaults in demo 13's
    kernels, issue #961). See lesson L507.
    """
    import taichi as ti

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=default_fp, offline_cache=False, log_level=ti.WARN)


# ---------------------------------------------------------------------------
# Pytest parametrization
# ---------------------------------------------------------------------------


# (case_name, default_fp)
_DEMO_CASES = [
    ("10_qs_tl_powerlaw_plastic", "f64"),
    ("11_impdyn_tl_evp_thermorad", "f64"),
    ("12_expdyn_tl_jc_coupled_pff", "f32"),
    ("13_qs_tl_powerlaw_volumetric_pff", "f64"),
]


@pytest.fixture(scope="module")
def mock_mesh_path():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield create_mock_hex8_mesh(Path(tmpdir))


@pytest.mark.parametrize("case_name,default_fp", _DEMO_CASES, ids=[c for c, _ in _DEMO_CASES])
def test_demo_reaches_step_one(case_name: str, default_fp: str, mock_mesh_path: Path):
    """Each demo should reach a successful first step."""
    import taichi as ti

    dtype = ti.f32 if default_fp == "f32" else ti.f64
    reset_taichi(dtype)

    demos_dir = Path(__file__).parent.parent / "demos"
    config_path = demos_dir / case_name / "config.yaml"
    assert config_path.exists(), f"missing config: {config_path}"

    result = run_demo_one_step(case_name, config_path, mock_mesh_path)

    assert result.step_ok, (
        f"\n--- {case_name} ---"
        f"\n  phase reached: {result.phase}"
        f"\n  strategy: {result.strategy}"
        f"\n  nelm/nnodes: {result.nelm}/{result.nnodes}"
        f"\n  error: {result.error}"
    )


def test_reset_taichi_frees_previous_program_objects_before_reset():
    """Cyclic garbage built on one program must die before ``ti.reset()`` (#961, L507)."""
    import taichi as ti
    from taichi.lang import impl

    reset_taichi(ti.f64)
    old_runtime = impl.get_runtime()
    freed_under = []

    class _Holder:
        pass

    holder = _Holder()
    holder.cycle = holder
    holder.field = ti.field(ti.f64, shape=4)
    weakref.finalize(holder, lambda: freed_under.append(impl.get_runtime() is old_runtime))
    del holder

    reset_taichi(ti.f64)
    assert freed_under == [True]


# ---------------------------------------------------------------------------
# Standalone script entry point (matches test_demo_smoke.py style)
# ---------------------------------------------------------------------------


def main():
    import taichi as ti

    demos_dir = Path(__file__).parent.parent / "demos"
    results: list[RunResult] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        mesh_path = create_mock_hex8_mesh(Path(tmpdir))
        print(f"Mock mesh: {mesh_path} (8 HEX8 elements, 27 nodes)")

        for case, fp in _DEMO_CASES:
            config_path = demos_dir / case / "config.yaml"
            if not config_path.exists():
                print(f"\n=== {case} ===\n  MISSING config.yaml")
                continue

            dtype = ti.f32 if fp == "f32" else ti.f64
            reset_taichi(dtype)

            print(f"\n=== {case} ===")
            result = run_demo_one_step(case, config_path, mesh_path)
            status = "PASS" if result.step_ok else "FAIL"
            print(f"  result:      {status}")
            print(f"  strategy:    {result.strategy}")
            print(f"  nelm/nnodes: {result.nelm}/{result.nnodes}")
            print(f"  phase:       {result.phase}")
            if result.error:
                print(f"  error:       {result.error}")
            results.append(result)

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    header = f"{'case':<38} {'strategy':<32} {'status':<6}"
    print(header)
    print("-" * len(header))
    for r in results:
        status = "PASS" if r.step_ok else "FAIL"
        strat = str(r.strategy) if r.strategy else "—"
        print(f"{r.case:<38} {strat:<32} {status:<6}")

    n_pass = sum(1 for r in results if r.step_ok)
    n_fail = sum(1 for r in results if not r.step_ok)
    print(f"\n{n_pass} pass / {n_fail} fail")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
