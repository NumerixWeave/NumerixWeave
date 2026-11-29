"""Application-level backend portability: tifft small-strain anisotropic FFT.

The smallest live ``UnifiedSimManager`` deck that exercises the registered
``AssociativeAnisotropicPlasticity`` + ``Hill48Criterion`` block through the
tifft small-strain FFT-Galerkin / Newton-Krylov path: a 4x4x4 periodic grid,
two phases carrying the SAME Hill48 material under two different orientations
(application-owned rotate-in/rotate-out), and two strain-controlled load
increments that drive both phases plastic.

Each (dtype, arch) cell runs the full manager solve and is compared with the
CPU-f64 solve computed earlier in this process (fresh ``ti.reset`` +
``ti.init(arch=cpu)``) on

* the homogenized (volume-averaged) stress after every increment,
* the per-voxel stress field after every increment,
* the per-voxel equivalent plastic strain after the last increment,

with the predicate ``|cand - ref| <= rtol |ref| + rtol max|ref|``,
``rtol = 1e-10`` (f64) / ``1e-5`` (f32).  Wall time and Newton statistics are
recorded as JSON evidence in ``<evidence dir>/<arch>_<dtype>.json`` under the
key ``tifft_small_strain_hill48_two_orientations``.  The evidence directory is
the test's ``tmp_path`` unless ``NW_BACKEND_EVIDENCE_DIR`` names one
(``none``/``off``/``0``/empty disables recording).

Certified fields: f64 asserts all three fields at ``1e-10``.  f32 is certified
on the stress fields only (``stress_field`` and ``homogenized_stress``) at the
``1e-5`` predicate; ``peeq_field`` at f32 is a MEASURED, UNCERTIFIED quantity:
its error is computed and recorded in the evidence (``certification:
"measured, not certified at f32"``) but not asserted.  The converged flags are
asserted for every dtype.

f32 cells run the constitutive (material-point) Newton at the certified f32
recipe ``rel_tol = 5e-6``, ``abs_tol = 5e-7``, passed through the deck's
``Behaviour.options``; the shipped f32 default ``rel_tol = 1e-5`` is not
certified.  f64 cells keep the shipped defaults.  The requested and effective
tolerances are recorded per cell.

Taichi ``fast_math``: cells run Taichi's default ``fast_math=True``.
``NW_BACKEND_FAST_MATH`` selects the candidate cells to collect: ``1``
(default) only the fast_math=True cells, ``0`` only fast_math=False cells,
``both`` both.  fast_math=False cells carry the id suffix ``-fast_math_false``
and record under the key
``tifft_small_strain_hill48_two_orientations_fast_math_false``, so they never
overwrite a fast_math=True cell.  The CPU-f64 reference always runs with
fast_math=True, whatever the knob says.

Backend selection mirrors the ticonstit backend-portability module: ``TI_ARCH``
is popped at import (Taichi 1.7.4 would otherwise force every ``ti.init`` --
including the tifft conftest's per-test CPU re-init and the CPU reference --
onto that arch) and restricts the matrix.  The tifft conftest re-inits CPU-f64
around every test, so each cell owns its own ``ti.reset`` / ``ti.init`` inside
the test body and switching backends in one process is safe.  Metal is
compile-smoke-only and does not run the application solve.

Cluster command (one backend per process is NOT required)::

    TI_ARCH=cuda python -m pytest apps/tifft/tests/integration/backends/\
test_anisotropic_backend_portability.py -p no:cacheprovider -o addopts="" -q -rA
"""

import gc
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pytest

_REQUESTED_ARCH = os.environ.pop("TI_ARCH", None)

import taichi as ti

from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager

_RTOL = {"f64": 1.0e-10, "f32": 1.0e-5}
# Fields asserted at _RTOL per dtype.  A compared field outside this set is
# measured and recorded, never asserted.
_CERTIFIED_FIELDS = {
    "f64": ("homogenized_stress", "stress_field", "peeq_field"),
    "f32": ("homogenized_stress", "stress_field"),
}
_UNCERTIFIED_NOTE = "measured, not certified at {dtype}"
# Newton-Krylov targets: tight enough that the converged fields sit well
# below the comparison tolerance of the dtype (not a comparison tolerance).
_SOLVER_TOL = {"f64": (1.0e-13, 1.0e-14), "f32": (1.0e-6, 1.0e-8)}
# Constitutive (material-point) Newton tolerances: the certified f32 recipe
# (the ticonstit module's _F32_CERTIFIED_REL_TOL with abs_tol = 0.1 * rel_tol).
# f64 keeps the shipped block defaults (no override).
_CONSTITUTIVE_NEWTON = {"f64": None, "f32": {"rel_tol": 5.0e-6, "abs_tol": 5.0e-7}}
_TI_ARCH = {"cpu": ti.cpu, "cuda": ti.cuda, "metal": ti.metal}
_TI_FP = {"f64": ti.f64, "f32": ti.f32}
_TORCH_DEVICE = {"cpu": "cpu", "cuda": "cuda"}
# Production default optimizer (tifft's own suites run it).  The bounded
# ticonstit lane (advanced_optimization=False, cfg_optimization=False)
# aborts the process here: Taichi 1.7.4 LLVM verifyFunction fails ("Instruction
# does not dominate all uses") while compiling SimManager._apply_macro_strain.
# Cache off: each cell records a wall time that includes the cold compile.
_LANE = {"offline_cache": False}
_KEY = "tifft_small_strain_hill48_two_orientations"

_DIMS = (4, 4, 4)
_ELASTIC = {"K": 10_000.0, "G": 5_000.0}
_PLASTIC = {"sigma0": 100.0, "K": 200.0, "n": 0.2, "p0": 0.001}
_HILL = {"F": 0.7, "G": 0.45, "H": 0.6, "L": 1.4, "M": 1.2, "N": 1.6}
_R_A = {"input_form": "axis_angle", "axis": [0.0, 0.0, 1.0], "angle": 0.37}
_R_B = {"input_form": "axis_angle", "axis": [1.0, -2.0, 0.5], "angle": 0.7}
_TARGET = {
    "eps_xx": 0.018,
    "eps_yy": -0.003,
    "eps_zz": 0.001,
    "eps_xy": 0.007,
    "eps_yz": -0.002,
    "eps_zx": 0.004,
}


def _phases():
    index = np.indices(_DIMS).sum(axis=0)
    phases = (index % 2).astype(np.int32)
    phases[0, 0, :] = 1  # break the checkerboard symmetry
    return phases


def _fast_math_modes():
    """Candidate fast_math values selected by ``NW_BACKEND_FAST_MATH`` (default: on only)."""

    raw = os.environ.get("NW_BACKEND_FAST_MATH", "1").strip().lower()
    modes = {"1": (True,), "0": (False,), "both": (True, False)}
    if raw not in modes:
        raise ValueError(f"NW_BACKEND_FAST_MATH={raw!r}: expected one of {sorted(modes)}")
    return modes[raw]


def _cell_key(fast_math):
    return _KEY if fast_math else f"{_KEY}_fast_math_false"


def _config(dtype, arch, tmp_path):
    phase_path = tmp_path / "phases.npz"
    np.savez(phase_path, phase=_phases())
    rtol, atol = _SOLVER_TOL[dtype]
    material = {"type": "PowerLawSimp", "Elastic": _ELASTIC, "Plastic": _PLASTIC}
    if _CONSTITUTIVE_NEWTON[dtype] is not None:
        material["Behaviour"] = {
            "model": "AssociativeAnisotropicPlasticity",
            "options": dict(_CONSTITUTIVE_NEWTON[dtype]),
        }
    hill = {"model": "hill48", "params": _HILL}
    return SimConfig.model_validate(
        {
            "version": "1.0",
            "name": f"backend_portability_{arch}_{dtype}",
            "grid": {"dims": list(_DIMS), "spacing": 0.25, "dim": 3, "periodic": True},
            "physics": {
                "mechanics": {
                    "enabled": True,
                    "formulation": "small_strain",
                    "analysis_type": "quasi_static",
                },
                "damage": {"enabled": False, "model": "none"},
            },
            "materials": [
                {**material, "id": 0, "Criterion": hill, "orientation": {"palette": [_R_A]}},
                {**material, "id": 1, "Criterion": hill, "orientation": {"palette": [_R_B]}},
            ],
            "microstructure": {"type": "voxel_file", "params": {"path": str(phase_path)}},
            "loading": {
                "control": "strain",
                # Linear ramp: half the target after increment 1, all of it
                # after increment 2 (a constant value would be applied whole
                # on the first increment and leave the second one idle).
                "components": [
                    {
                        "field": k,
                        "value": {
                            "type": "ramp",
                            "start": 0.0,
                            "end": v,
                            "t_start": 0.0,
                            "t_end": 0.5,
                        },
                    }
                    for k, v in _TARGET.items()
                ],
            },
            "solver": {
                "time": {"total": 0.5, "n_steps": 2, "dt": 0.25},
                "fft": {"backend": "pytorch", "scheme": "standard"},
                "mechanical": {
                    "type": "newton_krylov",
                    "linear_solver": "cg",
                    "preconditioner": "none",
                    "rtol": rtol,
                    "atol": atol,
                    "maxiter": 100,
                },
            },
            "output": {
                "directory": str(tmp_path / "output"),
                "format": "npz",
                "fields": ["stress", "strain"],
                "frequency": 1,
            },
            "optimization": {"ti_type": dtype, "torch_device": _TORCH_DEVICE[arch]},
        }
    )


def _init_runtime(arch, dtype, fast_math=True):
    gc.collect()
    ti.reset()
    ti.init(
        arch=_TI_ARCH[arch],
        default_fp=_TI_FP[dtype],
        fast_math=fast_math,
        log_level=ti.WARN,
        **_LANE,
    )
    cfg = ti.lang.impl.current_cfg()
    if cfg.arch != _TI_ARCH[arch]:
        return f"Taichi fell back to {cfg.arch}: the {arch} backend is unavailable"
    return None


def _restore_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _constitutive_newton(manager, dtype):
    """Requested and effective constitutive Newton tolerances per material."""

    effective = {
        str(mid): {
            attr: (float(getattr(model, attr)) if hasattr(model, attr) else None)
            for attr in ("rel_tol", "abs_tol", "max_iter")
        }
        for mid, model in sorted(manager.materials.items())
    }
    return {"requested": _CONSTITUTIVE_NEWTON[dtype], "effective": effective}


def _solve(arch, dtype, tmp_path, fast_math=True):
    """Run the manager solve; return per-step fields and evidence metrics."""

    unavailable = _init_runtime(arch, dtype, fast_math=fast_math)
    if unavailable is not None:
        return None, {"unavailable": unavailable}
    config = _config(dtype, arch, tmp_path)
    started = time.perf_counter()
    manager = UnifiedSimManager(config=config)
    constructed = time.perf_counter() - started
    results = manager.run()
    ti.sync()
    wall = time.perf_counter() - started
    sim_data = manager._bridge.sim_data
    files = sorted((tmp_path / "output").rglob("*.npz"))
    steps = []
    for path in files:
        with np.load(path) as payload:
            if "stress" in payload:
                steps.append(np.asarray(payload["stress"], dtype=np.float64))
    mech = [result.diagnostics["mech"] for result in results]
    record = {
        "stress_field": np.asarray(steps),
        "homogenized_stress": np.asarray(steps).mean(axis=(1, 2, 3)),
        "peeq_field": np.asarray(sim_data.peeq_t.to_numpy(), dtype=np.float64),
        "converged": np.asarray([1.0 if m["converged"] else 0.0 for m in mech]),
    }
    metrics = {
        "lane": {
            "arch": arch,
            "default_fp": dtype,
            **_LANE,
            "advanced_optimization": bool(ti.lang.impl.current_cfg().advanced_optimization),
            "cfg_optimization": bool(ti.lang.impl.current_cfg().cfg_optimization),
            "fast_math": bool(ti.lang.impl.current_cfg().fast_math),
        },
        "solver_rtol_atol": _SOLVER_TOL[dtype],
        "constitutive_newton": _constitutive_newton(manager, dtype),
        "manager_construction_s": constructed,
        "wall_s": wall,
        "steps": len(results),
        "output_files": len(files),
        "newton_iterations": [int(m["newton_iterations"]) for m in mech],
        "residual": [float(m["residual"]) for m in mech],
        "max_peeq": float(np.max(record["peeq_field"])),
        "plastic_voxels": int(np.count_nonzero(record["peeq_field"] > 0.0)),
    }
    return record, metrics


def _compare(candidate, reference, dtype):
    rtol = _RTOL[dtype]
    report, violations = {}, []
    for key, ref in reference.items():
        cand = candidate[key]
        if cand.shape != ref.shape:
            violations.append(f"{key}: shape {cand.shape} != {ref.shape}")
            continue
        diff = np.abs(cand - ref)
        if key == "converged":
            if np.any(diff != 0.0):
                violations.append(f"converged {cand.tolist()} != {ref.tolist()}")
            continue
        scale = float(np.max(np.abs(ref)))
        allowed = rtol * np.abs(ref) + rtol * scale
        within = bool(np.all(diff <= allowed))
        certified = key in _CERTIFIED_FIELDS[dtype]
        report[key] = {
            "rtol": rtol,
            "scale": scale,
            "max_abs_diff": float(np.max(diff)),
            "max_scaled_error": float(np.max(diff) / scale),
            "bitwise_equal": bool(np.array_equal(cand, ref)),
            "certification": "certified" if certified else _UNCERTIFIED_NOTE.format(dtype=dtype),
            "within_rtol": within,
        }
        if not certified:
            continue
        if not within:
            violations.append(
                f"{key}: max|diff|={np.max(diff):.3e} scaled={np.max(diff) / scale:.3e} "
                f"> rtol={rtol:.0e}"
            )
    return report, violations


def _record(arch, dtype, payload, default_dir, key=_KEY):
    raw = os.environ.get("NW_BACKEND_EVIDENCE_DIR")
    if raw is not None and raw.strip().lower() in ("", "none", "0", "off"):
        return
    directory = Path(raw) if raw else Path(default_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{arch}_{dtype}.json"
    data = {"schema": "backend_portability/v1", "cells": {}}
    if path.is_file():
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            pass
    data.setdefault("cells", {})[key] = json.loads(json.dumps(payload, default=float))
    data.setdefault("host", {}).update(
        {
            "node": platform.node(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "ti_arch_env": _REQUESTED_ARCH,
        }
    )
    data["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


_REFERENCE = {}


@pytest.fixture(scope="module")
def cpu_f64_reference(tmp_path_factory):
    if "record" not in _REFERENCE:
        try:
            record, metrics = _solve(
                "cpu", "f64", tmp_path_factory.mktemp("cpu_f64_ref"), fast_math=True
            )
        finally:
            _restore_cpu_runtime()
        _REFERENCE.update(record=record, metrics=metrics)
    return _REFERENCE


def _selected_arch():
    if _REQUESTED_ARCH is None:
        return None
    name = _REQUESTED_ARCH.strip().lower()
    return "cpu" if name in ("cpu", "x64", "arm64") else name


def _cell_params():
    params = []
    for fast_math in _fast_math_modes():
        suffix = "" if fast_math else "-fast_math_false"
        for arch in ("cpu", "cuda", "metal"):
            for dtype in ("f64", "f32"):
                params.append(pytest.param(dtype, arch, fast_math, id=f"{dtype}-{arch}{suffix}"))
    return params


@pytest.mark.parametrize(("dtype", "arch", "fast_math"), _cell_params())
def test_tifft_anisotropic_fft_solve_is_backend_portable(
    dtype, arch, fast_math, tmp_path, cpu_f64_reference
):
    selected = _selected_arch()
    if selected is not None and arch != selected:
        pytest.skip(f"deselected: TI_ARCH={_REQUESTED_ARCH} certifies {selected} only")
    if arch == "metal":
        pytest.skip("metal is compile-smoke only; the application FFT solve is not run on metal")
    reference = cpu_f64_reference["record"]
    assert reference["stress_field"].shape[0] == 2, "two load increments expected"
    assert np.all(reference["converged"] == 1.0)
    assert cpu_f64_reference["metrics"]["plastic_voxels"] == int(np.prod(_DIMS))
    assert all(n >= 1 for n in cpu_f64_reference["metrics"]["newton_iterations"]), (
        "both load increments must do Newton work"
    )

    payload = {"status": "running", "reference_metrics": cpu_f64_reference["metrics"]}
    violations = []
    try:
        record, metrics = _solve(arch, dtype, tmp_path, fast_math=fast_math)
        if record is None:
            pytest.skip(metrics["unavailable"])
        payload["metrics"] = metrics
        report, violations = _compare(record, reference, dtype)
        payload["comparison"] = report
        payload["certified_fields"] = list(_CERTIFIED_FIELDS[dtype])
        payload["uncertified"] = {
            key: _UNCERTIFIED_NOTE.format(dtype=dtype)
            for key in report
            if key not in _CERTIFIED_FIELDS[dtype]
        }
        payload["violations"] = violations
        payload["status"] = "fail" if violations else "pass"
    except pytest.skip.Exception:
        payload = None
        raise
    except BaseException as exc:
        payload["status"] = "fail"
        payload["failure"] = f"{type(exc).__name__}: {exc}"
        payload["traceback"] = traceback.format_exc(limit=8)
        raise
    finally:
        if payload is not None:
            _record(arch, dtype, payload, tmp_path / "evidence", key=_cell_key(fast_math))
        _restore_cpu_runtime()
    print(
        "[tifft backend portability]",
        arch,
        dtype,
        f"fast_math={fast_math}",
        metrics["wall_s"],
        report,
    )
    assert not violations, "; ".join(violations)


def test_tifft_comparison_detects_orientation_and_shear_errors(cpu_f64_reference):
    """Stress mutants must fail the f32 stress-only predicate.

    The f32 cell certifies the stress fields only (``peeq_field`` is measured,
    not certified), so every mutant is a stress-field mutant with ``peeq_field``
    left exact, and the detection must come from a certified stress key.  A
    peeq-only mutant shows the split: f64 rejects it, f32 records it without
    asserting.
    """

    reference = cpu_f64_reference["record"]
    field = reference["stress_field"]
    shear_half = field.copy()
    for i, j in ((0, 1), (0, 2), (1, 2)):
        shear_half[..., i, j] *= 0.5
        shear_half[..., j, i] *= 0.5
    # One-voxel shift of the field: on the (near-)checkerboard phase map this
    # hands each voxel its neighbour's orientation response.
    shifted = np.roll(field, 1, axis=1)
    for label, mutant in (("shear_half", shear_half), ("orientation_shift", shifted)):
        candidate = dict(reference)
        candidate["stress_field"] = mutant
        candidate["homogenized_stress"] = mutant.mean(axis=(1, 2, 3))
        _, violations = _compare(candidate, reference, "f32")
        assert violations, f"mutant {label} was not detected"
        assert any(v.startswith("stress_field:") for v in violations), violations
        assert not any(v.startswith("peeq_field:") for v in violations), violations

    peeq_only = dict(reference)
    peeq_only["peeq_field"] = reference["peeq_field"] * 1.01
    report_f32, violations_f32 = _compare(peeq_only, reference, "f32")
    _, violations_f64 = _compare(peeq_only, reference, "f64")
    assert any(v.startswith("peeq_field:") for v in violations_f64), violations_f64
    assert not violations_f32, violations_f32
    assert report_f32["peeq_field"]["certification"] == "measured, not certified at f32"
    assert report_f32["peeq_field"]["within_rtol"] is False
