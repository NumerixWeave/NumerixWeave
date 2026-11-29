"""Backend portability certification for the anisotropic-plasticity block.

Certification matrix: four registered behaviours x {f64, f32} x {cpu, cuda, metal}.

* ``hill48``  -- ``AssociativeAnisotropicPlasticity`` + ``Hill48Criterion``,
  small strain, substep policy ``(max_substeps=4, cut_factor=2)``;
* ``yld2004`` -- ``AssociativeAnisotropicPlasticity`` + ``Yld2004Criterion``
  (production derivative backend), small strain;
* ``nixon``   -- ``AssociativeAnisotropicPlasticity`` + ``NixonCriterion`` +
  ``NixonRateHardening`` (knot splitting active: the path crosses peeq 0.02);
* ``hencky_hill48`` -- ``HenckyAssociativePlasticity`` + ``Hill48Criterion``,
  finite strain, PK1 diagnostics entry.

Every behaviour is constructed through the real registry seams
(``build_evp_behaviour`` / ``build_finite_strain_behaviour``).  Each cell
drives a fixed 12-increment mixed-mode path (load, non-proportional shear,
elastic unload, reverse load) through one compiled ``update_with_tangent`` (or
``eval_pk1_state_diagnostics``) kernel and records every device output.  The
small-strain rows go through the constitutive harness
(:class:`constitutive_harness.harness.MaterialPointDriver`) with a batched
adapter that honours the harness ``integrate`` protocol; the finite-strain row
is F-driven, which the Voigt-increment harness does not express, so it uses an
explicit F-history loop with the same record format.

Comparison: each candidate trajectory is compared with the CPU-f64 trajectory
computed earlier IN THIS PROCESS (fresh ``ti.reset`` + ``ti.init(arch=cpu)``).
Tolerances are fixed, never widened per cell::

    |cand - ref| <= rtol * |ref| + rtol * max|ref|     (per quantity)
    rtol = 1e-10 (f64 vs f64)   rtol = 1e-5 (f32 vs f64)

Converged flags must match exactly; for f64 cells the Newton iteration and
substep counts must match exactly as well.  f32 iteration counts are recorded
but not asserted.

f32 certification class: f32 state
quantities keep the 1e-5 gate but only with the block's f32 Newton tolerance
tightened to the required recipe ``_F32_CERTIFIED_REL_TOL`` (the shipped f32
default 1e-5 is not certified; ``test_f32_state_tolerance_sweep`` measures
every candidate); the f32 tangent is certified at a gate derived from the
production finite-difference Hessian step and f32 eps
(``_derived_tangent_gate``); Hencky f32 is unsupported (strict xfail).
The CPU-f64 reference itself is anchored to independent oracles
(``_helpers/oracles`` for Yld2004 and Nixon, ``_helpers/aniso_sym_ref`` Hill
metric and ``HillReferenceHencky`` for Hill/Hencky).

Taichi lane (recorded per cell): ``offline_cache=False`` (honest cold compile),
``advanced_optimization=False`` and ``cfg_optimization=False`` (the bounded
compile lane used by the integrated Yld/Nixon certifications and the
Hencky CFG workaround, see lesson L126 and #889), and
Taichi's production default ``fast_math=True``.  ``test_f32_fast_math_off_delta``
additionally records the ``fast_math=False`` f32 delta for Hill48
(Kahan/reassociation risk, see lesson L361).

``BACKEND_PORTABILITY_FAST_MATH`` selects which certification cells are collected: ``1``
(default) only the ``fast_math=True`` cells, ``0`` only ``fast_math=False``
cells, ``both`` both.  A ``fast_math=False`` cell has the id suffix
``-fast_math_false`` (e.g. ``nixon-f32-cuda-fast_math_false``) and records under
the evidence key ``<behaviour>_cell_fast_math_false``, so it never overwrites the
``fast_math=True`` cell (or the Hill48 delta key ``hill48_fast_math_false``).
The CPU-f64 references always run with ``fast_math=True``, whatever the knob.

Backend selection: ``TI_ARCH`` (``cpu`` | ``cuda`` | ``metal``) restricts the
matrix to one backend.  Taichi 1.7.4 itself reads ``TI_ARCH`` inside every
``ti.init`` and would silently move the CPU reference onto the GPU (and
rejects the name ``cpu``), so this module pops the variable at import time and
applies the selection itself.  Unset means: cpu plus every backend the host
actually provides.  Metal cells are compile smoke only (one compile and one
plastic material-point step per behaviour).  A backend that is unavailable, or
a dtype the backend cannot express, SKIPs with the exact probe text.

Evidence: per-cell metrics are merged into
``$BACKEND_PORTABILITY_EVIDENCE_DIR/<arch>_<dtype>.json`` (default: a pytest
temporary directory; ``BACKEND_PORTABILITY_EVIDENCE_DIR=none`` disables writing).
"""

import gc
import json
import os
import platform
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_REQUESTED_ARCH = os.environ.pop("TI_ARCH", None)

import taichi as ti
from _helpers.aniso_sym_ref import (
    HillReferenceHencky,
    hill_flow_direction,
    hill_P_tensor,
    hill_sigma_eq,
)
from _helpers.anisotropic_behaviour_helpers import (
    _C_RAW,
    _LinearHardening,
    _StressModel,
)
from _helpers.criterion_rows import criterion_row
from _helpers.oracles import nixon_reference as nixon_ref
from _helpers.oracles import yld2004_reference as yld_ref
from constitutive_harness.harness import MaterialPointDriver

from ticonstit.bricks.anisotropic_plasticity import convergence_tolerance_floor
from ticonstit.bricks.behaviour_factory import (
    build_evp_behaviour,
    build_finite_strain_behaviour,
)
from ticonstit.bricks.hencky_anisotropic import HenckyAssociativePlasticityBlock
from ticonstit.criteria import (
    Hill48Criterion,
    NixonCriterion,
    NixonParams,
    Yld2004Criterion,
    Yld2004Params,
)
from ticonstit.criteria import nixon_j2j3 as _nixon_criterion_module
from ticonstit.criteria import yld2004 as _yld2004_criterion_module
from ticonstit.Stress_models import NixonRateHardening

# ---------------------------------------------------------------------------
# Matrix definition and fixed tolerances
# ---------------------------------------------------------------------------
_BEHAVIOURS = ("hill48", "yld2004", "nixon", "hencky_hill48")
_DTYPES = ("f64", "f32")
_ARCHS = ("cpu", "cuda", "metal")
_SMOKE_ONLY_ARCHS = frozenset({"metal"})
_RTOL = {"f64": 1.0e-10, "f32": 1.0e-5}
# f32 certification class.  State quantities keep the 1e-5 gate but are certified only with
# the block's f32 Newton tolerance tightened to _F32_CERTIFIED_REL_TOL (abs_tol
# scaled by the shipped abs/rel ratio, max_iter and substep policy as shipped);
# the shipped f32 default rel_tol=1e-5 is NOT certified.  The f32 tangent is
# certified at a gate derived from the finite-difference Hessian step and f32
# eps (_derived_tangent_gate), never at 1e-5 by reuse.
_F32_SHIPPED_REL_TOL = 1.0e-5
_F32_ABS_PER_REL = 0.1  # shipped f32 abs_tol / rel_tol = 1e-6 / 1e-5
_F32_SWEEP_REL_TOL = (1.0e-5, 5.0e-6, 2.0e-6, 1.0e-6, 5.0e-7)
_F32_CERTIFIED_REL_TOL = 5.0e-6  # loosest swept value passing the state gate (Hill48, Nixon)
_SWEEP_BEHAVIOURS = ("hill48", "yld2004", "nixon")
_TANGENT_KEYS = ("tangent",)
_U32 = float(np.finfo(np.float32).eps) / 2.0  # f32 unit roundoff 2**-24
# Production f32 central-difference Hessian steps (read, not copied):
# h_j = r * max(S, |sigma_j|) + a,  S = max(|sigma|_inf, |q|, sigma_ref).
_FD_STEP = {
    "yld2004": (
        _yld2004_criterion_module._F32_RELATIVE_STEP,
        _yld2004_criterion_module._F32_ABSOLUTE_STEP_MPA,
    ),
    "nixon": (
        _nixon_criterion_module._F32_STRESS_RELATIVE_STEP,
        _nixon_criterion_module._F32_STRESS_ABSOLUTE_STEP_MPA,
    ),
}
# Oracle anchor: 100x the f64 default Newton rel_tol (1e-10) of both blocks.
_ANCHOR_TOL = 1.0e-8
_N_STEPS = 12
_SMOKE_STEPS = 4
_THROUGHPUT_POINTS = {"cpu": 16384, "cuda": 65536, "metal": 1}
_THROUGHPUT_REPEATS = 5
_OPCOST_POINTS = {"cpu": 65536, "cuda": 262144, "metal": 1}
_OPCOST_REPEATS = 5
_ISSUE_751 = (
    "#751 Metal 'cannot extract entry point function' did not reproduce for "
    "Yld2004 under the bounded compile lane on 2026-10-07; strict again once "
    "re-tested under Taichi's default optimizer and for Yld2011"
)
_HENCKY_F32 = "Hencky f32 unsupported: f64-only R4/tensor_spectral kernels"
_LANE = {
    "offline_cache": False,  # cache off: each cell records its cold-compile wall time
    "advanced_optimization": False,
    "cfg_optimization": False,
}
_TI_ARCH = {"cpu": ti.cpu, "cuda": ti.cuda, "metal": ti.metal}
_TI_FP = {"f64": ti.f64, "f32": ti.f32}
_NP_FP = {"f64": np.float64, "f32": np.float32}
# Set per session by ``_default_evidence_dir`` (a pytest temporary directory).
_DEFAULT_EVIDENCE = None

# Small-strain material: the shared carrier (raw tensorial C, mu=80).
_ANISO_HILL = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)
_HILL_SIGMA0, _HILL_MODULUS = 120.0, 35.0
_SMALL_DT = 1.0
_D1 = np.array([1.0, -0.35, -0.35, 0.12, -0.06, 0.09])
_D2 = np.array([0.10, 0.05, -0.15, 0.35, -0.25, 0.30])

# Nixon: the synthetic test-owned card shared with nixon_reference.MATERIAL.
_NIXON_E, _NIXON_NU = 70_000.0, 0.31
_NIXON_PARAMS = NixonParams(
    tuple(nixon_ref.MATERIAL["peeq_knots"]),
    tuple(nixon_ref.MATERIAL["coefficient_values"][0]),
    tuple(nixon_ref.MATERIAL["coefficient_values"][1]),
    tuple(nixon_ref.MATERIAL["coefficient_values"][2]),
    tuple(nixon_ref.MATERIAL["coefficient_values"][3]),
    *(float(v) for v in nixon_ref.MATERIAL["a1_a5_a6"]),
)
_NIXON_CARD = dict(
    zip(("sigma0", "eps0", "n", "m", "edot0"), map(float, nixon_ref.MATERIAL["hardening"]))
)
_NIXON_DT = 0.01

# Hencky: the GooseFFT log-strain constants used by the Hencky suites.
_HK_K, _HK_MU, _HK_H, _HK_TAUY0 = 0.833, 0.386, 0.008, 0.006
_HK_DT = 1.0
_HK_D1 = np.array([[0.8, 0.35, -0.1], [0.05, -0.4, 0.2], [-0.15, 0.1, 0.3]])
_HK_D2 = np.array([[0.1, 0.45, 0.05], [-0.2, 0.05, 0.4], [0.3, -0.1, -0.15]])


def _small_path(scale):
    """Twelve raw tensorial Voigt increments: load, shear, unload, reverse."""

    rows = [_D1] * 4 + [_D2] * 2 + [-0.3 * _D2] + [-1.5 * _D1] * 5
    return scale * np.asarray(rows, dtype=np.float64)


def _hencky_f_path(scale):
    """Twelve deformation gradients (non-symmetric, det F within 5 %)."""

    increments = [_HK_D1] * 4 + [_HK_D2] * 2 + [-0.3 * _HK_D2] + [-1.5 * _HK_D1] * 5
    F = np.eye(3)
    path = []
    for increment in increments:
        F = F + scale * increment
        path.append(F.copy())
    return np.asarray(path)


# ---------------------------------------------------------------------------
# Behaviour factories (registry seams only; no constitutive logic here)
# ---------------------------------------------------------------------------
class _Context:
    def __init__(self, ti_type):
        self.ti_type = ti_type


def _nixon_elastic_matrix():
    lam = _NIXON_E * _NIXON_NU / ((1.0 + _NIXON_NU) * (1.0 - 2.0 * _NIXON_NU))
    two_mu = _NIXON_E / (1.0 + _NIXON_NU)
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[range(3), range(3)] += two_mu
    C[3:, 3:] = np.eye(3) * two_mu
    return C


_NIXON_C = _nixon_elastic_matrix()


def _yld2004_params():
    return Yld2004Params(
        float(yld_ref.EXPONENT), tuple(float(v) for v in yld_ref.SOURCE_COEFFICIENTS.flat)
    )


def _build(name, ti_type, *, hill_coeffs=_ANISO_HILL, rel_tol=None):
    """Registry-built behaviour; ``rel_tol`` overrides the f32 Newton tolerance.

    A ``rel_tol`` override also sets ``abs_tol = _F32_ABS_PER_REL * rel_tol``
    (the shipped f32 ratio); max_iter and the substep policy stay as shipped.
    """

    context = _Context(ti_type)
    tolerances = {}
    if rel_tol is not None:
        tolerances = {"rel_tol": float(rel_tol), "abs_tol": _F32_ABS_PER_REL * float(rel_tol)}
    block = {
        "Behaviour": {"model": "AssociativeAnisotropicPlasticity", "options": dict(tolerances)}
    }
    if name == "hill48":
        return build_evp_behaviour(
            {
                "Behaviour": {
                    "model": "AssociativeAnisotropicPlasticity",
                    "options": {
                        "substepping": {"max_substeps": 4, "cut_factor": 2},
                        **tolerances,
                    },
                },
                "Criterion": {"model": "hill48"},
            },
            stress_model=_StressModel(_LinearHardening(_HILL_SIGMA0, _HILL_MODULUS)),
            criterion=Hill48Criterion(hill_coeffs, ti_type),
            context=context,
        )
    if name == "yld2004":
        return build_evp_behaviour(
            {**block, "Criterion": {"model": "yld2004_18p"}},
            stress_model=_StressModel(_LinearHardening(_HILL_SIGMA0, _HILL_MODULUS)),
            criterion=Yld2004Criterion(_yld2004_params(), ti_type),
            context=context,
        )
    if name == "nixon":
        model = SimpleNamespace(
            elastic=SimpleNamespace(raw_voigt_matrix=lambda: _NIXON_C.copy()),
            plastic=NixonRateHardening(_NIXON_CARD, ti_type),
        )
        return build_evp_behaviour(
            {**block, "Criterion": {"model": "nixon_j2j3"}},
            stress_model=model,
            criterion=NixonCriterion(_NIXON_PARAMS, ti_type),
            context=context,
        )
    if name == "hencky_hill48":
        if rel_tol is not None:
            raise ValueError("Hencky f32 is unsupported; no f32 recipe applies.")
        # Importing the brick module registers it; the factory must return it.
        assert HenckyAssociativePlasticityBlock.__name__
        return build_finite_strain_behaviour(
            {
                "model": "HenckyAssociativePlasticity",
                "K": _HK_K,
                "mu": _HK_MU,
                "stress_measure": "pk1",
            },
            criterion=Hill48Criterion(hill_coeffs, ti_type),
            hardening=_LinearHardening(_HK_TAUY0, _HK_H),
            context=context,
        )
    raise KeyError(name)


@dataclass(frozen=True)
class _Spec:
    name: str
    finite: bool
    dt: float
    path: np.ndarray
    probe_peeq: float


_SPECS = {
    "hill48": _Spec("hill48", False, _SMALL_DT, _small_path(0.18), 0.1),
    "yld2004": _Spec("yld2004", False, _SMALL_DT, _small_path(0.18), 0.1),
    "nixon": _Spec("nixon", False, _NIXON_DT, _small_path(0.004), 0.03),
    "hencky_hill48": _Spec("hencky_hill48", True, _HK_DT, _hencky_f_path(0.004), 0.0),
}


# ---------------------------------------------------------------------------
# Runtime management
# ---------------------------------------------------------------------------
class _Unavailable(Exception):
    pass


def _init_runtime(arch, dtype, *, fast_math=True):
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
        raise _Unavailable(
            f"Taichi {ti.__version__} fell back to {cfg.arch} when arch={arch} was "
            f"requested: the {arch} backend is unavailable on {platform.node()}"
        )
    assert cfg.cfg_optimization is False
    assert cfg.advanced_optimization is False
    return {
        "arch": arch,
        "default_fp": dtype,
        "fast_math": bool(cfg.fast_math),
        "advanced_optimization": bool(cfg.advanced_optimization),
        "cfg_optimization": bool(cfg.cfg_optimization),
        "offline_cache": bool(cfg.offline_cache),
    }


def _restore_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


_PROBES: dict[tuple[str, str], str | None] = {}


def _probe(arch, dtype):
    """Return None when (arch, dtype) can run, else the exact skip reason."""

    key = (arch, dtype)
    if key in _PROBES:
        return _PROBES[key]
    reason = None
    try:
        _init_runtime(arch, dtype)
        fp = _TI_FP[dtype]
        out = ti.field(fp, shape=2)

        @ti.kernel
        def probe_kernel():
            for i in out:
                out[i] = ti.sqrt(ti.cast(i, fp) + 2.0)

        probe_kernel()
        ti.sync()
        if not np.allclose(out.to_numpy(), np.sqrt([2.0, 3.0]), rtol=1.0e-6):
            reason = f"{arch}/{dtype} probe kernel returned wrong values"
    except _Unavailable as exc:
        reason = str(exc)
    except Exception as exc:  # backend capability, recorded verbatim
        reason = f"{arch} backend cannot run {dtype}: {type(exc).__name__}: {exc}"
    finally:
        _restore_cpu_runtime()
    _PROBES[key] = reason
    return reason


def _selected_arch():
    if _REQUESTED_ARCH is None:
        return None
    name = _REQUESTED_ARCH.strip().lower()
    return "cpu" if name in ("cpu", "x64", "arm64") else name


def _sync_seconds(fn, *args):
    ti.sync()
    started = time.perf_counter()
    fn(*args)
    ti.sync()
    return time.perf_counter() - started


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------
def _evidence_dir():
    raw = os.environ.get("BACKEND_PORTABILITY_EVIDENCE_DIR")
    if raw is not None and raw.strip().lower() in ("", "none", "0", "off"):
        return None
    return Path(raw) if raw else _DEFAULT_EVIDENCE


def _host_info(arch):
    info = {
        "node": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "taichi": ".".join(str(v) for v in ti.__version__),
        "cpu_count": os.cpu_count(),
        "ti_arch_env": _REQUESTED_ARCH,
    }
    if arch == "cuda":
        try:
            import torch

            info["gpu"] = torch.cuda.get_device_name(0)
        except Exception as exc:
            info["gpu"] = f"unknown ({type(exc).__name__})"
    return info


def _json_ready(value):
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else repr(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def _record(arch, dtype, key, payload):
    directory = _evidence_dir()
    if directory is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{arch}_{dtype}.json"
    data = {"schema": "backend_portability/v1", "cells": {}}
    if path.is_file():
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            pass
    data.setdefault("cells", {})[key] = _json_ready(payload)
    data["host"] = _json_ready(_host_info(arch))
    data["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Batched device adapters (one compiled kernel per cell)
# ---------------------------------------------------------------------------
_SMALL_IVS = (
    "peeq",
    "edot",
    "eqv_stress",
    "j2_vm",
    "dlam",
    "plastic_work_increment",
    "iterations",
    "substeps",
    "converged",
)


@ti.data_oriented
class _SmallStrainBatch:
    """Batched ``update_with_tangent`` driver honouring the harness protocol.

    ``integrate`` runs lane 0 only (``n=1``); ``launch(n)`` runs ``n`` lanes of
    the SAME compiled kernel for throughput and lane-consistency checks.
    """

    internal_variables = _SMALL_IVS

    def __init__(self, behaviour, capacity, temperature=293.15):
        ft = behaviour.float_ti
        self.behaviour = behaviour
        self.float_ti = ft
        self.np_fp = np.float32 if ft == ti.f32 else np.float64
        self.capacity = int(capacity)
        self.temperature = float(temperature)
        self.sigma_n = ti.Vector.field(6, ft, shape=self.capacity)
        self.delta_eps = ti.Vector.field(6, ft, shape=self.capacity)
        self.peeq_n = ti.field(ft, shape=self.capacity)
        self.drive = ti.field(ft, shape=3)
        self.stress = ti.Vector.field(6, ft, shape=self.capacity)
        self.tangent = ti.Matrix.field(6, 6, ft, shape=self.capacity)
        self.scalars = ti.Vector.field(6, ft, shape=self.capacity)
        self.counts = ti.Vector.field(3, ti.i32, shape=self.capacity)

    @ti.kernel
    def _step(self, n: ti.i32):
        for p in range(n):
            (
                stress,
                peeq,
                edot,
                eqv,
                j2,
                dlam,
                work,
                iterations,
                substeps,
                converged,
                tangent,
            ) = self.behaviour.update_with_tangent(
                self.sigma_n[p],
                self.delta_eps[p],
                self.peeq_n[p],
                self.drive[0],
                self.drive[1],
                self.drive[2],
                ti.cast(0.0, self.float_ti),
            )
            flag = 0
            if converged:
                flag = 1
            self.stress[p] = stress
            self.tangent[p] = tangent
            self.scalars[p] = ti.Vector([peeq, edot, eqv, j2, dlam, work], dt=self.float_ti)
            self.counts[p] = ti.Vector(
                [ti.cast(iterations, ti.i32), ti.cast(substeps, ti.i32), flag], dt=ti.i32
            )

    def upload(self, sigma_n, delta_eps, peeq_n, dt):
        self.sigma_n.from_numpy(
            np.ascontiguousarray(
                np.broadcast_to(np.asarray(sigma_n, self.np_fp), (self.capacity, 6))
            )
        )
        self.delta_eps.from_numpy(
            np.ascontiguousarray(
                np.broadcast_to(np.asarray(delta_eps, self.np_fp), (self.capacity, 6))
            )
        )
        self.peeq_n.fill(float(peeq_n))
        self.drive.from_numpy(np.asarray([dt, self.temperature, 1.0], self.np_fp))

    def launch(self, n):
        self._step(int(n))

    def lane(self, index=0):
        scalars = self.scalars[index].to_numpy().astype(np.float64)
        counts = self.counts[index].to_numpy()
        return {
            "stress": self.stress[index].to_numpy().astype(np.float64),
            "tangent": self.tangent[index].to_numpy().astype(np.float64),
            "peeq": scalars[0],
            "edot": scalars[1],
            "eqv_stress": scalars[2],
            "j2_vm": scalars[3],
            "dlam": scalars[4],
            "plastic_work_increment": scalars[5],
            "iterations": float(counts[0]),
            "substeps": float(counts[1]),
            "converged": float(counts[2]),
        }

    # -- MaterialPointDriver protocol ------------------------------------
    def initial_state(self):
        state = dict.fromkeys(_SMALL_IVS, 0.0)
        state["sigma"] = np.zeros(6)
        return state

    def integrate(self, state, delta_eps, dt, T=None, tangent=False):
        self.upload(state["sigma"], delta_eps, state["peeq"], dt)
        self.launch(1)
        out = self.lane(0)
        new_state = {name: out[name] for name in _SMALL_IVS}
        new_state["sigma"] = out["stress"].copy()
        if tangent:
            return out["stress"], new_state, out["tangent"]
        return out["stress"], new_state


@ti.data_oriented
class _HenckyBatch:
    """Batched ``eval_pk1_state_diagnostics`` driver for the F-driven row."""

    def __init__(self, behaviour, capacity, temperature=293.15):
        ft = behaviour.float_ti
        self.behaviour = behaviour
        self.float_ti = ft
        self.np_fp = np.float32 if ft == ti.f32 else np.float64
        self.capacity = int(capacity)
        self.temperature = float(temperature)
        self.F = ti.Matrix.field(3, 3, ft, shape=self.capacity)
        self.F_t = ti.Matrix.field(3, 3, ft, shape=self.capacity)
        self.be_t = ti.Matrix.field(3, 3, ft, shape=self.capacity)
        self.ep_t = ti.field(ft, shape=self.capacity)
        self.drive = ti.field(ft, shape=3)
        self.P = ti.Matrix.field(3, 3, ft, shape=self.capacity)
        self.be = ti.Matrix.field(3, 3, ft, shape=self.capacity)
        self.tau = ti.Matrix.field(3, 3, ft, shape=self.capacity)
        self.dPdF = ti.field(ft, shape=(self.capacity, 81))
        self.scalars = ti.Vector.field(2, ft, shape=self.capacity)
        self.counts = ti.Vector.field(3, ti.i32, shape=self.capacity)

    @ti.kernel
    def _step(self, n: ti.i32):
        for p in range(n):
            state = self.behaviour.state_type(
                F=self.F[p],
                F_t=self.F_t[p],
                be_t=self.be_t[p],
                ep_t=self.ep_t[p],
                dt=self.drive[0],
                temperature=self.drive[1],
                yield_scale=self.drive[2],
            )
            (
                P,
                dPdF,
                be,
                ep,
                tau,
                dgamma,
                iterations,
                converged,
                plastic,
            ) = self.behaviour.eval_pk1_state_diagnostics(state, ti.cast(0.0, self.float_ti))
            self.P[p] = P
            self.be[p] = be
            self.tau[p] = tau
            for m in ti.static(range(81)):
                self.dPdF[p, m] = dPdF[m]
            self.scalars[p] = ti.Vector([ep, dgamma], dt=self.float_ti)
            self.counts[p] = ti.Vector(
                [
                    ti.cast(iterations, ti.i32),
                    ti.cast(converged, ti.i32),
                    ti.cast(plastic, ti.i32),
                ],
                dt=ti.i32,
            )

    def _fill_matrix(self, field, value):
        field.from_numpy(
            np.ascontiguousarray(
                np.broadcast_to(np.asarray(value, self.np_fp), (self.capacity, 3, 3))
            )
        )

    def upload(self, F, F_t, be_t, ep_t, dt):
        self._fill_matrix(self.F, F)
        self._fill_matrix(self.F_t, F_t)
        self._fill_matrix(self.be_t, be_t)
        self.ep_t.fill(float(ep_t))
        self.drive.from_numpy(np.asarray([dt, self.temperature, 1.0], self.np_fp))

    def launch(self, n):
        self._step(int(n))

    def lane(self, index=0):
        scalars = self.scalars[index].to_numpy().astype(np.float64)
        counts = self.counts[index].to_numpy()
        return {
            "P": self.P[index].to_numpy().astype(np.float64),
            "be": self.be[index].to_numpy().astype(np.float64),
            "tau": self.tau[index].to_numpy().astype(np.float64),
            "dPdF": np.array([self.dPdF[index, m] for m in range(81)], dtype=np.float64),
            "ep": scalars[0],
            "dgamma": scalars[1],
            "iterations": float(counts[0]),
            "converged": float(counts[1]),
            "plastic": float(counts[2]),
        }


# ---------------------------------------------------------------------------
# Trajectories
# ---------------------------------------------------------------------------
def _small_trajectory(adapter, spec, *, n_steps=_N_STEPS):
    history = MaterialPointDriver(adapter, dt=spec.dt).run(spec.path[:n_steps], tangent=True)
    record = {
        "stress": history.sigma_history,
        "tangent": history.tangent_history,
    }
    for name in _SMALL_IVS:
        record[name] = history.iv_history[name]
    return record


def _small_smoke_step(adapter, spec):
    sigma, state, tangent = adapter.integrate(
        adapter.initial_state(), spec.path[:_SMOKE_STEPS].sum(axis=0), spec.dt, tangent=True
    )
    record = {"stress": sigma[None, :], "tangent": tangent[None, :, :]}
    for name in _SMALL_IVS:
        record[name] = np.asarray([state[name]])
    return record


_HENCKY_KEYS = ("P", "be", "tau", "dPdF", "ep", "dgamma", "iterations", "converged", "plastic")


def _hencky_trajectory(adapter, spec, *, n_steps=_N_STEPS):
    F_t, be_t, ep_t = np.eye(3), np.eye(3), 0.0
    rows = {key: [] for key in _HENCKY_KEYS}
    inputs = []
    for F in spec.path[:n_steps]:
        inputs.append((F.copy(), F_t.copy(), be_t.copy(), ep_t))
        adapter.upload(F, F_t, be_t, ep_t, spec.dt)
        adapter.launch(1)
        out = adapter.lane(0)
        for key in _HENCKY_KEYS:
            rows[key].append(np.asarray(out[key], dtype=np.float64))
        F_t, be_t, ep_t = F.copy(), out["be"], out["ep"]
    record = {key: np.asarray(value) for key, value in rows.items()}
    record["_inputs"] = inputs
    return record


def _hencky_smoke_step(adapter, spec):
    F = spec.path[_SMOKE_STEPS - 1]
    adapter.upload(F, np.eye(3), np.eye(3), 0.0, spec.dt)
    adapter.launch(1)
    out = adapter.lane(0)
    return {key: np.asarray([out[key]], dtype=np.float64) for key in _HENCKY_KEYS}


def _new_adapter(spec, behaviour, capacity):
    return (
        _HenckyBatch(behaviour, capacity) if spec.finite else _SmallStrainBatch(behaviour, capacity)
    )


def _trajectory(adapter, spec):
    return _hencky_trajectory(adapter, spec) if spec.finite else _small_trajectory(adapter, spec)


def _smoke(adapter, spec):
    return _hencky_smoke_step(adapter, spec) if spec.finite else _small_smoke_step(adapter, spec)


def _plastic_mask(spec, record):
    return record["dgamma"] > 0.0 if spec.finite else record["dlam"] > 0.0


# ---------------------------------------------------------------------------
# Comparison (the certification predicate)
# ---------------------------------------------------------------------------
_EXACT_KEYS = ("converged",)
_F64_EXACT_KEYS = ("iterations", "substeps", "plastic")


def _compare(candidate, reference, dtype, tangent_gate=None):
    """Compare every recorded output; return ``(report, violations)``.

    For f32 the tangent uses ``tangent_gate`` (the derived gate) when given;
    every other quantity uses the fixed ``_RTOL[dtype]``.
    """

    report, violations = {}, []
    exact = _EXACT_KEYS + (_F64_EXACT_KEYS if dtype == "f64" else ())
    for key, ref in reference.items():
        if key.startswith("_"):
            continue
        ref = np.asarray(ref, dtype=np.float64)
        cand = np.asarray(candidate[key], dtype=np.float64)
        if cand.shape != ref.shape:
            violations.append(f"{key}: shape {cand.shape} != reference {ref.shape}")
            continue
        diff = np.abs(cand - ref)
        if key in ("iterations", "substeps", "converged", "plastic"):
            entry = {
                "max_abs_diff": float(np.max(diff)) if diff.size else 0.0,
                "candidate_max": float(np.max(cand)) if cand.size else 0.0,
                "candidate_mean": float(np.mean(cand)) if cand.size else 0.0,
                "asserted_exact": key in exact,
            }
            if key in exact and np.any(diff != 0.0):
                violations.append(f"{key}: candidate {cand.tolist()} != reference {ref.tolist()}")
            report[key] = entry
            continue
        if not np.all(np.isfinite(cand)):
            violations.append(f"{key}: non-finite candidate entries")
        rtol = _RTOL[dtype]
        gate_label = "state" if key not in _TANGENT_KEYS else "tangent"
        if dtype == "f32" and key in _TANGENT_KEYS and tangent_gate is not None:
            rtol = float(tangent_gate)
            gate_label = "f32 tangent (derived gate)"
        scale = float(np.max(np.abs(ref))) if ref.size else 0.0
        allowed = rtol * np.abs(ref) + rtol * max(scale, np.finfo(np.float64).tiny)
        ratio = diff / allowed
        worst = int(np.argmax(ratio)) if ratio.size else 0
        entry = {
            "rtol": rtol,
            "gate": gate_label,
            "scale": scale,
            "max_abs_diff": float(np.max(diff)) if diff.size else 0.0,
            "max_scaled_error": float(np.max(diff) / scale) if scale > 0.0 else float(np.max(diff)),
            "worst_ratio_to_tolerance": float(ratio.flat[worst]) if ratio.size else 0.0,
            "worst_index": list(np.unravel_index(worst, ratio.shape)) if ratio.size else [],
            "bitwise_equal": bool(np.array_equal(cand, ref)),
        }
        report[key] = entry
        if not np.all(diff <= allowed):
            violations.append(
                f"{key}: max|diff|={entry['max_abs_diff']:.3e} scale={scale:.3e} "
                f"scaled={entry['max_scaled_error']:.3e} > rtol={rtol:.3e} "
                f"(worst at {entry['worst_index']})"
            )
    return report, violations


def _worst(report):
    floats = {
        key: value["max_scaled_error"]
        for key, value in report.items()
        if isinstance(value, dict) and "max_scaled_error" in value
    }
    if not floats:
        return None
    key = max(floats, key=floats.get)
    return {"quantity": key, "max_scaled_error": floats[key]}


# ---------------------------------------------------------------------------
# Independent-oracle anchoring of the CPU-f64 reference
# ---------------------------------------------------------------------------
def _voigt_to_tensor(v):
    xx, yy, zz, xy, xz, yz = v
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def _tensor_to_voigt(T):
    return np.array([T[0, 0], T[1, 1], T[2, 2], T[0, 1], T[0, 2], T[1, 2]])


_HILL_P = hill_P_tensor(*_ANISO_HILL)


def _oracle_q_n_R(name, sigma, peeq, edot):
    """Independent equivalent stress, tensor normal and flow resistance."""

    if name == "hill48":
        tensor = _voigt_to_tensor(sigma)
        q = hill_sigma_eq(tensor, _HILL_P)
        normal = _tensor_to_voigt(hill_flow_direction(tensor, _HILL_P, q))
        return q, normal, _HILL_SIGMA0 + _HILL_MODULUS * peeq
    if name == "yld2004":
        return (
            yld_ref.equivalent_stress(sigma),
            yld_ref.analytical_gradient(sigma),
            _HILL_SIGMA0 + _HILL_MODULUS * peeq,
        )
    if name == "nixon":
        return (
            nixon_ref.equivalent_stress(sigma, peeq),
            nixon_ref.gradient(sigma, peeq),
            nixon_ref.hardening(peeq, edot),
        )
    raise KeyError(name)


def _small_anchor(spec, record, C):
    """Backward-Euler consistency, normality and peeq-update residuals."""

    sigma_prev, peeq_prev = np.zeros(6), 0.0
    consistency, normality, peeq_update, checked, split = [], [], [], [], []
    stress_scale = float(np.max(np.abs(record["stress"])))
    for k, delta in enumerate(spec.path):
        sigma, peeq, dlam = record["stress"][k], record["peeq"][k], record["dlam"][k]
        if dlam > 0.0:
            peeq_update.append(abs((peeq - peeq_prev) - dlam) / max(dlam, 1.0e-300))
            checked.append(k)
            if record["substeps"][k] != 1:
                # A knot-split / substepped step is a composition of returns:
                # one backward-Euler equation (and the step-averaged edot) does
                # not describe it, so only the peeq bookkeeping is checked.
                split.append(k)
            else:
                q, normal, resistance = _oracle_q_n_R(spec.name, sigma, peeq, record["edot"][k])
                consistency.append(abs(q - resistance) / resistance)
                predicted = sigma_prev + C @ (delta - dlam * normal)
                normality.append(float(np.max(np.abs(sigma - predicted)) / stress_scale))
        sigma_prev, peeq_prev = sigma, peeq
    return {
        "plastic_steps": checked,
        "split_steps_bookkeeping_only": split,
        "max_consistency_residual": max(consistency) if consistency else None,
        "max_normality_residual": max(normality) if normality else None,
        "normality_steps": len(normality),
        "max_peeq_update_residual": max(peeq_update) if peeq_update else None,
    }


def _hencky_anchor(record):
    oracle = HillReferenceHencky(_HK_K, _HK_MU, _HK_H, _HK_TAUY0, _ANISO_HILL)
    P_err, be_err, ep_err, A_err = [], [], [], []
    P_scale = float(np.max(np.abs(record["P"])))
    A_scale = float(np.max(np.abs(record["dPdF"])))
    for k, (F, F_t, be_t, ep_t) in enumerate(record["_inputs"]):
        P, dPdF, be, ep = oracle.constitutive(F, F_t, be_t, ep_t)
        P_err.append(float(np.max(np.abs(record["P"][k] - P)) / P_scale))
        be_err.append(float(np.max(np.abs(record["be"][k] - be))))
        ep_err.append(abs(record["ep"][k] - ep) / max(abs(ep), 1.0e-300) if ep > 0.0 else 0.0)
        A_err.append(float(np.max(np.abs(record["dPdF"][k] - dPdF.reshape(81))) / A_scale))
    return {
        "plastic_steps": [int(k) for k in np.flatnonzero(record["dgamma"] > 0.0)],
        "max_P_residual": max(P_err),
        "max_be_residual": max(be_err),
        "max_ep_residual": max(ep_err),
        "max_tangent_residual": max(A_err),
    }


def _anchor(spec, record):
    if spec.finite:
        return _hencky_anchor(record)
    return _small_anchor(spec, record, _NIXON_C if spec.name == "nixon" else _C_RAW)


def _anchor_violations(spec, anchor):
    keys = (
        ("max_P_residual", "max_be_residual", "max_ep_residual", "max_tangent_residual")
        if spec.finite
        else ("max_consistency_residual", "max_normality_residual", "max_peeq_update_residual")
    )
    bad = []
    for key in keys:
        value = anchor[key]
        if value is None or not (value <= _ANCHOR_TOL):
            bad.append(f"{key}={value!r} > {_ANCHOR_TOL:.0e}")
    return bad


# ---------------------------------------------------------------------------
# Derived f32 tangent gate
# ---------------------------------------------------------------------------
def _oracle_normal(name, peeq):
    if name == "hill48":
        return lambda s: _tensor_to_voigt(hill_flow_direction(_voigt_to_tensor(s), _HILL_P))
    if name == "yld2004":
        return yld_ref.analytical_gradient
    if name == "nixon":
        return lambda s: nixon_ref.gradient(s, peeq)
    raise KeyError(name)


def _central_columns(normal, sigma, steps):
    """``H[:, j] = (n(sigma + h_j e_j) - n(sigma - h_j e_j)) / (2 h_j)``."""

    H = np.empty((6, 6))
    for j in range(6):
        e = np.zeros(6)
        e[j] = steps[j]
        H[:, j] = (normal(sigma + e) - normal(sigma - e)) / (2.0 * steps[j])
    return H


_GATES: dict[str, dict] = {}
_ROUNDOFF: dict[str, dict] = {}


def _criterion_for(name, ti_type):
    if name == "hill48":
        return Hill48Criterion(_ANISO_HILL, ti_type)
    if name == "yld2004":
        return Yld2004Criterion(_yld2004_params(), ti_type)
    if name == "nixon":
        return NixonCriterion(_NIXON_PARAMS, ti_type)
    raise KeyError(name)


def _evaluate_criterion(name, dtype, stresses, peeqs):
    """Production ``value_grad_hess`` normal and Hessian at given states (CPU).

    For Yld2004 also returns, per state, which Hessian columns took the source
    second-difference fallback (an endpoint of the f32/f64 step had a
    non-simple spectrum) and the whole-spectrum fallback flag (column 6).
    """

    ft = _TI_FP[dtype]
    np_fp = _NP_FP[dtype]
    count = len(stresses)
    try:
        _init_runtime("cpu", dtype)
        criterion = _criterion_for(name, ft)
        sigma = ti.Vector.field(6, ft, shape=count)
        peeq = ti.field(ft, shape=count)
        normal_out = ti.Vector.field(6, ft, shape=count)
        hessian_out = ti.Matrix.field(6, 6, ft, shape=count)
        fallback = ti.Vector.field(7, ti.i32, shape=count)
        sigma.from_numpy(np.ascontiguousarray(np.asarray(stresses, dtype=np_fp)))
        peeq.from_numpy(np.ascontiguousarray(np.asarray(peeqs, dtype=np_fp)))
        is_yld = name == "yld2004"

        @ti.kernel
        def evaluate():
            for p in range(count):
                q, normal, hessian, _q_p, _n_p = criterion.value_grad_hess(
                    sigma[p], peeq[p], criterion_row(criterion)
                )
                normal_out[p] = normal
                hessian_out[p] = hessian
                if ti.static(is_yld):
                    _qh, _nh, whole = criterion._hybrid_tensor_gradient(
                        sigma[p], criterion_row(criterion)
                    )
                    flags = ti.Vector.zero(ti.i32, 7)
                    flags[6] = ti.cast(whole, ti.i32)
                    for column in ti.static(range(6)):
                        step = criterion._stress_step(sigma[p], q, column)
                        offset = sigma[p] - sigma[p]
                        offset[column] = step
                        _a, _b, plus = criterion._simple_analytical_tensor_gradient(
                            sigma[p] + offset, criterion_row(criterion)
                        )
                        _c, _d, minus = criterion._simple_analytical_tensor_gradient(
                            sigma[p] - offset, criterion_row(criterion)
                        )
                        flags[column] = 0 if (plus and minus) else 1
                    fallback[p] = flags

        evaluate()
        ti.sync()
        return (
            normal_out.to_numpy().astype(np.float64),
            hessian_out.to_numpy().astype(np.float64),
            fallback.to_numpy(),
        )
    finally:
        _restore_cpu_runtime()


def _measure_roundoff(name):
    """Measured f32 normal error (in units of u) and f32 Hessian error.

    At the single-segment plastic states of the CPU-f64 reference, evaluate
    the production criterion in f32 and in f64 on the CPU:
    ``c_n = max|n32 - n64| / (u max|n64|)`` and
    ``e_H = max|H32 - H64| / max|H64|`` (H64 uses the f64 step, so it stands
    in for the exact Hessian to O(1e-10)).
    """

    if name in _ROUNDOFF:
        return _ROUNDOFF[name]
    spec = _SPECS[name]
    record = _reference(name)["record"]
    steps = [
        int(k) for k in np.flatnonzero(_plastic_mask(spec, record)) if record["substeps"][k] == 1
    ]
    stresses = record["stress"][steps]
    peeqs = record["peeq"][steps]
    n64, H64, fb64 = _evaluate_criterion(name, "f64", stresses, peeqs)
    n32, H32, fb32 = _evaluate_criterion(name, "f32", stresses, peeqs)
    rows = []
    for i, k in enumerate(steps):
        rows.append(
            {
                "step": k,
                "c_n": float(np.max(np.abs(n32[i] - n64[i])) / (_U32 * np.max(np.abs(n64[i])))),
                "hessian_rel_error": float(
                    np.max(np.abs(H32[i] - H64[i])) / np.max(np.abs(H64[i]))
                ),
                "fallback_columns_f32": [int(c) for c in np.flatnonzero(fb32[i][:6])],
                "fallback_columns_f64": [int(c) for c in np.flatnonzero(fb64[i][:6])],
                "whole_spectrum_fallback_f32": bool(fb32[i][6]),
            }
        )
    _ROUNDOFF[name] = {"per_step": rows}
    return _ROUNDOFF[name]


def _derived_tangent_gate(name):
    """Measured gate: the model of ``_model_tangent_gate`` with measured c_n.

    ``E_k = (T_k + c_n,k R_k) / |H_k|`` for the central-difference Hessians
    (Yld2004, Nixon), replaced by the measured f32 Hessian error ``e_H,k``
    wherever a Yld2004 fallback column is active; ``E_k = e_H,k`` for the
    analytic Hill48 Hessian.  ``gate = 1e-5 + max_k 2 kappa_k E_k``.
    """

    if name in _GATES:
        return _GATES[name]
    model = _model_tangent_gate(name)
    measured = _measure_roundoff(name)
    by_step = {row["step"]: row for row in measured["per_step"]}
    rows = []
    for row in model["per_step"]:
        m = by_step[row["step"]]
        if model["fd_step"] is None:
            E = m["hessian_rel_error"]
            basis = "measured Hessian error (analytic Hessian)"
        else:
            E = row["truncation_rel"] + m["c_n"] * row["rounding_rel"]
            basis = "T + c_n R"
            if m["fallback_columns_f32"] or m["whole_spectrum_fallback_f32"]:
                E = max(E, m["hessian_rel_error"])
                basis = "max(T + c_n R, measured Hessian error): fallback columns active"
        rows.append(
            {
                **row,
                **{key: m[key] for key in m if key != "step"},
                "E": E,
                "basis": basis,
                "tangent_term_measured": 2.0 * row["kappa"] * E,
            }
        )
    term = max(row["tangent_term_measured"] for row in rows)
    _GATES[name] = {
        **{key: model[key] for key in ("u", "fd_step", "rtol_state")},
        "formula": "rtol_state + max_k 2*kappa_k*E_k, E_k = (T_k + c_n,k*R_k)/|H_k|",
        "model_gate_c_n_1": model["gate"],
        "max_c_n": max(row["c_n"] for row in rows),
        "max_hessian_rel_error": max(row["hessian_rel_error"] for row in rows),
        "max_tangent_term": term,
        "gate": _RTOL["f32"] + term,
        "per_step": rows,
    }
    return _GATES[name]


_MODEL_GATES: dict[str, dict] = {}


def _model_tangent_gate(name):
    """Gate for the f32 consistent tangent, derived per plastic step.

    Hessian (tensor normal derivative) error of the production f32 central
    difference with step ``h_j = r max(S, |sigma_j|) + a``::

        |dH| <= T + R,  T = |H_fd(h; f64 oracle) - H_exact|_max  (truncation),
                        R = u |n|_inf / min_j h_j               (rounding, u = 2^-24)

    ``H_exact`` is the Richardson-extrapolated f64 central difference of the
    independent oracle normal at ``h = 1e-4 S``.  An analytic Hessian (Hill48)
    has ``T = 0`` and ``R = u |H|_max``.  First-order perturbation of the
    tangent, assembled from ``A = I + dlam C H`` twice (``A^-1 C`` and the
    Schur column), bounds its relative change by ``2 kappa dH/|H|`` with
    ``kappa = ||A^-1 dlam C H||_2``.  The gate adds the f32 state gate::

        gate = rtol_state + max_k 2 kappa_k (T_k + R_k) / |H_k|_max
    """

    if name in _MODEL_GATES:
        return _MODEL_GATES[name]
    spec = _SPECS[name]
    record = _reference(name)["record"]
    C = _NIXON_C if name == "nixon" else _C_RAW
    r, a = _FD_STEP.get(name, (None, None))
    rows = []
    for k in np.flatnonzero(_plastic_mask(spec, record)):
        if record["substeps"][k] != 1:
            continue
        sigma, peeq, dlam = record["stress"][k], record["peeq"][k], record["dlam"][k]
        normal = _oracle_normal(name, peeq)
        q, n, _resistance = _oracle_q_n_R(name, sigma, peeq, record["edot"][k])
        S = max(float(np.max(np.abs(sigma))), abs(q), 1.0)
        h_ref = np.full(6, 1.0e-4 * S)
        H_exact = (
            4.0 * _central_columns(normal, sigma, 0.5 * h_ref)
            - _central_columns(normal, sigma, h_ref)
        ) / 3.0
        H_scale = float(np.max(np.abs(H_exact)))
        if r is None:
            h32 = None
            T, R = 0.0, _U32 * H_scale
        else:
            h32 = r * np.maximum(S, np.abs(sigma)) + a
            T = float(np.max(np.abs(_central_columns(normal, sigma, h32) - H_exact)))
            R = _U32 * float(np.max(np.abs(n))) / float(np.min(h32))
        M = dlam * C @ H_exact
        kappa = float(np.linalg.norm(np.linalg.solve(np.eye(6) + M, M), 2))
        rows.append(
            {
                "step": int(k),
                "S": S,
                "h_min": None if h32 is None else float(np.min(h32)),
                "truncation_rel": T / H_scale,
                "rounding_rel": R / H_scale,
                "kappa": kappa,
                "tangent_term": 2.0 * kappa * (T + R) / H_scale,
            }
        )
    term = max(row["tangent_term"] for row in rows)
    _MODEL_GATES[name] = {
        "formula": "rtol_state + max_k 2*kappa_k*(T_k + R_k)/|H_k|_max",
        "u": _U32,
        "fd_step": None if r is None else {"relative": r, "absolute": a},
        "rtol_state": _RTOL["f32"],
        "max_tangent_term": term,
        "gate": _RTOL["f32"] + term,
        "per_step": rows,
    }
    return _MODEL_GATES[name]


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------
def _criterion_costs(criterion, ft, sigma, peeq, n_points):
    """Cold compile and warm ns/evaluation of value / gradient / Hessian."""

    np_fp = np.float32 if ft == ti.f32 else np.float64
    probes = ti.Vector.field(6, ft, shape=n_points)
    sink = ti.field(ft, shape=n_points)
    jitter = 1.0 + 1.0e-6 * np.linspace(-1.0, 1.0, n_points)[:, None]
    probes.from_numpy(np.ascontiguousarray((np.asarray(sigma)[None, :] * jitter).astype(np_fp)))
    peeq_value = float(peeq)

    @ti.kernel
    def value_kernel():
        for p in range(n_points):
            sink[p] = criterion.value(probes[p], ti.cast(peeq_value, ft), criterion_row(criterion))

    @ti.kernel
    def gradient_kernel():
        for p in range(n_points):
            q, normal, q_p = criterion.value_grad(
                probes[p], ti.cast(peeq_value, ft), criterion_row(criterion)
            )
            sink[p] = q + q_p + normal.sum()

    @ti.kernel
    def hessian_kernel():
        for p in range(n_points):
            q, normal, hessian, q_p, n_p = criterion.value_grad_hess(
                probes[p], ti.cast(peeq_value, ft), criterion_row(criterion)
            )
            sink[p] = q + q_p + normal.sum() + hessian.sum() + n_p.sum()

    costs = {}
    for label, kernel in (
        ("value", value_kernel),
        ("gradient", gradient_kernel),
        ("hessian", hessian_kernel),
    ):
        first = _sync_seconds(kernel)
        warm = [_sync_seconds(kernel) for _ in range(_OPCOST_REPEATS)]
        costs[label] = {
            "cold_compile_s": max(first - min(warm), 0.0),
            "warm_ns_per_eval": 1.0e9 * float(np.median(warm)) / n_points,
            "points": n_points,
        }
    if not np.all(np.isfinite(sink.to_numpy())):
        raise AssertionError("criterion cost kernels produced non-finite output")
    return costs


def _throughput(adapter, spec, record, arch):
    """Warm updates/s and lane spread for a fixed batch of plastic points."""

    plastic = np.flatnonzero(_plastic_mask(spec, record))
    k = int(plastic[0]) if plastic.size else 0
    n = min(_THROUGHPUT_POINTS[arch], adapter.capacity)
    if spec.finite:
        F, F_t, be_t, ep_t = record["_inputs"][k]
        adapter.upload(F, F_t, be_t, ep_t, spec.dt)
        expected = record["P"][k]
    else:
        sigma_n = record["stress"][k - 1] if k > 0 else np.zeros(6)
        peeq_n = record["peeq"][k - 1] if k > 0 else 0.0
        adapter.upload(sigma_n, spec.path[k], peeq_n, spec.dt)
        expected = record["stress"][k]
    first = _sync_seconds(adapter.launch, n)
    times = [_sync_seconds(adapter.launch, n) for _ in range(_THROUGHPUT_REPEATS)]
    if spec.finite:
        lanes = adapter.P.to_numpy()[:n].reshape(n, -1).astype(np.float64)
        expected = expected.reshape(-1)
    else:
        lanes = adapter.stress.to_numpy()[:n].astype(np.float64)
    scale = float(np.max(np.abs(expected)))
    return {
        "points": n,
        "repeats": _THROUGHPUT_REPEATS,
        "state_step": k,
        "first_batch_s": first,
        "median_batch_s": float(np.median(times)),
        "warm_updates_per_s": n / float(np.median(times)),
        "lane_spread_scaled": float(np.max(np.abs(lanes - lanes[0])) / scale),
        "lane0_vs_trajectory_scaled": float(np.max(np.abs(lanes[0] - expected)) / scale),
    }


def _iteration_stats(spec, record):
    plastic = _plastic_mask(spec, record)
    stats = {}
    keys = ("iterations",) if spec.finite else ("iterations", "substeps")
    for key in keys:
        values = np.asarray(record[key])
        active = values[plastic] if np.any(plastic) else values
        stats[key] = {
            "mean_plastic": float(np.mean(active)),
            "max": float(np.max(values)),
            "per_step": values.tolist(),
        }
    stats["plastic_steps"] = int(np.count_nonzero(plastic))
    return stats


def _f32_recipe(spec, dtype):
    """The certified f32 Newton tolerance for a small-strain f32 cell."""

    return _F32_CERTIFIED_REL_TOL if (dtype == "f32" and not spec.finite) else None


def _run_cell(
    spec,
    arch,
    dtype,
    *,
    smoke,
    fast_math=True,
    hill_coeffs=_ANISO_HILL,
    rel_tol=None,
    light=False,
):
    """Compile once, drive the path (or the smoke step), collect metrics."""

    metrics = {"lane": _init_runtime(arch, dtype, fast_math=fast_math), "smoke_only": smoke}
    ft = _TI_FP[dtype]
    behaviour = _build(spec.name, ft, hill_coeffs=hill_coeffs, rel_tol=rel_tol)
    metrics["newton_tolerance"] = {
        "requested_rel_tol": rel_tol,
        "effective_rel_tol": getattr(behaviour, "rel_tol", None),
        "effective_abs_tol": getattr(behaviour, "abs_tol", None),
        "max_iter": getattr(behaviour, "max_iter", None),
    }
    capacity = 1 if smoke else _THROUGHPUT_POINTS[arch]
    adapter = _new_adapter(spec, behaviour, capacity)
    started = time.perf_counter()
    if smoke:
        smoke_record = _smoke(adapter, spec)
        first = time.perf_counter() - started
        warm = _sync_seconds(adapter.launch, 1)
        metrics["cold_first_call_s"] = first
        metrics["cold_compile_s"] = max(first - warm, 0.0)
        return None, smoke_record, metrics
    smoke_record = _smoke(adapter, spec)
    first = time.perf_counter() - started
    warm = _sync_seconds(adapter.launch, 1)
    metrics["cold_first_call_s"] = first
    metrics["cold_compile_s"] = max(first - warm, 0.0)
    metrics["warm_single_point_s"] = warm
    started = time.perf_counter()
    record = _trajectory(adapter, spec)
    metrics["trajectory_wall_s"] = time.perf_counter() - started
    metrics["newton"] = _iteration_stats(spec, record)
    if light:
        return record, smoke_record, metrics
    metrics["throughput"] = _throughput(adapter, spec, record, arch)
    probe = _tensor_to_voigt(record["tau"][-1]) if spec.finite else record["stress"][-1]
    metrics["criterion_costs"] = _criterion_costs(
        behaviour.criterion, ft, probe, spec.probe_peeq, _OPCOST_POINTS[arch]
    )
    return record, smoke_record, metrics


# ---------------------------------------------------------------------------
# CPU-f64 reference (computed first, once per behaviour per process)
# ---------------------------------------------------------------------------
_REFERENCES: dict[str, dict] = {}
_CANDIDATES: dict[tuple, dict] = {}


def _reference(name):
    if name not in _REFERENCES:
        spec = _SPECS[name]
        try:
            record, smoke_record, metrics = _run_cell(
                spec, "cpu", "f64", smoke=False, fast_math=True
            )
            _REFERENCES[name] = {
                "record": record,
                "smoke": smoke_record,
                "metrics": metrics,
                "anchor": _anchor(spec, record),
            }
        finally:
            _restore_cpu_runtime()
    return _REFERENCES[name]


@pytest.fixture(scope="module", autouse=True)
def _leave_cpu_runtime():
    yield
    _restore_cpu_runtime()


@pytest.fixture(scope="module", autouse=True)
def _default_evidence_dir(tmp_path_factory):
    """Write evidence under a temporary directory unless the env var overrides it."""

    global _DEFAULT_EVIDENCE
    _DEFAULT_EVIDENCE = tmp_path_factory.mktemp("backend_portability_evidence")
    yield
    _DEFAULT_EVIDENCE = None


def _fast_math_modes():
    """Candidate fast_math values selected by ``BACKEND_PORTABILITY_FAST_MATH`` (default: on only)."""

    raw = os.environ.get("BACKEND_PORTABILITY_FAST_MATH", "1").strip().lower()
    modes = {"1": (True,), "0": (False,), "both": (True, False)}
    if raw not in modes:
        raise ValueError(f"BACKEND_PORTABILITY_FAST_MATH={raw!r}: expected one of {sorted(modes)}")
    return modes[raw]


def _cell_key(name, fast_math):
    return name if fast_math else f"{name}_cell_fast_math_false"


def _cell_params():
    params = []
    for fast_math in _fast_math_modes():
        suffix = "" if fast_math else "-fast_math_false"
        for name in _BEHAVIOURS:
            for dtype in _DTYPES:
                for arch in _ARCHS:
                    marks = ()
                    if name == "hencky_hill48" and dtype == "f32":
                        marks = (pytest.mark.xfail(strict=True, reason=_HENCKY_F32),)
                    if name == "yld2004" and arch == "metal" and dtype == "f32":
                        # Only the documented compile failure (a Taichi
                        # RuntimeError) is expected; a tolerance AssertionError
                        # stays a FAIL and a clean compile + pass reports XPASS
                        # without failing the run.
                        marks = (
                            pytest.mark.xfail(strict=False, raises=RuntimeError, reason=_ISSUE_751),
                        )
                    params.append(
                        pytest.param(
                            name,
                            dtype,
                            arch,
                            fast_math,
                            marks=marks,
                            id=f"{name}-{dtype}-{arch}{suffix}",
                        )
                    )
    return params


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("name", "dtype", "arch", "fast_math"), _cell_params())
def test_backend_portability_cell(name, dtype, arch, fast_math, request):
    """One (behaviour, dtype, arch, fast_math) certification cell against the CPU-f64 run."""

    selected = _selected_arch()
    if selected is not None and arch != selected:
        pytest.skip(f"deselected: TI_ARCH={_REQUESTED_ARCH} certifies {selected} only")
    if arch != "cpu":
        reason = _probe(arch, dtype)
        if reason is not None:
            if "fell back" not in reason:
                # The backend exists but cannot express this dtype: a measured
                # capability limit, recorded as evidence (not a code failure).
                _record(
                    arch, dtype, _cell_key(name, fast_math), {"status": "skip", "reason": reason}
                )
            pytest.skip(reason)

    spec = _SPECS[name]
    reference = _reference(name)
    smoke = arch in _SMOKE_ONLY_ARCHS
    marker = request.node.get_closest_marker("xfail")
    payload = {
        "status": "running",
        "expected_failure": marker.kwargs.get("reason") if marker else None,
        "reference_metrics": reference["metrics"],
    }
    try:
        gate = None
        if dtype == "f32" and not spec.finite:
            gate = _derived_tangent_gate(name)
            payload["f32_tangent_derived_gate"] = gate
        tangent_gate = gate["gate"] if gate else None
        record, smoke_record, metrics = _run_cell(
            spec,
            arch,
            dtype,
            smoke=smoke,
            fast_math=fast_math,
            rel_tol=_f32_recipe(spec, dtype),
        )
        payload["metrics"] = metrics
        smoke_report, violations = _compare(
            smoke_record, reference["smoke"], dtype, tangent_gate=tangent_gate
        )
        violations = [f"smoke_step.{v}" for v in violations]
        payload["smoke_step_comparison"] = smoke_report
        if record is not None:
            _CANDIDATES[(name, dtype, arch, fast_math)] = record
            report, more = _compare(record, reference["record"], dtype, tangent_gate=tangent_gate)
            payload["trajectory_comparison"] = report
            payload["worst"] = _worst(report)
            violations = violations + more
        else:
            payload["worst"] = _worst(smoke_report)
        if arch == "cpu" and dtype == "f64":
            payload["oracle_anchor"] = reference["anchor"]
        payload["violations"] = violations
        payload["status"] = "fail" if violations else "pass"
    except BaseException as exc:
        payload["status"] = "fail"
        payload["failure"] = f"{type(exc).__name__}: {exc}"
        payload["traceback"] = traceback.format_exc(limit=8)
        raise
    finally:
        expected_raises = marker.kwargs.get("raises") if marker is not None else None
        if (
            marker is not None
            and payload["status"] == "fail"
            and (
                expected_raises is None
                or str(payload.get("failure", "")).startswith("RuntimeError")
            )
        ):
            payload["status"] = "xfail"
        _record(arch, dtype, _cell_key(name, fast_math), payload)
        _restore_cpu_runtime()
    assert not violations, f"{name}/{dtype}/{arch}/fast_math={fast_math}: " + "; ".join(violations)


@pytest.mark.parametrize("name", _BEHAVIOURS)
def test_cpu_f64_reference_matches_independent_oracle(name):
    """The CPU-f64 reference itself satisfies independent oracle equations."""

    spec = _SPECS[name]
    reference = _reference(name)
    anchor = reference["anchor"]
    record = reference["record"]
    assert np.all(record["converged"] == 1.0)
    assert len(anchor["plastic_steps"]) >= 4, anchor
    assert np.any(~_plastic_mask(spec, record)), "path must contain elastic steps"
    if not spec.finite:
        assert anchor["normality_steps"] >= 4, anchor
    if name == "nixon":
        # The path must exercise the knot-split return on every backend.
        assert anchor["split_steps_bookkeeping_only"], anchor
    bad = _anchor_violations(spec, anchor)
    assert not bad, f"{name}: " + "; ".join(bad)


def test_cross_backend_comparison_detects_plausible_wrong_results():
    """The certification predicate is not vacuous: plausible errors go red."""

    reference = _reference("hill48")["record"]
    clean, clean_violations = _compare(reference, reference, "f64")
    assert not clean_violations and all(v.get("bitwise_equal", True) for v in clean.values())

    def mutated(fn):
        return {
            k: (fn(k, np.array(v)) if not k.startswith("_") else v) for k, v in reference.items()
        }

    # 1. engineering/tensorial shear slip: half factor on the shear stress slots.
    half_shear = mutated(
        lambda k, v: v * np.array([1, 1, 1, 0.5, 0.5, 0.5]) if k == "stress" else v
    )
    # 2. Voigt slot swap xz <-> yz (canonical order violation).
    swapped = mutated(lambda k, v: v[..., [0, 1, 2, 3, 5, 4]] if k == "stress" else v)
    # 3. tangent shear columns doubled (raw-vs-engineering strain columns).
    tangent_cols = mutated(
        lambda k, v: v * np.array([1, 1, 1, 2, 2, 2])[None, None, :] if k == "tangent" else v
    )
    # 4. an f32-precision result presented as f64.
    rounded = mutated(
        lambda k, v: v.astype(np.float32).astype(np.float64) if v.dtype.kind == "f" else v
    )
    # 5. one extra Newton iteration reported on a plastic step.
    iterations = mutated(lambda k, v: v + (np.arange(v.size) == 5) if k == "iterations" else v)
    outcomes = {}
    for label, candidate, dtype in (
        ("half_shear_f64", half_shear, "f64"),
        ("half_shear_f32", half_shear, "f32"),
        ("slot_swap_f32", swapped, "f32"),
        ("tangent_shear_columns_f32", tangent_cols, "f32"),
        ("f32_rounded_as_f64", rounded, "f64"),
        ("extra_iteration_f64", iterations, "f64"),
    ):
        _, violations = _compare(candidate, reference, dtype)
        outcomes[label] = violations
    print("[backend-portability mutants]", {k: len(v) for k, v in outcomes.items()})
    for label, violations in outcomes.items():
        assert violations, f"mutant {label} was not detected"
    # The f32 predicate accepts the same f32 rounding it must tolerate.
    assert not _compare(rounded, reference, "f32")[1]
    # The oracle anchor independently rejects the half-shear trajectory.
    bad_anchor = _small_anchor(_SPECS["hill48"], half_shear, _C_RAW)
    assert bad_anchor["max_normality_residual"] > 1.0e3 * _ANCHOR_TOL, bad_anchor


def test_device_level_wrong_hill_coefficients_are_detected():
    """A compiled material-frame transcription error (L and N swapped) is red."""

    spec = _SPECS["hill48"]
    reference = _reference("hill48")["record"]
    wrong = (*_ANISO_HILL[:3], _ANISO_HILL[5], _ANISO_HILL[4], _ANISO_HILL[3])
    try:
        record, _smoke_record, _metrics = _run_cell(
            spec, "cpu", "f64", smoke=False, hill_coeffs=wrong
        )
    finally:
        _restore_cpu_runtime()
    report, violations = _compare(record, reference, "f32")
    print("[backend-portability device mutant L<->N]", _worst(report))
    assert violations, "swapped Hill shear coefficients were not detected at f32 tolerance"
    bad_anchor = _small_anchor(spec, record, _C_RAW)
    assert bad_anchor["max_consistency_residual"] > 1.0e3 * _ANCHOR_TOL, bad_anchor


def test_f32_fast_math_off_delta():
    """Record Hill48 f32 with fast_math=False against fast_math=True and f64."""

    selected = _selected_arch() or "cpu"
    if selected in _SMOKE_ONLY_ARCHS:
        pytest.skip(f"{selected} is compile-smoke only; the fast_math delta needs a full path")
    if selected != "cpu":
        reason = _probe(selected, "f32")
        if reason is not None:
            pytest.skip(reason)
    spec = _SPECS["hill48"]
    reference = _reference("hill48")["record"]
    try:
        default = _CANDIDATES.get(("hill48", "f32", selected, True))
        recipe = _f32_recipe(spec, "f32")
        if default is None:
            default, _, _ = _run_cell(spec, selected, "f32", smoke=False, rel_tol=recipe)
        strict, _, metrics = _run_cell(
            spec, selected, "f32", smoke=False, fast_math=False, rel_tol=recipe
        )
    finally:
        _restore_cpu_runtime()
    gate = _derived_tangent_gate("hill48")
    strict_report, strict_violations = _compare(strict, reference, "f32", tangent_gate=gate["gate"])
    delta = {
        key: float(np.max(np.abs(np.asarray(strict[key]) - np.asarray(default[key]))))
        for key in ("stress", "tangent", "peeq", "dlam")
    }
    payload = {
        "status": "fail" if strict_violations else "pass",
        "metrics": metrics,
        "fast_math_false_vs_f64": strict_report,
        "f32_tangent_derived_gate": gate,
        "worst": _worst(strict_report),
        "max_abs_delta_fast_math_false_vs_true": delta,
        "violations": strict_violations,
    }
    _record(selected, "f32", "hill48_fast_math_false", payload)
    print("[backend-portability fast_math=False delta]", delta, _worst(strict_report))
    assert not strict_violations, "; ".join(strict_violations)


_SWEEP_CACHE: dict[tuple, dict] = {}


@pytest.mark.parametrize("rel_tol", _F32_SWEEP_REL_TOL, ids=lambda value: f"{value:.0e}")
@pytest.mark.parametrize("name", _SWEEP_BEHAVIOURS)
def test_f32_state_tolerance_sweep(name, rel_tol):
    """Measure f32 error vs CPU-f64 at each requested f32 Newton tolerance.

    A measurement, not a gate: the certified recipe (_F32_CERTIFIED_REL_TOL)
    is the loosest rel_tol whose state error passes 1e-5 for Hill48 and Nixon;
    the certification cells enforce it.  Tolerances below the block's f32
    floor (16 eps) are clamped by the block, so requested and effective
    values are both recorded and identical effective values are not re-run.
    """

    selected = _selected_arch() or "cpu"
    if selected != "cpu":
        pytest.skip(f"the f32 tolerance sweep is a CPU-only measurement (TI_ARCH={selected})")
    spec = _SPECS[name]
    reference = _reference(name)["record"]
    gate = _derived_tangent_gate(name)
    effective = max(float(rel_tol), convergence_tolerance_floor(ti.f32))
    key = (name, effective)
    if key not in _SWEEP_CACHE:
        try:
            record, _smoke_record, metrics = _run_cell(
                spec, "cpu", "f32", smoke=False, rel_tol=rel_tol, light=True
            )
        finally:
            _restore_cpu_runtime()
        report, violations = _compare(record, reference, "f32", tangent_gate=gate["gate"])
        state = {
            k: v["max_scaled_error"]
            for k, v in report.items()
            if "max_scaled_error" in v and k not in _TANGENT_KEYS
        }
        _SWEEP_CACHE[key] = {
            "metrics": metrics,
            "state_scaled_errors": state,
            "worst_state": max(state.items(), key=lambda item: item[1]),
            "tangent_scaled_error": report["tangent"]["max_scaled_error"],
            "tangent_gate": gate["gate"],
            "state_violations": [v for v in violations if not v.startswith("tangent")],
            "tangent_violations": [v for v in violations if v.startswith("tangent")],
            "all_converged": bool(np.all(record["converged"] == 1.0)),
        }
    result = dict(_SWEEP_CACHE[key])
    result.update(
        {
            "requested_rel_tol": float(rel_tol),
            "effective_rel_tol": result["metrics"]["newton_tolerance"]["effective_rel_tol"],
            "passes_state_gate": not result["state_violations"] and result["all_converged"],
            "passes_tangent_gate": not result["tangent_violations"],
        }
    )
    _record("cpu", "f32", f"{name}_f32_sweep_rel_tol_{float(rel_tol):.0e}", result)
    print(
        "[backend-portability f32 sweep]",
        name,
        f"requested={float(rel_tol):.1e}",
        f"effective={result['effective_rel_tol']:.3e}",
        "worst_state=",
        result["worst_state"],
        f"tangent={result['tangent_scaled_error']:.3e}",
        f"gate={result['tangent_gate']:.3e}",
        "iterations=",
        result["metrics"]["newton"]["iterations"]["mean_plastic"],
        result["metrics"]["newton"]["iterations"]["max"],
    )
    assert result["all_converged"] or rel_tol < _F32_SHIPPED_REL_TOL, result


@pytest.mark.parametrize("name", _SWEEP_BEHAVIOURS)
def test_f32_criterion_roundoff_is_measured(name):
    """Record measured c_n, f32 Hessian error, fallback columns and the gate."""

    selected = _selected_arch() or "cpu"
    if selected != "cpu":
        pytest.skip(f"the c_n measurement is a CPU-only measurement (TI_ARCH={selected})")
    gate = _derived_tangent_gate(name)
    _record("cpu", "f32", f"{name}_f32_roundoff_measurement", gate)
    print(
        "[backend-portability measured c_n]",
        name,
        f"max_c_n={gate['max_c_n']:.3g}",
        f"max_hessian_rel_error={gate['max_hessian_rel_error']:.3e}",
        f"model_gate={gate['model_gate_c_n_1']:.4e}",
        f"measured_gate={gate['gate']:.4e}",
        [(r["step"], round(r["c_n"], 2), r["fallback_columns_f32"]) for r in gate["per_step"]],
    )
    assert np.isfinite(gate["gate"]) and gate["max_c_n"] >= 0.0
