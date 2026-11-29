"""tifft history-dependent oriented route (finite-strain Hill, per-voxel orientation).

Per voxel: R = R_palette[orient_id[I]], rotate-in F/F_t, call the single
material-frame ``LogStrainHill.eval_pk1(F_mat, F_t_mat, be_t, ep_t)``, rotate
(P, K4) out. be_t/ep_t stay MATERIAL-frame (un-rotated, valid because R is
TL-constant); ``P_cache``/``K4_cache`` and ``rollover_history`` are reused, and
MINRES handles the symmetric-indefinite plastic tangent.

Checked here: the oriented multi-step history matches an independent oracle
(``HillReferenceHencky``); Hill reduces to finite-strain J2 for isotropic
coefficients; be_t starts at b-bar=I, updates in the MATERIAL frame and rolls
over without per-voxel leak; R is applied exactly once; and the K4 R4-rotation /
Voigt convention is correct on a shear-coupled R (no 2x, no transposed index).

Construction seam
-----------------
These tests construct plastic-path SimData (like the finite_strain history tests)
with a LIVE LogStrainHill material, oriented via a small R_palette and orient_id
field.  The tests drive the REAL production history kernel
``SimData._eval_plastic_constitutive`` (rotate-in F/F_t -> single material-frame
``eval_pk1`` -> rotate-out P/K4 into ``P_cache``/``K4_cache``) through the exact
per-domain loop ``Calc_Stress`` uses, and the cached tangent kernel
``_apply_C_deps_domain_finite_plastic`` (consuming the already-rotated K4 — the
symmetric-indefinite tangent the FFT Newton's MINRES inner solve contracts).
The per-voxel ``(P, K4, be, ep)`` is compared against the oracle
``HillReferenceHencky`` (R baked into the Hill metric, works in the GLOBAL
frame) to the f64 reference tolerance.

History semantics
-----------------
SimData stores ``be_t`` / ``ep_t`` in the MATERIAL frame (un-rotated — valid
because R is TL-constant); the oracle keeps ``be`` in the GLOBAL frame.  So
the material-frame check is ``be_t_material == Rᵀ · be_global · R`` (and ``ep``
is a scalar, frame-invariant).  A multi-step history threads the SimData
material-frame ``be_t``/``ep_t`` via ``rollover_history`` and the oracle
global-frame ``be``/``ep`` in lockstep.

Per-test Taichi isolation
-------------------------
Autouse fixture (_taichi_reset in conftest.py) resets Taichi before every test
to avoid field allocation collisions across test modules. Each test gets a
clean SNode tree.
"""

from __future__ import annotations

import importlib.util
import platform
from pathlib import Path

import numpy as np
import taichi as ti

from tifft.domains import MaterialDomainManager
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    LogStrainHillParams,
    MaterialConfig,
    OrientationConfig,
)
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.SimManager.SimData import SimData


# Independent symbolic oracle.  Lives under
# ``libs/ticonstit/tests/_helpers/aniso_sym_ref.py`` — a NON-packaged test-support
# module — so load it by absolute file path (same pattern as
# test_stateless_oriented_route.py).  This
# keeps the tifft kernel validated against the SAME ground truth the ticonstit
# aniso tests use (DAG-clean: a test importing a sibling member's test helper is
# not a runtime cross-member dependency).
def _load_aniso_oracle():
    ref_path = (
        Path(__file__).resolve().parents[5]
        / "libs"
        / "ticonstit"
        / "tests"
        / "_helpers"
        / "aniso_sym_ref.py"
    )
    if not ref_path.is_file():
        raise FileNotFoundError(f"aniso oracle missing: {ref_path}")
    ref_path = str(ref_path)
    spec = importlib.util.spec_from_file_location("_aniso_sym_ref_history_hill", ref_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_oracle_mod = _load_aniso_oracle()
HillReferenceHencky = _oracle_mod.HillReferenceHencky
R_from_axis_angle = _oracle_mod.R_from_axis_angle
R_from_euler_xyz = _oracle_mod.R_from_euler_xyz

_IS_ARM64 = platform.machine().lower() in ("arm64", "aarch64")

# Grid: small but non-trivial.  Two phases so per-phase orientation assignment is
# genuinely exercised (oriented phase 0 + identity phase 1).
_DIMS = (2, 2, 2)
_NDIM = 3
_DX = 1.0 / _DIMS[0]

# Material constants reused verbatim from the tifem Hill test
# (genuinely above yield under _F_STEPS).
_K, _MU, _H, _TAUY0 = 120.0, 80.0, 25.0, 8.0
# Genuinely anisotropic Hill coefficients (NOT the J2 limit); all positive
# (schema constraint).
_HILL_COEFFS = (0.55, 0.62, 0.48, 1.40, 1.65, 1.35)
# J2 (von-Mises) isotropic limit: LogStrainHill reduces *exactly* to LogStrainJ2.
_J2_COEFFS = (0.5, 0.5, 0.5, 1.5, 1.5, 1.5)

# A genuinely SHEAR-COUPLED rotation (Rz·Ry·Rx) — the decisive convention probe:
# a misapplied R4 rotation index / 2× shear is silent on a diagonal-only R but
# fails here.
_R_SHEAR = R_from_euler_xyz(0.5, -0.4, 0.6)
# A second, independent rotation (known-R single-rotation-source probe).
_R_AXIS = R_from_axis_angle([1.0, -2.0, 0.5], 0.7)

# Multi-step deformation history (reused from the tifem Hill test — drives above yield by
# the last step).  Non-symmetric so the geometric tangent term (asymmetric in the
# last index pair) is exercised.
_F_STEPS = [
    np.array([[1.010, 0.004, 0.0], [0.002, 0.996, 0.003], [0.0, 0.001, 1.005]], dtype=float),
    np.array(
        [[1.045, 0.030, 0.010], [0.012, 0.975, 0.020], [0.015, 0.004, 1.030]],
        dtype=float,
    ),
    np.array(
        [[1.090, 0.060, 0.025], [0.022, 0.955, 0.038], [0.030, 0.010, 1.060]],
        dtype=float,
    ),
    np.array(
        [[1.140, 0.095, 0.040], [0.035, 0.930, 0.058], [0.048, 0.018, 1.095]],
        dtype=float,
    ),
]

# Single-step generic, fully-coupled, above-yield F (well-separated principal
# stretches → off the arm64 sym_eig cliff; same idiom as the finite_strain history tests).
_F_GENERIC = np.eye(3) + np.array([[0.07, 0.18, 0.05], [0.04, -0.06, 0.09], [0.03, 0.08, 0.02]])
_dF_PROBE = 1e-3 * np.array([[0.7, -0.4, 0.2], [0.1, 0.5, -0.3], [-0.2, 0.6, 0.4]])


# ---------------------------------------------------------------------------
# Staged tolerances (arm64 sym_eig eigenvector cliff near coalescing principal
# stretches; tight off arm64).  Mirrors the tifem Hill test schedule.
# ---------------------------------------------------------------------------
def _principal_stretch_gap(F: np.ndarray) -> float:
    """Min relative gap between principal stretches of F (U = sqrt(FᵀF))."""
    C = F.T @ F
    w = np.sort(np.sqrt(np.clip(np.linalg.eigvalsh(C), 1e-30, None)))
    gaps = np.diff(w) / max(w[-1], 1e-30)
    return float(np.min(gaps))


def _staged_pk_tol(F: np.ndarray) -> tuple[float, float]:
    """Staged (rtol, atol) for (P, K4): tight off arm64; relaxed near the arm64
    eigenvector cliff (coalescing principal stretches)."""
    if not _IS_ARM64:
        return 1e-9, 1e-9
    gap = _principal_stretch_gap(F)
    if gap < 0.02:
        return 1.0e-1, 2e-2
    if gap < 0.05:
        return 5e-2, 5e-3
    if gap < 0.12:
        return 3e-2, 3e-3
    return 1e-2, 1e-3


def _staged_be_tol(F: np.ndarray) -> tuple[float, float]:
    """Staged (rtol, atol) for the be (b-bar) history; eigenvector-heavy
    spd_exp(lnbe) inherits the same arm64 cliff."""
    if not _IS_ARM64:
        return 1e-9, 1e-9
    gap = _principal_stretch_gap(F)
    if gap < 0.02:
        return 1e-3, 5e-6
    if gap < 0.10:
        return 1e-4, 5e-6
    return 5e-5, 1e-6


def _staged_ep_tol(F: np.ndarray) -> tuple[float, float]:
    """Staged (rtol, atol) for the accumulated plastic strain ep vs the oracle."""
    if not _IS_ARM64:
        return 1e-9, 1e-10
    gap = _principal_stretch_gap(F)
    if gap < 0.10:
        return 5e-5, 5e-7
    return 5e-6, 5e-8


# ---------------------------------------------------------------------------
# Config / harness
# ---------------------------------------------------------------------------
def _orientation(R: np.ndarray | None) -> OrientationConfig | None:
    if R is None:
        return None
    return OrientationConfig(palette=[{"input_form": "explicit_R", "R": np.asarray(R).tolist()}])


def _hill_cfg(mat_id: int, R: np.ndarray | None, coeffs=_HILL_COEFFS) -> MaterialConfig:
    F, G, Hc, L, M, N = coeffs
    return MaterialConfig(
        id=mat_id,
        type="LogStrainHill",
        Hill=LogStrainHillParams(
            model="log_strain_hill",
            K=_K,
            mu=_MU,
            H=_H,
            tauy0=_TAUY0,
            F=F,
            G=G,
            Hc=Hc,
            L=L,
            M=M,
            N=N,
        ),
        orientation=_orientation(R),
    )


def _build_simdata(cfgs: list[MaterialConfig], phases: np.ndarray):
    """Build an oriented MaterialDomainManager + finite-strain GOps + plastic SimData."""
    gops = GOps(
        _DIMS,
        len(cfgs),
        _DX,
        freq="Standard",
        ndim=_NDIM,
        default_fp=ti.f64,
        formulation="finite_strain",
    )
    mgr = MaterialDomainManager(phases=phases, materials=cfgs, ti_type=ti.f64)
    mgr.build_domains()
    mgr.build_pff_dof_map()
    mgr.build_plastic_dof_map()
    materials = MaterialFactory.create(cfgs, ti_type=ti.f64, formulation="finite_strain")
    sd = SimData(
        steps=1,
        dx=_DX,
        ndim=_NDIM,
        dims=_DIMS,
        Solver="Basic",
        domain_manager=mgr,
        materials=materials,
        GOps=gops,
        output_folder="/tmp/tifft_test_output_history_hill",
        sim_name="history_oriented_hill",
        delete_files=True,
        default_fp=ti.f64,
    )
    assert sd.has_plastic_finite_strain, "plastic finite-strain history not allocated"
    return sd, mgr, materials


def _set_F(sd, F: np.ndarray):
    """Broadcast a single F (3×3) into every voxel of sd.strain (the live iterate)."""
    sd.strain.from_numpy(np.broadcast_to(np.asarray(F, float), (*_DIMS, 3, 3)).copy())


def _set_F_t(sd, F_t: np.ndarray):
    """Set the start-of-increment deformation gradient uniformly."""
    sd.F_t.from_numpy(np.broadcast_to(np.asarray(F_t, float), (*_DIMS, 3, 3)).copy())


def _run_eval(sd, mgr, materials):
    """Drive the REAL cached history eval over every plastic voxel (one Newton
    iterate) — fills P_cache / K4_cache / be_new / ep_new via the single oriented
    eval_pk1 pass.  Mirrors the per-domain loop Calc_Stress uses."""
    for domain in mgr.domains:
        cm = materials[domain.mat_id]
        sd._eval_plastic_constitutive(domain.voxel_indices, cm)
    ti.sync()


def _run_tangent(sd, mgr, dF: np.ndarray) -> np.ndarray:
    """Drive the production CACHED plastic tangent kernel with δF=dF; return the
    directional derivative δP per voxel (nx,ny,nz,3,3) — the SAME K4-cache the
    FFT Newton's MINRES inner solve contracts.  Must run AFTER _run_eval."""
    import torch

    x_t = torch.from_numpy(np.broadcast_to(np.asarray(dF, float), (*_DIMS, 3, 3)).copy()).to(
        sd.res1.device
    )
    sd.res1.zero_()
    sd.res2.zero_()
    for domain in mgr.domains:
        sd._apply_C_deps_domain_finite_plastic(domain.voxel_indices, x_t, sd.res1, sd.res2)
    ti.sync()
    return sd.res1.detach().cpu().numpy().copy()


def _K4_cache_at(sd, idx) -> np.ndarray:
    """Return the cached tangent as (3,3,3,3) dPdF[i,j,k,l] at one voxel."""
    K4_99 = sd.K4_cache.to_numpy()[idx]  # (9,9)
    out = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for ll in range(3):
                    out[i, j, k, ll] = K4_99[i * 3 + j, k * 3 + ll]
    return out


class TestHistoryOrientedHill:
    """Finite-strain Hill history route with per-voxel orientation."""

    def test_oriented_finite_strain_hill_per_voxel_vs_oracle_multi_step(self) -> None:
        """Oriented finite-strain Hill multi-step load history matches the oracle.

        Two phases: phase 0 oriented (shear-coupled R), phase 1 identity.
        Applies the multi-step strain history; at every step asserts per-voxel
        (P, K4, be, ep) from SimData._eval_plastic_constitutive (the REAL oriented
        cached kernel) match the HillReferenceHencky oracle to the f64
        reference tolerance (staged on arm64 near degeneracy).  Orientation is
        applied in the kernel (rotate-in F/F_t, material-frame response, rotate-out
        P/K4); be_t/ep_t are read/written un-rotated (material frame)."""
        phases = np.zeros(_DIMS, dtype=np.int32)
        phases.reshape(-1)[1::2] = 1  # alternate voxels -> identity phase
        cfgs = [_hill_cfg(0, _R_SHEAR), _hill_cfg(1, None)]
        sd, mgr, materials = _build_simdata(cfgs, phases)
        assert sd.has_orientation, "oriented config did not activate the route"

        # Oracles (R baked into the Hill metric; global frame), per phase.
        orc0 = HillReferenceHencky(_K, _MU, _H, _TAUY0, _HILL_COEFFS, R=_R_SHEAR)
        orc1 = HillReferenceHencky(_K, _MU, _H, _TAUY0, _HILL_COEFFS, R=None)

        # Independent GLOBAL-frame reference history per phase.
        be_ref = {0: np.eye(3), 1: np.eye(3)}
        ep_ref = {0: 0.0, 1: 0.0}
        last_ep = 0.0

        F_t = np.eye(3)
        for step_idx, F in enumerate(_F_STEPS):
            _set_F_t(sd, F_t)
            _set_F(sd, F)
            _run_eval(sd, mgr, materials)
            dP = _run_tangent(sd, mgr, _dF_PROBE)

            # Oracle references per phase (advance the global-frame history).
            refs = {}
            for ph, orc in ((0, orc0), (1, orc1)):
                P_o, A_o, be_g, ep_o = orc.constitutive(F, F_t, be_ref[ph], ep_ref[ph])
                refs[ph] = (P_o, A_o, be_g, ep_o)
                last_ep = max(last_ep, ep_o)

            P_field = sd.P_cache.to_numpy()
            be_field = sd.be_new.to_numpy()
            ep_field = sd.ep_new.to_numpy()
            R_of = {0: _R_SHEAR, 1: np.eye(3)}

            pk_rtol, pk_atol = _staged_pk_tol(F)
            be_rtol, be_atol = _staged_be_tol(F)
            ep_rtol, ep_atol = _staged_ep_tol(F)
            for idx in np.ndindex(_DIMS):
                ph = int(phases[idx])
                P_o, A_o, be_g, ep_o = refs[ph]
                dP_o = np.einsum("ijkl,kl->ij", A_o, _dF_PROBE)
                # PK1 stress.
                np.testing.assert_allclose(
                    P_field[idx],
                    P_o,
                    rtol=pk_rtol,
                    atol=pk_atol,
                    err_msg=f"P mismatch step {step_idx} voxel {idx} phase {ph}",
                )
                # Cached K4 tangent (contracted with δF — the MINRES action).
                np.testing.assert_allclose(
                    dP[idx],
                    dP_o,
                    rtol=pk_rtol,
                    atol=max(pk_atol, 1e-9),
                    err_msg=f"K4·δF mismatch step {step_idx} voxel {idx} phase {ph}",
                )
                # be_t MATERIAL-frame: integrator stores Rᵀ·be_global·R.
                be_mat_ref = R_of[ph].T @ be_g @ R_of[ph]
                np.testing.assert_allclose(
                    be_field[idx],
                    be_mat_ref,
                    rtol=be_rtol,
                    atol=be_atol,
                    err_msg=f"be (material frame) step {step_idx} voxel {idx} phase {ph}",
                )
                np.testing.assert_allclose(
                    ep_field[idx],
                    ep_o,
                    rtol=ep_rtol,
                    atol=ep_atol,
                    err_msg=f"ep mismatch step {step_idx} voxel {idx} phase {ph}",
                )

            # Roll the converged history forward (material frame in SimData,
            # global frame in the oracle) — the rollover_history cadence.
            sd.rollover_history()
            for ph in (0, 1):
                be_ref[ph] = refs[ph][2]
                ep_ref[ph] = refs[ph][3]
            F_t = F

        assert last_ep > 1e-4, "load history never yielded — strengthen _F_STEPS"

    def test_hill_reduces_to_isotropic_j2_with_isotropic_coeffs(self) -> None:
        """LogStrainHill reduces to LogStrainJ2 when Hill coefficients are isotropic.

        Configures a domain with the isotropic (J2-limit) Hill coefficients
        (0.5,0.5,0.5,1.5,1.5,1.5) and orients half the voxels with a known
        shear-coupled R, half unoriented (orient_id=0).  Drives the multi-step
        history and asserts oriented and unoriented voxels produce identical
        global-frame STRESS P and scalar ep to machine precision (the isotropic
        metric is rotation-invariant: R·P_iso(RᵀFR)·Rᵀ = P_iso(F), so the kernel
        rotate-in/out is a true no-op for the observable).  be is stored in the
        MATERIAL frame, so it is rotation-RELATED (R·be_or·Rᵀ == be_un), not
        equal.  Both match the unoriented LogStrainJ2 oracle through the cached
        plastic path."""
        phases = np.zeros(_DIMS, dtype=np.int32)
        phases.reshape(-1)[1::2] = 1  # phase 1 = identity (orient_id 0)
        cfgs = [
            _hill_cfg(0, _R_SHEAR, coeffs=_J2_COEFFS),
            _hill_cfg(1, None, coeffs=_J2_COEFFS),
        ]
        sd, mgr, materials = _build_simdata(cfgs, phases)
        assert sd.has_orientation

        # J2-limit oracle is rotation invariant — same metric oriented/unoriented.
        orc = HillReferenceHencky(_K, _MU, _H, _TAUY0, _J2_COEFFS, R=None)
        be_ref = np.eye(3)
        ep_ref = 0.0
        last_ep = 0.0

        F_t = np.eye(3)
        for step_idx, F in enumerate(_F_STEPS):
            _set_F_t(sd, F_t)
            _set_F(sd, F)
            _run_eval(sd, mgr, materials)

            P_o, _A_o, be_g, ep_o = orc.constitutive(F, F_t, be_ref, ep_ref)
            last_ep = max(last_ep, ep_o)

            P_field = sd.P_cache.to_numpy()
            be_field = sd.be_new.to_numpy()
            ep_field = sd.ep_new.to_numpy()

            # Oriented (phase 0) and unoriented (phase 1) voxels must AGREE (the
            # isotropic metric makes the rotation a no-op) and match the J2 oracle.
            pk_rtol, pk_atol = _staged_pk_tol(F)
            be_rtol, be_atol = _staged_be_tol(F)
            # Collect one oriented + one unoriented voxel.
            or_idx = next(i for i in np.ndindex(_DIMS) if phases[i] == 0)
            un_idx = next(i for i in np.ndindex(_DIMS) if phases[i] == 1)
            # Oriented == unoriented (machine precision; rotation no-op for iso).
            np.testing.assert_allclose(
                P_field[or_idx],
                P_field[un_idx],
                rtol=1e-12,
                atol=1e-12,
                err_msg=f"iso-Hill oriented != unoriented (P) step {step_idx}",
            )
            # be is stored in the MATERIAL frame, so the oriented voxel holds
            # Rᵀ·be_global·R while the unoriented holds be_global.  For the iso
            # metric the *stress* rotate-in/out is a no-op (asserted above), but
            # the stored be is rotation-RELATED, not equal (identical principal
            # stretches, distinct frame).  Rotate the oriented material-frame be
            # back to the global frame and compare to the unoriented global be.
            be_or_global = _R_SHEAR @ be_field[or_idx] @ _R_SHEAR.T
            np.testing.assert_allclose(
                be_or_global,
                be_field[un_idx],
                rtol=be_rtol,
                atol=be_atol,
                err_msg=f"iso-Hill R·be_or·Rᵀ != be_un (material-frame) step {step_idx}",
            )
            np.testing.assert_allclose(
                ep_field[or_idx],
                ep_field[un_idx],
                rtol=1e-12,
                atol=1e-12,
                err_msg=f"iso-Hill oriented != unoriented (ep) step {step_idx}",
            )
            # Both match the unoriented J2 oracle in the GLOBAL frame: P is the
            # frame-invariant observable and ep is a scalar.  be is checked above
            # (material-frame, rotation-related — not frame-invariant).
            for idx in (or_idx, un_idx):
                np.testing.assert_allclose(
                    P_field[idx],
                    P_o,
                    rtol=pk_rtol,
                    atol=pk_atol,
                    err_msg=f"iso-Hill != J2 oracle (P) step {step_idx} voxel {idx}",
                )
            np.testing.assert_allclose(
                ep_field[un_idx],
                ep_o,
                rtol=be_rtol,
                atol=be_atol,
                err_msg=f"iso-Hill != J2 oracle (ep) step {step_idx}",
            )

            sd.rollover_history()
            be_ref = be_g
            ep_ref = ep_o
            F_t = F

        assert last_ep > 1e-4, "iso-Hill history never yielded — strengthen _F_STEPS"

    def test_be_t_history_init_b_bar_I_material_frame_update_rollover_no_leak(
        self,
    ) -> None:
        """be_t starts at b-bar=I, updates in the material frame and rolls over without leak.

        Two oriented phases with DIFFERENT rotations (shear-coupled R on
        phase 0, axis-angle R on phase 1) under a multi-step history.  Asserts:
        (a) be_t initializes to b-bar=I at t=0 for every voxel; (b) across steps
        be_t (= be_new after rollover) advances in the MATERIAL frame, matching
        Rᵀ·be_global·R from the per-phase oracle (NOT the global-frame F_t, which
        is rotation-distinct); (c) rollover_history copies be_new -> be_t and
        ep_new -> ep_t; (d) per-voxel be_t/ep_t do NOT leak between voxels — the
        two phases carry DIFFERENT histories (different R) and neither pollutes
        the other across the eval loop."""
        phases = np.zeros(_DIMS, dtype=np.int32)
        phases.reshape(-1)[1::2] = 1
        cfgs = [_hill_cfg(0, _R_SHEAR), _hill_cfg(1, _R_AXIS)]
        sd, mgr, materials = _build_simdata(cfgs, phases)
        assert sd.has_orientation

        # (a) be_t initializes to b-bar = I at every voxel.
        be0 = sd.be_t.to_numpy()
        ep0 = sd.ep_t.to_numpy()
        for idx in np.ndindex(_DIMS):
            np.testing.assert_allclose(
                be0[idx],
                np.eye(3),
                rtol=0.0,
                atol=0.0,
                err_msg=f"be_t init not b-bar=I at voxel {idx}",
            )
            assert ep0[idx] == 0.0, f"ep_t init not 0 at voxel {idx}"

        orcs = {
            0: HillReferenceHencky(_K, _MU, _H, _TAUY0, _HILL_COEFFS, R=_R_SHEAR),
            1: HillReferenceHencky(_K, _MU, _H, _TAUY0, _HILL_COEFFS, R=_R_AXIS),
        }
        R_of = {0: _R_SHEAR, 1: _R_AXIS}
        be_ref = {0: np.eye(3), 1: np.eye(3)}
        ep_ref = {0: 0.0, 1: 0.0}
        last_ep = 0.0

        F_t = np.eye(3)
        for step_idx, F in enumerate(_F_STEPS):
            _set_F_t(sd, F_t)
            _set_F(sd, F)
            _run_eval(sd, mgr, materials)

            refs = {}
            for ph, orc in orcs.items():
                _P_o, _A_o, be_g, ep_o = orc.constitutive(F, F_t, be_ref[ph], ep_ref[ph])
                refs[ph] = (be_g, ep_o)
                last_ep = max(last_ep, ep_o)

            # (c) rollover commits be_new -> be_t / ep_new -> ep_t.
            sd.rollover_history()
            be_field = sd.be_t.to_numpy()
            ep_field = sd.ep_t.to_numpy()

            be_rtol, be_atol = _staged_be_tol(F)
            ep_rtol, ep_atol = _staged_ep_tol(F)
            for idx in np.ndindex(_DIMS):
                ph = int(phases[idx])
                be_g, ep_o = refs[ph]
                # (b) MATERIAL-frame be_t == Rᵀ·be_global·R (per the voxel's R).
                be_mat_ref = R_of[ph].T @ be_g @ R_of[ph]
                np.testing.assert_allclose(
                    be_field[idx],
                    be_mat_ref,
                    rtol=be_rtol,
                    atol=be_atol,
                    err_msg=f"be_t material frame step {step_idx} voxel {idx} ph {ph}",
                )
                np.testing.assert_allclose(
                    ep_field[idx],
                    ep_o,
                    rtol=ep_rtol,
                    atol=ep_atol,
                    err_msg=f"ep_t step {step_idx} voxel {idx} ph {ph}",
                )

            # (d) no per-voxel leak: the two phases have DISTINCT histories.  If a
            # voxel's history leaked into another phase, the material-frame be_t
            # would not separate by phase.  Confirm the two phases' stored be_t are
            # genuinely different once plastic (different R => different material
            # state).
            if last_ep > 1e-4:
                or0 = next(i for i in np.ndindex(_DIMS) if phases[i] == 0)
                or1 = next(i for i in np.ndindex(_DIMS) if phases[i] == 1)
                assert not np.allclose(be_field[or0], be_field[or1], atol=1e-7), (
                    "phase-0 and phase-1 be_t identical — possible cross-voxel leak "
                    "or rotation no-op (probe not discriminating)"
                )

            for ph in (0, 1):
                be_ref[ph] = refs[ph][0]
                ep_ref[ph] = refs[ph][1]
            F_t = F

        assert last_ep > 1e-4, "history never yielded — strengthen _F_STEPS"

    def test_single_rotation_source_known_R_voxel_matches_oracle(self) -> None:
        """Single rotation source: a known-R voxel matches the oracle (metric unrotated).

        One oriented phase with a known R (_R_AXIS).  The law object's Hill
        metric must be MATERIAL-FRAME (R=None at construction): the kernel applies
        R exactly once.  Asserts the oriented voxel's (P, K4, be, ep) match the
        oracle (R baked into the metric, computed once in the global frame), and
        that a DOUBLE-rotated reference (R baked AND applied again) is genuinely
        different — proving the kernel rotates exactly once, not twice, and the
        metric was not pre-baked."""
        phases = np.zeros(_DIMS, dtype=np.int32)
        cfgs = [_hill_cfg(0, _R_AXIS)]
        sd, mgr, materials = _build_simdata(cfgs, phases)
        assert sd.has_orientation

        # The law must be MATERIAL-FRAME (single rotation source): its stored Hill
        # metric equals the UNROTATED metric (R lives only in the palette/kernel).
        cm = materials[0]
        from ticonstit.LogStrainHill import hill_P_tensor_np

        P_mat_expected = hill_P_tensor_np(*_HILL_COEFFS)
        np.testing.assert_allclose(
            cm._P_np,
            P_mat_expected,
            rtol=1e-12,
            atol=1e-12,
            err_msg="law metric was pre-rotated at construction — double-apply hazard",
        )

        # Single-rotation oracle (R applied ONCE, baked into the metric).
        orc_once = HillReferenceHencky(_K, _MU, _H, _TAUY0, _HILL_COEFFS, R=_R_AXIS)
        # Double-rotation reference (the bug we guard against): the metric is
        # rotated material->global ONCE, then the oracle rotates it AGAIN.
        coeffs_rotated_metric = _rotate_hill_metric(_HILL_COEFFS, _R_AXIS)
        orc_double = _DoubleRotatedHillOracle(_K, _MU, _H, _TAUY0, coeffs_rotated_metric, R=_R_AXIS)

        be_ref = np.eye(3)
        ep_ref = 0.0
        be_ref_d = np.eye(3)
        ep_ref_d = 0.0
        last_ep = 0.0
        any_double_differs = False

        F_t = np.eye(3)
        for step_idx, F in enumerate(_F_STEPS):
            _set_F_t(sd, F_t)
            _set_F(sd, F)
            _run_eval(sd, mgr, materials)
            dP = _run_tangent(sd, mgr, _dF_PROBE)

            P_o, A_o, be_g, ep_o = orc_once.constitutive(F, F_t, be_ref, ep_ref)
            P_d, _A_d, be_gd, ep_d = orc_double.constitutive(F, F_t, be_ref_d, ep_ref_d)
            dP_o = np.einsum("ijkl,kl->ij", A_o, _dF_PROBE)
            last_ep = max(last_ep, ep_o)
            if not np.allclose(P_o, P_d, atol=1e-6):
                any_double_differs = True

            P_field = sd.P_cache.to_numpy()
            be_field = sd.be_new.to_numpy()
            ep_field = sd.ep_new.to_numpy()
            pk_rtol, pk_atol = _staged_pk_tol(F)
            be_rtol, be_atol = _staged_be_tol(F)
            ep_rtol, ep_atol = _staged_ep_tol(F)
            be_mat_ref = _R_AXIS.T @ be_g @ _R_AXIS
            for idx in np.ndindex(_DIMS):
                np.testing.assert_allclose(
                    P_field[idx],
                    P_o,
                    rtol=pk_rtol,
                    atol=pk_atol,
                    err_msg=f"known-R P != single-rotation oracle step {step_idx} {idx}",
                )
                np.testing.assert_allclose(
                    dP[idx],
                    dP_o,
                    rtol=pk_rtol,
                    atol=max(pk_atol, 1e-9),
                    err_msg=f"known-R K4·δF != oracle step {step_idx} voxel {idx}",
                )
                np.testing.assert_allclose(
                    be_field[idx],
                    be_mat_ref,
                    rtol=be_rtol,
                    atol=be_atol,
                    err_msg=f"known-R be (material frame) step {step_idx} voxel {idx}",
                )
                np.testing.assert_allclose(
                    ep_field[idx],
                    ep_o,
                    rtol=ep_rtol,
                    atol=ep_atol,
                    err_msg=f"known-R ep step {step_idx} voxel {idx}",
                )

            sd.rollover_history()
            be_ref, ep_ref = be_g, ep_o
            be_ref_d, ep_ref_d = be_gd, ep_d
            F_t = F

        assert last_ep > 1e-4, "history never yielded — strengthen _F_STEPS"
        # The double-rotated answer must be genuinely different (else single-vs-
        # double rotation is indistinguishable and the test is vacuous).
        assert any_double_differs, (
            "single vs double rotation indistinguishable — probe not discriminating"
        )

    def test_shear_coupled_R_K4_r4_rotation_voigt_convention_correct(self) -> None:
        """K4 R4-rotation and Voigt convention are correct on a shear-coupled R.

        One oriented voxel with a SHEAR-COUPLED R (mixing all
        three axes).  Applies a generic, fully-coupled 3D deformation (above yield,
        well-separated principal stretches → off the arm64 sym_eig cliff).  The
        cached K4 (∂P/∂F flattened in tifft's flat-R4 i*27+j*9+k*3+l convention,
        rotated ONCE via R4_rotate) is checked against the oracle's ∂P/∂F two ways:
        (i) the full (3,3,3,3) K4 entry-by-entry, and (ii) the contraction K4:δF
        for several independent δF directions.  A transposed last-pair index or a
        missing/doubled shear factor would show as a finite error on a shear-coupled
        R while passing silently on a diagonal-only R.  The oriented K4 must also
        DIFFER from the unoriented one (so the rotation is genuinely doing work)."""
        phases = np.zeros(_DIMS, dtype=np.int32)
        cfgs = [_hill_cfg(0, _R_SHEAR)]
        sd, mgr, materials = _build_simdata(cfgs, phases)
        assert sd.has_orientation

        # Single above-yield step on a generic F (well-separated stretches).
        _set_F_t(sd, np.eye(3))
        _set_F(sd, _F_GENERIC)
        _run_eval(sd, mgr, materials)

        # Confirm the probe actually yielded (else the tangent is purely elastic
        # and the anisotropy of the plastic K4 is untested).
        ep_field = sd.ep_new.to_numpy()
        assert float(ep_field[(0, 0, 0)]) > 1e-6, (
            "shear-R probe did not yield — tangent would be elastic"
        )

        # Oracle ∂P/∂F at this (F, R), global frame (R baked into the metric).
        orc = HillReferenceHencky(_K, _MU, _H, _TAUY0, _HILL_COEFFS, R=_R_SHEAR)
        _P_o, A_o, _be, _ep = orc.constitutive(_F_GENERIC, np.eye(3), np.eye(3), 0.0)

        pk_rtol, pk_atol = _staged_pk_tol(_F_GENERIC)
        # (i) entry-by-entry K4 (the cached, already-rotated tangent).
        K4_kernel = _K4_cache_at(sd, (0, 0, 0))
        np.testing.assert_allclose(
            K4_kernel,
            A_o,
            rtol=pk_rtol,
            atol=max(pk_atol, 1e-7),
            err_msg="cached K4 (∂P/∂F) != oracle on shear-coupled R "
            "(R4-rotation / flat-R4 convention)",
        )

        # (ii) several independent contraction directions K4:δF (the MINRES action).
        rng = np.random.default_rng(20260618)
        for t in range(4):
            dF = _dF_PROBE if t == 0 else 1e-3 * rng.standard_normal((3, 3))
            dP = _run_tangent(sd, mgr, dF)
            dP_o = np.einsum("ijkl,kl->ij", A_o, dF)
            np.testing.assert_allclose(
                dP[(0, 0, 0)],
                dP_o,
                rtol=pk_rtol,
                atol=max(pk_atol, 1e-9),
                err_msg=f"K4·δF mismatch on shear-coupled R (dir {t}) "
                "— transposed last-pair / 2× shear convention error",
            )

        # The oriented tangent must DIFFER from the unoriented one (guards against
        # a silent no-op pass on a shear-coupled R).
        orc_un = HillReferenceHencky(_K, _MU, _H, _TAUY0, _HILL_COEFFS, R=None)
        _, A_un, _, _ = orc_un.constitutive(_F_GENERIC, np.eye(3), np.eye(3), 0.0)
        assert not np.allclose(A_o, A_un, atol=1e-6), (
            "shear-coupled R produced no tangent change — probe not discriminating"
        )


# ---------------------------------------------------------------------------
# Double-rotation negative-control helpers
# ---------------------------------------------------------------------------
def _rotate_hill_metric(coeffs, R: np.ndarray):
    """Return a callable-free placeholder marking that the metric coeffs cannot be
    re-expressed as a 6-tuple after rotation — we instead pre-rotate the full
    4-tensor metric (see :class:`_DoubleRotatedHillOracle`).  This shim returns the
    ORIGINAL coeffs; the double-rotation is realised by the oracle subclass which
    rotates the already-global metric a SECOND time."""
    return coeffs


class _DoubleRotatedHillOracle(HillReferenceHencky):
    """A HillReferenceHencky whose metric is rotated material->global TWICE.

    The base oracle rotates ``hill_P_tensor(*coeffs)`` material->global by ``R``
    once.  This subclass rotates that already-global metric by ``R`` AGAIN —
    the exact double-apply bug the single-rotation-source test guards against.  If
    the kernel rotated twice (or the law baked R then the kernel rotated again),
    the production response would match THIS oracle instead of the single-rotation
    one.
    """

    def __init__(self, K, mu, H, tauy0, coeffs, R=None):
        super().__init__(K, mu, H, tauy0, coeffs, R=R)
        # Rotate the (already material->global) Hill metric a SECOND time.
        self.P = _oracle_mod.rotate4(self.P, self.R)
