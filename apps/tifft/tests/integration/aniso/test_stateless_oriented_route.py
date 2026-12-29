"""tifft stateless oriented route (branch-free per-voxel rotate-in/out on F).

Checks oriented orthotropic elastic and HGO fibre stress + tangent against an
independent symbolic oracle, the R4-rotation / Voigt convention on a
shear-coupled R (no 2× shear, no transposed index), that an identity orientation
is a byte-identical no-op, and that R is applied exactly once.

Design under test (branch-free, single rotation source on finite-strain F)
--------------------------------------------------------------------------
The FFT constitutive kernel ``SimData._calc_stress_domain_finite`` gains a
stateless per-voxel oriented route:

    for each voxel I:
        R = R_palette[orient_id[I]]          # indexed gather — no branch
        F_mat = Rᵀ F R                        # rotate-in on deformation gradient
        (P_mat, A_mat) = eval_pk1(F_mat)     # single material-frame law
        P = R P_mat Rᵀ                        # rotate-out PK1 stress
        A_r4 = R4_rotate(A_mat, R)           # rotate R4 tangent (flat i*27+j*9+k*3+l)
        → feed (P, A_r4) to finite-strain Green operator chain + Apply_C_deps / K4 path

The SAME rotate-in/out is applied in the tangent path
``SimData._apply_C_deps_domain_finite`` (which re-materialises ``eval_pk1`` for
the stateless elastic case), so stress and tangent live in the SAME global frame
(Newton-consistent).

Covers oriented orthotropic-elastic (anisotropic StVK) and HGO — both stateless,
laws material-frame (single rotation source, no pre-bake). The R4 tangent uses
tifft's flat-R4 convention (matching K4_cache indexing).

Isotropic / StVK paths stay bit-for-bit unchanged (orient_id==0, R=I → no-op).
Single rotation source verified: a known-R voxel matches the oracle, proving no
double-apply.

Harness
-------
Drives the REAL production kernels ``_calc_stress_domain_finite`` (stress) and
``_apply_C_deps_domain_finite`` (tangent contraction) on a SimData built from an
oriented MaterialDomainManager + a finite-strain GOps — i.e. the exact code path
the FFT Newton solve invokes (RHS stress + LHS tangent of the mechanical
operator).  The per-voxel result is compared against the symbolic oracle
``SymOrientedMaterial`` to the f64 reference tolerance (rtol=1e-10).
"""

import gc
import importlib.util
import os

import numpy as np
import taichi as ti

from tifft.domains import MaterialDomainManager
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    ElasticAnisotropicParams,
    HyperElasticHGOParams,
    MaterialConfig,
    OrientationConfig,
)
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.SimManager.SimData import SimData


# Independent symbolic oracle.  It lives under
# ``libs/ticonstit/tests/_helpers/aniso_sym_ref.py`` — a NON-packaged test-support
# module (no ``ticonstit.tests`` import path) — so load it by absolute file
# path.  This is the same energy-first SymPy oracle the ticonstit aniso tests
# use; reusing it keeps the tifft kernel validated against the SAME ground truth
# (DAG-clean: a test importing a sibling member's test helper is not a runtime
# cross-member dependency).
def _load_aniso_oracle():
    here = os.path.dirname(__file__)
    ref_path = os.path.abspath(
        os.path.join(
            here,
            "..",
            "..",
            "..",
            "..",
            "..",
            "libs",
            "ticonstit",
            "tests",
            "_helpers",
            "aniso_sym_ref.py",
        )
    )
    spec = importlib.util.spec_from_file_location("_aniso_sym_ref_stateless", ref_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_oracle_mod = _load_aniso_oracle()
R_from_axis_angle = _oracle_mod.R_from_axis_angle
R_from_euler_xyz = _oracle_mod.R_from_euler_xyz
SymOrientedMaterial = _oracle_mod.SymOrientedMaterial

_TOL = 1e-10  # CPU-f64 reference parity (rtol/atol).

# Grid: small but non-trivial.  Two phases so per-phase orientation assignment is
# genuinely exercised (oriented phase + identity phase).
_DIMS = (2, 2, 2)
_NDIM = 3
_DX = 1.0 / _DIMS[0]

# A genuinely SHEAR-COUPLED rotation (Rz·Ry·Rx) — the decisive convention probe:
# a misapplied R4 rotation index / 2× shear is silent on a diagonal-only R but
# fails here (cross-phase warning #1).
_R_SHEAR = R_from_euler_xyz(0.5, -0.4, 0.6)
# A second, independent rotation.
_R_AXIS = R_from_axis_angle([1.0, -2.0, 0.5], 0.7)

# Probe deformation gradients (non-symmetric so the geometric tangent term, which
# is NOT symmetric in the last index pair, is exercised).
_F_PROBE = np.array(
    [
        [1.04, 0.05, -0.02],
        [0.03, 0.99, 0.04],
        [-0.01, 0.02, 1.03],
    ]
)
_dF_PROBE = 1e-3 * np.array(
    [
        [0.7, -0.4, 0.2],
        [0.1, 0.5, -0.3],
        [-0.2, 0.6, 0.4],
    ]
)


def _spd_C_voigt() -> np.ndarray:
    """Orthotropic (genuinely anisotropic) SPD 6×6 tensorial Voigt stiffness."""
    C = np.diag([200.0, 180.0, 160.0, 60.0, 55.0, 50.0]).astype(float)
    C[0, 1] = C[1, 0] = 40.0
    C[0, 2] = C[2, 0] = 35.0
    C[1, 2] = C[2, 1] = 38.0
    assert np.all(np.linalg.eigvalsh(C) > 0)
    return C


_HGO_NEO = {"mu": 1.0e6, "kappa": 10.0e6}
_HGO_FIB = {"a0": [1.0, 0.0, 0.0], "k1": 2.0e6, "k2": 5.0}


# ---------------------------------------------------------------------------
# Harness: build a SimData with oriented materials, drive the real kernels.
# ---------------------------------------------------------------------------
def _orientation(R: np.ndarray | None) -> OrientationConfig | None:
    if R is None:
        return None
    return OrientationConfig(palette=[{"input_form": "explicit_R", "R": np.asarray(R).tolist()}])


def _aniso_cfg(mat_id: int, R: np.ndarray | None) -> MaterialConfig:
    return MaterialConfig(
        id=mat_id,
        type="ElasticAnisotropic",
        Anisotropic=ElasticAnisotropicParams(model="anisotropic", C_voigt=_spd_C_voigt().tolist()),
        orientation=_orientation(R),
    )


def _hgo_cfg(mat_id: int, R: np.ndarray | None) -> MaterialConfig:
    return MaterialConfig(
        id=mat_id,
        type="HyperElasticHGO",
        HGO=HyperElasticHGOParams(model="hgo", fibers=[dict(_HGO_FIB)], **_HGO_NEO),
        orientation=_orientation(R),
    )


def _build_simdata(cfgs: list[MaterialConfig], phases: np.ndarray):
    """Build an oriented MaterialDomainManager + finite-strain GOps + SimData."""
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
        output_folder="/tmp/tifft_test_output_stateless_oriented",
        sim_name="stateless_oriented_route",
        delete_files=True,
        default_fp=ti.f64,
    )
    return sd, mgr, materials


def _set_strain(sd, F: np.ndarray):
    """Broadcast a single F (3×3) into every voxel of sd.strain."""
    F_field = np.broadcast_to(np.asarray(F, dtype=float), (*_DIMS, 3, 3)).copy()
    sd.strain.from_numpy(F_field)


def _run_stress(sd, mgr, materials) -> np.ndarray:
    """Drive the production stress kernel; return P per voxel (nx,ny,nz,3,3)."""
    sd.res1.zero_()
    sd.res2.zero_()
    for domain in mgr.domains:
        cm = materials[domain.mat_id]
        # Oriented aniso materials here are damage-free → identity
        # sentinel (g≡1), so the degraded kernel is byte-identical to the
        # undegraded path.
        degr = sd._select_degradation_func(cm)
        sd._calc_stress_domain_finite(domain.voxel_indices, cm, degr, sd.res1, sd.res2)
    ti.sync()
    # .copy(): ``sd.res1.cpu().numpy()`` can SHARE memory with the torch tensor,
    # so a later ``_run_tangent`` (which overwrites ``sd.res1``) would corrupt a
    # captured stress array.  Copy out to a standalone numpy array.
    return sd.res1.detach().cpu().numpy().copy()


def _run_tangent(sd, mgr, materials, dF: np.ndarray) -> np.ndarray:
    """Drive the production tangent kernel with δF=dF (broadcast); return
    ``A:δF`` per voxel (nx,ny,nz,3,3) — the directional derivative δP.

    The increment ``x`` is passed as an ``_res_ndarray`` (a torch tensor with
    ``element_dim=2``), the SAME type ``Apply_C_deps`` receives from the FFT
    Newton loop.  No new ``ti.field`` is allocated here (that would extend the
    sealed SNode tree and invalidate ``sd.strain``)."""
    import torch

    x_t = torch.from_numpy(np.broadcast_to(np.asarray(dF, dtype=float), (*_DIMS, 3, 3)).copy()).to(
        sd.res1.device
    )
    sd.res1.zero_()
    sd.res2.zero_()
    for domain in mgr.domains:
        cm = materials[domain.mat_id]
        # Damage-free oriented materials → identity sentinel (g≡1).
        degr = sd._select_degradation_func(cm)
        sd._apply_C_deps_domain_finite(domain.voxel_indices, cm, degr, x_t, sd.res1, sd.res2)
    ti.sync()
    return sd.res1.detach().cpu().numpy().copy()


def _oracle_pk1(law: str, params: dict, R: np.ndarray | None, F: np.ndarray):
    """Symbolic-oracle PK1 (P, A4) in the GLOBAL frame at orientation R."""
    oracle = SymOrientedMaterial(law, params, R=(None if R is None else R))
    return oracle.eval_pk1(F)


class TestStatelessOrientedRoute:
    """Stateless per-voxel oriented route (orthotropic elastic + HGO)."""

    def test_oriented_orthotropic_elastic_per_voxel_vs_symbolic_oracle_fft_solve(self):
        """A per-voxel oriented orthotropic-elastic field (anisotropic StVK)
        matches the symbolic oracle (SymOrientedMaterial) at sampled (F,R) through
        the FFT finite-strain kernels to the f64 reference tolerance (stress + tangent)."""
        # Two phases: phase 0 oriented (shear-coupled R), phase 1 identity.
        phases = np.zeros(_DIMS, dtype=np.int32)
        phases.reshape(-1)[1::2] = 1
        cfgs = [_aniso_cfg(0, _R_SHEAR), _aniso_cfg(1, None)]
        sd, mgr, materials = _build_simdata(cfgs, phases)
        assert sd.has_orientation, "oriented config did not activate the route"

        C = _spd_C_voigt()
        _set_strain(sd, _F_PROBE)
        P = _run_stress(sd, mgr, materials)
        dP = _run_tangent(sd, mgr, materials, _dF_PROBE)

        # Oracle references per phase.
        P_o0, A_o0 = _oracle_pk1("aniso_elastic", {"C_voigt": C}, _R_SHEAR, _F_PROBE)
        P_o1, A_o1 = _oracle_pk1("aniso_elastic", {"C_voigt": C}, None, _F_PROBE)
        dP_o0 = np.einsum("ijkl,kl->ij", A_o0, _dF_PROBE)
        dP_o1 = np.einsum("ijkl,kl->ij", A_o1, _dF_PROBE)

        ph = phases
        for idx in np.ndindex(_DIMS):
            ref_P = P_o0 if ph[idx] == 0 else P_o1
            ref_dP = dP_o0 if ph[idx] == 0 else dP_o1
            assert np.allclose(P[idx], ref_P, rtol=_TOL, atol=_TOL), (
                f"voxel {idx} phase {ph[idx]}: P max err {np.max(np.abs(P[idx] - ref_P)):.3e}"
            )
            assert np.allclose(dP[idx], ref_dP, rtol=_TOL, atol=_TOL), (
                f"voxel {idx} phase {ph[idx]}: tangent·δF max err "
                f"{np.max(np.abs(dP[idx] - ref_dP)):.3e}"
            )

    def test_an_anisotropic_elastic_block_gives_the_stress_and_tangent_of_the_type(self):
        """``type: Elastic`` with an anisotropic block and ``type: ElasticAnisotropic`` are one law.

        Both phases have the oblique orientation. E and nu of the block are far from C_voigt, so a
        law built from them would show."""
        phases = np.zeros(_DIMS, dtype=np.int32)
        phases.reshape(-1)[1::2] = 1
        block = ElasticAnisotropicParams(
            model="anisotropic", C_voigt=_spd_C_voigt().tolist(), E=9.0, nu=0.2
        )
        elastic = MaterialConfig(
            id=0, type="Elastic", Elastic=block, orientation=_orientation(_R_SHEAR)
        )
        sd, mgr, materials = _build_simdata([elastic, _aniso_cfg(1, _R_SHEAR)], phases)
        assert sd.has_orientation

        _set_strain(sd, _F_PROBE)
        P = _run_stress(sd, mgr, materials)
        dP = _run_tangent(sd, mgr, materials, _dF_PROBE)
        np.testing.assert_allclose(P[phases == 0], P[phases == 1], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(dP[phases == 0], dP[phases == 1], rtol=1e-13, atol=1e-13)

        P_o, A_o = _oracle_pk1("aniso_elastic", {"C_voigt": _spd_C_voigt()}, _R_SHEAR, _F_PROBE)
        dP_o = np.einsum("ijkl,kl->ij", A_o, _dF_PROBE)
        for idx in np.ndindex(_DIMS):
            assert np.allclose(P[idx], P_o, rtol=_TOL, atol=_TOL)
            assert np.allclose(dP[idx], dP_o, rtol=_TOL, atol=_TOL)

    def test_oriented_hgo_fibre_per_voxel_vs_symbolic_oracle(self):
        """A per-voxel oriented HGO fibre field matches the symbolic oracle
        (HGO, law 6) at sampled (F,R) through the FFT finite-strain kernels."""
        phases = np.zeros(_DIMS, dtype=np.int32)
        phases.reshape(-1)[1::2] = 1
        cfgs = [_hgo_cfg(0, _R_SHEAR), _hgo_cfg(1, None)]
        sd, mgr, materials = _build_simdata(cfgs, phases)
        assert sd.has_orientation

        # Drive the fibre into tension along the GLOBAL fibre direction so the
        # tension-only HGO term is active (else the oriented effect is vacuous).
        a_glob = _R_SHEAR @ np.array(_HGO_FIB["a0"], dtype=float)
        a_glob /= np.linalg.norm(a_glob)
        F = np.eye(3) + 0.15 * np.outer(a_glob, a_glob)
        _set_strain(sd, F)
        P = _run_stress(sd, mgr, materials)
        dP = _run_tangent(sd, mgr, materials, _dF_PROBE)

        params = {**_HGO_NEO, "fibers": [dict(_HGO_FIB)]}
        # Production HGO uses the tension-only bracket → oracle tension_only=True.
        o0 = SymOrientedMaterial("hgo", params, R=_R_SHEAR, tension_only=True)
        o1 = SymOrientedMaterial("hgo", params, R=None, tension_only=True)
        P_o0, A_o0 = o0.eval_pk1(F)
        P_o1, A_o1 = o1.eval_pk1(F)
        # Confirm the oriented fibre is genuinely active (I4 > 1).
        C = F.T @ F
        assert float(a_glob @ C @ a_glob) > 1.02, "oriented fibre left inactive"
        dP_o0 = np.einsum("ijkl,kl->ij", A_o0, _dF_PROBE)
        dP_o1 = np.einsum("ijkl,kl->ij", A_o1, _dF_PROBE)

        ph = phases
        for idx in np.ndindex(_DIMS):
            ref_P = P_o0 if ph[idx] == 0 else P_o1
            ref_dP = dP_o0 if ph[idx] == 0 else dP_o1
            assert np.allclose(P[idx], ref_P, rtol=_TOL, atol=_TOL), (
                f"voxel {idx} phase {ph[idx]}: HGO P max err {np.max(np.abs(P[idx] - ref_P)):.3e}"
            )
            assert np.allclose(dP[idx], ref_dP, rtol=_TOL, atol=_TOL), (
                f"voxel {idx} phase {ph[idx]}: HGO tangent·δF max err "
                f"{np.max(np.abs(dP[idx] - ref_dP)):.3e}"
            )

    def test_shear_coupled_r_r4_rotation_voigt_convention_no_double_shear(self):
        """With a shear-coupled R that mixes normal and shear
        components, the R4-rotation / Voigt convention is correct (no 2× shear,
        no transposed index). A wrong rotation index or 2× shear error is silent on
        diagonal-only R but fails here."""
        # Single oriented phase, the shear-coupled R.  Use the anisotropic-StVK
        # law (constant anisotropic C) — its R4 tangent has off-diagonal coupling
        # that a transposed/2×-shear bug corrupts.
        phases = np.zeros(_DIMS, dtype=np.int32)
        cfgs = [_aniso_cfg(0, _R_SHEAR)]
        sd, mgr, materials = _build_simdata(cfgs, phases)
        assert sd.has_orientation

        C = _spd_C_voigt()
        _set_strain(sd, _F_PROBE)
        P = _run_stress(sd, mgr, materials)
        dP = _run_tangent(sd, mgr, materials, _dF_PROBE)

        P_o, A_o = _oracle_pk1("aniso_elastic", {"C_voigt": C}, _R_SHEAR, _F_PROBE)
        dP_o = np.einsum("ijkl,kl->ij", A_o, _dF_PROBE)

        # The shear-coupled-R oracle parity is decisive: a 2× shear / transposed
        # R4 index would diverge here while passing on a diagonal-only R.
        for idx in np.ndindex(_DIMS):
            assert np.allclose(P[idx], P_o, rtol=_TOL, atol=_TOL), (
                f"shear-R P max err {np.max(np.abs(P[idx] - P_o)):.3e}"
            )
            assert np.allclose(dP[idx], dP_o, rtol=_TOL, atol=_TOL), (
                f"shear-R tangent·δF max err {np.max(np.abs(dP[idx] - dP_o)):.3e} "
                "(R4-rotation / Voigt convention)"
            )

        # And the oriented tangent must DIFFER from the unoriented one (so the
        # rotation is genuinely doing work — guards against a silent no-op pass).
        _, A_unor = _oracle_pk1("aniso_elastic", {"C_voigt": C}, None, _F_PROBE)
        dP_unor = np.einsum("ijkl,kl->ij", A_unor, _dF_PROBE)
        assert not np.allclose(dP_o, dP_unor, atol=1e-6), (
            "shear-coupled R produced no change — probe is not discriminating"
        )

    def test_explicit_identity_orientation_deduplicates_to_unoriented_no_op(self):
        """An explicit identity orientation is a bit-for-bit no-op.

        The global palette deduplicates the explicit identity against its
        reserved identity entry, so the oriented arm is not compiled.
        """
        # Build the SAME anisotropic material WITHOUT orientation vs WITH an
        # identity-only palette: the stress/tangent must be byte-identical, and
        # has_orientation must be False (so the oriented arm is not compiled).
        phases = np.zeros(_DIMS, dtype=np.int32)

        cfgs_plain = [_aniso_cfg(0, None)]
        sd_p, mgr_p, mat_p = _build_simdata(cfgs_plain, phases)
        assert sd_p.has_orientation is False, (
            "unoriented config must NOT activate the oriented route"
        )
        _set_strain(sd_p, _F_PROBE)
        P_plain = _run_stress(sd_p, mgr_p, mat_p)
        dP_plain = _run_tangent(sd_p, mgr_p, mat_p, _dF_PROBE)

        # Fresh Taichi context for the second build (autouse fixture only resets
        # between tests, so reset explicitly to re-allocate fields).
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)

        # Identity-only orientation: a non-None palette whose single entry is I.
        cfgs_id = [_aniso_cfg(0, np.eye(3))]
        sd_i, mgr_i, mat_i = _build_simdata(cfgs_id, phases)
        # The palette deduplicates this entry against the reserved identity, avoiding
        # a redundant oriented kernel specialization.
        assert sd_i.has_orientation is False
        _set_strain(sd_i, _F_PROBE)
        P_id = _run_stress(sd_i, mgr_i, mat_i)
        dP_id = _run_tangent(sd_i, mgr_i, mat_i, _dF_PROBE)

        # The deduplicated identity config must be byte-identical to the plain
        # unoriented path.
        assert np.array_equal(P_plain, P_id), (
            f"R=I stress not byte-identical: max err {np.max(np.abs(P_plain - P_id)):.3e}"
        )
        assert np.array_equal(dP_plain, dP_id), (
            f"R=I tangent not byte-identical: max err {np.max(np.abs(dP_plain - dP_id)):.3e}"
        )

    def test_single_rotation_source_known_r_voxel_vs_oracle_not_double_rotated(self):
        """With the constitutive law built material-frame (single rotation
        source), a known-R voxel matches the oracle (not double-rotated). Proves R is
        applied ONLY in the kernel, not pre-baked at construction time."""
        phases = np.zeros(_DIMS, dtype=np.int32)
        cfgs = [_aniso_cfg(0, _R_AXIS)]
        sd, mgr, materials = _build_simdata(cfgs, phases)
        assert sd.has_orientation

        # The law object must be MATERIAL-FRAME (no baked R): its stored C equals
        # the UNROTATED input C (single rotation source — R lives only in the
        # palette / kernel).
        cm = materials[0]
        assert np.allclose(cm.C_tensor_np, _spd_C_voigt()), (
            "law was pre-rotated at construction — double-apply hazard"
        )

        C = _spd_C_voigt()
        _set_strain(sd, _F_PROBE)
        P = _run_stress(sd, mgr, materials)

        # Single rotation (R applied ONCE, in the kernel): matches the oracle at R.
        P_once, _ = _oracle_pk1("aniso_elastic", {"C_voigt": C}, _R_AXIS, _F_PROBE)
        # Double rotation (the bug we guard against): R baked AND applied again.
        C_rot = SymOrientedMaterial(  # rotate the stiffness once to mimic a bake
            "aniso_elastic", {"C_voigt": C}, R=_R_AXIS
        )
        _ = C_rot  # (built only to assert the SINGLE-rotation answer differs)
        P_double, _ = _oracle_pk1(
            "aniso_elastic",
            {"C_voigt": _rotate_voigt(C, _R_AXIS)},
            _R_AXIS,
            _F_PROBE,
        )

        for idx in np.ndindex(_DIMS):
            assert np.allclose(P[idx], P_once, rtol=_TOL, atol=_TOL), (
                f"known-R voxel {idx}: P != single-rotation oracle "
                f"({np.max(np.abs(P[idx] - P_once)):.3e})"
            )
        # The double-rotated answer must be genuinely different (else the test is
        # vacuous — a true single application is being verified).
        assert not np.allclose(P_once, P_double, atol=1e-6), (
            "single vs double rotation indistinguishable — probe not discriminating"
        )


def _rotate_voigt(C6: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate a tensorial 6×6 Voigt stiffness material→global (for the
    double-rotation reference only)."""
    from ticonstit.Stress_models.ElasticAnisotropic import rotate_voigt_stiffness

    return rotate_voigt_stiffness(np.asarray(C6, dtype=float), np.asarray(R, dtype=float))
