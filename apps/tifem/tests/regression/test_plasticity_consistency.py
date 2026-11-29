"""Single-hex8 consistency of the quasi-static plastic mechanical operator (demo10 scale).

The real ``UnifiedSimManager`` operator is driven at uniform strain states on a
25 mm cube: the stress is Hooke's law on the Hughes-Winget midpoint strain of the imposed
gradient, the residual matches ``K U``, ``u . f_int`` equals
twice the strain energy (Voigt metric on shear), ``K`` is symmetric, J2 yield
switches on at the analytical strain and never under pure dilation, and the
full-fill debug assembly equals the mirrored one. A slow probe measures the gap between
``K U`` and the finite-difference derivative of the residual along ``U`` (#929): ``0.36 eps``
for the shipped symmetric tangent, O(eps^2) for the exact one.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Any

import meshio
import numpy as np
import pytest
import taichi as ti

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

# Demo10 mild steel. Yield sits above the elastic probe strains (1e-4).
E_VAL = 200.0e9  # Pa
NU_VAL = 0.29
RHO_VAL = 7850.0  # kg/m^3
SIGMA0_VAL = 250.0e6  # Pa
K_HARD = 500.0e6  # Pa
N_HARD = 0.25

LAME_LAMBDA = E_VAL * NU_VAL / ((1.0 + NU_VAL) * (1.0 - 2.0 * NU_VAL))
LAME_MU = E_VAL / (2.0 * (1.0 + NU_VAL))
BULK_K = E_VAL / (3.0 * (1.0 - 2.0 * NU_VAL))
EPS_YIELD_UNIAXIAL = SIGMA0_VAL / E_VAL

L = 0.025  # cube side, m

HEX8_CORNERS = np.array(
    [
        [0.0, 0.0, 0.0],
        [L, 0.0, 0.0],
        [L, L, 0.0],
        [0.0, L, 0.0],
        [0.0, 0.0, L],
        [L, 0.0, L],
        [L, L, L],
        [0.0, L, L],
    ],
    dtype=np.float64,
)
HEX8_CONN = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)
POINT_SETS = {
    "sym_x": np.array([0, 3, 4, 7], dtype=np.int32),
    "sym_y": np.array([0, 1, 4, 5], dtype=np.int32),
    "bottom": np.array([0, 1, 2, 3], dtype=np.int32),
    "top": np.array([4, 5, 6, 7], dtype=np.int32),
}

PLASTIC_MODELS = ["PowerLawSimp", "PowerLawModel"]

# Voigt strain [exx, eyy, ezz, gxy, gxz, gyz] (engineering shear).
LOADING_CASES = {
    "uniaxial_z": np.array([0.0, 0.0, 1.0e-4, 0.0, 0.0, 0.0]),
    "shear_xy": np.array([0.0, 0.0, 0.0, 1.0e-4, 0.0, 0.0]),
    "shear_yz": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0e-4]),
    "hydrostatic": np.array([1.0e-4, 1.0e-4, 1.0e-4, 0.0, 0.0, 0.0]),
}


def _write_unit_cube_mesh(path: Path) -> Path:
    """Abaqus .inp keeps the point/cell sets that meshio's VTU writer drops."""
    mesh = meshio.Mesh(
        points=HEX8_CORNERS.copy(),
        cells=[meshio.CellBlock("hexahedron", HEX8_CONN.copy())],
        point_sets={k: v.copy() for k, v in POINT_SETS.items()},
        cell_sets={"0": [np.array([0], dtype=np.int32)]},
    )
    mesh.write(str(path))
    return path


def _build_config(mesh_path: Path, model_name: str, results_dir: Path) -> Any:
    """Demo10-shaped config; the probes write ``Displacement`` directly, so BCs stay minimal."""
    from tifem.Sim_managers.config.schema import SimConfig

    if model_name == "PowerLawSimp":
        plastic = {"sigma0": SIGMA0_VAL, "K": K_HARD, "n": N_HARD}
    else:
        # m = 0 removes rate dependence; k = 0 removes thermal softening.
        plastic = {
            "sigma0": SIGMA0_VAL,
            "eps0": SIGMA0_VAL / E_VAL,
            "n": N_HARD,
            "edot0": 1.0,
            "m": 0.0,
            "k": 0.0,
            "T_melt": 1700.0,
        }

    def _fixed(region: str, component: str) -> dict:
        return {"field": "displacement", "region": region, "components": [component], "value": 0.0}

    raw = {
        "name": f"regression_{model_name.lower()}",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "dim": 3, "scale_factor": 1.0},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "quasi_static",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": model_name,
                "Elastic": {"E": E_VAL, "nu": NU_VAL, "rho": RHO_VAL},
                "Plastic": plastic,
                "Thermal": {
                    "thermal_expansion": 12.0e-6,
                    "specific_heat": 460.0,
                    "QT_factor": 0.0,
                    "conductivity": 45.0,
                },
            }
        ],
        "boundary_conditions": {
            "dirichlet": [_fixed("sym_x", "x"), _fixed("sym_y", "y"), _fixed("bottom", "z")],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-8,
                "atol": 1.0e-10,
                "maxiter": 50,
            },
        },
        "output": {
            "directory": str(results_dir),
            "frequency": 1,
            "format": "vtu",
            "fields": ["displacement", "stress", "strain", "peeq"],
        },
        "optimization": {"ti_type": "f64"},
    }
    return SimConfig(**raw)


@pytest.fixture(scope="module", params=PLASTIC_MODELS)
def hex_manager(request, tmp_path_factory):
    """One ``UnifiedSimManager`` per plastic model on the 1-element cube (compiled once)."""
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    tmp = tmp_path_factory.mktemp(f"single_hex_{request.param}")
    mesh_path = _write_unit_cube_mesh(tmp / "single_hex.inp")
    results = tmp / "results"
    results.mkdir()
    yield UnifiedSimManager(config=_build_config(mesh_path, request.param, results))
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _set_displacement_uniform(sim, eps_voigt: np.ndarray) -> None:
    """Write ``U_i = H X_i`` for the symmetric displacement gradient of ``eps_voigt``."""
    e = eps_voigt
    H = np.array(
        [
            [e[0], 0.5 * e[3], 0.5 * e[4]],
            [0.5 * e[3], e[1], 0.5 * e[5]],
            [0.5 * e[4], 0.5 * e[5], e[2]],
        ]
    )
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    sim.Displacement.from_numpy((X @ H.T).astype(np.float64))
    sim.dU.fill(0.0)


def _reset_state(sim) -> None:
    for name in ("Stress", "Stress0", "Strain", "Strain0", "PEEQ", "EPrate", "El_Temp"):
        if hasattr(sim, name):
            getattr(sim, name).fill(0.0)
    sim.Force.fill(0.0)
    sim.dU.fill(0.0)


def _evaluate(mgr, eps_voigt: np.ndarray):
    """Reset, impose ``eps_voigt`` and run ``update_operator`` + ``assemble_residual`` at dt = 1.

    ``QuasiStaticStrategy`` feeds the constitutive layer ``dt = 1``; the probes match it.
    """
    mech = mgr.components.fe_operators["mechanical"]
    sim = mech.sim
    _reset_state(sim)
    _set_displacement_uniform(sim, eps_voigt)
    sim.dt = 1.0
    mech.update_operator(state=None)
    mech.assemble_residual(x=None, state=None, out_r=None)
    return mech, sim


def _apply_K(mech, sim, u: np.ndarray) -> np.ndarray:
    """``K u`` through the operator matvec (``sim.dU`` is its workspace)."""
    sim.Displacement.from_numpy(u.astype(np.float64))
    sim.dU.fill(0.0)
    mech.apply_A(sim.Displacement, None, sim.dU)
    Ku = sim.dU.to_numpy().copy()
    sim.dU.fill(0.0)
    return Ku


def _midpoint_strain_voigt(eps_voigt: np.ndarray) -> np.ndarray:
    """Strain the corotational (Hughes-Winget) TL route sees for a one-step gradient ``H``.

    The rate of deformation is evaluated at the midpoint configuration, so the one-step
    increment is ``sym(H (I + H/2)^-1)``, not ``sym(H)``: for a uniaxial ``eps`` that is
    ``eps / (1 + eps/2)``, half a strain below the Green-Lagrange and small-strain measures.
    """
    e = eps_voigt
    H = np.array(
        [
            [e[0], 0.5 * e[3], 0.5 * e[4]],
            [0.5 * e[3], e[1], 0.5 * e[5]],
            [0.5 * e[4], 0.5 * e[5], e[2]],
        ]
    )
    d = H @ np.linalg.inv(np.eye(3) + 0.5 * H)
    d = 0.5 * (d + d.T)
    return np.array([d[0, 0], d[1, 1], d[2, 2], 2.0 * d[0, 1], 2.0 * d[0, 2], 2.0 * d[1, 2]])


def _hooke_voigt(eps_voigt: np.ndarray) -> np.ndarray:
    tr = float(eps_voigt[:3].sum())
    sig = np.empty(6)
    sig[:3] = LAME_LAMBDA * tr + 2.0 * LAME_MU * eps_voigt[:3]
    sig[3:] = LAME_MU * eps_voigt[3:]
    return sig


@pytest.mark.parametrize("case_name", list(LOADING_CASES))
def test_elastic_residual_matches_hooke_and_tangent(hex_manager, case_name):
    """GP stress is Hooke's law on the midpoint strain; ``K U`` matches ``f_int`` to first order.

    ``K`` is assembled before the residual here, so it carries no stress terms, and ``f_int``
    is nonlinear in ``U``: the two differ by O(eps). A strain-rate vs strain-increment mix-up
    scales ``f_int`` by dt but not ``K U``; the volumetric Heaviside double count at zero
    pressure doubles the bulk term. Both are O(1) and still caught.
    """
    eps = LOADING_CASES[case_name]
    mech, sim = _evaluate(hex_manager, eps)

    stress_avg = sim.Stress.to_numpy()[0].mean(axis=0)
    stress_ref = _hooke_voigt(_midpoint_strain_voigt(eps))
    rel_stress = np.max(np.abs(stress_avg - stress_ref)) / np.max(np.abs(stress_ref))
    assert rel_stress < 1e-6, f"sigma={stress_avg}, expected {stress_ref}"

    f_int = sim.Force.to_numpy().copy()
    K_U = _apply_K(mech, sim, sim.Displacement.to_numpy())
    f_norm = float(np.linalg.norm(f_int))
    assert f_norm > 1e-12
    rel = float(np.linalg.norm(K_U - f_int)) / f_norm
    assert rel < 2.0 * float(np.max(np.abs(eps))), f"|K U - f_int| / |f_int| = {rel:.3e}"


# The total-Lagrangian Green strain adds an O(eps) term to u . f_int (5e-5 uniaxial,
# 1.5e-4 hydrostatic at eps = 1e-4). A missing shear metric G gives rel ~ 0.5 on the
# shear cases and an over-applied one rel ~ 1 on the diagonal cases.
WORK_IDENTITY_RTOL = 1.0e-3


@pytest.mark.parametrize("case_name", list(LOADING_CASES))
def test_work_identity_elastic(hex_manager, case_name):
    """``u . f_int == integral sigma : eps dV`` with engineering-shear ``sigma : eps``."""
    eps = LOADING_CASES[case_name]
    _mech, sim = _evaluate(hex_manager, eps)
    f_int = sim.Force.to_numpy()
    u = sim.Displacement.to_numpy().astype(np.float64)

    tr = float(eps[:3].sum())
    sigma_dot_eps = (
        LAME_LAMBDA * tr * tr
        + 2.0 * LAME_MU * float((eps[:3] ** 2).sum())
        + LAME_MU * float((eps[3:] ** 2).sum())
    )
    work_external = float(np.einsum("ij,ij->", u, f_int))
    work_strain = sigma_dot_eps * L**3
    rel = abs(work_external - work_strain) / abs(work_strain)
    assert rel < WORK_IDENTITY_RTOL, f"u.f_int={work_external:.6e} vs {work_strain:.6e}"


@pytest.mark.parametrize("case_name", ["uniaxial_z", "shear_xy"])
def test_assembled_K_is_bilinear_symmetric(hex_manager, case_name):
    """``a . K b == b . K a`` for random vectors (no reliance on the stored mirror)."""
    mech, sim = _evaluate(hex_manager, LOADING_CASES[case_name])
    rng = np.random.default_rng(seed=7)
    a = rng.standard_normal((sim.position.shape[0], 3))
    b = rng.standard_normal((sim.position.shape[0], 3))
    aKb = float(np.einsum("ij,ij->", a, _apply_K(mech, sim, b)))
    bKa = float(np.einsum("ij,ij->", b, _apply_K(mech, sim, a)))
    assert abs(aKb - bKa) / max(abs(aKb), abs(bKa)) < 1e-10


def test_yield_detection_uniaxial(hex_manager):
    """PEEQ is exactly 0 below and > 0 above the Voigt-uniaxial yield strain sigma_0 / (2 mu)."""
    eps_y_voigt = SIGMA0_VAL / (2.0 * LAME_MU)
    mgr = hex_manager

    _mech, sim = _evaluate(mgr, np.array([0.0, 0.0, 0.95 * eps_y_voigt, 0.0, 0.0, 0.0]))
    assert sim.PEEQ.to_numpy().max() == 0.0

    # 3x yield: PowerLawSimp's singular dR/dp at p = 0 throttles the first return-map step.
    _mech, sim = _evaluate(mgr, np.array([0.0, 0.0, 3.0 * eps_y_voigt, 0.0, 0.0, 0.0]))
    assert sim.PEEQ.to_numpy().max() > 1.0e-8


def test_hydrostatic_remains_elastic(hex_manager):
    """Pure dilation at 10x the yield strain leaves J2 dormant and sigma = 3 K eps_mid I."""
    eps_h = 10.0 * EPS_YIELD_UNIAXIAL
    eps = np.array([eps_h, eps_h, eps_h, 0.0, 0.0, 0.0])
    _mech, sim = _evaluate(hex_manager, eps)
    assert sim.PEEQ.to_numpy().max() == 0.0

    sigma_avg = sim.Stress.to_numpy()[0].mean(axis=0)
    sigma_ref = _hooke_voigt(_midpoint_strain_voigt(eps))
    assert sigma_ref[3:].max() == 0.0 and sigma_ref[0] == pytest.approx(
        3.0 * BULK_K * eps_h / (1.0 + eps_h / 2.0)
    )
    rel = np.max(np.abs(sigma_avg - sigma_ref)) / np.max(np.abs(sigma_ref))
    assert rel < 1e-6, f"sigma={sigma_avg}, expected {sigma_ref}"


@pytest.mark.parametrize("state", ["elastic", "yielded"])
def test_full_K_fill_matches_mirrored_K(hex_manager, state):
    """``Sim.debug.assemble_full_K`` reproduces the lower-triangle + mirror ``Ktangent``."""
    eps_z = LOADING_CASES["uniaxial_z"][2] if state == "elastic" else 1.5 * EPS_YIELD_UNIAXIAL
    mech = hex_manager.components.fe_operators["mechanical"]
    sim = mech.sim
    _reset_state(sim)
    _set_displacement_uniform(sim, np.array([0.0, 0.0, eps_z, 0.0, 0.0, 0.0]))

    def _ktangent(flag: bool) -> np.ndarray:
        sim.debug.assemble_full_K = flag
        sim.dt = 1.0
        mech.update_operator(state=None)
        return np.asarray(sim.Ktangent.to_numpy(), dtype=np.float64).copy()

    try:
        K_mirrored = _ktangent(False)
        K_full = _ktangent(True)
    finally:
        sim.debug.assemble_full_K = False
    atol = 1e-14 * max(float(np.max(np.abs(K_mirrored))), 1.0)
    np.testing.assert_allclose(K_full, K_mirrored, rtol=0.0, atol=atol)


# Uniaxial eps_z levels for the tangent-gap probe, all below the Voigt yield strain
# sigma_0 / (2 mu) = 1.6e-3 so the corotational route stays on its elastic branch.
TANGENT_GAP_STRAINS = (1.0e-3, 1.0e-4, 1.0e-5)
# Yielded bases for the exact-tangent probe: 1.5x and 3x the uniaxial yield strain sigma_0 / E.
TANGENT_GAP_YIELDED_STRAINS = (1.5 * EPS_YIELD_UNIAXIAL, 3.0 * EPS_YIELD_UNIAXIAL)
# Relative central-difference step along U. Its truncation error is O(h^2) in a residual
# that is nearly linear in U, and the measured gap is step-independent between 1e-3 and 1e-5.
TANGENT_GAP_FD_STEP = 1.0e-3
# K is assembled after the residual, the Newton-Krylov order, so its stress terms (K_geo and
# the pull-back stress modulus of #929) see the current PK2. Measured 2026-10-22 (PowerLawSimp
# and PowerLawModel, f64, CPU), |dr/dh - K U| / |K U| over eps_z:
#   shipped symmetric tangent: 0.362 at every elastic level; yielded 0.357 / 0.352 at 1.5x
#     (PowerLawSimp / PowerLawModel) and 0.203 at 3x. The rest is the unsymmetric
#     S (x) C^-1 half (docs/apps/tifem/workflows/fem-demos.md).
#   exact tangent (_tl_tangent_symmetric = False): 0.25 eps_z, i.e. O(eps^2); yielded
#     5e-4 at 1.5x and 9e-4 at 3x (PowerLawSimp), so the algorithmic return-map tangent is
#     consistent and the old yielded excess was the same pull-back term.
#   before #929: 1.00 elastic, 1.07 / 1.02 yielded in this order. The 0.500 recorded earlier
#     came from assembling K before the residual, where both stress terms read a zero stress.
TANGENT_GAP_SYMMETRIC_BAND = (0.33, 0.39)
TANGENT_GAP_EXACT_MAX = 5.0e-3


def _reset_state_and_archives(sim) -> None:
    """``_reset_state`` plus the implicit-path archives the corotational route reads."""
    _reset_state(sim)
    for name in ("PEEQ0", "EPrate0", "El_Temp0", "Displacement0"):
        if hasattr(sim, name):
            getattr(sim, name).fill(0.0)


def _residual_fresh_state(mgr, eps_voigt: np.ndarray) -> np.ndarray:
    """``f_int`` of the corotational route at ``U = H X`` from a zero archive, then ``K`` at that state.

    Residual first, tangent second, as in ``NewtonKrylov.step``; the tangent pass leaves
    ``Sim.Force`` untouched.
    """
    mech = mgr.components.fe_operators["mechanical"]
    sim = mech.sim
    _reset_state_and_archives(sim)
    _set_displacement_uniform(sim, eps_voigt)
    sim.dt = 1.0
    mech.assemble_residual(x=None, state=None, out_r=None)
    mech.update_operator(state=None)
    return sim.Force.to_numpy().copy()


def _tangent_gap_over_eps(mgr, eps_z: float) -> float:
    """``|dr/dh - K U| / |K U| / eps_z`` for the uniaxial ``eps_z`` from a zero archive."""
    h = TANGENT_GAP_FD_STEP
    eps = np.array([0.0, 0.0, eps_z, 0.0, 0.0, 0.0])
    _residual_fresh_state(mgr, eps)
    mech = mgr.components.fe_operators["mechanical"]
    K_U = _apply_K(mech, mech.sim, mech.sim.Displacement.to_numpy())
    r_plus = _residual_fresh_state(mgr, (1.0 + h) * eps)
    r_minus = _residual_fresh_state(mgr, (1.0 - h) * eps)
    dr_dh = (r_plus - r_minus) / (2.0 * h)
    norm = float(np.linalg.norm(K_U))
    assert norm > 1e-12
    return float(np.linalg.norm(dr_dh - K_U)) / norm / eps_z


@pytest.mark.slow
@pytest.mark.parametrize("model_name", PLASTIC_MODELS)
def test_tangent_gap_to_fd_residual_derivative(model_name, tmp_path_factory):
    """``K U`` vs the central-difference derivative of ``f_int`` along ``U`` (#929).

    The shipped tangent keeps the major-symmetric part of the pull-back stress modulus (CG-safe)
    and sits at ``0.36 eps``; the exact tangent closes the gap to O(eps^2), elastic and yielded.
    One fresh manager per elastic level for the shipped tangent, one more for the exact tangent
    (the flag is read at JIT); every residual starts from a zero archive. ~2 min of kernel
    compilation per manager.
    """
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    tmp = tmp_path_factory.mktemp(f"tangent_gap_{model_name}")
    mesh_path = _write_unit_cube_mesh(tmp / "single_hex.inp")

    def manager(tag: str):
        results = tmp / f"results_{tag}"
        results.mkdir()
        return UnifiedSimManager(config=_build_config(mesh_path, model_name, results))

    lo, hi = TANGENT_GAP_SYMMETRIC_BAND
    for eps_z in TANGENT_GAP_STRAINS:
        ratio = _tangent_gap_over_eps(manager(f"{eps_z:g}"), eps_z)
        assert lo < ratio < hi, (
            f"symmetric tangent, eps_z={eps_z:g}: |dr/dh - K U| / |K U| = {ratio:.3f} eps_z; "
            f"expected within {TANGENT_GAP_SYMMETRIC_BAND}"
        )

    mgr = manager("exact")
    mgr.components.fe_operators["mechanical"].integrator._tl_tangent_symmetric = False
    for eps_z in TANGENT_GAP_STRAINS + TANGENT_GAP_YIELDED_STRAINS:
        ratio = _tangent_gap_over_eps(mgr, eps_z)
        assert ratio < TANGENT_GAP_EXACT_MAX, (
            f"exact tangent, eps_z={eps_z:g}: |dr/dh - K U| / |K U| = {ratio:.2e} eps_z; "
            f"expected < {TANGENT_GAP_EXACT_MAX}"
        )
    assert mgr.components.fe_operators["mechanical"].sim.PEEQ.to_numpy().max() > 1.0e-4


def _analytical_uniaxial_curve(strain_path: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """VM stress and PEEQ of PowerLawSimp under uniaxial Voigt strain: 2 mu (eps - p) = sigma_y(p)."""

    def sigma_y(p: float) -> float:
        return SIGMA0_VAL + K_HARD * (max(p, 1e-12) ** N_HARD)

    sig_vm = np.zeros_like(strain_path)
    peeq = np.zeros_like(strain_path)
    p = 0.0
    for i, eps in enumerate(strain_path):
        if 2.0 * LAME_MU * (eps - p) > sigma_y(p):
            for _ in range(50):
                f = 2.0 * LAME_MU * (eps - p) - sigma_y(p)
                fp = -2.0 * LAME_MU - K_HARD * N_HARD * (max(p, 1e-12) ** (N_HARD - 1.0))
                p_new = max(p - f / fp, 0.0)
                done = abs(p_new - p) < 1e-15
                p = p_new
                if done:
                    break
        sig_vm[i] = 2.0 * LAME_MU * (eps - p)
        peeq[i] = p
    return sig_vm, peeq


@pytest.mark.xfail(
    reason=(
        "PowerLawSimp's dR/dp is singular at p = 0, so the first plastic increment "
        "trails the analytical curve by ~20 % and never catches up."
    ),
    strict=False,
)
def test_uniaxial_stressstrain_curve_powerlawsimp(hex_manager):
    """A 5-step uniaxial ramp follows the analytical VM stress and PEEQ within 5 %."""
    if hex_manager.config.materials[0].type != "PowerLawSimp":
        pytest.skip("analytical curve is for PowerLawSimp hardening")
    mech = hex_manager.components.fe_operators["mechanical"]
    sim = mech.sim
    _reset_state(sim)
    sim.dt = 1.0

    strain_totals = np.linspace(EPS_YIELD_UNIAXIAL, 5.0 * EPS_YIELD_UNIAXIAL, 5)
    sig_ref, peeq_ref = _analytical_uniaxial_curve(strain_totals)

    for k, eps in enumerate(strain_totals):
        _set_displacement_uniform(sim, np.array([0.0, 0.0, eps, 0.0, 0.0, 0.0]))
        mech.update_operator(state=None)
        mech.assemble_residual(x=None, state=None, out_r=None)
        sim.Stress0.from_numpy(sim.Stress.to_numpy())
        sim.Strain0.from_numpy(sim.Strain.to_numpy())

        s = sim.Stress.to_numpy()[0].mean(axis=0)
        dev = s.copy()
        dev[:3] -= s[:3].sum() / 3.0
        vm = float(np.sqrt(1.5 * (np.sum(dev[:3] ** 2) + 2.0 * np.sum(dev[3:] ** 2))))
        peeq_avg = sim.PEEQ.to_numpy()[0].mean()

        assert abs(vm - sig_ref[k]) < max(0.05 * abs(sig_ref[k]), 1e6), (k, vm, sig_ref[k])
        assert abs(peeq_avg - peeq_ref[k]) < max(0.05 * max(peeq_ref[k], 1e-9), 1e-6)
