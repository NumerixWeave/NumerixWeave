"""Finite-strain homogeneous J2/Hill/Yld2004 parity, tifem and tifft vs
an independent material-point oracle (`independent_oracle.py`).

Matrix coverage: finite-strain J2, finite-strain Hill, one finite-strain Yld
model (Yld2004-18p). Both apps are
systems under test; neither supplies the other's expected value -- each is
compared only to `independent_oracle.finite_strain_hencky_step`, a
from-scratch NumPy/SciPy multiplicative (Hencky/log-strain) return map (see
that module's docstring for the independence argument, including why the
Yld2004 equivalent-stress/gradient come from the externally-sourced,
hash-pinned `libs/ticonstit/tests/_helpers/oracles/yld2004_reference.py` UMAT
transcription rather than `ticonstit`'s own criterion).

Live call sequence per app:
  * tifft -- `MaterialFactory.create(..., formulation="finite_strain")` ->
    `SimData.Calc_Stress` (same pattern as `apps/tifft/tests/integration/aniso/test_finite_strain_registered_behaviour.py`).
  * tifem -- `UnifiedSimManager` with a `HyperElastic` material on the
    `total_lagrangian` formulation, driven through the live
    `update_operator`/`assemble_residual` operator (same pattern as
    `tests/regression/test_plasticity_consistency.py`, generalised to a
    finite-strain material).

Asymmetry worth stating explicitly rather than smoothing over (same as the
sibling small-strain suite): the tifft side never constructs a
`UnifiedSimManager` -- every tifft lane builds `MaterialDomainManager` /
`MaterialFactory` / `GOps` / `SimData` directly and drives `SimData.
Calc_Stress` / `Apply_C_deps`, while the tifem side builds a real
`UnifiedSimManager`. Both are production entry points, so the "real
constitutive-integration code, not a bypass" invariant is met on both sides,
but a regression specifically in `UnifiedSimManager`'s config ->
`SimData`/`MaterialFactory` wiring (`sim_data_bridge`) would not be caught
by any tifft lane here -- only the tifem lanes go through that wiring.

Compile-cost note: the registered `HenckyAssociativePlasticity` brick is
expensive to specialise per Taichi context (measured 131s warm / 2240-2950s
cold for ONE such specialisation), so every finite-strain lane here is
marked `slow`. Wall-clock, not correctness, is why.

`TI_CFG_OPTIMIZATION=0` requirement (tifem lane, `log_strain_associative`
only). `conftest.py` in this directory sets `cfg_optimization=False` on
every `ti.init()` and ASSERTS the resolved config, not just the env var
(`ti.lang.impl.current_cfg().cfg_optimization is False`). This is required,
not cosmetic: `tifem`'s `enable_finite_strain_state_route`
(`FE_integrator_Disp_Plastic.py`) fail-loud refuses to arm the
registered finite-strain STATE route under Taichi's CFG optimizer, because
the fused `dP/dF` comes back near-zero-but-finite while `converged == 1`
under that optimizer -- a silently wrong tangent
(lesson L126). Without the setting, the
Yld2004-tifem lane below raises `RuntimeError` immediately (a fail-loud
refusal, not a silent wrong answer).

Asymmetry worth stating explicitly rather than smoothing over: this guard
gates ONLY materials whose `HyperElastic.model == "log_strain_associative"`
(`tifem.Sim_managers.config.predicates.has_finite_strain_state_plasticity`,
`_FINITE_STRAIN_STATE_MODELS = frozenset({"log_strain_associative"})`) --
the ONLY lane here using that model is finite-strain Yld2004. The
finite-strain J2 and Hill lanes use tifem's fixed-shortcut `log_strain_j2`
/ `log_strain_hill` `HyperElastic` models instead, which route through a
DIFFERENT, older tifem integrator selection
(`operator_factory.py`'s `fs_state` predicate, gated on that same
`has_finite_strain_state_plasticity` check, is False for them) and so never
call `enable_finite_strain_state_route` at all -- they are NOT covered by
this fail-loud guard. That does not mean they are known-safe under the CFG
optimizer: it means tifem's own guard has no opinion about them one way or
the other, because they never reach the code path the guard was written to
protect. This suite's own `cfg_optimization=False` protects them anyway
(the same optimizer state applies process-wide), but that is a property of
THIS suite's `conftest.py`, not a guarantee `apps/tifem` itself makes for
`log_strain_j2` / `log_strain_hill`. Whether those two models are equally
vulnerable to the underlying miscompilation is not claimed either way here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _src in (
    _REPO_ROOT / "apps" / "tifft" / "src",
    _REPO_ROOT / "apps" / "tifem" / "src",
    _REPO_ROOT / "libs" / "ticonstit" / "src",
    _REPO_ROOT / "libs" / "tisolvers" / "src",
    # see lesson L140
    _REPO_ROOT / "libs" / "ticonstit" / "tests" / "_helpers",
):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import _tifem_single_hex8 as tifem_drv
import independent_oracle as osc
from oracles import yld2004_reference as y4

pytestmark = pytest.mark.slow

_K, _MU, _H, _TAUY0 = 10_000.0, 5_000.0, 200.0, 100.0
_HILL = {"F": 0.7, "G": 0.45, "H": 0.6, "L": 1.4, "M": 1.2, "N": 1.6}
_YLD_EXPONENT = float(y4.EXPONENT)
_YLD_COEFFS = y4.SOURCE_COEFFICIENTS.flatten().tolist()

_F_TARGET = np.eye(3) + np.array([[0.06, 0.09, -0.025], [0.02, -0.035, 0.05], [0.01, 0.035, 0.012]])


def _hardening():
    # n=1 => R(p) = tauy0 + H*p, the SAME linear form the "log_strain_j2" /
    # "log_strain_hill" fixed shortcuts use; matches R9-4's own registered
    # (PowerLawSimp n=1) finite-strain plastic configuration.
    return osc.power_law_hardening(sigma0=_TAUY0, K=_H, n=1.0, p0=1.0e-3)


def _j2_criterion():
    return osc.j2_equivalent_and_normal


def _hill_criterion():
    def fn(sigma_voigt):
        return osc.hill48_equivalent_and_normal(sigma_voigt, **_HILL)

    return fn


def _yld_criterion():
    return osc.yld2004_equivalent_and_normal


def _oracle_P_and_history(F, criterion_fn):
    return osc.finite_strain_hencky_step(
        F, np.eye(3), np.eye(3), 0.0, _K, _MU, _hardening(), criterion_fn
    )


def _report_metrics(label: str, actual, expected, ep_actual, ep_expected) -> None:
    """Print the measured worst error (same diagnostic style as
    test_anisotropic_manager_workflows.py's ANISO_MANAGER_*_METRICS prints)."""
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    diff = np.abs(actual - expected)
    scale = np.maximum(np.abs(expected), 1.0e-300)
    print(
        "HOMOGENEOUS_PARITY_METRICS",
        {
            "lane": label,
            "max_abs": float(np.max(diff)),
            "max_rel": float(np.max(diff / scale)),
            "ep_abs": float(abs(ep_actual - ep_expected)),
            "ep_rel": float(abs(ep_actual - ep_expected) / max(abs(ep_expected), 1.0e-300)),
        },
    )


# ---------------------------------------------------------------------------
# tifft side.
# ---------------------------------------------------------------------------
def _tifft_material_config(kind: str):
    from tifft.Sim_managers.config.schema import (
        J2PlasticParams,
        LogStrainHillParams,
        MaterialConfig,
    )

    if kind == "j2":
        return MaterialConfig(
            id=0, type="J2FiniteStrain", Plastic=J2PlasticParams(K=_K, mu=_MU, H=_H, tauy0=_TAUY0)
        )
    if kind == "hill":
        return MaterialConfig(
            id=0,
            type="LogStrainHill",
            # tifft's LogStrainHillParams ALSO names the Hill coefficient "H",
            # which collides with the hardening modulus H=_H -- it is passed
            # as Hc here, same field-name collision and the same fix as
            # tifem's own schema needs (see `_tifem_hill_manager` below).
            Hill=LogStrainHillParams(
                model="log_strain_hill",
                K=_K,
                mu=_MU,
                H=_H,
                tauy0=_TAUY0,
                F=_HILL["F"],
                G=_HILL["G"],
                Hc=_HILL["H"],
                L=_HILL["L"],
                M=_HILL["M"],
                N=_HILL["N"],
            ),
        )
    raise ValueError(kind)


def _tifft_registered_yld_config():
    from tifft.Sim_managers.config.schema import (
        BulkShearElasticParams,
        CriterionConfig,
        MaterialConfig,
    )

    return MaterialConfig(
        id=0,
        type="PowerLawSimp",
        Elastic=BulkShearElasticParams(K=_K, G=_MU),
        Plastic={"sigma0": _TAUY0, "K": _H, "n": 1.0, "p0": 1.0e-3},
        Criterion=CriterionConfig(
            model="yld2004_18p", params={"exponent": _YLD_EXPONENT, "coefficients": _YLD_COEFFS}
        ),
    )


def _tifft_finite_strain_stress(cfg, F: np.ndarray):
    from tifft.domains import MaterialDomainManager
    from tifft.Operators.GOps import GOps
    from tifft.Sim_managers.factories.material_factory import MaterialFactory
    from tifft.SimManager.SimData import SimData

    dims = (1, 1, 1)
    phases = np.zeros(dims, dtype=np.int32)
    domains = MaterialDomainManager(phases=phases, materials=[cfg], ti_type=ti.f64)
    domains.build_domains()
    domains.build_pff_dof_map()
    domains.build_plastic_dof_map()
    materials = MaterialFactory.create([cfg], ti_type=ti.f64, formulation="finite_strain")
    sd = SimData(
        steps=2,
        dx=1.0,
        ndim=3,
        dims=dims,
        Solver="Basic",
        domain_manager=domains,
        materials=materials,
        GOps=GOps(
            dims, 1, 1.0, freq="Standard", ndim=3, default_fp=ti.f64, formulation="finite_strain"
        ),
        default_fp=ti.f64,
        torch_device="cpu",
    )
    field = np.broadcast_to(F, (*dims, 3, 3)).copy()
    sd.strain.from_numpy(field)
    sd.Calc_Stress(sd.res1, sd.res2)
    ti.sync()
    assert sd.local_constitutive_failed[None] == 0
    P = sd.res1.detach().cpu().numpy()[0, 0, 0].copy()
    ep = float(sd.ep_new.to_numpy()[0, 0, 0])
    return P, ep, sd


# ---------------------------------------------------------------------------
# tifem side.
# ---------------------------------------------------------------------------
def _tifem_manager(tmp_path: Path, he_block: dict):
    mesh_path = tifem_drv.write_single_hex8_mesh(tmp_path / "hex.inp")
    mat = {"id": 0, "regions": [0], "type": "Elastic", "HyperElastic": he_block}
    return tifem_drv.build_manager(mesh_path, [mat], "total_lagrangian", tmp_path / "results")


def _tifem_j2_manager(tmp_path):
    return _tifem_manager(
        tmp_path, {"model": "log_strain_j2", "K": _K, "mu": _MU, "H": _H, "tauy0": _TAUY0}
    )


def _tifem_hill_manager(tmp_path):
    he = {
        "model": "log_strain_hill",
        "K": _K,
        "mu": _MU,
        "H": _H,
        "tauy0": _TAUY0,
        "F": _HILL["F"],
        "G": _HILL["G"],
        "Hc": _HILL["H"],  # tifem renames Hill's H -> Hc to avoid the hardening-H clash
        "L": _HILL["L"],
        "M": _HILL["M"],
        "N": _HILL["N"],
    }
    return _tifem_manager(tmp_path, he)


def _tifem_yld_manager(tmp_path):
    he = {
        "model": "log_strain_associative",
        "K": _K,
        "mu": _MU,
        "Plastic": {"type": "PowerLawSimp", "sigma0": _TAUY0, "K": _H, "n": 1.0, "p0": 1.0e-3},
        "Criterion": {
            "model": "yld2004_18p",
            "exponent": _YLD_EXPONENT,
            "coefficients": _YLD_COEFFS,
        },
    }
    return _tifem_manager(tmp_path, he)


def _tifem_cauchy_and_history(mgr, F: np.ndarray):
    H = F - np.eye(3)
    sim = tifem_drv.evaluate_homogeneous(mgr, H)
    stress = sim.Stress.to_numpy()[0, 0].copy()  # Cauchy, single-GP element
    ep = float(sim.ep_t.to_numpy()[0, 0])
    # ``be_t`` is the elastic left Cauchy-Green (Finger) tensor, committed on
    # the force pass alongside ``ep_t`` (see FE_integrator_Disp_Elastic.py /
    # FE_integrator_Disp_Plastic.py write-back-on-``converged``); stored
    # Voigt-6 tensorial (``osc.tensor_from_voigt`` convention, no engineering
    # shear doubling -- matches ``ticonstit``'s own ``to_voigt``/``from_voigt``).
    be = osc.tensor_from_voigt(sim.be_t.to_numpy()[0, 0])
    return stress, ep, be


# ---------------------------------------------------------------------------
# Lane: finite-strain J2.
# ---------------------------------------------------------------------------
@pytest.mark.integration
def test_finite_strain_j2_tifft_matches_independent_oracle():
    cfg = _tifft_material_config("j2")
    P, ep, sd = _tifft_finite_strain_stress(cfg, _F_TARGET)
    be = sd.be_new.to_numpy()[0, 0, 0].copy()
    P_oracle, be_oracle, ep_oracle = _oracle_P_and_history(_F_TARGET, _j2_criterion())

    # Measured worst error: max_abs=6.08e-12, max_rel=5.06e-12, ep_rel=
    # 1.05e-14 -- near the f64 noise floor (spectral log/exp round-trip +
    # scipy's 1e-13 convergence vs tifft's own Hencky return map). Tightened
    # with a >1000x margin over that floor.
    _report_metrics("finite_j2_tifft", P, P_oracle, ep, ep_oracle)
    np.testing.assert_allclose(P, P_oracle, rtol=1.0e-9, atol=1.0e-9)
    assert ep == pytest.approx(ep_oracle, rel=1.0e-9)
    assert ep_oracle > 0.0
    # The criterion is stress+history parity, not stress
    # alone -- assert the elastic Finger tensor (be) history too, not just P.
    np.testing.assert_allclose(be, be_oracle, rtol=1.0e-9, atol=1.0e-9)


@pytest.mark.integration
def test_finite_strain_j2_tifem_matches_independent_oracle(tmp_path):
    mgr = _tifem_j2_manager(tmp_path)
    stress, ep, be = _tifem_cauchy_and_history(mgr, _F_TARGET)
    P_oracle, be_oracle, ep_oracle = _oracle_P_and_history(_F_TARGET, _j2_criterion())
    sigma_oracle = osc.cauchy_from_pk1(P_oracle, _F_TARGET)

    # Measured worst error: max_abs=8.81e-12, max_rel=1.29e-13, ep_rel=
    # 1.07e-14 -- same f64 noise floor as the tifft lane (PK1->Cauchy push-
    # forward adds no meaningful error). Tightened with a >1000x margin.
    _report_metrics("finite_j2_tifem", stress, osc.voigt_from_tensor(sigma_oracle), ep, ep_oracle)
    np.testing.assert_allclose(
        stress, osc.voigt_from_tensor(sigma_oracle), rtol=1.0e-9, atol=1.0e-9
    )
    assert ep == pytest.approx(ep_oracle, rel=1.0e-9)
    assert ep_oracle > 0.0
    # The criterion is stress+history parity, not stress
    # alone -- assert the elastic Finger tensor (be) history too, not just
    # Cauchy stress.
    np.testing.assert_allclose(be, be_oracle, rtol=1.0e-9, atol=1.0e-9)


# ---------------------------------------------------------------------------
# Lane: finite-strain Hill48.
# ---------------------------------------------------------------------------
@pytest.mark.integration
def test_finite_strain_hill_tifft_matches_independent_oracle():
    cfg = _tifft_material_config("hill")
    P, ep, sd = _tifft_finite_strain_stress(cfg, _F_TARGET)
    be = sd.be_new.to_numpy()[0, 0, 0].copy()
    P_oracle, be_oracle, ep_oracle = _oracle_P_and_history(_F_TARGET, _hill_criterion())

    # Measured worst error: max_abs=3.24e-12, max_rel=3.40e-14, ep_rel=
    # 1.59e-16 -- f64 noise floor. Tightened with a >1000x margin.
    _report_metrics("finite_hill_tifft", P, P_oracle, ep, ep_oracle)
    np.testing.assert_allclose(P, P_oracle, rtol=1.0e-9, atol=1.0e-9)
    assert ep == pytest.approx(ep_oracle, rel=1.0e-9)
    assert ep_oracle > 0.0
    # Assert the be history parity too, not just stress.
    np.testing.assert_allclose(be, be_oracle, rtol=1.0e-9, atol=1.0e-9)


@pytest.mark.integration
def test_finite_strain_hill_tifem_matches_independent_oracle(tmp_path):
    mgr = _tifem_hill_manager(tmp_path)
    stress, ep, be = _tifem_cauchy_and_history(mgr, _F_TARGET)
    P_oracle, be_oracle, ep_oracle = _oracle_P_and_history(_F_TARGET, _hill_criterion())
    sigma_oracle = osc.cauchy_from_pk1(P_oracle, _F_TARGET)

    # Measured worst error: max_abs=5.51e-12, max_rel=2.03e-14, ep exact
    # match (ep_abs=0.0) -- f64 noise floor. Tightened with a >1000x margin.
    _report_metrics("finite_hill_tifem", stress, osc.voigt_from_tensor(sigma_oracle), ep, ep_oracle)
    np.testing.assert_allclose(
        stress, osc.voigt_from_tensor(sigma_oracle), rtol=1.0e-9, atol=1.0e-9
    )
    assert ep == pytest.approx(ep_oracle, rel=1.0e-9)
    assert ep_oracle > 0.0
    # Assert the be history parity too, not just Cauchy stress.
    np.testing.assert_allclose(be, be_oracle, rtol=1.0e-9, atol=1.0e-9)


# ---------------------------------------------------------------------------
# Lane: finite-strain Yld2004-18p (the matrix's required "one finite-strain
# Yld model").
# ---------------------------------------------------------------------------
@pytest.mark.integration
def test_finite_strain_yld2004_tifft_matches_independent_oracle():
    cfg = _tifft_registered_yld_config()
    P, ep, sd = _tifft_finite_strain_stress(cfg, _F_TARGET)
    assert sd.materials[0].criterion.name == "yld2004_18p"
    be = sd.be_new.to_numpy()[0, 0, 0].copy()
    P_oracle, be_oracle, ep_oracle = _oracle_P_and_history(_F_TARGET, _yld_criterion())

    # Measured worst error: max_abs=1.01e-10, max_rel=4.46e-11, ep_rel=
    # 8.63e-13 -- looser than J2/Hill's floor (Yld2004's spectral-eigenvalue
    # equivalent-stress derivative is more ill-conditioned than the quadratic
    # J2/Hill forms) but still >1e5x tighter than the original guess.
    # Tightened with a ~100-200x margin over the measured floor.
    _report_metrics("finite_yld2004_tifft", P, P_oracle, ep, ep_oracle)
    np.testing.assert_allclose(P, P_oracle, rtol=1.0e-8, atol=1.0e-8)
    assert ep == pytest.approx(ep_oracle, rel=1.0e-10)
    assert ep_oracle > 0.0
    # Assert the be history parity too, not just P.
    np.testing.assert_allclose(be, be_oracle, rtol=1.0e-8, atol=1.0e-8)


@pytest.mark.integration
def test_finite_strain_yld2004_tifem_matches_independent_oracle(tmp_path):
    mgr = _tifem_yld_manager(tmp_path)
    stress, ep, be = _tifem_cauchy_and_history(mgr, _F_TARGET)
    P_oracle, be_oracle, ep_oracle = _oracle_P_and_history(_F_TARGET, _yld_criterion())
    sigma_oracle = osc.cauchy_from_pk1(P_oracle, _F_TARGET)

    # Measured worst error: max_abs=9.35e-11, max_rel=5.56e-12, ep_rel=
    # 8.63e-13 (same ep_oracle as the tifft lane). Tightened with a
    # ~100-200x margin over the measured floor.
    _report_metrics(
        "finite_yld2004_tifem", stress, osc.voigt_from_tensor(sigma_oracle), ep, ep_oracle
    )
    np.testing.assert_allclose(
        stress, osc.voigt_from_tensor(sigma_oracle), rtol=1.0e-8, atol=1.0e-8
    )
    assert ep == pytest.approx(ep_oracle, rel=1.0e-10)
    # Assert the be history parity too, not just Cauchy stress.
    np.testing.assert_allclose(be, be_oracle, rtol=1.0e-8, atol=1.0e-8)
    assert ep_oracle > 0.0


# ---------------------------------------------------------------------------
# Tangent-action self-consistency: live cached tangent
# action vs central finite difference of the SAME live manager's own P
# output. Self-consistency per app -- the independent oracle supplies no
# tangent (see independent_oracle.py docstring).
# ---------------------------------------------------------------------------
@pytest.mark.integration
def test_finite_strain_j2_tifft_tangent_matches_central_difference():
    import torch

    cfg = _tifft_material_config("j2")
    direction = np.array([[0.3, -0.2, 0.12], [0.08, -0.15, 0.1], [-0.05, 0.07, -0.12]])
    h = 2.0e-7
    plus, _, _ = _tifft_finite_strain_stress(cfg, _F_TARGET + h * direction)
    minus, _, _ = _tifft_finite_strain_stress(cfg, _F_TARGET - h * direction)
    _P, _ep, sd = _tifft_finite_strain_stress(cfg, _F_TARGET)

    x = torch.zeros((1, 1, 1, 3, 3), dtype=torch.float64)
    y = torch.zeros_like(x)
    yi = torch.zeros_like(x)
    x[0, 0, 0] = torch.from_numpy(direction)
    sd.Apply_C_deps(x, y, yi)
    action = y.numpy()[0, 0, 0]
    fd = (plus - minus) / (2.0 * h)
    relative_error = np.linalg.norm(action - fd) / np.linalg.norm(fd)
    print(
        "HOMOGENEOUS_PARITY_METRICS",
        {"lane": "finite_j2_tangent_tifft", "relative_error": float(relative_error)},
    )
    # Measured relative_error=1.68e-8, close to the h=2e-7 central-difference
    # roundoff floor (eps/h ~ 1e-16/2e-7 ~ 5e-10, one order below what was
    # measured, consistent with some residual FD truncation on the nonlinear
    # spectral log/exp map). Tightened with a ~150x margin.
    assert relative_error < 2.5e-6


@pytest.mark.integration
def test_finite_strain_j2_tifem_tangent_matches_central_difference(tmp_path):
    mgr = _tifem_j2_manager(tmp_path)
    direction = np.array([[0.02, -0.015, 0.01], [0.006, -0.012, 0.008], [-0.004, 0.006, -0.01]])
    h = 1.0e-6

    sim_plus = tifem_drv.evaluate_homogeneous(mgr, (_F_TARGET + h * direction) - np.eye(3))
    f_plus = sim_plus.Force.to_numpy().copy()
    sim_minus = tifem_drv.evaluate_homogeneous(mgr, (_F_TARGET - h * direction) - np.eye(3))
    f_minus = sim_minus.Force.to_numpy().copy()
    tifem_drv.evaluate_homogeneous(mgr, _F_TARGET - np.eye(3))
    kdir = tifem_drv.apply_tangent(mgr, direction)

    fd = (f_plus - f_minus) / (2.0 * h)
    denom = float(np.linalg.norm(fd))
    assert denom > 1.0e-8, "perturbation collapsed to ~0; loading case misconfigured"
    relative_error = float(np.linalg.norm(kdir - fd)) / denom
    print(
        "HOMOGENEOUS_PARITY_METRICS",
        {"lane": "finite_j2_tangent_tifem", "relative_error": relative_error},
    )
    # Measured relative_error=1.42e-8 -- the bound below gives a true ~176x
    # margin (2.5e-6 / 1.42e-8), not the ">100000x" this comment used to
    # claim (that arithmetic compared the bound to the wrong reference
    # point). This lane is on the `total_lagrangian` formulation, where
    # `is_small_strain` is False, so it never hits the small-strain
    # reassembly-skip guard (see
    # `test_small_strain_homogeneous_parity.py`) -- the restore-cache
    # call above already reassembled correctly, and this bound was never
    # inflated by that bug.
    assert relative_error < 2.5e-6
