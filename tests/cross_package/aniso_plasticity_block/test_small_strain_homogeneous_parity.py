"""Small-strain homogeneous J2/Hill parity, tifem and tifft vs an
independent material-point oracle (`independent_oracle.py`).

Both apps are systems under test. Neither supplies the other's expected
value: each is compared only to `independent_oracle.associative_return_map`,
a from-scratch NumPy/SciPy backward-Euler return map that imports nothing
from `ticonstit`, `tifem`, or `tifft` (see the module docstring there for
the independence argument). Matrix coverage: small-strain J2, small-strain
Hill, and the rotated-material lane (folded into the Hill case).

Every live call here goes through a production manager path:
  * tifft  -- `SimData.Calc_Stress` off a `MaterialFactory`-built material
    (same pattern as `apps/tifft/tests/integration/aniso/test_small_strain_plasticity_live_routing.py`).
  * tifem  -- `UnifiedSimManager`'s live mechanical operator
    (`update_operator` + `assemble_residual`), the same pattern the
    permanent regression suite `tests/regression/test_plasticity_consistency.py`
    uses to probe the real per-element constitutive-integration kernel.

Asymmetry worth stating explicitly rather than smoothing over: the tifft
side never constructs a `UnifiedSimManager` -- every tifft lane builds
`MaterialDomainManager` / `MaterialFactory` / `GOps` / `SimData` directly in
this file and drives `SimData.Calc_Stress` / `Apply_C_deps` on them, while
the tifem side DOES build a real `UnifiedSimManager` and drive its live
operator. Both are production entry points (`SimData.Calc_Stress` is what
`UnifiedSimManager`'s own step loop calls internally too), so the invariant
that matters here -- exercising real constitutive-integration code, not
a bypass -- is met on both sides. But the asymmetry means a regression
specifically in `UnifiedSimManager`'s config -> `SimData`/`MaterialFactory`
wiring (the `sim_data_bridge` layer) would not be caught by any lane in this
file: tifem is checked through that wiring, tifft is not.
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
):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import _tifem_single_hex8 as tifem_drv
import independent_oracle as osc

# ---------------------------------------------------------------------------
# Shared material parameters (same numbers already certified live by
# apps/tifft's R9-3 recovery tests, reused here so both apps and the oracle
# model the identical physical material).
# ---------------------------------------------------------------------------
_K, _G = 10_000.0, 5_000.0
# tifem's small-strain `PowerLawSimpleParams` schema does not expose `p0`
# (extra="forbid", no such field) -- it always uses ticonstit's PowerLawSimp
# default (p0=1e-4). Both sides + the oracle use that same default explicitly
# so no side depends on an implicit default silently matching another.
_PLASTIC = {"sigma0": 100.0, "K": 200.0, "n": 0.2}
_P0 = 1.0e-4
_HILL = {"F": 0.7, "G": 0.45, "H": 0.6, "L": 1.4, "M": 1.2, "N": 1.6}
# E, nu equivalent to (K, G) above (E = 9KG/(3K+G), nu = (3K-2G)/(2(3K+G))) --
# tifem's small-strain material takes (E, nu), tifft's takes (K, G) directly.
_E_EQUIV = 9.0 * _K * _G / (3.0 * _K + _G)
_NU_EQUIV = (3.0 * _K - 2.0 * _G) / (2.0 * (3.0 * _K + _G))

_ANGLE = 0.37
_C, _S = np.cos(_ANGLE), np.sin(_ANGLE)
_R = np.array([[_C, -_S, 0.0], [_S, _C, 0.0], [0.0, 0.0, 1.0]])


def _hardening():
    return osc.power_law_hardening(
        sigma0=_PLASTIC["sigma0"], K=_PLASTIC["K"], n=_PLASTIC["n"], p0=_P0
    )


def _j2_criterion():
    return osc.j2_equivalent_and_normal


def _hill_criterion():
    def fn(sigma_voigt):
        return osc.hill48_equivalent_and_normal(sigma_voigt, **_HILL)

    return fn


def _oracle_stress_history(strain_tensor: np.ndarray, criterion_fn) -> tuple[np.ndarray, float]:
    C = osc.isotropic_stiffness_voigt(_K, _G)
    trial = C @ osc.voigt_from_tensor(strain_tensor)
    sigma_new, peeq_new, _dgamma = osc.associative_return_map(
        trial, 0.0, C, _hardening(), criterion_fn
    )
    return osc.tensor_from_voigt(sigma_new), peeq_new


def _report_metrics(
    label: str, stress_actual, stress_expected, peeq_actual, peeq_expected, atol: float = 1.0e-5
) -> None:
    """Print the measured worst error so tolerances can be justified against
    real numbers, not guessed. Matches the diagnostic style already used by
    apps/tifft's own tests (e.g. test_anisotropic_manager_workflows.py's
    ANISO_MANAGER_SMALL_METRICS print). Visible with pytest -s; harmless otherwise.

    ``atol`` clamps the relative-error denominator (default matches this
    module's most common stress atol). A component that is exactly zero in
    the oracle (e.g. an unloaded shear component) but O(1e-15) roundoff noise
    in the candidate is NOT a real accuracy problem, but dividing by a
    1e-300 floor turns that roundoff into an astronomical, meaningless
    "relative error" (observed: stress_max_rel=5.63e+285 on the
    small_j2_tifem lane before this fix) -- clamping to the same atol the
    assertion actually uses keeps the printed ratio informative.
    """
    stress_actual = np.asarray(stress_actual, dtype=np.float64)
    stress_expected = np.asarray(stress_expected, dtype=np.float64)
    diff = np.abs(stress_actual - stress_expected)
    scale = np.maximum(np.abs(stress_expected), atol)
    print(
        "HOMOGENEOUS_PARITY_METRICS",
        {
            "lane": label,
            "stress_max_abs": float(np.max(diff)),
            "stress_max_rel": float(np.max(diff / scale)),
            "peeq_abs": float(abs(peeq_actual - peeq_expected)),
            "peeq_rel": float(abs(peeq_actual - peeq_expected) / max(abs(peeq_expected), atol)),
        },
    )


@pytest.mark.unit
def test_independent_oracle_hill_reduces_to_j2_at_isotropic_limit():
    """PURPOSE: pin the oracle's own internal consistency (no ticonstit/tifem/tifft).

    DESCRIPTION: `hill48_equivalent_and_normal` at the isotropic coefficients
    (F=G=H=1/2, L=M=N=3/2) must equal `j2_equivalent_and_normal` exactly
    (both q and the full 6-component tensor normal, shear entries included).
    This assertion actually caught a real bug during development: an
    earlier version of the tensor-gradient formula for Hill's shear entries
    was off by a factor of 2 (a raw-coordinate vs. tensor-gradient mixup,
    the classic engineering-vs-tensorial-shear trap) -- this check failed
    loudly (component 3-5 mismatched by exactly 2x) before the fix and
    passes at 1e-9 after it.
    """
    rng = np.random.default_rng(0)
    for _ in range(20):
        sigma = rng.normal(size=6) * 100.0
        q_j2, n_j2 = osc.j2_equivalent_and_normal(sigma)
        q_hill, n_hill = osc.hill48_equivalent_and_normal(sigma, 0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
        assert q_j2 == pytest.approx(q_hill, rel=1.0e-9)
        np.testing.assert_allclose(n_j2, n_hill, rtol=1.0e-9, atol=1.0e-9)


# ---------------------------------------------------------------------------
# tifft side.
# ---------------------------------------------------------------------------
def _tifft_material_config(criterion: str | None, R: np.ndarray | None = None):
    from tifft.Sim_managers.config.schema import (
        BulkShearElasticParams,
        CriterionConfig,
        MaterialConfig,
        OrientationConfig,
    )

    orientation = None
    if R is not None:
        orientation = OrientationConfig(palette=[{"input_form": "explicit_R", "R": R.tolist()}])
    return MaterialConfig(
        id=0,
        type="PowerLawSimp",
        Elastic=BulkShearElasticParams(K=_K, G=_G),
        Plastic={**_PLASTIC, "p0": _P0},
        Criterion=(
            CriterionConfig(model=criterion, params=_HILL if criterion == "hill48" else None)
            if criterion is not None
            else None
        ),
        orientation=orientation,
    )


def _tifft_candidate_stress(cfg, strain_tensor: np.ndarray):
    from tifft.domains import MaterialDomainManager
    from tifft.Operators.GOps import GOps
    from tifft.Sim_managers.factories.material_factory import MaterialFactory
    from tifft.SimManager.SimData import SimData

    dims = (1, 1, 1)
    phases = np.zeros(dims, dtype=np.int32)
    domains = MaterialDomainManager(phases=phases, materials=[cfg])
    domains.build_domains()
    domains.build_pff_dof_map()
    domains.build_plastic_dof_map()
    materials = MaterialFactory.create([cfg], ti_type=ti.f64)
    sd = SimData(
        steps=2,
        dx=1.0,
        ndim=3,
        dims=dims,
        Solver="Basic",
        domain_manager=domains,
        materials=materials,
        GOps=GOps(dims, 1, 1.0, freq="Standard", ndim=3, default_fp=ti.f64),
        default_fp=ti.f64,
        torch_device="cpu",
    )
    sd.set_time_increment(1.0)
    field = np.zeros((1, 1, 1, 3, 3), dtype=np.float64)
    field[0, 0, 0] = strain_tensor
    sd.strain.from_numpy(field)
    sd.Calc_Stress(sd.res1, sd.res2)
    ti.sync()
    assert sd.local_constitutive_failed[None] == 0
    stress = sd.res1.detach().cpu().numpy()[0, 0, 0].copy()
    peeq = float(sd.peeq_new.to_numpy()[0])
    return stress, peeq, sd


# ---------------------------------------------------------------------------
# tifem side.
# ---------------------------------------------------------------------------
def _tifem_material(criterion: str | None, R: np.ndarray | None = None) -> dict:
    mat: dict = {
        "id": 0,
        "regions": [0],
        "type": "PowerLawSimp",
        "Elastic": {"E": _E_EQUIV, "nu": _NU_EQUIV, "rho": 7850.0},
        "Plastic": dict(_PLASTIC),
        # Plastic-work heating gate requires a resolved specific heat even
        # though this probe never touches the thermal solve.
        "Physical": {"cp": 460.0},
    }
    if criterion is not None:
        mat["Criterion"] = {"model": criterion, "params": _HILL if criterion == "hill48" else None}
    if R is not None:
        mat["orientation"] = {"palette": [{"input_form": "explicit_R", "R": R.tolist()}]}
    return mat


def _tifem_manager(tmp_path: Path, criterion: str | None, R: np.ndarray | None = None):
    mesh_path = tifem_drv.write_single_hex8_mesh(tmp_path / "hex.inp")
    mat = _tifem_material(criterion, R)
    return tifem_drv.build_manager(mesh_path, [mat], "small_strain", tmp_path / "results")


def _tifem_manager_past_the_schema(tmp_path: Path, criterion: str, R: np.ndarray | None = None):
    """Build the J2 card, then set ``Criterion`` on the validated config.

    The schema refuses a Hill criterion on this route; installing it after validation shows
    what the small-strain EVP return does with it, which is why the refusal exists.
    """
    from tifem.Sim_managers.config.schema import CriterionConfig

    def install(cfg):
        cfg.materials[0].Criterion = CriterionConfig(
            model=criterion, params=_HILL if criterion == "hill48" else None
        )

    mesh_path = tifem_drv.write_single_hex8_mesh(tmp_path / "hex.inp")
    mat = _tifem_material(None, R)
    return tifem_drv.build_manager(
        mesh_path, [mat], "small_strain", tmp_path / "results", edit_config=install
    )


# ---------------------------------------------------------------------------
# Lane: small-strain J2.
# ---------------------------------------------------------------------------
_STRAIN = np.array([[0.02, 0.01, 0.0], [0.01, -0.004, 0.0], [0.0, 0.0, 0.0]])


@pytest.mark.integration
def test_small_strain_j2_tifft_matches_independent_oracle():
    cfg = _tifft_material_config(criterion=None)
    stress, peeq, _sd = _tifft_candidate_stress(cfg, _STRAIN)
    expected_stress, expected_peeq = _oracle_stress_history(_STRAIN, _j2_criterion())

    # Measured worst error (rtol=2e-7/atol=3e-5 run): stress_max_abs=2.72e-7,
    # stress_max_rel=3.57e-9, peeq_rel=3.86e-9 -- tightened ~30-40x over that
    # floor (independent scipy return map vs tifft's own Newton return map,
    # each converged to its own tolerance, so not bit-identical).
    _report_metrics("small_j2_tifft", stress, expected_stress, peeq, expected_peeq)
    np.testing.assert_allclose(stress, expected_stress, rtol=1.0e-7, atol=1.0e-5)
    assert peeq == pytest.approx(expected_peeq, rel=1.0e-7)
    assert expected_peeq > 0.0, "loading must actually be plastic for this to be a real check"


@pytest.mark.integration
def test_small_strain_j2_tifem_matches_independent_oracle(tmp_path):
    mgr = _tifem_manager(tmp_path, criterion=None)
    sim = tifem_drv.evaluate_homogeneous(mgr, _STRAIN)
    stress = tifem_drv.gp_stress(sim)
    peeq = tifem_drv.gp_history(sim)
    expected_stress, expected_peeq = _oracle_stress_history(_STRAIN, _j2_criterion())

    # Measured worst error (rtol=1e-6/atol=1e-4 run): stress_max_abs=2.72e-7
    # (matches tifft's own worst error to the printed precision), peeq_rel=
    # 3.86e-9. NOTE: the printed stress_max_rel is a numerical artifact, not
    # a real accuracy figure -- the loading's xz/xy shear component is exact
    # zero in the oracle but tifem's FE assembly returns O(1e-15) roundoff
    # noise there, so diff/max(|expected|,1e-300) explodes; atol (not rtol)
    # is what actually bounds that component, hence atol carries the weight
    # here rather than rtol.
    _report_metrics(
        "small_j2_tifem", stress, osc.voigt_from_tensor(expected_stress), peeq, expected_peeq
    )
    np.testing.assert_allclose(
        stress, osc.voigt_from_tensor(expected_stress), rtol=1.0e-7, atol=1.0e-5
    )
    assert peeq == pytest.approx(expected_peeq, rel=1.0e-7)
    assert expected_peeq > 0.0


# ---------------------------------------------------------------------------
# Lane: small-strain Hill48, unrotated and rotated (rotated = the required
# "one rotated material case" matrix lane).
# ---------------------------------------------------------------------------
_ROTATED_STRAIN = np.array([[0.018, 0.007, 0.0], [0.007, -0.003, 0.0], [0.0, 0.0, 0.001]])


@pytest.mark.integration
def test_small_strain_hill_tifft_matches_independent_oracle():
    cfg = _tifft_material_config(criterion="hill48")
    stress, peeq, _sd = _tifft_candidate_stress(cfg, _STRAIN)
    expected_stress, expected_peeq = _oracle_stress_history(_STRAIN, _hill_criterion())

    # Measured worst error: stress_max_abs=4.10e-11, stress_max_rel=3.53e-13,
    # peeq_rel=2.21e-13 -- near the f64 noise floor for this state (both the
    # oracle's scipy solve and tifft's own return map converge far inside
    # 1e-10). atol=1e-7 previously gave a ~2400x margin (1.0e-7 / 4.10e-11),
    # not the "~100x" this comment used to claim; tightened to atol=1e-10 (a
    # true ~2.4x margin over the measured floor) with rtol=1e-10 to meet
    # the workspace f64 reference-check standard.
    _report_metrics("small_hill_tifft", stress, expected_stress, peeq, expected_peeq, atol=1.0e-10)
    np.testing.assert_allclose(stress, expected_stress, rtol=1.0e-10, atol=1.0e-10)
    assert peeq == pytest.approx(expected_peeq, rel=1.0e-10)
    assert expected_peeq > 0.0


_TIFEM_SMALL_STRAIN_CRITERION_GAP = (
    "tifem's small-strain (EVP/CPP) route builds every material through "
    "ticonstit.Mat_Obj_builder.build_material(family='evp'), which returns "
    "EVP_Uni.constitutive_model for EVERY Criterion: a hill48/yld2004_18p/"
    "yld2011_27p/nixon_j2j3 selector is not wired to the small-strain FE "
    "integration path, which integrates the isotropic J2 EVP_Uni block. "
    "SimConfig refuses the configuration (issue #1082); see "
    "apps/tifem/tests/integration/orientation/multi_material_cases.yaml "
    "certified_gaps.gap_build_material_returns_evp_uni."
)


@pytest.mark.integration
def test_small_strain_hill_tifem_collapses_to_isotropic_j2_known_gap(tmp_path):
    """PURPOSE: make the small-strain Hill48-on-tifem gap explicit and pinned.

    DESCRIPTION: tifem's schema refuses a Hill48 Criterion on a small-strain
    plastic card (`test_small_strain_hill_tifem_is_refused_by_the_schema`),
    because the live FE path integrates the isotropic J2 EVP_Uni block
    instead (see `_TIFEM_SMALL_STRAIN_CRITERION_GAP`). The criterion is
    installed here after validation, and this test PINS what the route does
    with it: tifem's "Hill48" output matches the independent J2 oracle, not
    the independent Hill oracle. If tifem's build_material is ever fixed to
    honor the criterion, this assertion goes red and must be replaced by a
    real Hill parity test (mirroring `test_small_strain_hill_tifft_matches_independent_oracle`).
    """
    mgr = _tifem_manager_past_the_schema(tmp_path, criterion="hill48")
    sim = tifem_drv.evaluate_homogeneous(mgr, _STRAIN)
    stress = tifem_drv.gp_stress(sim)
    peeq = tifem_drv.gp_history(sim)

    expected_hill_stress, expected_hill_peeq = _oracle_stress_history(_STRAIN, _hill_criterion())
    expected_j2_stress, expected_j2_peeq = _oracle_stress_history(_STRAIN, _j2_criterion())

    # The observed (collapsed) behavior: matches J2, not Hill. Same measured
    # floor as small_j2_tifem (~2.7e-7 abs); same tightened tolerance.
    np.testing.assert_allclose(
        stress, osc.voigt_from_tensor(expected_j2_stress), rtol=1.0e-7, atol=1.0e-5
    )
    assert peeq == pytest.approx(expected_j2_peeq, rel=1.0e-7)
    # And it demonstrably does NOT match the Hill oracle at any tolerance a
    # correct wiring would need -- proves this isn't a coincidental collapse.
    assert not np.allclose(
        stress, osc.voigt_from_tensor(expected_hill_stress), rtol=1.0e-3, atol=1.0e-2
    )
    assert expected_j2_peeq > 0.0 and expected_hill_peeq > 0.0


def _assert_refused(tmp_path: Path, R: np.ndarray | None = None) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as excinfo:
        _tifem_manager(tmp_path, criterion="hill48", R=R)
    message = str(excinfo.value)
    assert "An anisotropic Criterion is not wired on this route" in message
    assert "material id=0 (PowerLawSimp plastic card, Criterion.model='hill48')" in message
    # The refusal names the routes that do honour the criterion.
    assert "log_strain_associative" in message
    assert "GeneralizedAnisotropicGTN" in message


@pytest.mark.integration
def test_small_strain_hill_tifem_is_refused_by_the_schema(tmp_path):
    """The small-strain EVP route would integrate J2 (`_TIFEM_SMALL_STRAIN_CRITERION_GAP`),
    so the Hill card is refused before any manager is built. When the criterion is wired
    (issue #1082) this becomes a Hill parity test against `_hill_criterion()`."""
    _assert_refused(tmp_path)


@pytest.mark.integration
def test_small_strain_hill_rotated_tifft_matches_rotated_oracle():
    """PURPOSE: the matrix's required rotated-material lane, small-strain side."""
    cfg = _tifft_material_config(criterion="hill48", R=_R)
    stress, peeq, _sd = _tifft_candidate_stress(cfg, _ROTATED_STRAIN)

    strain_material = _R.T @ _ROTATED_STRAIN @ _R
    expected_stress_material, expected_peeq = _oracle_stress_history(
        strain_material, _hill_criterion()
    )
    expected_stress_global = _R @ expected_stress_material @ _R.T

    # Measured worst error: stress_max_abs=2.50e-12, stress_max_rel=2.85e-14,
    # peeq_rel=2.82e-14 -- also at the f64 noise floor (rotation is applied
    # exactly, not iteratively, so it adds no extra numerical slop beyond
    # the return map itself). atol=1e-7 previously gave a ~40000x margin
    # (1.0e-7 / 2.50e-12), not the "~100x" this comment used to claim;
    # tightened to atol=1e-10 (a true ~40x margin over the measured floor)
    # with rtol=1e-10 to meet the workspace f64 reference-check standard.
    _report_metrics(
        "small_hill_rotated_tifft",
        stress,
        expected_stress_global,
        peeq,
        expected_peeq,
        atol=1.0e-10,
    )
    np.testing.assert_allclose(stress, expected_stress_global, rtol=1.0e-10, atol=1.0e-10)
    assert peeq == pytest.approx(expected_peeq, rel=1.0e-10)
    assert expected_peeq > 0.0
    # The rotation must actually change the answer, or this test could pass
    # with orientation silently ignored.
    unrotated_stress_material, _ = _oracle_stress_history(_ROTATED_STRAIN, _hill_criterion())
    assert np.linalg.norm(stress - unrotated_stress_material) > 1.0


@pytest.mark.integration
def test_small_strain_hill_rotated_tifem_collapses_to_isotropic_j2_known_gap(tmp_path):
    """PURPOSE: pin the rotated-material lane's small-strain tifem gap.

    DESCRIPTION: same `_TIFEM_SMALL_STRAIN_CRITERION_GAP` as the unrotated
    case; the criterion is installed after validation, as there. Since the collapsed EVP_Uni block is ISOTROPIC, rotating it has
    no observable effect at all (an isotropic response commutes with any
    orientation: `R @ sigma(R^T eps R) @ R^T == sigma(eps)`), so the
    orientation config is doubly inert here -- neither the Hill metric NOR
    the rotation reaches the small-strain FE path. Pinned against the
    independent PLAIN (unrotated) J2 oracle.
    """
    mgr = _tifem_manager_past_the_schema(tmp_path, criterion="hill48", R=_R)
    sim = tifem_drv.evaluate_homogeneous(mgr, _ROTATED_STRAIN)
    stress = tifem_drv.gp_stress(sim)
    peeq = tifem_drv.gp_history(sim)

    expected_j2_stress, expected_j2_peeq = _oracle_stress_history(_ROTATED_STRAIN, _j2_criterion())
    expected_hill_stress, _ = _oracle_stress_history(_R.T @ _ROTATED_STRAIN @ _R, _hill_criterion())

    np.testing.assert_allclose(
        stress, osc.voigt_from_tensor(expected_j2_stress), rtol=1.0e-7, atol=1.0e-5
    )
    assert peeq == pytest.approx(expected_j2_peeq, rel=1.0e-7)
    assert not np.allclose(
        stress,
        osc.voigt_from_tensor(_R @ expected_hill_stress @ _R.T),
        rtol=1.0e-3,
        atol=1.0e-2,
    )


@pytest.mark.integration
def test_small_strain_hill_rotated_tifem_is_refused_by_the_schema(tmp_path):
    """Rotated lane of `test_small_strain_hill_tifem_is_refused_by_the_schema`: the
    orientation does not change the refusal."""
    _assert_refused(tmp_path, R=_R)


# ---------------------------------------------------------------------------
# Tangent-action self-consistency: live cached tangent
# action vs central finite difference of the SAME live manager's own stress
# output. This is a self-consistency check per app -- it does not need the
# independent oracle, which has no tangent (see module docstring in
# independent_oracle.py: stress + history parity comes from the oracle,
# tangent-action parity comes from each app's own live FD self-check, the
# same split R9-3/R9-4 already established).
# ---------------------------------------------------------------------------
@pytest.mark.integration
def test_small_strain_j2_tifft_tangent_matches_central_difference():
    import torch

    cfg = _tifft_material_config(criterion=None)
    base = _STRAIN
    direction = np.array([[0.4, -0.3, 0.2], [-0.3, -0.1, 0.15], [0.2, 0.15, -0.2]])
    h = 1.0e-7
    plus, _, sd = _tifft_candidate_stress(cfg, base + h * direction)
    minus, _, _ = _tifft_candidate_stress(cfg, base - h * direction)
    _stress, _peeq, sd = _tifft_candidate_stress(cfg, base)  # restore cache at base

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
        {"lane": "small_j2_tangent_tifft", "relative_error": float(relative_error)},
    )
    # Measured relative_error=1.61e-9, near the central-difference roundoff
    # floor (eps/h ~ 1e-16/1e-7 ~ 1e-9 at this step size) -- tightened with a
    # ~60x margin, well above that floor so it stays non-flaky.
    assert relative_error < 1.0e-7


@pytest.mark.integration
def test_small_strain_j2_tifem_tangent_matches_central_difference(tmp_path):
    mgr = _tifem_manager(tmp_path, criterion=None)
    base = _STRAIN
    direction = np.array(
        [[0.003, -0.002, 0.001], [-0.002, -0.001, 0.0015], [0.001, 0.0015, -0.002]]
    )
    h = 1.0e-6

    sim_plus = tifem_drv.evaluate_homogeneous(mgr, base + h * direction)
    f_plus = sim_plus.Force.to_numpy().copy()
    sim_minus = tifem_drv.evaluate_homogeneous(mgr, base - h * direction)
    f_minus = sim_minus.Force.to_numpy().copy()
    # `evaluate_homogeneous` now passes `policy={"force": True}` through to
    # `update_operator` (see its docstring), so this call TRULY reassembles K
    # at the base state and restores the tangent cache there before
    # `apply_tangent` reads it below -- before that fix, tifem's adapter
    # skipped reassembly on this call (small-strain + already-assembled +
    # not force) and `apply_tangent` silently applied the tangent left over
    # from the `base - h * direction` probe instead.
    tifem_drv.evaluate_homogeneous(mgr, base)  # restore the tangent cache at the base state
    kdir = tifem_drv.apply_tangent(mgr, direction)

    fd = (f_plus - f_minus) / (2.0 * h)
    denom = float(np.linalg.norm(fd))
    assert denom > 1.0e-10, "perturbation collapsed to ~0; loading case misconfigured"
    relative_error = float(np.linalg.norm(kdir - fd)) / denom
    print(
        "HOMOGENEOUS_PARITY_METRICS",
        {"lane": "small_j2_tangent_tifem", "relative_error": relative_error},
    )
    # Measured relative_error=3.12e-9 with the force=True fix applied (the
    # previously recorded 1.96e-7 was dominated by the stale-tangent bug
    # above, not central-difference roundoff -- fixing it dropped the error
    # by ~63x). Tightened to 1e-7, a real ~32x margin over the measured
    # floor.
    assert relative_error < 1.0e-7
