"""Generated hardening carriers: manifest registration and provenance, in-kernel compile
smoke, derivative FD checks, SwiftVoce(K=0) == Voce, Johnson-Cook data point and the
Armstrong-Frederick Bauschinger effect."""

import json
import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import taichi as ti

# Importing the package triggers the manifest auto-register loop (idempotent).
import ticonstit.generated
from ticonstit import registry
from ticonstit.generated.plasticity.armstrong_frederick import ArmstrongFrederick
from ticonstit.generated.plasticity.chaboche import Chaboche
from ticonstit.generated.plasticity.johnson_cook import JohnsonCook
from ticonstit.generated.plasticity.swift_voce import SwiftVoce
from ticonstit.generated.plasticity.tabulated_isotropic import TabulatedIsotropic
from ticonstit.generated.plasticity.zerilli_armstrong import ZerilliArmstrong
from ticonstit.Stress_models.PlasticityModels import VoceHardeningModel

# The Bauschinger driver reuses the material-point harness in ``tests/constitutive_harness``.
_TESTS_DIR = str(Path(__file__).resolve().parents[2])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from constitutive_harness import (
    MaterialPointDriver,
    assert_monotonic_iv,
    uniaxial_cyclic,
)

# ---------------------------------------------------------------------------
# Catalog: the six generated plasticity carriers.
# ---------------------------------------------------------------------------
# One tuple per law: (registry_name, module_stem, class_name, target_contract).
# The generated Johnson-Cook registers as "JohnsonCookGenerated" so the
# hand-written "JohnsonCook" keeps its name.
_CATALOG = [
    (
        "SwiftVoce",
        "swift_voce",
        "SwiftVoce",
        "VoceHardeningModel",
    ),
    (
        "JohnsonCookGenerated",
        "johnson_cook",
        "JohnsonCook",
        "IsotropicHardening_v1",
    ),
    (
        "TabulatedIsotropic",
        "tabulated_isotropic",
        "TabulatedIsotropic",
        "IsotropicHardening_v1",
    ),
    (
        "ZerilliArmstrong",
        "zerilli_armstrong",
        "ZerilliArmstrong",
        "IsotropicHardeningCoupled_v1",
    ),
    (
        "ArmstrongFrederick",
        "armstrong_frederick",
        "ArmstrongFrederick",
        "KinematicHardening_v1",
    ),
    (
        "Chaboche",
        "chaboche",
        "Chaboche",
        "KinematicHardening_v1",
    ),
]

_EXPECTED_NAMES = [row[0] for row in _CATALOG]

# src/ticonstit/generated/plasticity from this test at tests/generated/.
_GEN_PLASTICITY_DIR = (
    Path(__file__).resolve().parents[3] / "src" / "ticonstit" / "generated" / "plasticity"
)
_MANIFEST_PATH = _GEN_PLASTICITY_DIR.parent / "_manifest.json"


def _header_hash(path: Path) -> str:
    """Return the ``source_hash`` stamped in a carrier module's first line."""
    first_line = path.read_text(encoding="utf-8").splitlines()[0]
    assert "source_hash:" in first_line, f"{path.name}: no source_hash stamp: {first_line!r}"
    return first_line.split("source_hash:", 1)[1].strip()


def _manifest() -> dict:
    return json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))


# Fields every manifest law entry carries (documented in the manifest's _schema block).
_MANIFEST_ENTRY_FIELDS = {
    "name",
    "kind",
    "source",
    "source_hash",
    "generated_by",
    "target_contract",
    "exports",
    "parameters",
    "tests",
}


@pytest.fixture(autouse=True)
def _preserve_registry():
    """Re-register the generated catalog for each test and restore the registry after."""
    saved = registry.snapshot_registry_for_tests()
    ticonstit.generated._register_from_manifest()
    yield
    registry.restore_registry_for_tests(saved)


class TestHardeningCatalogImports:
    def test_package_reexports_all_six(self):
        """``ticonstit.generated.plasticity`` re-exports all six carrier classes."""
        import ticonstit.generated.plasticity as pkg

        for _name, module_stem, class_name, _contract in _CATALOG:
            cls = getattr(pkg, class_name, None)
            assert cls is not None, (
                f"ticonstit.generated.plasticity does not re-export {class_name!r} "
                f"(from {module_stem}.py)"
            )
            assert class_name in pkg.__all__, (
                f"{class_name!r} missing from ticonstit.generated.plasticity.__all__"
            )
        # Exactly the six carriers (no stragglers), one per catalog row.
        assert len(pkg.__all__) == len(_CATALOG)


class TestHardeningCatalogRegistration:
    """``import ticonstit.generated`` auto-registers all six laws."""

    @pytest.mark.parametrize(
        ("registry_name", "module_stem", "class_name", "contract"),
        _CATALOG,
        ids=_EXPECTED_NAMES,
    )
    def test_law_registered(
        self,
        registry_name: str,
        module_stem: str,
        class_name: str,
        contract: str,
    ):
        """Each law resolves in the plasticity bucket with the expected metadata."""
        spec = registry.get("plasticity", registry_name)
        assert spec.cls.__name__ == class_name, (
            f"registry '{registry_name}'.cls is {spec.cls.__name__!r}, expected {class_name!r}"
        )
        assert spec.cls.__module__ == (f"ticonstit.generated.plasticity.{module_stem}"), (
            f"registry '{registry_name}'.cls came from {spec.cls.__module__!r}"
        )
        assert spec.generated is True
        assert spec.contract == contract

    def test_all_six_present_in_bucket(self):
        """The plasticity bucket contains all six generated carrier names."""
        names = set(registry.list_laws("plasticity"))
        missing = set(_EXPECTED_NAMES) - names
        assert not missing, f"generated laws missing from registry: {sorted(missing)}"

    def test_manifest_matches_carrier_files_and_registry(self):
        """Each carrier file has a manifest entry; header, manifest and LawSpec hashes agree."""
        entries = {e["source"]: e for e in _manifest()["laws"]}
        files = {p.name: p for p in _GEN_PLASTICITY_DIR.glob("*.py") if p.name != "__init__.py"}
        assert set(entries) == set(files)
        for source, entry in entries.items():
            assert _header_hash(files[source]) == entry["source_hash"], source
            assert registry.get("plasticity", entry["name"]).source_hash == entry["source_hash"]

    def test_manifest_entries_carry_documented_schema_fields(self):
        manifest = _manifest()
        assert isinstance(manifest["laws"], list)
        for entry in manifest["laws"]:
            assert set(entry) >= _MANIFEST_ENTRY_FIELDS, entry.get("name")
        assert set(manifest["_schema"]["laws_entry_fields"]) >= _MANIFEST_ENTRY_FIELDS

    def test_reregistration_from_manifest_is_idempotent(self):
        before = set(registry.list_laws("plasticity"))
        ticonstit.generated._register_from_manifest()
        assert set(registry.list_laws("plasticity")) == before


class TestHardeningCatalogHazards:
    """Registry name collision between generated and hand-written carriers."""

    def test_generated_johnson_cook_does_not_shadow_legacy(self):
        """The generated JC registers separately from the hand-written JohnsonCook."""
        legacy = registry.get("plasticity", "JohnsonCook")
        assert legacy.generated is False
        assert legacy.cls.__module__ == ("ticonstit.Stress_models.PlasticityModels"), (
            f"legacy JohnsonCook now comes from {legacy.cls.__module__!r}"
        )

        generated = registry.get("plasticity", "JohnsonCookGenerated")
        assert generated.generated is True
        assert generated.cls.__module__ == ("ticonstit.generated.plasticity.johnson_cook")
        # Genuinely distinct classes, not the same object under two keys.
        assert legacy.cls is not generated.cls


# ---------------------------------------------------------------------------
# Kernel compile-smoke drivers
# ---------------------------------------------------------------------------
# Each driver evaluates a carrier's @ti.func surface at one point and folds an
# all-finite flag into ``flag[0]`` with ``ti.abs(x) < _FINITE_BIG`` (``x == x``
# is elided under fast_math). The host also checks np.isfinite(vals).

# Finiteness threshold: |x| < 1e300 rejects +/-inf and NaN (NaN < 1e300 is False)
# without depending on ``x == x`` (dead under fast_math).
_FINITE_BIG = 1.0e300

# Single physical evaluation point (accumulated plastic strain, plastic strain
# rate, temperature, yield-scale, signed plastic increment, current backstress).
_PEEQ_SMOKE = 0.05
_EDOT_SMOKE = 1.0e-2
_T_SMOKE = 350.0
_YS_SMOKE = 1.0
_DEP_SMOKE = 1.0e-3
_XI_SMOKE = 1.0e6


@ti.kernel
def _smoke_eval_components(
    model: ti.template(),
    vals: ti.template(),
    flag: ti.template(),
    peeq: ti.f64,
    edot: ti.f64,
    T: ti.f64,
    yield_scale: ti.f64,
):
    # Shared 6-tuple isotropic surface (SwiftVoce / JohnsonCook /
    # TabulatedIsotropic / ZerilliArmstrong all expose eval_components).
    R, rate, thermal, dR, drate, dthermal = model.eval_components(peeq, edot, T, yield_scale)
    vals[0] = R
    vals[1] = rate
    vals[2] = thermal
    vals[3] = dR
    vals[4] = drate
    vals[5] = dthermal
    finite = (
        (ti.abs(R) < _FINITE_BIG)
        & (ti.abs(rate) < _FINITE_BIG)
        & (ti.abs(thermal) < _FINITE_BIG)
        & (ti.abs(dR) < _FINITE_BIG)
        & (ti.abs(drate) < _FINITE_BIG)
        & (ti.abs(dthermal) < _FINITE_BIG)
    )
    flag[0] = ti.cast(finite, ti.i32)


@ti.kernel
def _smoke_za_getR(
    model: ti.template(),
    vals: ti.template(),
    flag: ti.template(),
    peeq: ti.f64,
    edot: ti.f64,
    T: ti.f64,
    yield_scale: ti.f64,
):
    # ZerilliArmstrong's coupled flow stress uses the EXTENDED get_R / get_dR
    # arity (peeq, edot, T, yield_scale) — distinct from the factorising carriers'
    # get_R(peeq, yield_scale). Call it per its actual signature.
    R = model.get_R(peeq, edot, T, yield_scale)
    dR = model.get_dR(peeq, edot, T, yield_scale)
    vals[0] = R
    vals[1] = dR
    finite = (ti.abs(R) < _FINITE_BIG) & (ti.abs(dR) < _FINITE_BIG)
    flag[0] = ti.cast(finite, ti.i32)


@ti.kernel
def _smoke_kinematic(
    model: ti.template(),
    vals: ti.template(),
    flag: ti.template(),
    peeq: ti.f64,
    dep: ti.f64,
    X_i: ti.f64,
):
    # Kinematic backstress surface: closed-form total X / dX plus the per-
    # backstress incremental AF ODE. ``get_backstress_increment`` takes a
    # compile-time ``i: ti.template()`` index, so the loop MUST be a
    # ti.static-unrolled range over n_back.
    X = model.get_X(peeq)
    dX = model.get_dX(peeq)
    vals[0] = X
    vals[1] = dX
    finite = (ti.abs(X) < _FINITE_BIG) & (ti.abs(dX) < _FINITE_BIG)
    for i in ti.static(range(model.n_back)):
        dXi = model.get_backstress_increment(i, X_i, dep)
        vals[2 + i] = dXi
        finite = finite & (ti.abs(dXi) < _FINITE_BIG)
    flag[0] = ti.cast(finite, ti.i32)


# Construction params for the compile-smoke drivers. Each set turns the carrier's
# live ti.static branches ON (rate + thermal + Swift terms; both ZA variants; a
# 2-term Chaboche) so the pruning is genuinely compiled, not short-circuited.
_SMOKE_PARAMS = {
    "swift_voce": {
        "sigma0": 200.0e6,
        "Q_inf": 150.0e6,
        "b": 12.0,
        "K": 300.0e6,
        "n": 0.3,
        "p0": 1.0e-4,
        "edot0": 1.0e-3,
        "m": 0.02,
        "alpha": 5.0e-4,
        "T_ref": 300.0,
    },
    # Johnson-Cook OFHC copper (Johnson & Cook 1983).
    "johnson_cook": {
        "A": 90.0e6,
        "B": 292.0e6,
        "n_JC": 0.31,
        "C_JC": 0.025,
        "m_JC": 1.09,
        "T_ref": 298.0,
        "T_melt": 1356.0,
        "edot_ref": 1.0,
    },
    "tabulated_isotropic": {
        "table": [[0.0, 200.0e6], [0.05, 300.0e6], [0.2, 400.0e6], [1.0, 500.0e6]],
    },
    "zerilli_armstrong_bcc": {
        "C0": 50.0e6,
        "C1": 200.0e6,
        "C2": 150.0e6,
        "C3": 3.0e-3,
        "C4": 1.0e-4,
        "C5": 100.0e6,
        "n": 0.5,
        "variant": "BCC",
    },
    "zerilli_armstrong_fcc": {
        "C0": 50.0e6,
        "C1": 200.0e6,
        "C2": 150.0e6,
        "C3": 3.0e-3,
        "C4": 1.0e-4,
        "C5": 100.0e6,
        "n": 0.5,
        "variant": "FCC",
    },
    "armstrong_frederick": {
        "C": 20.0e9,
        "gamma": 200.0,
        "sigma0": 200.0e6,
    },
    "chaboche": {
        "backstress_parameters": [[20.0e9, 200.0], [5.0e9, 50.0]],
        "sigma0": 200.0e6,
        "Q": 50.0e6,
        "b": 10.0,
    },
}


class TestHardeningCatalogKernelSmoke:
    """Every carrier compiles and runs inside a @ti.kernel with finite outputs."""

    @pytest.mark.parametrize(
        ("ctor", "params_key"),
        [
            (SwiftVoce, "swift_voce"),
            (JohnsonCook, "johnson_cook"),
            (TabulatedIsotropic, "tabulated_isotropic"),
        ],
        ids=["swift_voce", "johnson_cook", "tabulated_isotropic"],
    )
    def test_isotropic_eval_components_compiles_finite(self, ctor, params_key, skip_if_no_taichi):
        """Factorising isotropic carriers: eval_components compiles + stays finite."""
        model = ctor(_SMOKE_PARAMS[params_key])
        vals = ti.field(ti.f64, shape=6)
        flag = ti.field(ti.i32, shape=1)
        _smoke_eval_components(model, vals, flag, _PEEQ_SMOKE, _EDOT_SMOKE, _T_SMOKE, _YS_SMOKE)
        assert flag[0] == 1, (
            f"{params_key}: eval_components produced a non-finite output in-kernel "
            f"(vals={vals.to_numpy().tolist()})"
        )
        assert np.isfinite(vals.to_numpy()).all(), (
            f"{params_key}: eval_components non-finite (host np.isfinite backstop)"
        )

    @pytest.mark.parametrize(
        "variant_key",
        ["zerilli_armstrong_bcc", "zerilli_armstrong_fcc"],
        ids=["BCC", "FCC"],
    )
    def test_zerilli_armstrong_extended_arity_compiles_finite(self, variant_key, skip_if_no_taichi):
        """ZerilliArmstrong: eval_components AND the extended get_R arity compile."""
        model = ZerilliArmstrong(_SMOKE_PARAMS[variant_key])

        ev_vals = ti.field(ti.f64, shape=6)
        ev_flag = ti.field(ti.i32, shape=1)
        _smoke_eval_components(
            model, ev_vals, ev_flag, _PEEQ_SMOKE, _EDOT_SMOKE, _T_SMOKE, _YS_SMOKE
        )
        assert ev_flag[0] == 1, (
            f"{variant_key}: eval_components non-finite in-kernel "
            f"(vals={ev_vals.to_numpy().tolist()})"
        )
        assert np.isfinite(ev_vals.to_numpy()).all(), (
            f"{variant_key}: eval_components non-finite (host backstop)"
        )

        r_vals = ti.field(ti.f64, shape=2)
        r_flag = ti.field(ti.i32, shape=1)
        _smoke_za_getR(model, r_vals, r_flag, _PEEQ_SMOKE, _EDOT_SMOKE, _T_SMOKE, _YS_SMOKE)
        assert r_flag[0] == 1, (
            f"{variant_key}: extended get_R/get_dR non-finite in-kernel "
            f"(vals={r_vals.to_numpy().tolist()})"
        )
        assert np.isfinite(r_vals.to_numpy()).all(), (
            f"{variant_key}: extended get_R/get_dR non-finite (host backstop)"
        )

    @pytest.mark.parametrize(
        ("ctor", "params_key"),
        [
            (ArmstrongFrederick, "armstrong_frederick"),
            (Chaboche, "chaboche"),
        ],
        ids=["armstrong_frederick", "chaboche"],
    )
    def test_kinematic_backstress_compiles_finite(self, ctor, params_key, skip_if_no_taichi):
        """Kinematic carriers: get_X / get_dX / get_backstress_increment compile."""
        model = ctor(_SMOKE_PARAMS[params_key])
        vals = ti.field(ti.f64, shape=2 + model.n_back)
        flag = ti.field(ti.i32, shape=1)
        _smoke_kinematic(model, vals, flag, _PEEQ_SMOKE, _DEP_SMOKE, _XI_SMOKE)
        assert flag[0] == 1, (
            f"{params_key}: get_X/get_dX/get_backstress_increment non-finite "
            f"in-kernel (vals={vals.to_numpy().tolist()})"
        )
        assert np.isfinite(vals.to_numpy()).all(), (
            f"{params_key}: kinematic surface non-finite (host backstop)"
        )


# ===========================================================================
# Numerical suite: FD-derivative checks, Johnson-Cook point, Bauschinger
# ===========================================================================
# Finite-difference
# checks of every carrier's analytical hardening derivative, a Johnson-Cook
# published-data-point reproduction, and a kinematic-hardening Bauschinger test
# driven through the material-point harness. Kinematic derivatives and sign
# conventions are the highest-risk item; the FD checks below pin ``get_dX`` for
# both kinematic carriers, and the Bauschinger driver is sign-audited by a C->0
# control that proves the forward/reverse asymmetry comes from the backstress.

# Central-difference step for the carrier-derivative FD checks. h=1e-7 is the
# FD default tuned for ti.f64 (the harness ``check_tangent`` uses
# the same value); the derivatives here are all O(>=1e7) so the FD signal is well
# above the ~sub-Pa cancellation floor.
_FD_H = 1.0e-7

# --- FD kernels (analytical derivative vs central difference, IN-KERNEL) -----
# ``check_tangent`` (constitutive_harness) is deliberately NOT used here: it targets a
# brick's 6x6 consistent tangent dsigma/d(Delta eps), whereas the carrier
# derivatives are SCALAR (dR/dp, dX/dp). A direct scalar-kernel central
# difference is the right tool for a scalar carrier derivative, so each kernel
# evaluates BOTH the analytical derivative and the central difference of the
# primal at the SAME point and writes them out for a host-side tolerance check.


@ti.kernel
def _fd_dR_factorising_kernel(
    model: ti.template(),
    out: ti.template(),  # [analytic dR/dp, central-difference dR/dp]
    peeq: ti.f64,
    h: ti.f64,
    yield_scale: ti.f64,
):
    # Factorising isotropic carriers (SwiftVoce / JohnsonCook / TabulatedIsotropic)
    # expose get_R(peeq, yield_scale); the rate/thermal factors are separate, so
    # dR/dp is a pure peeq derivative.
    out[0] = model.get_dR(peeq, yield_scale)
    r_plus = model.get_R(peeq + h, yield_scale)
    r_minus = model.get_R(peeq - h, yield_scale)
    out[1] = (r_plus - r_minus) / (2.0 * h)


@ti.kernel
def _fd_dR_coupled_kernel(
    model: ti.template(),
    out: ti.template(),  # [analytic dR/dp, central-difference dR/dp]
    peeq: ti.f64,
    edot: ti.f64,
    T: ti.f64,
    h: ti.f64,
    yield_scale: ti.f64,
):
    # ZerilliArmstrong's coupled flow stress uses the EXTENDED arity
    # get_R(peeq, edot, T, yield_scale); the FD perturbs peeq only (edot, T fixed),
    # so the p-free thermal-activation term cancels and the FD isolates dR/dpeeq.
    out[0] = model.get_dR(peeq, edot, T, yield_scale)
    r_plus = model.get_R(peeq + h, edot, T, yield_scale)
    r_minus = model.get_R(peeq - h, edot, T, yield_scale)
    out[1] = (r_plus - r_minus) / (2.0 * h)


@ti.kernel
def _fd_dX_kinematic_kernel(
    model: ti.template(),
    out: ti.template(),  # [analytic dX/dp, central-difference dX/dp]
    peeq: ti.f64,
    h: ti.f64,
):
    # Kinematic carriers (ArmstrongFrederick / Chaboche) expose the closed-form
    # monotonic backstress get_X(peeq) and its derivative get_dX(peeq). This is the
    # critical check: a wrong sign or magnitude in the exp-derivative sum shows
    # up here as an analytic/FD mismatch.
    out[0] = model.get_dX(peeq)
    x_plus = model.get_X(peeq + h)
    x_minus = model.get_X(peeq - h)
    out[1] = (x_plus - x_minus) / (2.0 * h)


@ti.kernel
def _flow_stress_rhq_kernel(
    model: ti.template(),
    out: ti.template(),  # [R * H * Q]
    peeq: ti.f64,
    edot: ti.f64,
    T: ti.f64,
):
    # Full factorised flow stress sigma = R(p) * H(edot) * Q(T). Used by the
    # Johnson-Cook data-point test: evaluating the PRODUCT (not just get_R) also
    # confirms H and Q are exactly neutral at the reference (edot_ref, T_ref).
    out[0] = model.get_R(peeq, 1.0) * model.get_H(edot) * model.get_Q(T)


# --- Host-side reusable helpers ---------------------------------------------


def fd_dR_factorising(model, peeq, *, h=_FD_H, yield_scale=1.0):
    """Return (analytic dR/dp, central-difference dR/dp) for a factorising carrier."""
    out = ti.field(ti.f64, shape=2)
    _fd_dR_factorising_kernel(model, out, float(peeq), float(h), float(yield_scale))
    a, fd = out.to_numpy()
    return float(a), float(fd)


def fd_dR_coupled(model, peeq, edot, T, *, h=_FD_H, yield_scale=1.0):
    """Return (analytic dR/dp, central-difference dR/dp) for the coupled ZA carrier."""
    out = ti.field(ti.f64, shape=2)
    _fd_dR_coupled_kernel(
        model, out, float(peeq), float(edot), float(T), float(h), float(yield_scale)
    )
    a, fd = out.to_numpy()
    return float(a), float(fd)


def fd_dX_kinematic(model, peeq, *, h=_FD_H):
    """Return (analytic dX/dp, central-difference dX/dp) for a kinematic carrier."""
    out = ti.field(ti.f64, shape=2)
    _fd_dX_kinematic_kernel(model, out, float(peeq), float(h))
    a, fd = out.to_numpy()
    return float(a), float(fd)


def jc_flow_stress(model, peeq, edot, T):
    """Return the factorised flow stress R(peeq)*H(edot)*Q(T) of a carrier."""
    out = ti.field(ti.f64, shape=1)
    _flow_stress_rhq_kernel(model, out, float(peeq), float(edot), float(T))
    return float(out.to_numpy()[0])


def assert_fd_close(analytic, fd, *, rtol=1.0e-5, atol=10.0, label=""):
    """Assert an analytical derivative matches its central-difference at rtol=1e-5.

    Uses ``|analytic - fd| <= rtol*|analytic| + atol`` (the ``np.allclose`` form).
    The atol floor (10 Pa) is negligible against every derivative checked here
    (all O(>=1e7)) and only guards against a 0/0 on a hypothetically-zero slope.
    Finiteness is checked host-side with ``np.isfinite`` (NOT ``x == x``).
    """
    assert np.isfinite(analytic) and np.isfinite(fd), (
        f"{label}: non-finite derivative (analytic={analytic!r}, fd={fd!r})"
    )
    err = abs(analytic - fd)
    tol = rtol * abs(analytic) + atol
    assert err <= tol, (
        f"{label}: |analytic - fd| = {err:.3e} > rtol*|analytic|+atol = {tol:.3e} "
        f"(analytic={analytic:.6e}, fd={fd:.6e})"
    )


# ===========================================================================
# Bauschinger driver: test-layer 1-D J2 + kinematic-hardening return map
# ===========================================================================
# Mirrors the ``J2SwiftVoceLaw`` adapter pattern (module-scope @ti.kernel +
# lazily-cached SNode fields placed exactly once, single Gauss point,
# ``integrate(state, delta_eps, dt) -> (sigma, new_state)``). It is a 1-D
# (uniaxial-stress) bar: it consumes the axial strain increment ``delta_eps[0]``
# and returns the uniaxial axial stress in ``sigma[0]`` (lateral components zero).
# The uniaxial reduction is exactly the setting the carrier's SCALAR backstress
# (saturating to C/gamma) and scalar ``get_backstress_increment`` are defined in,
# so ``||s - X||_vm - R(p)`` collapses to the 1-D form ``|sigma - X| - R(p)``.
# The return map stays in the test layer (not src/): it is not a library brick.

_MAX_NBACK = 8  # field capacity for backstresses (AF: 1, Chaboche: >=2)
_BFIELDS: dict = {}


def _bfields() -> dict:
    """Lazily place the Bauschinger kernel's SNode fields exactly once."""
    if not _BFIELDS:
        _BFIELDS["sig_n"] = ti.field(ti.f64, shape=())
        _BFIELDS["d_eps"] = ti.field(ti.f64, shape=())
        _BFIELDS["X_n"] = ti.field(ti.f64, shape=_MAX_NBACK)
        _BFIELDS["out"] = ti.field(ti.f64, shape=4)  # [sig_new, peeq_new, dp, conv]
        _BFIELDS["X_out"] = ti.field(ti.f64, shape=_MAX_NBACK)
    return _BFIELDS


@ti.kernel
def _bauschinger_step_kernel(
    law: ti.template(),
    sig_n: ti.template(),  # scalar axial stress sigma_n
    d_eps: ti.template(),  # scalar axial total-strain increment
    X_n: ti.template(),  # per-backstress state (first n_back used)
    out: ti.template(),  # [sig_new, peeq_new, dp, converged]
    X_out: ti.template(),  # updated per-backstress state
    E: ti.f64,
    peeq_n: ti.f64,
    max_iter: ti.i32,
    tol: ti.f64,
):
    # --- elastic predictor (freeze plastic strain) --------------------------
    sig_tr = sig_n[None] + E * d_eps[None]
    x_tot = 0.0
    for i in ti.static(range(law.n_back)):
        x_tot += X_n[i]
    xi_tr = sig_tr - x_tot  # relative (backstress-shifted) trial stress
    r_n = law.get_R(peeq_n, 1.0)
    f_tr = ti.abs(xi_tr) - r_n  # 1-D yield: |sigma - X| - R(p)

    sig_new = sig_tr
    peeq_new = peeq_n
    dp = 0.0
    converged = 1
    for i in ti.static(range(law.n_back)):
        X_out[i] = X_n[i]

    if f_tr > 0.0:
        # Plastic flow direction (sign of the relative stress). The return map
        # multiplier and the backstress increment both key off this SIGNED s, so a
        # tension pre-load (s=+1) builds X>0 and the reverse leg (s=-1) yields early.
        s = 1.0
        if xi_tr < 0.0:
            s = -1.0

        # Forward-Euler backstress makes the plastic response linear in dp with a
        # constant modulus K_lin = E + sum_i s * dX_i(dep=s). dX_i(dep=s) is exactly
        # the per-unit-dp increment (the carrier's increment is linear in dep for
        # fixed X_n), so this reconstructs the plastic modulus straight from the
        # carrier's public get_backstress_increment (no re-derivation).
        k_lin = E
        for i in ti.static(range(law.n_back)):
            k_lin += s * law.get_backstress_increment(i, X_n[i], s)

        # Newton on the consistency residual g(dp) = |xi_tr| - k_lin*dp - R(p_n+dp).
        # Only R is nonlinear (constant sigma0 for AF, Voce for Chaboche), so this
        # converges in one step for AF and a handful for Chaboche.
        dp = 0.0
        converged = 0
        for _it in range(max_iter):
            r_val = law.get_R(peeq_n + dp, 1.0)
            dr_val = law.get_dR(peeq_n + dp, 1.0)
            g = ti.abs(xi_tr) - k_lin * dp - r_val
            if ti.abs(g) <= tol:
                converged = 1
                break
            gp = -k_lin - dr_val  # <= -E < 0, so g/gp is always well-defined
            dp = dp - g / gp
            if dp < 0.0:
                dp = 0.0

        peeq_new = peeq_n + dp
        # Signed plastic strain increment dep = s*dp; update each backstress via
        # the carrier's AF ODE, and return the axial stress onto the yield surface.
        for i in ti.static(range(law.n_back)):
            X_out[i] = X_n[i] + law.get_backstress_increment(i, X_n[i], s * dp)
        sig_new = sig_tr - E * s * dp

    out[0] = sig_new
    out[1] = peeq_new
    out[2] = dp
    out[3] = ti.cast(converged, ti.f64)


class KinematicJ2Bar1D:
    """Harness-contract adapter: 1-D J2 + kinematic-hardening return map."""

    # peeq + total backstress X are recorded into StepOutput.iv_history; the raw
    # per-backstress vector X_back and the Voigt stress are carried state.
    internal_variables: ClassVar[list] = ["peeq", "X"]

    def __init__(self, law, *, E=200.0e9, max_iter=50, tol=1.0e-4):
        self.law = law
        self.n_back = int(law.n_back)
        # The shared backstress SNode fields are sized to _MAX_NBACK; a law with
        # more backstresses than that capacity would silently overflow X_n/X_out
        # via the ti.static(range(n_back)) loops. Fail loud instead.
        if self.n_back > _MAX_NBACK:
            raise ValueError(
                f"KinematicJ2Bar1D: law.n_back={self.n_back} exceeds backstress "
                f"field capacity _MAX_NBACK={_MAX_NBACK}; raise _MAX_NBACK."
            )
        self.E = float(E)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def initial_state(self) -> dict:
        """Stress-free, virgin 1-D material point."""
        return {
            "sigma": np.zeros(6, dtype=np.float64),
            "peeq": 0.0,
            "X_back": np.zeros(self.n_back, dtype=np.float64),
            "X": 0.0,
        }

    def integrate(self, state, delta_eps, dt, *, tangent=False, T=None, **_ignored):
        sig_n = float(np.asarray(state["sigma"], dtype=np.float64).reshape(-1)[0])
        peeq_n = float(state["peeq"])
        x_back_n = np.ascontiguousarray(state["X_back"], dtype=np.float64).reshape(-1)
        d_eps_axial = float(np.asarray(delta_eps, dtype=np.float64).reshape(-1)[0])

        b = _bfields()
        b["sig_n"][None] = sig_n
        b["d_eps"][None] = d_eps_axial
        for i in range(self.n_back):
            b["X_n"][i] = float(x_back_n[i])

        _bauschinger_step_kernel(
            self.law,
            b["sig_n"],
            b["d_eps"],
            b["X_n"],
            b["out"],
            b["X_out"],
            self.E,
            peeq_n,
            self.max_iter,
            self.tol,
        )
        res = b["out"].to_numpy()
        # Fail loud on non-convergence (a bad solve would otherwise corrupt the
        # Bauschinger yield-point extraction).
        if res[3] != 1.0:
            raise RuntimeError(
                "Bauschinger 1-D return map did not converge "
                f"(dp={res[2]!r}, peeq={res[1]!r}, max_iter={self.max_iter})."
            )
        sig_new = float(res[0])
        peeq_new = float(res[1])
        x_new = b["X_out"].to_numpy()[: self.n_back].copy()

        sigma_voigt = np.zeros(6, dtype=np.float64)
        sigma_voigt[0] = sig_new  # uniaxial stress state
        new_state = {
            "sigma": sigma_voigt,
            "peeq": peeq_new,
            "X_back": x_new,
            "X": float(x_new.sum()),
        }
        return sigma_voigt, new_state


# Bauschinger parameters. C/gamma = 20e9/200 = 1e8 = sigma0/2, so the tension leg
# saturates the backstress toward ~0.5*sigma0: forward first-yield ~ sigma0 = 2e8,
# reverse first-yield ~ |X_max - sigma0| ~ 1e8 (a clear ~2x Bauschinger margin).
_BAUSCHINGER_E = 200.0e9
_BAUSCHINGER_AF_PARAMS = {"C": 20.0e9, "gamma": 200.0, "sigma0": 200.0e6}
# Spurious-pass control: C=0 kills the backstress (X stays 0), collapsing the law
# to isotropic elastic-perfectly-plastic where reverse yield == forward yield.
_BAUSCHINGER_AF_C0_PARAMS = {"C": 0.0, "gamma": 200.0, "sigma0": 200.0e6}


def run_bauschinger(
    params,
    *,
    ctor=ArmstrongFrederick,
    E=_BAUSCHINGER_E,
    amplitude=0.02,
    steps_per_half=200,
    max_iter=50,
    tol=1.0e-4,
):
    """Drive one tension->compression cycle and extract the yield points.

    Yield onset is detected from the accumulated-plastic-strain history: a step is
    plastic iff its peeq increment is > 0 (elastic steps set dp == 0 exactly). The
    forward yield onset is the first plastic step on the tension leg (steps
    ``[0, steps_per_half)``); the reverse yield onset is the first plastic step on
    the compression leg (steps ``[steps_per_half, 2*steps_per_half)``). The yield
    stress is the RETURNED axial stress at the onset step (already on the yield
    surface |sigma - X| = R), so it is free of trial-step overshoot.
    """
    law = ctor(params)
    adapter = KinematicJ2Bar1D(law, E=E, max_iter=max_iter, tol=tol)
    driver = MaterialPointDriver(adapter, dt=1.0)
    path = uniaxial_cyclic(amplitude, n_cycles=1, steps_per_half=steps_per_half)
    out = driver.run(path)

    sig11 = out.sigma_history[:, 0]
    peeq = out.iv_history["peeq"]
    x_tot = out.iv_history["X"]

    n = steps_per_half
    # Plastic step <=> peeq strictly increased (elastic steps give exactly 0).
    dpeeq = np.diff(peeq, prepend=0.0)
    plastic = dpeeq > 1.0e-14

    fwd = next((k for k in range(0, n) if plastic[k]), None)
    rev = next((k for k in range(n, 2 * n) if plastic[k]), None)
    if fwd is None:
        raise AssertionError("Bauschinger drive never yielded on the tension leg.")
    if rev is None:
        raise AssertionError("Bauschinger drive never re-yielded on the compression leg.")

    return {
        "sigma_forward": float(abs(sig11[fwd])),  # forward yield ONSET magnitude
        "sigma_reverse": float(abs(sig11[rev])),  # reverse yield ONSET magnitude
        "sigma_forward_peak": float(abs(sig11[n - 1])),  # forward FLOW at reversal
        "fwd_index": int(fwd),
        "rev_index": int(rev),
        "X_at_reversal": float(x_tot[n - 1]),  # backstress developed in tension
        "peeq_tension_end": float(peeq[n - 1]),
        "peeq": np.asarray(peeq, dtype=np.float64),
    }


# ===========================================================================
# Numerical tests
# ===========================================================================


class TestCatalogFDDerivatives:
    """Analytical hardening derivatives vs central-difference FD (rtol=1e-5)."""

    @pytest.mark.parametrize(
        ("ctor", "params_key", "peeq"),
        [
            (SwiftVoce, "swift_voce", 0.05),
            (JohnsonCook, "johnson_cook", 0.05),
            # Tabulated dR is a per-segment constant slope, discontinuous at the
            # knots: evaluate STRICTLY inside segment [0.05, 0.2) (peeq=0.1), never
            # at a knot where the +/-h straddle would span two slopes.
            (TabulatedIsotropic, "tabulated_isotropic", 0.1),
        ],
        ids=["swift_voce", "johnson_cook", "tabulated_isotropic"],
    )
    def test_fd_dR_factorising_isotropic(self, ctor, params_key, peeq, skip_if_no_taichi):
        """dR/dp matches the central difference of R(p) at rtol=1e-5."""
        model = ctor(_SMOKE_PARAMS[params_key])
        analytic, fd = fd_dR_factorising(model, peeq)
        assert_fd_close(analytic, fd, label=f"{params_key} dR/dp @ p={peeq}")

    @pytest.mark.parametrize(
        "variant_key",
        ["zerilli_armstrong_bcc", "zerilli_armstrong_fcc"],
        ids=["BCC", "FCC"],
    )
    def test_fd_dR_zerilli_armstrong_coupled(self, variant_key, skip_if_no_taichi):
        """ZA coupled dR/dp matches the central difference of the extended get_R."""
        model = ZerilliArmstrong(_SMOKE_PARAMS[variant_key])
        analytic, fd = fd_dR_coupled(model, 0.05, _EDOT_SMOKE, _T_SMOKE)
        assert_fd_close(analytic, fd, label=f"{variant_key} dR/dp")

    @pytest.mark.parametrize(
        ("ctor", "params_key"),
        [
            (ArmstrongFrederick, "armstrong_frederick"),
            (Chaboche, "chaboche"),
        ],
        ids=["armstrong_frederick", "chaboche"],
    )
    def test_fd_dX_kinematic(self, ctor, params_key, skip_if_no_taichi):
        """Kinematic dX/dp matches the central difference of X(p)."""
        model = ctor(_SMOKE_PARAMS[params_key])
        analytic, fd = fd_dX_kinematic(model, 0.005)
        # Sign sanity: monotonic AF backstress increases in p, so dX/dp > 0.
        assert analytic > 0.0, f"{params_key}: dX/dp must be positive, got {analytic}"
        assert_fd_close(analytic, fd, label=f"{params_key} dX/dp @ p=0.005")


# --- SwiftVoce: K=0 reduces exactly to VoceHardeningModel ------------------
_VOCE_PARAMS = {
    "sigma0": 200.0e6,
    "Q_inf": 150.0e6,
    "b": 12.0,
    "edot0": 1.0e-3,
    "m": 0.02,
    "alpha": 5.0e-4,
    "T_ref": 300.0,
}
_SWIFT_GUARD_PARAMS = {**_VOCE_PARAMS, "K": 300.0e6, "n": 0.3, "p0": 1.0e-4}


@ti.kernel
def _eval_components_grid(
    model: ti.template(),
    peeq_field: ti.template(),
    out: ti.template(),
    n: ti.i32,
    edot_v: ti.f64,
    T_v: ti.f64,
):
    for i in range(n):
        R, rate, thermal, dR, drate, dthermal = model.eval_components(
            peeq_field[i], edot_v, T_v, 1.0
        )
        out[i, 0] = R
        out[i, 1] = rate
        out[i, 2] = thermal
        out[i, 3] = dR
        out[i, 4] = drate
        out[i, 5] = dthermal


@ti.kernel
def _eval_guard_point(model: ti.template(), out: ti.template(), peeq_v: ti.f64, edot_v: ti.f64):
    out[0] = model.get_R(peeq_v, 1.0)
    out[1] = model.get_dR(peeq_v, 1.0)
    out[2] = model.get_H(edot_v)
    out[3] = model.get_dH(edot_v)


def _components_on_grid(model, peeq_grid, edot, T):
    peeq = np.ascontiguousarray(peeq_grid, dtype=np.float64)
    peeq_field = ti.field(ti.f64, shape=peeq.shape[0])
    peeq_field.from_numpy(peeq)
    out = ti.field(ti.f64, shape=(peeq.shape[0], 6))
    _eval_components_grid(model, peeq_field, out, peeq.shape[0], float(edot), float(T))
    return out.to_numpy()


class TestSwiftVoce:
    @pytest.mark.parametrize(
        ("edot", "T"),
        [(0.0, 300.0), (1.0e-2, 350.0), (5.0e-1, 250.0), (2.5, 400.0)],
        ids=["isothermal_rate_free", "warm", "cold", "fast_hot"],
    )
    def test_k0_matches_voce_all_components(self, edot, T, skip_if_no_taichi):
        """SwiftVoce(K=0) equals VoceHardeningModel on all six components (rtol=1e-10)."""
        peeq_grid = np.linspace(0.0, 1.0, 50)
        voce = _components_on_grid(VoceHardeningModel(_VOCE_PARAMS), peeq_grid, edot, T)
        swift = _components_on_grid(SwiftVoce({**_VOCE_PARAMS, "K": 0.0}), peeq_grid, edot, T)
        for col, name in enumerate(("R", "H", "Q", "dR", "dH", "dQ")):
            np.testing.assert_allclose(swift[:, col], voce[:, col], rtol=1e-10, err_msg=name)

    @pytest.mark.parametrize(
        ("peeq", "edot"),
        [(0.0, 0.0), (-2.0e-4, 0.0), (10.0, 0.0), (0.05, 0.0)],
        ids=["onset", "below_minus_p0_floor", "large_peeq", "zero_rate"],
    )
    def test_domain_guards_keep_R_dR_H_dH_finite(self, peeq, edot, skip_if_no_taichi):
        """peeq < -p0 trips the (peeq + p0) floor; without it the n < 1 Swift term is NaN."""
        out = ti.field(ti.f64, shape=4)
        _eval_guard_point(SwiftVoce(_SWIFT_GUARD_PARAMS), out, float(peeq), float(edot))
        assert np.isfinite(out.to_numpy()).all(), out.to_numpy()


class TestJohnsonCookDataPoint:
    """Johnson-Cook OFHC-copper published flow-stress point within 1%."""

    def test_ofhc_copper_quasistatic_room_temp(self, skip_if_no_taichi):
        """Reproduce the JC 1983 OFHC-copper flow stress within 1% relative error."""
        model = JohnsonCook(_SMOKE_PARAMS["johnson_cook"])
        # The published value is the static strength (rate factor 1). The smooth rate factor
        # 1 + C ln(1 + edot/edot_ref) is 1 at zero rate and C ln 2 above it at edot_ref.
        sigma_model = jc_flow_stress(model, 0.30, 0.0, 298.0)
        sigma_published = 291.04e6  # Pa: A + B * 0.30**0.31 = 90 + 292 * 0.6885 MPa

        rel_err = abs(sigma_model - sigma_published) / sigma_published
        assert rel_err < 0.01, (
            "Johnson-Cook OFHC-copper flow stress off the published point by "
            f"{rel_err * 100:.4f}% (model={sigma_model:.6e} Pa, "
            f"published={sigma_published:.6e} Pa)"
        )


class TestBauschinger:
    """Kinematic-hardening Bauschinger effect via the material-point harness."""

    def test_armstrong_frederick_reverse_below_forward(self, skip_if_no_taichi):
        """Reverse yield magnitude is strictly below forward yield (Bauschinger)."""
        res = run_bauschinger(_BAUSCHINGER_AF_PARAMS)

        # The drive must genuinely yield in both legs and accumulate plastic strain.
        assert res["peeq_tension_end"] > 0.0, "tension leg must accumulate plastic strain"
        assert res["fwd_index"] < res["rev_index"], "reversal must follow the tension leg"
        # The CAUSE of the effect: a tensile backstress developed during pre-load.
        assert res["X_at_reversal"] > 0.0, (
            f"tensile backstress must develop, got X={res['X_at_reversal']:.3e}"
        )
        # Forward first-yield ~ sigma0 (virgin material yields at the isotropic radius).
        assert res["sigma_forward"] == pytest.approx(200.0e6, rel=0.05), (
            f"forward yield {res['sigma_forward']:.4e} != ~sigma0=2e8"
        )

        # CLASSIC BAUSCHINGER: reverse yield strictly below forward yield, with a
        # clear (~2x) margin so it is not a floating-point fluke.
        assert res["sigma_reverse"] < res["sigma_forward"], (
            f"reverse yield {res['sigma_reverse']:.4e} not < forward {res['sigma_forward']:.4e}"
        )
        assert res["sigma_reverse"] < 0.9 * res["sigma_forward"], (
            "Bauschinger margin too small: reverse "
            f"{res['sigma_reverse']:.4e} vs forward {res['sigma_forward']:.4e}"
        )
        # Equal-accumulated-plastic-strain reading also holds: reverse yield is
        # below the forward FLOW stress at reversal (both at p ~ p_max).
        assert res["sigma_reverse"] < res["sigma_forward_peak"]

        # Harness sanity: accumulated plastic strain never decreases,
        # even across the reversal.
        assert_monotonic_iv({"peeq": res["peeq"]}, "peeq")

    def test_bauschinger_vanishes_without_kinematic_hardening(self, skip_if_no_taichi):
        """C -> 0 control: the forward/reverse asymmetry vanishes (no backstress)."""
        res = run_bauschinger(_BAUSCHINGER_AF_C0_PARAMS)

        # No backstress develops.
        assert res["X_at_reversal"] == pytest.approx(0.0, abs=1.0e-3), (
            f"C=0 must leave the backstress at 0, got X={res['X_at_reversal']:.3e}"
        )
        # Symmetry restored: reverse and forward yield magnitudes coincide.
        assert res["sigma_reverse"] == pytest.approx(res["sigma_forward"], rel=1.0e-3), (
            "without kinematic hardening reverse yield must equal forward yield "
            f"(forward={res['sigma_forward']:.6e}, reverse={res['sigma_reverse']:.6e})"
        )
