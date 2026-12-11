"""``build_materials(..., ti_type=...)`` reaches every finite-strain carrier, and the f64
default reproduces the direct (no-``ti_type``) construction exactly (issue #768)."""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit.HyperElastic import (
    HyperElasticHGO,
    HyperElasticNeoHookean,
    StVenantKirchhoff,
)
from ticonstit.LogStrainHill import LogStrainHill
from ticonstit.LogStrainJ2 import LogStrainJ2
from ticonstit.Mat_Obj_builder import (
    _build_hgo,
    _build_log_strain_hill,
    build_hyperelastic_objects,
    build_materials,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

# --------------------------------------------------------------------------- #
# Material blocks — one per FINITE_STRAIN_MODEL_TABLE entry
# --------------------------------------------------------------------------- #
_HGO_FIBERS = [{"a0": [1.0, 0.0, 0.0], "k1": 1.0e8, "k2": 2.0}]
_HILL_COEFFS = (0.5, 0.5, 0.5, 1.5, 1.5, 1.5)

#: ``model name -> HyperElastic sub-dict`` for every buildable law.
HE_BLOCKS: dict[str, dict] = {
    "neo_hookean": {"model": "neo_hookean", "mu": 8.0e10, "kappa": 1.6e11},
    # Paper-exact log-J Neo-Hookean of the finite composite boxel. Lamé-parameterised
    # here; the (E, nu) branch of ``_build_neo_hookean_logj`` reaches the same
    # constructor, so one block is enough for the dtype census.
    "neo_hookean_logj": {"model": "neo_hookean_logj", "lam": 1.2e11, "mu": 8.0e10},
    "stvenant_kirchhoff": {"model": "stvenant_kirchhoff", "K": 1.6e11, "mu": 8.0e10},
    "log_strain_j2": {
        "model": "log_strain_j2",
        "K": 1.6e11,
        "mu": 8.0e10,
        "H": 1.0e9,
        "tauy0": 2.0e8,
    },
    "hgo": {
        "model": "hgo",
        "mu": 8.0e10,
        "kappa": 1.6e11,
        "fibers": [dict(f) for f in _HGO_FIBERS],
    },
    "log_strain_hill": {
        "model": "log_strain_hill",
        "K": 1.6e11,
        "mu": 8.0e10,
        "H": 1.0e9,
        "tauy0": 2.0e8,
        "F": 0.5,
        "G": 0.5,
        "Hc": 0.5,
        "L": 1.5,
        "M": 1.5,
        "N": 1.5,
    },
    "log_strain_associative": {
        "model": "log_strain_associative",
        "K": 1.6e11,
        "mu": 8.0e10,
        "Plastic": {
            "type": "PowerLawModel",
            "sigma0": 2.0e8,
            "eps0": 1.0e-3,
            "n": 0.2,
            "edot0": 1.0,
            "m": 0.0,
            "k": 0.0,
            "T_melt": 1800.0,
        },
    },
}

#: Models compared against a direct construction (``log_strain_associative`` has
#: no direct-constructor baseline).
RESIDUAL_MODELS = (
    "neo_hookean",
    "stvenant_kirchhoff",
    "log_strain_j2",
    "hgo",
    "log_strain_hill",
)

#: The per-Gauss-point state bundle a composed finite-strain behaviour exposes.
#: Asserted as a SET so the dtype census can never silently become partial.
_STATE_MEMBERS = frozenset({"F", "F_t", "be_t", "ep_t", "dt", "temperature", "yield_scale"})


def _pre_fix_direct(name: str):
    """Construct *name* directly with each constructor's own ``ti.f64`` default."""
    if name == "neo_hookean":
        return HyperElasticNeoHookean(mu=8.0e10, kappa=1.6e11)
    if name == "stvenant_kirchhoff":
        return StVenantKirchhoff(K=1.6e11, mu=8.0e10)
    if name == "log_strain_j2":
        return LogStrainJ2(K=1.6e11, mu=8.0e10, H=1.0e9, tauy0=2.0e8)
    if name == "hgo":
        return HyperElasticHGO(mu=8.0e10, kappa=1.6e11, fibers=[dict(f) for f in _HGO_FIBERS])
    if name == "log_strain_hill":
        return LogStrainHill(
            K=1.6e11,
            mu=8.0e10,
            H=1.0e9,
            tauy0=2.0e8,
            coeffs=_HILL_COEFFS,
            R=None,
        )
    raise AssertionError(f"no pre-fix baseline defined for {name!r}")


def _build(name: str, ti_type=None):
    """Build one hyperelastic law through the family builder under test."""
    materials = [{"id": 0, "HyperElastic": dict(HE_BLOCKS[name])}]
    kwargs = {} if ti_type is None else {"ti_type": ti_type}
    return build_materials(materials, family="hyperelastic", **kwargs)[0]


def _dtype_census(law) -> dict:
    """Observable Taichi dtypes of the carriers *law* materializes (not its signature)."""
    out: dict = {"float_ti": str(law.float_ti)}

    nh = getattr(law, "_nh_model", None)
    if nh is not None:
        out["_nh_model.float_ti"] = str(nh.float_ti)

    a_ti = getattr(law, "_A_ti", None)
    if a_ti is not None:
        out["_A_ti.dtype"] = sorted({str(a.to_numpy().dtype) for a in a_ti})

    mat6 = getattr(law, "mat6", None)
    if mat6 is not None:
        out["mat6.dtype"] = str(mat6.dtype)

    for attr in ("P6", "_R_ti"):
        mat = getattr(law, attr, None)
        if mat is not None:
            out[f"{attr}.dtype"] = str(mat.to_numpy().dtype)

    behaviour = getattr(law, "_behaviour", None)
    if behaviour is not None:
        members = dict(behaviour.state_type.members)
        assert set(members) == _STATE_MEMBERS, (
            f"state_type membership changed to {sorted(members)}; the dtype "
            f"census would silently stop covering the new/renamed members"
        )
        out["state_type"] = {k: str(getattr(v, "dtype", v)) for k, v in sorted(members.items())}
        out["behaviour.float_ti"] = str(behaviour.float_ti)
        out["behaviour.hardening.float_ti"] = str(behaviour.hardening.float_ti)
        out["behaviour.G.dtype"] = str(behaviour.G.to_numpy().dtype)
        out["behaviour.tolerances"] = (
            behaviour.rel_tol,
            behaviour.abs_tol,
            behaviour._tol_floor,
        )

    return out


def _dtype_leaves(census: dict) -> list[str]:
    """Every dtype STRING in a census, flattened — for a blanket f32/f64 check."""
    leaves: list[str] = []
    for key, value in census.items():
        if key == "behaviour.tolerances":
            continue
        if isinstance(value, str):
            leaves.append(value)
        elif isinstance(value, list):
            leaves.extend(value)
        elif isinstance(value, dict):
            leaves.extend(value.values())
    return leaves


@pytest.fixture(scope="module", autouse=True)
def _taichi_module_scope():
    """f64 runtime: per-law ``ti_type`` must be honoured independently of the default."""
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


# --------------------------------------------------------------------------- #
# 1. Every model honours the requested dtype
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64], ids=["f32", "f64"])
@pytest.mark.parametrize("name", sorted(HE_BLOCKS))
def test_requested_dtype_reaches_every_hyperelastic_carrier(name, dtype):
    census = _dtype_census(_build(name, dtype))
    leaves = _dtype_leaves(census)
    expected = {"f32", "float32"} if dtype == ti.f32 else {"f64", "float64"}
    assert leaves, f"{name}: census exposed no dtype observable at all"
    assert set(leaves) <= expected, f"{name}: a {dtype} request produced {census!r}"


def test_f32_and_f64_censuses_actually_differ():
    """The census is not blind: f32 and f64 builds report different dtypes."""
    for name in sorted(HE_BLOCKS):
        assert _dtype_census(_build(name, ti.f32)) != _dtype_census(_build(name, ti.f64)), (
            f"{name}: f32 and f64 censuses are identical — the census is blind"
        )


# --------------------------------------------------------------------------- #
# 2. Non-regression: the f64 default path is unchanged
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", sorted(RESIDUAL_MODELS))
def test_f64_default_matches_the_pre_fix_construction(name):
    """Default and explicit-f64 builds match the direct construction's census."""
    baseline = _dtype_census(_pre_fix_direct(name))
    assert _dtype_census(_build(name)) == baseline, (
        f"{name}: the DEFAULT (no ti_type) builder path changed"
    )
    assert _dtype_census(_build(name, ti.f64)) == baseline, (
        f"{name}: the explicit ti.f64 builder path changed"
    )


@pytest.mark.parametrize("name", sorted(RESIDUAL_MODELS))
def test_f64_default_scalar_parameters_unchanged(name):
    """Every non-Taichi attribute of the f64 build equals the direct construction's."""
    built = _build(name, ti.f64)
    baseline = _pre_fix_direct(name)
    for attr, expected in sorted(vars(baseline).items()):
        actual = getattr(built, attr)
        if isinstance(expected, np.ndarray):
            assert np.array_equal(actual, expected), f"{name}.{attr} differs"
        elif isinstance(expected, (int, float, str, bool, tuple)):
            assert actual == expected, f"{name}.{attr}: {actual!r} != {expected!r}"


@pytest.mark.usefixtures("bit_identity_cpu")
def test_f64_kernel_output_is_bit_for_bit_unchanged():
    """f64 PK2 is byte-identical to the direct law; the f32 build computes in single precision."""
    F_np = np.array([[1.02, 0.01, 0.00], [0.00, 0.99, 0.02], [0.01, 0.00, 1.01]], dtype=np.float64)

    def _stress(law, ti_type):
        out = ti.Matrix.field(3, 3, dtype=ti_type, shape=())

        @ti.kernel
        def run():
            F = ti.Matrix(
                [
                    [F_np[0, 0], F_np[0, 1], F_np[0, 2]],
                    [F_np[1, 0], F_np[1, 1], F_np[1, 2]],
                    [F_np[2, 0], F_np[2, 1], F_np[2, 2]],
                ],
                ti_type,
            )
            out[None] = law.stress_ti(F)

        run()
        # Read at FIELD level: ``out[None].to_numpy()`` promotes the python-scope
        # matrix to float64 and would hide the f32 storage entirely.
        return out.to_numpy()

    pre_fix = _stress(_pre_fix_direct("neo_hookean"), ti.f64)
    built_f64 = _stress(_build("neo_hookean", ti.f64), ti.f64)
    assert built_f64.dtype == pre_fix.dtype == np.float64
    assert built_f64.tobytes() == pre_fix.tobytes(), (
        "the f64 neo_hookean kernel output changed — forwarding ctx.ti_type at "
        "the default was NOT a no-op"
    )

    built_f32 = _stress(_build("neo_hookean", ti.f32), ti.f32)
    assert built_f32.dtype == np.float32
    assert built_f32.astype(np.float64).tobytes() != pre_fix.tobytes(), (
        "the f32 neo_hookean kernel reproduced the f64 result bit-for-bit, "
        "which would mean the f32 request never reached the arithmetic"
    )
    # ...but it is the SAME law, just in single precision. ``rtol=1e-4`` rather
    # than the workspace's usual f32 ``1e-5``: the deviatoric/volumetric split
    # differences ``I - (I1/3) C⁻¹`` and ``J - 1`` cancel, so the observed max
    # relative deviation on this F is 1.6e-05 — a precision effect, not a
    # different constitutive response.
    np.testing.assert_allclose(built_f32, pre_fix, rtol=1e-4)


# --------------------------------------------------------------------------- #
# 3. The two builders that had no parameter to receive the dtype
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("builder", [_build_hgo, _build_log_strain_hill])
def test_special_case_builders_take_and_honour_ti_type(builder):
    """``_build_hgo`` / ``_build_log_strain_hill`` honour a keyword ``ti_type`` (default f64)."""
    name = "hgo" if builder is _build_hgo else "log_strain_hill"
    config = dict(HE_BLOCKS[name])

    assert builder(config).float_ti == ti.f64, "the default must stay ti.f64"
    assert builder(config, ti_type=ti.f32).float_ti == ti.f32
    # ``R`` stays positional-compatible for legacy callers (it is ignored).
    assert builder(config, None, ti_type=ti.f32).float_ti == ti.f32


def test_build_hyperelastic_objects_shim_still_builds_f64():
    """The historical shim (no ``ti_type``) builds every model at f64."""
    materials = [
        {"id": i, "HyperElastic": dict(HE_BLOCKS[name])} for i, name in enumerate(sorted(HE_BLOCKS))
    ]
    for law in build_hyperelastic_objects(materials).values():
        assert law.float_ti == ti.f64
