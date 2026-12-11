"""Corotational tangent stores and Mandel transforms on the CPU."""

from contextlib import nullcontext

import numpy as np
import pytest
import taichi as ti
from _helpers import hw_tangent as hw
from _helpers.gtn_single_element import set_homogeneous_F

from ticonstit import _nw_engine
from ticonstit.utils import native_tensor
from tifem.Elements.Kinematics import TLCorotated
from tifem.FE_integrators.FE_integrator_Disp_GTN import MechanicalIntegrator as GTNIntegrator
from tifem.FE_integrators.FE_integrator_Disp_PF_Plastic import MechanicalPFIntegrator
from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
    MechanicalIntegrator as PlasticIntegrator,
)


@pytest.fixture(params=[ti.f32, ti.f64], ids=["f32", "f64"])
def dtype(request):
    ti.init(arch=ti.cpu, default_fp=request.param, offline_cache=False)
    yield request.param
    ti.reset()


def _require_native(dtype):
    if not _nw_engine.supports(
        native_tensor.OPERATION,
        dtype=str(dtype),
        arch=_nw_engine.current_arch_name(),
        representation="mandel",
    ):
        pytest.skip(f"this engine has no CPU {dtype} Mandel transform")


@pytest.mark.parametrize("native", [False, True], ids=["reference", "native"])
def test_gtn_tangent_transforms(dtype, native, monkeypatch):
    monkeypatch.setattr(native_tensor, "QUALIFIED", frozenset())
    if native:
        _require_native(dtype)

    rng = np.random.default_rng(456)
    n = 8
    # The f32 case pairs f32 data with the default f64 kinematics object.
    kin = TLCorotated()
    C = ti.Matrix.field(6, 6, dtype, shape=n)
    F = ti.Matrix.field(3, 3, dtype, shape=n)
    R = ti.Matrix.field(3, 3, dtype, shape=n)
    # Independent paired indices impose minor symmetry and retain major asymmetry.
    C.from_numpy(rng.normal(size=(n, 6, 6)))
    F.from_numpy(np.eye(3) + 0.1 * rng.normal(size=(n, 3, 3)))
    rotations, _ = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    rotations[:, :, 0] *= np.linalg.det(rotations)[:, None]
    R.from_numpy(rotations)
    old = ti.Matrix.field(6, 6, dtype, shape=(n, 2))
    actual = ti.Matrix.field(6, 6, dtype, shape=(n, 2))

    @ti.kernel
    def transform():
        for i in C:
            old[i, 0] = kin.rotate_tangent_voigt_tensorial(C[i], R[i])
            old[i, 1] = kin.push_spatial_c_to_material_C(C[i], F[i])
            if ti.static(native):
                actual[i, 0] = kin.rotate_tangent_selected_path(C[i], R[i])
                actual[i, 1] = kin.push_spatial_c_to_material_C_selected_path(C[i], F[i])
            else:
                actual[i, 0] = kin.transform_tangent_voigt_tensorial(C[i], R[i])
                actual[i, 1] = kin.transform_tangent_voigt_tensorial(
                    C[i], F[i].inverse(), F[i].determinant(), True
                )

    select_path = native_tensor.selected_path
    expected_path = "native" if native else "reference"

    def check_operand_dtype(operand_dtype, representation, opt_in=False):
        assert operand_dtype == dtype
        assert not opt_in
        path = select_path(operand_dtype, representation)
        assert path == expected_path
        return path

    monkeypatch.setattr(native_tensor, "selected_path", check_operand_dtype)
    with native_tensor.forced_native(dtype) if native else nullcontext():
        transform()
    _assert_tangents_close(actual.to_numpy(), old.to_numpy())


def _assert_tangents_close(actual, expected):
    rtol = 64 * np.finfo(expected.dtype).eps
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=rtol * np.abs(expected).max())


def _store_integrator(route, tmp_path, dtype):
    pf = route == "pf_plastic"
    card = {
        "gtn": hw.gtn_card(0),
        "plastic": hw.power_law_card(0),
        "pf_plastic": hw.phase_field_card(0, "spall"),
    }[route]
    mesh = hw.write_hex8_cube(tmp_path / "cube.inp", 1)
    raw = hw.raw_config(
        mesh,
        tmp_path,
        tl_tangent="symmetric",
        materials=[card],
        phase_field="spall" if pf else None,
        gtn=route == "gtn",
    )
    raw["optimization"]["ti_type"] = str(dtype)
    step = hw.FrozenStep(raw)
    (integ,) = step.integrators
    if route == "gtn":
        assert isinstance(integ, GTNIntegrator)
    else:
        assert type(integ) is (MechanicalPFIntegrator if pf else PlasticIntegrator)
    sim = step.sim
    sim.dt = 0.001
    if pf:
        sim.Phi.fill(0.35)

    set_homogeneous_F(
        sim, np.array([[1.01, 0.017, 0.009], [-0.002, 0.996, 0.003], [0.007, 0.004, 1.0]])
    )
    return integ


@pytest.mark.parametrize("route", ["gtn", "plastic", "pf_plastic"])
@pytest.mark.parametrize("native", [False, True], ids=["legacy_bits", "native"])
def test_tangent_store_matches_legacy(dtype, route, native, tmp_path, monkeypatch):
    monkeypatch.setattr(native_tensor, "QUALIFIED", frozenset())
    if native:
        _require_native(dtype)
    selected = _store_integrator(route, tmp_path, dtype)
    legacy = _store_integrator(route, tmp_path, dtype)
    legacy._native_tangent_store = False
    assert selected._native_tangent_store
    selections = []
    select_path = native_tensor.selected_path

    def record_path(operand_dtype, representation, opt_in=False):
        assert representation == "mandel"
        assert not opt_in
        path = select_path(operand_dtype, representation)
        assert path == ("native" if native and operand_dtype == dtype else "reference")
        selections.append(path)
        return path

    monkeypatch.setattr(native_tensor, "selected_path", record_path)
    with native_tensor.forced_native(dtype) if native else nullcontext():
        selected._tl_store_cmat_kernel()
    # Each native store also selects the inner Mandel transform. A material can
    # supply an f64 midpoint tangent even when the store field is f32.
    reference_stores = selections.count("reference")
    assert selections.count("native") == 2 * (2 - reference_stores)
    assert ("native" in selections) == native
    selections.clear()
    legacy._tl_store_cmat_kernel()
    assert not selections
    actual = selected._tl_Cmat.to_numpy()
    expected = legacy._tl_Cmat.to_numpy()
    assert actual.dtype == (np.float32 if dtype == ti.f32 else np.float64)
    assert np.isfinite(actual).all() and np.any(actual)
    if native:
        _assert_tangents_close(actual, expected)
    else:
        np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8))
