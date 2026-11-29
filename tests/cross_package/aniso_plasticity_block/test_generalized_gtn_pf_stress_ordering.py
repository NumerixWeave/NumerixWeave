"""Actual GTN/PF stress ordering at finite nonspherical F.

The fixed-F FD checks the material stress derivative of the consumer's exact
spatial tangent. It does not qualify a full finite-strain FE solve, geometric
stiffness, evolving F, or the existing FE helper that symmetrizes tangents.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from tifem.Elements.Kinematics import TLCorotated

_PATH = Path(__file__).parents[3] / (
    "libs/ticonstit/tests/integration/gtn/test_generalized_gtn_phase_field.py"
)
_SPEC = importlib.util.spec_from_file_location("_gtn_pf_stress_ordering_support", _PATH)
support = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = support
_SPEC.loader.exec_module(support)
orc = support.orc
F = np.array([[1.17, 0.23, 0.07], [0.04, 0.88, 0.12], [0.02, -0.06, 1.06]])
KIN = {}


@pytest.fixture(autouse=True)
def runtime(_fresh_taichi):
    # Allocate after the existing per-test reset; never keep stale Taichi fields.
    gen = support.runtime.__wrapped__()
    next(gen)
    KIN["kin"] = TLCorotated(float_ti=ti.f64)
    yield
    KIN.clear()
    try:
        next(gen)
    except StopIteration:
        pass


@ti.kernel
def pk2_kernel(
    kin: ti.template(),
    sigma: ti.types.ndarray(dtype=ti.f64, ndim=1),
    deformation: ti.types.ndarray(dtype=ti.f64, ndim=2),
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    stress = ti.Vector([sigma[k] for k in range(6)])
    f = ti.Matrix([[deformation[i, j] for j in range(3)] for i in range(3)])
    result = kin.spatial_to_PK2(kin.from_voigt_tensorial_2nd(stress), f)
    raw = kin.to_voigt_tensorial_2nd(result)
    for k in ti.static(range(6)):
        out[k] = raw[k]


def pk2_device(sigma):
    out = np.zeros(6)
    pk2_kernel(KIN["kin"], np.ascontiguousarray(sigma), F, out)
    return out


def pk2_numpy(sigma):
    inverse = np.linalg.inv(F)
    return orc.to_raw(np.linalg.det(F) * inverse @ orc.to_tensor(sigma) @ inverse.T)


def test_actual_gtn_stress_split_precedes_real_fe_pk2_pullback():
    mat, hist, _, _ = orc.reference("coupled")
    deps = orc.raw_rotation(support.ROTATION) @ orc.DEPS_REF
    result = support.run("dual", mat, hist, deps)
    right = pk2_device(result["sigma"])
    np.testing.assert_allclose(right, pk2_numpy(result["sigma"]), rtol=1e-12, atol=1e-10)
    wrong = support.split_numpy(pk2_device(result["sigma_pre"]), result["ws"], result["wt"])
    assert support.error(wrong, right) > 1e-2
    # Positive Kirchhoff rescaling and a rigid rotation commute with the split.
    j = np.linalg.det(F)
    np.testing.assert_allclose(
        support.split_numpy(j * result["sigma_pre"], result["ws"], result["wt"]),
        j * result["sigma"],
        rtol=1e-13,
        atol=1e-10,
    )


def test_exact_unsymmetric_tangent_fixed_F_tensor_push_matches_full_reintegration_fd():
    mat, hist, _, _ = orc.reference("coupled")
    deps = orc.raw_rotation(support.ROTATION) @ orc.DEPS_REF
    result = support.run("dual", mat, hist, deps)
    inverse = np.linalg.inv(F)
    stress_push = orc.raw_rotation(inverse)
    strain_push = orc.raw_rotation(inverse.T)
    pushed = np.linalg.det(F) * stress_push @ result["Cep"] @ strain_push
    h = 1e-7
    fd = np.column_stack(
        [
            (
                pk2_device(support.run("dual", mat, hist, deps + h * strain_push[:, k])["sigma"])
                - pk2_device(support.run("dual", mat, hist, deps - h * strain_push[:, k])["sigma"])
            )
            / (2 * h)
            for k in range(6)
        ]
    )
    support.ERRORS["finite fixed-F full FD"] = support.error(pushed, fd)
    assert support.error(pushed, fd) < 1e-6
    # Exact spatial split before push differs from split applied after push.
    ws, wt = result["ws"], result["wt"]
    scaled = {**mat, "ws": mat["ws"] * ws}
    _, mechanical = orc.integrate_step(scaled, hist, orc.DEPS_REF, 1.0)
    rotation = orc.raw_rotation(support.ROTATION)
    cep_pre = rotation @ mechanical["Cep"] @ np.linalg.inv(rotation)
    pushed_pre = np.linalg.det(F) * stress_push @ cep_pre @ strain_push
    wrong = support.left_split(pk2_numpy(result["sigma_pre"]), ws, wt) @ pushed_pre
    assert support.error(wrong, fd) > 1e-3
    # Metric symmetrization is detectable; never market that approximation as exact.
    metric = orc.G @ pushed
    symmetrized = np.linalg.solve(orc.G, (metric + metric.T) / 2)
    assert support.error(symmetrized, fd) > 1e-4
