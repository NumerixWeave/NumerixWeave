"""``PureElastic``: the no-op plasticity branch (sentinel yield, zero derivatives)
that ``type: Elastic`` materials build through ``MODEL_TABLE``."""

from __future__ import annotations

import gc

import pytest
import taichi as ti

from ticonstit.Mat_Obj_builder import build_material_objects
from ticonstit.Stress_models.PlasticityModels import PureElastic


@pytest.fixture(scope="module")
def taichi_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield
    gc.collect()
    ti.reset()


@pytest.fixture
def pure_elastic_material():
    return {
        "id": "elastic_steel",
        "type": "Elastic",
        "Elastic": {"K": 1.6e11, "G": 8.0e10, "model": "isotropic"},
    }


def test_eval_components_return_sentinel_and_zero_derivatives(taichi_env):
    m = PureElastic()
    components = ti.Vector.field(6, dtype=ti.f64, shape=())

    @ti.kernel
    def drive():
        R, rate, thermal, dR, drate, dthermal = m.eval_components(1.0e-3, 1.0, 300.0)
        components[None] = ti.Vector([R, rate, thermal, dR, drate, dthermal])

    drive()
    v = components.to_numpy()
    assert v[0] == m.sigma0
    assert v[1] == 1.0  # rate (H)
    assert v[2] == 1.0  # thermal (Q)
    assert v[3] == 0.0 and v[4] == 0.0 and v[5] == 0.0


def test_R_is_independent_of_peeq(taichi_env):
    m = PureElastic()
    out = ti.field(dtype=ti.f64, shape=12)

    @ti.kernel
    def sweep():
        peeqs = ti.Vector([0.0, 1e-6, 1e-3, 1e-1, 5e-1, 1.0])
        for i in ti.static(range(6)):
            out[2 * i] = m.get_R(peeqs[i])
            out[2 * i + 1] = m.get_dR(peeqs[i])

    sweep()
    arr = out.to_numpy()
    for i in range(6):
        assert arr[2 * i] == m.sigma0, f"R changed at peeq[{i}]"
        assert arr[2 * i + 1] == 0.0, f"dR non-zero at peeq[{i}]"


def test_elastic_material_builds_pure_elastic_with_sentinel_yield(
    taichi_env, pure_elastic_material
):
    objs = build_material_objects([pure_elastic_material])
    plastic = objs["elastic_steel"].StressModel.plastic
    assert isinstance(plastic, PureElastic)
    assert plastic.sigma0 == 1e30
