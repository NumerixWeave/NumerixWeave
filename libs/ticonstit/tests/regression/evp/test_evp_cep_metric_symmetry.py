"""Every EVP ``get_Cep_*`` tangent is metric-symmetric, G·Cep = (G·Cep)^T with G = diag(1,1,1,2,2,2).

The rank-1 plastic correction must use ``a ⊗ C_dev^T (G n)``; the simplified ``a ⊗ G a``
breaks the symmetry on shear-loaded yielded states (and with it the FE tangent and CG).
"""

from __future__ import annotations

import gc

import numpy as np
import pytest
import taichi as ti

# Mild steel, rate-independent power law.
MATERIAL_DICT = {
    "id": "test_material",
    "type": "PowerLawSimp",
    "Elastic": {"E": 200.0e9, "nu": 0.29, "rho": 7850.0},
    "Thermal": {
        "thermal_expansion": 12e-6,
        "specific_heat": 460.0,
        "QT_factor": 0.0,
        "k": 45.0,
    },
    "Plastic": {"sigma0": 250.0e6, "K": 500.0e6, "n": 0.25},
}

PEEQ = 0.005
EL_TEMP = 293.0
EDOT = 1.0e-3
DT = 1.0
SIGMA_VM = 1.5 * MATERIAL_DICT["Plastic"]["sigma0"]


@pytest.fixture(scope="module")
def taichi_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    from ticonstit import ElastoViscoPlastic_Single as evp_single_module
    from ticonstit import EVP_Uni as evp_module
    from ticonstit.Stress_models import SM_factory as sm_module
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    yield {
        "EVP_Uni": evp_module,
        "EVP_Single": evp_single_module,
        "SM_factory": sm_module,
        "ElasticIsotropic": ElasticIsotropic,
        "ThermalIsotropic": ThermalIsotropic,
        "PowerLawSimp": PowerLawSimp,
    }
    gc.collect()
    ti.reset()


@pytest.fixture
def stress_model(taichi_env):
    return taichi_env["SM_factory"].StressModel(
        MATERIAL_DICT,
        taichi_env["ElasticIsotropic"],
        taichi_env["ThermalIsotropic"],
        taichi_env["PowerLawSimp"],
        PF_model=None,
        EOS=None,
        ti_type=ti.f64,
    )


@pytest.fixture
def evp_uni_model(taichi_env, stress_model):
    return taichi_env["EVP_Uni"].constitutive_model(
        stress_model,
        is_eng=2,
        Stress_Update_Flag="Closest_Point_Projection",
        Use_Is=False,
        do_rate=0,
        ti_type=ti.f64,
    )


@pytest.fixture
def evp_single_model(taichi_env, stress_model):
    return taichi_env["EVP_Single"].constitutive_model(
        stress_model,
        is_eng=2,
        Stress_Update_Flag="Closest_Point_Projection",
        Use_Is=False,
        do_rate=0,
        ti_type=ti.f64,
    )


# Stress states yielded enough for the rank-1 plastic correction to fire.
STRESS_STATES = {
    "uniaxial": np.array([SIGMA_VM, 0.0, 0.0, 0.0, 0.0, 0.0]),
    "pure_shear": np.array([0.0, 0.0, 0.0, SIGMA_VM / np.sqrt(3.0), 0.0, 0.0]),
    "biaxial": np.array([SIGMA_VM * 0.7, -SIGMA_VM * 0.4, 0.0, SIGMA_VM * 0.3, 0.0, 0.0]),
}


def _voigt_metric_np() -> np.ndarray:
    return np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])


def _assert_metric_symmetric(Cep: np.ndarray, label: str) -> None:
    G = _voigt_metric_np()
    GK = G @ Cep
    asym = GK - GK.T
    denom = max(np.linalg.norm(GK), 1e-30)
    rel = np.linalg.norm(asym) / denom
    assert rel < 1e-10, (
        f"{label}: G·Cep is not metric-symmetric, "
        f"‖G·Cep − (G·Cep)^T‖_F / ‖G·Cep‖_F = {rel:.3e}. "
        "The rank-1 plastic correction in get_Cep_* must use the general "
        "form a ⊗ (C^T G n) — DO NOT simplify rhs to (G a)."
    )


def _eval_cep_5arg(model, method_name: str, stress: np.ndarray) -> np.ndarray:
    """Invoke ``model.<method_name>(stress, peeq, T, edot, dt)`` (the 5-arg
    signature shared by get_Cep_cut_plane / get_Cep_cpp_dev_only)."""
    out = ti.Matrix.field(6, 6, ti.f64, shape=())
    stress_v = ti.Vector.field(6, ti.f64, shape=())
    stress_v[None] = ti.Vector(stress.tolist(), ti.f64)
    method = getattr(model, method_name)

    @ti.kernel
    def _run():
        out[None] = method(stress_v[None], PEEQ, EL_TEMP, EDOT, DT)

    _run()
    return out.to_numpy().astype(np.float64)


def _eval_cep_cpp(model, stress: np.ndarray) -> np.ndarray:
    """Invoke ``model.get_Cep_cpp(stress, peeq, T, edot, dt, d_s, d_t)``."""
    out = ti.Matrix.field(6, 6, ti.f64, shape=())
    stress_v = ti.Vector.field(6, ti.f64, shape=())
    stress_v[None] = ti.Vector(stress.tolist(), ti.f64)

    @ti.kernel
    def _run():
        out[None] = model.get_Cep_cpp(stress_v[None], PEEQ, EL_TEMP, EDOT, DT, 0.0, 0.0)

    _run()
    return out.to_numpy().astype(np.float64)


_METHODS = ("get_Cep_cut_plane", "get_Cep_cpp", "get_Cep_cpp_dev_only")


@pytest.mark.parametrize("state", list(STRESS_STATES))
@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("module", ["evp_uni_model", "evp_single_model"])
def test_cep_is_metric_symmetric(request, module, method, state):
    model = request.getfixturevalue(module)
    stress = STRESS_STATES[state]
    if method == "get_Cep_cpp":
        Cep = _eval_cep_cpp(model, stress)
    else:
        Cep = _eval_cep_5arg(model, method, stress)
    _assert_metric_symmetric(Cep, f"{module}.{method}@{state}")
