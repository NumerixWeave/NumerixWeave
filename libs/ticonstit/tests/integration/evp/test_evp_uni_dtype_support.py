"""f32 working precision of the EVP quadrature-point update built by ``build_material_objects``.

The f32 update tracks the f64 reference at per-field tolerances (including the
phase-field-degraded branch and a cyclic history), the struct carriers follow the
working precision, and the f64 update is bitwise deterministic on CPU.
"""

import gc

import numpy as np
import pytest
import taichi as ti


@pytest.fixture(scope="module")
def taichi_cpu(taichi_initialized, bit_identity_init_kwargs):
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu, **bit_identity_init_kwargs)
    yield
    gc.collect()
    ti.reset()


# Johnson-Cook steel; identical parameters for both precisions.
_MATERIAL = {
    "id": "dtype_material",
    "type": "JohnsonCook",
    "Elastic": {"E": 210e9, "nu": 0.3, "rho": 7800.0},
    "Thermal": {
        "thermal_expansion": 12e-6,
        "specific_heat": 450.0,
        "QT_factor": 0.9,
        "k": 50.0,
    },
    "Plastic": {
        "A": 350e6,
        "B": 275e6,
        "n": 0.36,
        "C": 0.022,
        "edot0": 1.0,
        "m": 1.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    },
}
_PF_MATERIAL = {
    **_MATERIAL,
    "id": "dtype_asb",
    "PF_model": {
        "pf_type": "asb",
        "params": {"Gc": 1.0e4, "ell": 1.0e-3, "a1": 1.0, "a2": 0.0, "xi": 1.0},
    },
}


def _build_model(material, ti_type):
    from ticonstit.Mat_Obj_builder import build_material_objects

    return build_material_objects(
        [material], Stress_Update_Flag="Closest_Point_Projection", ti_type=ti_type
    )[material["id"]]


def _stress_update(model, ti_type, D_list, stress_list, peeq, temp, dt, d_s=0.0):
    """Single-point CPP update; returns ``(stress[6], peeq, VM)`` as float64."""
    out_stress = ti.field(ti_type, shape=6)
    out_scalars = ti.field(ti_type, shape=2)

    @ti.kernel
    def run():
        D = ti.Vector(D_list, ti_type)
        stress = ti.Vector(stress_list, ti_type)
        s, p, _edot, _T, vm, _psi = model.Closest_Point_Projection(
            D, stress, ti_type(peeq), ti_type(temp), ti_type(dt), d_s=ti_type(d_s)
        )
        for i in ti.static(range(6)):
            out_stress[i] = s[i]
        out_scalars[0] = p
        out_scalars[1] = vm

    run()
    scalars = out_scalars.to_numpy()
    return out_stress.to_numpy().astype(np.float64), float(scalars[0]), float(scalars[1])


# (D, stress0, peeq, T, dt, d_s, rtol_stress, rtol_scalar).  VM = sqrt(1.5 s:s) and
# peeq carry one more f32 rounding than the stress tensor, the degraded branch one
# more again (the degradation multiply).
_CASES = {
    "elastic": ([1e-4, -3e-5, -3e-5, 0, 0, 0], [0.0] * 6, 0.0, 293.0, 1e-4, 0.0, 1e-5, 3e-5),
    "plastic_load": (
        [1e-3, -3e-4, -3e-4, 0, 0, 0],
        [9.0e8, 0, 0, 0, 0, 0],
        0.0,
        293.0,
        1e-4,
        0.0,
        1e-5,
        3e-5,
    ),
    "unload": (
        [-1e-3, 3e-4, 3e-4, 0, 0, 0],
        [8.0e8, 0, 0, 0, 0, 0],
        0.05,
        293.0,
        1e-4,
        0.0,
        1e-5,
        3e-5,
    ),
    "multiaxial": (
        [5e-4, -2e-4, -2e-4, 3e-4, 1e-4, 0],
        [6.0e8, 2.0e8, 0, 3.0e8, 0, 0],
        0.01,
        293.0,
        1e-4,
        0.0,
        1e-5,
        3e-5,
    ),
    "high_rate": ([10.0, -3.0, -3.0, 0, 0, 0], [0.0] * 6, 0.0, 293.0, 1e-3, 0.0, 1e-5, 3e-5),
    "pf_degraded": (
        [1e-3, -3e-4, -3e-4, 0, 0, 0],
        [9.0e8, 0, 0, 0, 0, 0],
        0.0,
        293.0,
        1e-4,
        0.3,
        3e-5,
        1e-4,
    ),
}


@pytest.mark.parametrize("case", list(_CASES))
def test_f32_update_tracks_f64_reference(taichi_cpu, case):
    D, s0, peeq, T, dt, d_s, rtol, rtol_scalar = _CASES[case]
    material = _PF_MATERIAL if d_s > 0.0 else _MATERIAL
    m64, m32 = _build_model(material, ti.f64), _build_model(material, ti.f32)
    if d_s > 0.0:
        assert m32.has_asb

    s64, p64, vm64 = _stress_update(m64, ti.f64, D, s0, peeq, T, dt, d_s)
    s32, p32, vm32 = _stress_update(m32, ti.f32, D, s0, peeq, T, dt, d_s)

    assert np.all(np.isfinite(s32))
    scale = max(abs(vm64), 1.0)
    np.testing.assert_allclose(s32, s64, rtol=rtol, atol=rtol * scale)
    assert abs(vm32 - vm64) <= rtol_scalar * scale
    assert abs(p32 - p64) <= rtol_scalar * max(abs(p64), 1.0) + 1e-9


def test_f32_vs_f64_cyclic_loading_history(taichi_cpu):
    m64, m32 = _build_model(_MATERIAL, ti.f64), _build_model(_MATERIAL, ti.f32)
    dt = 1e-4
    edot = 20.0  # 2e-3 strain per step, above the ~1.67e-3 yield strain
    # Load past yield, reverse past reverse yield, reload.
    phases = [+1, +1, +1, -1, -1, -1, -1, +1, +1, +1]

    def history(model, ti_type):
        stress, peeq, traj = [0.0] * 6, 0.0, []
        for sign in phases:
            a = sign * edot
            s, p, vm = _stress_update(
                model, ti_type, [a, -0.3 * a, -0.3 * a, 0, 0, 0], stress, peeq, 293.0, dt
            )
            stress, peeq = s.tolist(), p
            traj.append((s, p, vm))
        return traj

    traj64, traj32 = history(m64, ti.f64), history(m32, ti.f32)
    # Tolerances scale with the peak flow stress: a per-step VM scale is ~0 at reversals.
    stress_scale = max(max(abs(vm) for _, _, vm in traj64), 1.0)
    for i, ((s64, p64, vm64), (s32, p32, vm32)) in enumerate(zip(traj64, traj32)):
        assert np.all(np.isfinite(s32)), i
        np.testing.assert_allclose(s32, s64, rtol=1e-5, atol=5e-5 * stress_scale, err_msg=str(i))
        assert abs(vm32 - vm64) <= 1e-4 * stress_scale, i
        assert abs(p32 - p64) <= 3e-5 * abs(p64) + 5e-7, i
    assert traj32[-1][1] > 0.0


def test_f32_local_newton_converges(taichi_cpu):
    m32 = _build_model(_MATERIAL, ti.f32)
    for edot in (1.0, 1000.0):
        for T in (293.0, 800.0):
            m32.reset_failed_flag()
            _s, _p, vm = _stress_update(
                m32,
                ti.f32,
                [0.01, -0.003, -0.003, 0, 0, 0],
                [9.0e8, 0, 0, 0, 0, 0],
                0.0,
                T,
                0.01 / edot,
            )
            assert int(m32.simulation_failed_flag[None]) == 0, (edot, T)
            assert np.isfinite(vm)


@pytest.mark.parametrize("ti_type", [ti.f32, ti.f64])
def test_struct_carriers_follow_working_precision(taichi_cpu, ti_type):
    model = _build_model(_MATERIAL, ti_type)
    assert model.float_ti == ti_type
    assert model.SUInput.members["stress"].dtype == ti_type
    assert model.SUOutput.members["stress"].dtype == ti_type


def test_f64_update_is_bitwise_deterministic(taichi_cpu):
    m64 = _build_model(_MATERIAL, ti.f64)
    args = ([1e-3, -3e-4, -3e-4, 0, 0, 0], [9.0e8, 0, 0, 0, 0, 0], 0.0, 293.0, 1e-4)
    s_a, p_a, vm_a = _stress_update(m64, ti.f64, *args)
    s_b, p_b, vm_b = _stress_update(m64, ti.f64, *args)
    np.testing.assert_array_equal(s_a, s_b)
    assert p_a == p_b and vm_a == vm_b
    # Sy(0) = 350 MPa; about 3e-4 plastic strain lands near 360-380 MPa.
    assert 3e8 < vm_a < 6e8
