"""``MechBase.get_rotation_J`` integrates a constant spin into the expected rotation."""

import gc
import math

import taichi as ti

from ticonstit.MechBase import MechBase


def test_get_rotation_J_integrates_unit_spin_about_z():
    gc.collect()
    ti.init(arch=ti.cpu)
    mb = MechBase(ti_type=ti.f64)

    @ti.kernel
    def kernel_run(dt: float) -> ti.types.matrix(3, 3, float):
        F = ti.Matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        # L = Fd F^-1 = Fd; its skew part W has axial vector w = (0, 0, 1)
        Fd = ti.Matrix([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        _D, _W, R = mb.get_rotation_J(F, Fd, dt)
        return R

    R = kernel_run(1.0)
    c, s = math.cos(1.0), math.sin(1.0)
    assert abs(R[0, 0] - c) < 1e-5
    assert abs(R[0, 1] + s) < 1e-5
    assert abs(R[1, 0] - s) < 1e-5
    assert abs(R[1, 1] - c) < 1e-5
    assert abs(R[2, 2] - 1.0) < 1e-5
