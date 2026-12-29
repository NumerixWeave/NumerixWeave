# SPDX-License-Identifier: MIT
import taichi as ti


@ti.data_oriented
class DoubleVoceRadius:
    @ti.func
    def radius(self, p, row):
        # row[0]: sigma0
        # row[1]: Q1
        # row[2]: b1
        # row[3]: Q2
        # row[4]: b2
        fast = ti.exp(-row[2] * p)
        slow = ti.exp(-row[4] * p)
        R = row[0] + row[1] * (ti.f64(1.0) - fast) + row[3] * (ti.f64(1.0) - slow)
        dR = row[1] * row[2] * fast + row[3] * row[4] * slow
        return R, dR
