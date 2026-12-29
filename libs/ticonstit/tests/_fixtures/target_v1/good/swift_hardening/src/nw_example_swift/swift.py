# SPDX-License-Identifier: MIT
import taichi as ti


@ti.data_oriented
class SwiftRadius:
    @ti.func
    def radius(self, p, row):
        base = p + row[3]
        power = base ** row[2]
        R = row[0] + row[1] * (power - row[3] ** row[2])
        dR = row[1] * row[2] * power / base
        return R, dR
