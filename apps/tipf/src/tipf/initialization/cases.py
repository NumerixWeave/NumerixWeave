import taichi as ti


@ti.data_oriented
class InitialConditionRegistry:
    def __init__(self, eps, grid_size):
        self.eps = eps
        self.grid_size = grid_size

    @ti.func
    def CASE_1(self, phis, c, c_i_eq, I):
        #  CASE 1: 2 phases liquid layer in solid
        eps = self.eps
        grid_size = self.grid_size
        length_x = grid_size[0] - 1
        length_y = grid_size[1] - 1

        phis[1] = 0.0

        phis[2] = (
            0.5
            * (1 + ti.math.tanh((1.5 / eps) * (I[1] - ((4.5 / 10) * length_y))))
            * 0.5
            * (1 - ti.math.tanh((1.5 / eps) * (I[1] - ((5.5 / 10) * length_y))))
            * 0.5
            * (1 - ti.math.tanh((1.5 / eps) * (I[0] - ((95 / 100) * length_x))))
        )

        phis[0] = 1.0 - (phis[1] + phis[2])

        c[0] = ((c_i_eq[2, 0] + 0.002) - (c_i_eq[0, 0] - 0.001)) * (phis[2]) + (
            c_i_eq[0, 0] - 0.001
        )

        return phis[0], phis[1], phis[2], c[0]

    @ti.func
    def CASE_2(self, phis, c, c_i_eq, I):
        #  CASE 2: 3 phases liquid layer in GB
        eps = self.eps
        grid_size = self.grid_size
        length_x = grid_size[0] - 1
        length_y = grid_size[1] - 1

        phis[0] = (
            0.5
            * (1 + ti.math.tanh((1.5 / eps) * (I[1] - ((5.5 / 10) * length_y))))
            * 0.5
            * (1 - ti.math.tanh((1.5 / eps) * (I[0] - ((95 / 100) * length_x))))
        ) + (
            0.5
            * (1 + ti.math.tanh((1.5 / eps) * (I[1] - (length_y / 2))))
            * 0.5
            * (1 + ti.math.tanh((1.5 / eps) * (I[0] - ((95 / 100) * length_x))))
        )

        phis[1] = (
            0.5
            * (1 - ti.math.tanh((1.5 / eps) * (I[1] - ((4.5 / 10) * length_y))))
            * 0.5
            * (1 - ti.math.tanh((1.5 / eps) * (I[0] - ((95 / 100) * length_x))))
        ) + (
            0.5
            * (1 - ti.math.tanh((1.5 / eps) * (I[1] - (length_y / 2))))
            * 0.5
            * (1 + ti.math.tanh((1.5 / eps) * (I[0] - ((95 / 100) * length_x))))
        )

        phis[2] = 1.0 - (phis[0] + phis[1])

        c[0] = ((c_i_eq[2, 0] + 0.002) - (c_i_eq[0, 0] - 0.001)) * (phis[2]) + (
            c_i_eq[0, 0] - 0.001
        )

        return phis[0], phis[1], phis[2], c[0]

    @ti.func
    def CASE_3(self, phis, c, c_i_eq, I):
        #  CASE 3: 2 phases liquid layer in solid with liquid reservoir
        eps = self.eps
        grid_size = self.grid_size
        length_x = grid_size[0] - 1
        length_y = grid_size[1] - 1

        phis[0] = (
            (
                0.5
                * (1 + ti.math.tanh((1.5 / eps) * (I[1] - ((5.5 / 10) * length_y))))
                * 0.5
                * (1 + ti.math.tanh((1.5 / eps) * (I[0] - ((15 / 250) * length_x))))
                * 0.5
                * (1 - ti.math.tanh((1.5 / eps) * (I[0] - ((95 / 100) * length_x))))
            )
            + (
                0.5
                * (1 - ti.math.tanh((1.5 / eps) * (I[1] - ((4.5 / 10) * length_y))))
                * 0.5
                * (1 + ti.math.tanh((1.5 / eps) * (I[0] - ((15 / 250) * length_x))))
                * 0.5
                * (1 - ti.math.tanh((1.5 / eps) * (I[0] - ((95 / 100) * length_x))))
            )
            + (0.5 * (1 + ti.math.tanh((1.5 / eps) * (I[0] - ((95 / 100) * length_x)))))
        )

        phis[1] = 0.0

        phis[2] = 1.0 - (phis[0] + phis[1])

        c[0] = ((c_i_eq[2, 0] + 0.002) - (c_i_eq[0, 0] - 0.001)) * (phis[2]) + (
            c_i_eq[0, 0] - 0.001
        )

        return phis[0], phis[1], phis[2], c[0]

    @ti.func
    def CASE_4(self, phis, c, c_i_eq, I):
        #  CASE 4: 3 phases liquid layer in GB with liquid reservoir
        eps = self.eps
        grid_size = self.grid_size
        length_x = grid_size[0] - 1
        length_y = grid_size[1] - 1

        phis[0] = 0.5 * (1 - ti.math.tanh((1.5 / eps) * (I[0] - ((95 / 100) * length_x)))) * 0.5 * (
            1 + ti.math.tanh((1.5 / eps) * (I[0] - ((15 / 250) * length_x)))
        ) * 0.5 * (1 + ti.math.tanh((1.5 / eps) * (I[1] - ((5.5 / 10) * length_y)))) + (
            0.5
            * (1 + ti.math.tanh((1.5 / eps) * (I[1] - (length_y / 2))))
            * 0.5
            * (1 + ti.math.tanh((1.5 / eps) * (I[0] - ((95 / 100) * length_x))))
        )

        phis[1] = 0.5 * (1 - ti.math.tanh((1.5 / eps) * (I[0] - ((95 / 100) * length_x)))) * 0.5 * (
            1 + ti.math.tanh((1.5 / eps) * (I[0] - ((15 / 250) * length_x)))
        ) * 0.5 * (1 - ti.math.tanh((1.5 / eps) * (I[1] - ((4.5 / 10) * length_y)))) + (
            0.5
            * (1 - ti.math.tanh((1.5 / eps) * (I[1] - (length_y / 2))))
            * 0.5
            * (1 + ti.math.tanh((1.5 / eps) * (I[0] - ((95 / 100) * length_x))))
        )

        phis[2] = 1.0 - (phis[0] + phis[1])

        c[0] = ((c_i_eq[2, 0] + 0.002) - (c_i_eq[0, 0] - 0.001)) * (phis[2]) + (
            c_i_eq[0, 0] - 0.001
        )

        return phis[0], phis[1], phis[2], c[0]

    @ti.func
    def CASE_5(self, phis, c, c_i_eq, I):
        #  CASE 5: 3 phases grooving
        eps = self.eps
        grid_size = self.grid_size
        length_x = grid_size[0] - 1
        length_y = grid_size[1] - 1

        phis[0] = (
            0.5
            * (1 + ti.math.tanh((1.5 / eps) * (I[0] - ((50 / 250) * length_x))))
            * 0.5
            * (1 + ti.math.tanh((1.5 / eps) * (I[1] - (length_y / 2))))
        )

        phis[1] = (
            0.5
            * (1 + ti.math.tanh((1.5 / eps) * (I[0] - ((50 / 250) * length_x))))
            * 0.5
            * (1 - ti.math.tanh((1.5 / eps) * (I[1] - (length_y / 2))))
        )

        phis[2] = 1.0 - (phis[0] + phis[1])

        c[0] = ((c_i_eq[2, 0] + 0.002) - (c_i_eq[0, 0] - 0.001)) * (phis[2]) + (
            c_i_eq[0, 0] - 0.001
        )

        return phis[0], phis[1], phis[2], c[0]

    @ti.func
    def CASE_6(self, phis, c, c_i_eq, I):
        # CASE 6: circle
        eps = self.eps
        grid_size = self.grid_size
        length_x = grid_size[0] - 1
        length_y = grid_size[1] - 1

        phis[0] = 1 - (
            0.5
            * (
                1
                - ti.math.tanh(
                    0.05
                    * (1.5 / eps)
                    * (
                        ti.pow((I[0] - (length_x / 2)), 2)
                        + ti.pow((I[1] - (length_y / 2)), 2)
                        - ti.pow(20, 2)
                    )
                )
            )
        )

        phis[1] = 0.0

        phis[2] = 1.0 - (phis[0] + phis[1])

        c[0] = ((c_i_eq[2, 0] + 0.002) - (c_i_eq[0, 0] - 0.001)) * (phis[2]) + (
            c_i_eq[0, 0] - 0.001
        )

        return phis[0], phis[1], phis[2], c[0]

    @ti.func
    def CASE_7(self, phis, c, c_i_eq, I):
        # CASE 7: square
        eps = self.eps
        grid_size = self.grid_size
        length_x = grid_size[0] - 1
        length_y = grid_size[1] - 1

        phis[0] = 1 - (
            0.5
            * (1 - ti.math.tanh((1.5 / eps) * (I[0] - ((35 / 50) * length_x))))
            * 0.5
            * (1 + ti.math.tanh((1.5 / eps) * (I[0] - ((15 / 50) * length_x))))
            * 0.5
            * (1 - ti.math.tanh((1.5 / eps) * (I[1] - ((35 / 50) * length_y))))
            * 0.5
            * (1 + ti.math.tanh((1.5 / eps) * (I[1] - ((15 / 50) * length_y))))
        )

        phis[1] = 0.0

        phis[2] = 1.0 - (phis[0] + phis[1])

        c[0] = ((c_i_eq[2, 0] + 0.002) - (c_i_eq[0, 0] - 0.001)) * (phis[2]) + (
            c_i_eq[0, 0] - 0.001
        )

        return phis[0], phis[1], phis[2], c[0]

    @ti.func
    def CASE_8(self, phis, c, c_i_eq, I):
        # CASE 8: rectangle
        eps = self.eps
        grid_size = self.grid_size
        length_x = grid_size[0] - 1
        length_y = grid_size[1] - 1

        phis[0] = 1 - (
            0.5
            * (1 - ti.math.tanh((1.5 / eps) * (I[0] - ((95 / 100) * length_x))))
            * 0.5
            * (1 + ti.math.tanh((1.5 / eps) * (I[0] - ((20 / 250) * length_x))))
            * 0.5
            * (1 - ti.math.tanh((1.5 / eps) * (I[1] - ((5.5 / 10) * length_y))))
            * 0.5
            * (1 + ti.math.tanh((1.5 / eps) * (I[1] - ((4.5 / 10) * length_y))))
        )

        phis[1] = 0.0

        phis[2] = 1.0 - (phis[0] + phis[1])

        c[0] = ((c_i_eq[2, 0] + 0.002) - (c_i_eq[0, 0] - 0.001)) * (phis[2]) + (
            c_i_eq[0, 0] - 0.001
        )

        return phis[0], phis[1], phis[2], c[0]

    @ti.func
    def CASE_9(self, phis, c, c_i_eq, I):
        # CASE 9: Two circles
        eps = self.eps
        grid_size = self.grid_size
        length_x = grid_size[0] - 1
        length_y = grid_size[1] - 1

        phis[0] = 0.5 * (
            1
            - ti.math.tanh(
                0.1
                * (1.5 / eps)
                * (
                    ti.pow((I[0] - (length_x / 4)), 2)
                    + ti.pow((I[1] - (length_y / 2)), 2)
                    - ti.pow(5, 2)
                )
            )
        )

        phis[1] = 0.5 * (
            1
            - ti.math.tanh(
                0.1
                * (1.5 / eps)
                * (
                    ti.pow((I[0] - (3 * length_x / 4)), 2)
                    + ti.pow((I[1] - (length_y / 2)), 2)
                    - ti.pow(5, 2)
                )
            )
        )

        phis[2] = 1.0 - (phis[0] + phis[1])

        c[0] = ((c_i_eq[2, 0] + 0.002) - (c_i_eq[0, 0] - 0.001)) * (phis[2]) + (
            c_i_eq[0, 0] - 0.001
        )

        return phis[0], phis[1], phis[2], c[0]
