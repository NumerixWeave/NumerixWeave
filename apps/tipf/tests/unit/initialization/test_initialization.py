"""InitialConditionRegistry CASE_* setters produce bounded phase fields that sum to one."""

import numpy as np
import pytest


def _run_case(case: str, grid_size=(50, 20), eps: float = 4.0):
    import taichi as ti

    from tipf.initialization.cases import InitialConditionRegistry

    init = InitialConditionRegistry(eps, grid_size)
    setter = getattr(init, case)
    phis_out = ti.Vector.field(3, dtype=ti.f64, shape=grid_size)
    c_out = ti.field(dtype=ti.f64, shape=grid_size)

    @ti.kernel
    def run():
        for i, j in phis_out:
            phis = ti.Vector([0.0, 0.0, 0.0])
            c = ti.Vector([0.0])
            c_i_eq = ti.Matrix([[0.01], [0.01], [0.05]])
            p0, p1, p2, cc = setter(phis, c, c_i_eq, ti.Vector([i, j]))
            phis_out[i, j] = ti.Vector([p0, p1, p2])
            c_out[i, j] = cc

    run()
    return phis_out.to_numpy(), c_out.to_numpy()


@pytest.mark.taichi
@pytest.mark.parametrize("case", ["CASE_1", "CASE_2"])
def test_case_is_a_bounded_partition_of_unity(skip_if_no_taichi, taichi_initialized, case):
    phis, _ = _run_case(case)
    assert np.allclose(phis.sum(axis=-1), 1.0, atol=1e-12)
    assert phis.min() >= -1e-12
    assert phis.max() <= 1.0 + 1e-12


@pytest.mark.taichi
def test_case_1_concentration_is_a_mole_fraction(skip_if_no_taichi, taichi_initialized):
    _, c = _run_case("CASE_1")
    assert c.min() >= -0.01
    assert c.max() <= 1.0
