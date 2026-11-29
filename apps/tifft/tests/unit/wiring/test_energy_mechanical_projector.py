"""Driver-facing checks for the variational symmetric-strain projector."""

# No postponed annotations: Taichi kernel annotations must stay concrete.

import numpy as np
import pytest
import taichi as ti

from tifft.domains import MaterialDomainManager
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import BulkShearElasticParams, MaterialConfig
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.Sim_managers.wiring.energy_mechanical_projector import (
    SymmetricCompatibleProjector,
)
from tifft.SimManager.SimData import SimData

_DIMS = (3, 3, 3)


def _sim_data(dims, dtype, freq, nyquist) -> SimData:
    config = MaterialConfig(
        id=0,
        type="Elastic",
        Elastic=BulkShearElasticParams(K=17.3e3, G=8.0e3),
    )
    materials = MaterialFactory.create([config], ti_type=dtype)
    phases = np.zeros(dims, dtype=np.int32)
    manager = MaterialDomainManager(phases=phases, materials=[config])
    manager.build_domains()
    manager.build_pff_dof_map()
    manager.build_plastic_dof_map()
    return SimData(
        steps=1,
        dx=0.5,
        ndim=3,
        dims=dims,
        Solver="Implicit_Stag",
        domain_manager=manager,
        materials=materials,
        GOps=GOps(
            dims,
            1,
            0.5,
            freq=freq,
            ndim=3,
            default_fp=dtype,
            nyquist=nyquist,
        ),
        output_folder="/tmp/tifft_energy_projector",
        sim_name="energy-projector",
        delete_files=True,
        default_fp=dtype,
    )


@pytest.mark.parametrize(
    ("dims", "dtype", "freq", "nyquist", "tolerance"),
    (
        ((3, 3, 3), ti.f64, "Standard", "component", 2.0e-11),
        ((4, 4, 4), ti.f32, "Rotated", "native", 2.0e-3),
    ),
)
def test_live_symmetric_projector_is_idempotent_self_adjoint_and_zero_mean(
    dims,
    dtype,
    freq,
    nyquist,
    tolerance,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sd = _sim_data(dims, dtype, freq, nyquist)
    projector = SymmetricCompatibleProjector(sd)
    x = ti.Matrix.field(3, 3, dtype, shape=dims)
    y = ti.Matrix.field(3, 3, dtype, shape=dims)
    px = ti.Matrix.field(3, 3, dtype, shape=dims)
    ppx = ti.Matrix.field(3, 3, dtype, shape=dims)
    py = ti.Matrix.field(3, 3, dtype, shape=dims)
    max_error = ti.field(dtype, shape=())
    max_skew = ti.field(dtype, shape=())
    sum_px = ti.Matrix.field(3, 3, dtype, shape=())
    pair_left = ti.field(dtype, shape=())
    pair_right = ti.field(dtype, shape=())

    @ti.kernel
    def fill():
        for index in ti.grouped(x):
            i, j, k = index
            x[index] = ti.Matrix(
                [
                    [1.0 + i, 0.2 * (j + 1), -0.1 * k],
                    [0.2 * (j + 1), -0.4 + j, 0.15 * (i + k)],
                    [-0.1 * k, 0.15 * (i + k), 0.3 + k],
                ],
                dt=dtype,
            )
            y[index] = ti.Matrix(
                [
                    [-0.5 + k, 0.1 * i, 0.25 * (j + 1)],
                    [0.1 * i, 0.7 - i, -0.2 * k],
                    [0.25 * (j + 1), -0.2 * k, 0.4 + j],
                ],
                dt=dtype,
            )

    @ti.kernel
    def diagnostics():
        max_error[None] = 0.0
        max_skew[None] = 0.0
        sum_px[None] = ti.Matrix.zero(dtype, 3, 3)
        pair_left[None] = 0.0
        pair_right[None] = 0.0
        ti.loop_config(serialize=True)
        for index in ti.grouped(x):
            for a, b in ti.static(ti.ndrange(3, 3)):
                max_error[None] = ti.max(
                    max_error[None], ti.abs(ppx[index][a, b] - px[index][a, b])
                )
                max_skew[None] = ti.max(max_skew[None], ti.abs(px[index][a, b] - px[index][b, a]))
                pair_left[None] += px[index][a, b] * y[index][a, b]
                pair_right[None] += x[index][a, b] * py[index][a, b]
            sum_px[None] += px[index]

    fill()

    def fail_transfer(*_args, **_kwargs):
        raise AssertionError("projector attempted a full-field Taichi host transfer")

    monkeypatch.setattr(type(x), "to_numpy", fail_transfer)
    monkeypatch.setattr(type(x), "from_numpy", fail_transfer)
    projector.project(px, x)
    projector.project(ppx, px)
    projector.project(py, y)
    diagnostics()

    assert float(max_error[None]) < tolerance
    assert float(max_skew[None]) < tolerance
    assert abs(float(pair_left[None] - pair_right[None])) < tolerance * np.prod(dims)
    assert float(sum_px[None].norm()) < tolerance * np.prod(dims)
