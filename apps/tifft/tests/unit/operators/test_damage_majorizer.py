"""Majorization on disconnected anisotropic fiber domains."""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from tifft.Operators.compact_fd_neumann import build_compact_fd_neumann
from tifft.Sim_managers.config.schema import PhiSolverConfig
from tifft.Sim_managers.wiring.damage_majorizer import DamageMajorizer

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_compact_metric_bounds_operator_and_refreshes(dtype):
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=dtype, **_TI_CACHE)
    active = np.zeros((6, 5, 4), dtype=bool)
    active[:2, :2, :2] = True
    active[4, 3, :3] = True
    grad = build_compact_fd_neumann(
        active,
        spacing=(0.5, 0.25, 1.0),
        periodic=(True, True, True),
        q=np.geomspace(1e-2, 1e2, active.sum()),
    )
    n = grad.ndof
    mass = ti.field(dtype, shape=n)
    phi = ti.field(dtype, shape=n)
    builder = DamageMajorizer(phi)

    @ti.kernel
    def mass_apply(out: ti.template(), x: ti.template()):
        for i in range(n):
            out[i] = mass[i] * x[i]

    def apply(out, x):
        mass_apply(out, x)
        grad.apply_add(out, x)

    G = grad.dense()
    beta = np.max(np.sum(abs(G), axis=1))
    for values in (np.geomspace(1, 1e7, n), np.geomspace(10, 1e4, n)[::-1].copy()):
        mass.from_numpy(values)
        P = builder.build(apply, 1.05 * (values.max() + beta), 1.05).to_numpy()
        # Numerical PSD check includes disconnected components and anisotropic spacing.
        assert np.linalg.eigvalsh(np.diag(P - mass.to_numpy()) - G).min() >= -1e-7
        cushion = 1.05 * (values.max() + beta) * (1e-6 if dtype == ti.f32 else 1e-14)
        np.testing.assert_allclose(
            P, 1.05 * (mass.to_numpy() + beta + cushion), rtol=2e-5 if dtype == ti.f32 else 1e-8
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "overrides", [{"type": "pdas_cg"}, {"lipschitz_mode": "power"}, {"stop_units": "step"}]
)
def test_metric_policy_rejects_incompatible_settings(overrides):
    args = {
        "type": "fista",
        "lipschitz_mode": "analytic",
        "stop_units": "gradient",
        "diagonal_preconditioner": True,
    }
    args.update(overrides)
    with pytest.raises(ValueError):
        PhiSolverConfig(**args)
