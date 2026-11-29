"""Shared setup for the rate-form thermal-eigenstrain route tests.

A power-law card with a yield stress far above the thermal stress, so the return map stays
elastic and the reference is closed form. ``rate_form_config`` builds a bar config whose temperature is
prescribed on every node and ramps ``T_START -> T_END`` over two steps; ``check`` compares a
stress array with a closed-form value to ``RTOL``.
"""

from __future__ import annotations

import numpy as np

from _helpers import eigenstrain_block as eb

ALPHA, T_START, T_END = 1.2e-5, 300.0, 400.0
THETA = ALPHA * (T_END - T_START)
SCALE = eb.E_PA * THETA
RTOL = 1e-10
POWER_LAW = {
    "sigma0": 5.0e10,
    "eps0": 1.0e-3,
    "n": 0.3,
    "edot0": 1.0,
    "m": 0.02,
    "k": 1.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
}


def card(**kw):
    out = eb.card(0, kind="PowerLawModel", plastic=dict(POWER_LAW), t_sf=T_START, **kw)
    out["Thermal"]["QT_factor"] = 0.0
    return out


def rate_form_config(tmp_path, case, formulation, **card_kw):
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh = eb.write_bar(tmp_path / "bar.inp", (0, 0))
    return eb.bar_config(
        mesh,
        tmp_path / "out",
        [card(**card_kw)],
        eb.dirichlet(case, 2),
        t0=T_START,
        formulation=formulation,
        steps=2,
        temperature_ramp=(T_START, T_END),
    )


def check(stress, expected):
    expected = np.broadcast_to(np.asarray(expected, dtype=float), stress.shape)
    np.testing.assert_allclose(stress, expected, rtol=RTOL, atol=RTOL * SCALE)
