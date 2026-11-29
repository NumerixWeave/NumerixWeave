"""Closed-form stresses of thermal eigenstrain on the rate-form plastic integrator.

Small strain and corotational TL, power-law card with a yield stress far above the thermal
stress, so the return map stays elastic. The temperature is prescribed on every node and
ramps ``300 -> 400 K`` over two steps; the card is stress-free at 300 K, the initial
temperature. The return map receives ``D - alpha (T - T_c) I / dt`` with ``T_c`` the committed
per-point start temperature ``EigTemp0``, so after the ramp: free expansion has zero stress, the clamped bar ``sigma = -3 K alpha dT I`` and the
uniaxially clamped bar ``sigma_xx = -E alpha dT``. Rotated orthotropic expansion runs on small
strain (fixed material frame) against ``-C : (R diag(alpha_i dT) R^T)``; the corotational route's
orthotropic expansion is covered in ``test_eigenstrain_corotational_orthotropic.py``. The EOS
card and the tangent check are in ``test_eigenstrain_rate_form_eos_and_tangent.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb
from _helpers.eigenstrain_rate_form import (
    T_END,
    T_START,
    THETA,
    check,
    rate_form_config,
)

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
@pytest.mark.parametrize("case", ["free", "clamped", "uniaxial"])
def test_rate_form_thermal_eigenstrain(tmp_path, case, formulation):
    mgr = eb.run(rate_form_config(tmp_path, case, formulation))
    np.testing.assert_allclose(mgr.fields.to_original_numpy("T_GP"), T_END, rtol=1e-12)
    stress = mgr.fields.to_original_numpy("Stress")
    if case == "free":
        check(stress, 0.0)
    elif case == "clamped":
        p = -3.0 * eb.BULK * THETA
        check(stress, [p, p, p, 0.0, 0.0, 0.0])
    else:
        check(stress, [-eb.E_PA * THETA, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.all(mgr.fields.to_original_numpy("PEEQ") == 0.0)


def test_rate_form_rotated_orthotropic_small_strain(tmp_path):
    from ticonstit.orientation import R_from_euler_xyz

    alphas = (1.0e-5, 2.5e-5, -4.0e-6)
    euler = (0.37, -1.1, 2.3)
    mgr = eb.run(
        rate_form_config(
            tmp_path,
            "clamped",
            "small_strain",
            principal=alphas,
            orientation=eb.rotated_orientation(*euler),
        )
    )
    R = R_from_euler_xyz(*euler)
    eps_star = R @ np.diag(np.asarray(alphas) * (T_END - T_START)) @ R.T
    ref = -eb.isotropic_c6() @ eb.voigt(eps_star)
    check(mgr.fields.to_original_numpy("Stress"), ref)
