"""Generated-law cards on the grouped per-material rate-form routes.

A three-element column with every node prescribed (``_helpers.generated_law_column``) is owned
by two clearly different cards, interleaved ``(7, 101, 7)``: a generated-law card with a typed
card, or two generated-law cards. Each element of the grouped run must match the one-card run
of its owner (rtol 1e-10 on the scaled history). The two owners differ in every hardening,
rate, thermal and elastic parameter, and the test asserts that swapping them would change
PEEQ, stress and temperature by more than 1e-3 of their scale (the measured margins are
recorded as test properties).
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers.generated_law_column import OWNER_HISTORY, owner_history, prescribed_column

from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_SWIFT_VOCE = {
    "type": "SwiftVoce",
    "Elastic": {"E": 2.0e5, "nu": 0.3},
    "Physical": {"rho": 5000.0, "cp": 0.05, "taylor_quinney": 0.9},
    "Plastic": {
        "sigma0": 160.0,
        "Q_inf": 120.0,
        "b": 60.0,
        "K": 300.0,
        "n": 0.5,
        "p0": 1.0e-3,
        "edot0": 1.0,
        "m": 0.02,
        "alpha": 2.0e-3,
        "T_ref": 250.0,
    },
}
_ZERILLI_ARMSTRONG = {
    "type": "ZerilliArmstrong",
    "Elastic": {"E": 2.6e5, "nu": 0.25},
    "Physical": {"rho": 6500.0, "cp": 0.06, "taylor_quinney": 0.8},
    "Plastic": {
        "C0": 90.0,
        "C1": 250.0,
        "C2": 0.0,
        "C3": 2.0e-3,
        "C4": 0.0,
        "C5": 900.0,
        "n": 1.0,
    },
}
_JOHNSON_COOK_GENERATED = {
    "type": "JohnsonCookGenerated",
    "Elastic": {"E": 3.1e5, "nu": 0.22},
    "Physical": {"rho": 8000.0, "cp": 0.08, "taylor_quinney": 0.6},
    "Plastic": {
        "A": 260.0,
        "B": 150.0,
        "n_JC": 0.25,
        "C_JC": 0.05,
        "m_JC": 0.6,
        "T_ref": 200.0,
        "T_melt": 1600.0,
        "edot_ref": 0.5,
    },
}
_JOHNSON_COOK = {
    "type": "JohnsonCook",
    "Elastic": {"E": 3.1e5, "nu": 0.22},
    "Physical": {"rho": 8000.0, "cp": 0.08, "taylor_quinney": 0.6},
    "Plastic": {
        "A": 260.0,
        "B": 150.0,
        "n": 0.25,
        "C": 0.05,
        "m": 0.6,
        "edot0": 0.5,
        "T_ref": 200.0,
        "T_melt": 1600.0,
    },
}
_POWER_LAW = {
    "type": "PowerLawModel",
    "Elastic": {"E": 3.1e5, "nu": 0.22},
    "Physical": {"rho": 8000.0, "cp": 0.08, "taylor_quinney": 0.6},
    "Plastic": {
        "sigma0": 300.0,
        "eps0": 2e-3,
        "n": 0.15,
        "edot0": 1e-3,
        "m": 0.05,
        "k": 0.1,
        "T_melt": 1600.0,
    },
}


@pytest.mark.parametrize(
    ("analysis", "formulation", "first", "second"),
    [
        ("explicit_dynamic", "small_strain", _SWIFT_VOCE, _JOHNSON_COOK),
        ("explicit_dynamic", "total_lagrangian", _ZERILLI_ARMSTRONG, _JOHNSON_COOK_GENERATED),
        ("quasi_static", "small_strain", _SWIFT_VOCE, _POWER_LAW),
    ],
    ids=["explicit_swift_voce_with_johnson_cook", "explicit_tl_two_generated", "qs_swift_voce"],
)
def test_grouped_elements_match_their_owner_card(
    tmp_path, record_property, analysis, formulation, first, second
):
    owners = (7, 101, 7)
    grouped = prescribed_column(
        tmp_path / "grouped", {7: first, 101: second}, owners, formulation, analysis
    )
    assert isinstance(grouped.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    observed = owner_history(grouped)
    singles = {}
    for owner, card in ((7, first), (101, second)):
        single = prescribed_column(
            tmp_path / f"single_{owner}", {7: card}, (7, 7, 7), formulation, analysis
        )
        assert not isinstance(
            single.components.fe_operators["mechanical"], GroupedMechanicalOperator
        )
        singles[owner] = owner_history(single)
    for name in OWNER_HISTORY:
        soft, hard = singles[7][name], singles[101][name]
        scale = max(np.abs(soft).max(), np.abs(hard).max(), 1e-30)
        margin = float(np.abs(soft - hard).max() / scale)
        record_property(f"swap_margin_{name}", margin)
        if name in ("PEEQ", "Stress", "El_Temp"):
            assert margin > 1e-3, name
        expected = np.stack([singles[owner][name][e] for e, owner in enumerate(owners)])
        np.testing.assert_allclose(
            observed[name] / scale, expected / scale, rtol=0, atol=1e-10, err_msg=name
        )
    assert np.all(observed["PEEQ"] > 0) and np.all(observed["El_Temp"] > 0)
