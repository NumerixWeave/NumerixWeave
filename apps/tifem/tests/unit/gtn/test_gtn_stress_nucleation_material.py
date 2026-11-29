"""A classical GTN material card with ``GTN.stress_nucleation`` builds a stress-nucleating law."""

from __future__ import annotations

import pytest

from tifem.Sim_managers.config.schema import MaterialConfig
from tifem.Sim_managers.factories.material_factory import MaterialFactory


def _card(stress_nucleation):
    gtn = {"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25, "f_N": 0.04}
    if stress_nucleation is not None:
        gtn["stress_nucleation"] = stress_nucleation
    return MaterialConfig(
        id=0,
        regions=[0],
        type="VoceHardening",
        Elastic={"E": 210.0e9, "nu": 0.3, "rho": 7800.0},
        Plastic={
            "sigma0": 400.0e6,
            "Q_inf": 200.0e6,
            "b": 10.0,
            "m": 0.0,
            "edot0": 1.0,
            "alpha": 0.0,
            "T_ref": 293.0,
        },
        Thermal={"thermal_expansion": 0.0, "specific_heat": 460.0, "QT_factor": 0.0},
        GTN=gtn,
    )


pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime")


def test_enabled_block_reaches_the_classical_law():
    block = {"enabled": True, "f_N": 0.02, "s_N": 5.0e7, "sig_N": 8.0e8}
    model = MaterialFactory.create([_card(block)])[0]
    assert model.stress_nucleation is True
    assert (model._nuc_f_N_stress, model._nuc_s_N_stress, model._nuc_sig_N) == (0.02, 5.0e7, 8.0e8)
    # The single palette group carries the same stress law.
    names = ("sig_N", "f_N_stress", "s_N_stress")
    from ticonstit.GTN_Uni import _GTN_PARAM_NAMES

    row = model._gtn_param_field.to_numpy()[0]
    assert [row[_GTN_PARAM_NAMES.index(n)] for n in names] == [8.0e8, 0.02, 5.0e7]


@pytest.mark.parametrize("block", [None, {"enabled": False}])
def test_absent_or_disabled_block_keeps_strain_nucleation_only(block):
    model = MaterialFactory.create([_card(block)])[0]
    assert model.stress_nucleation is False
