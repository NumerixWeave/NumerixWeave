"""Configurations that cannot apply ``physics.mechanics.eigenstrains`` fail at build time.

Each case would otherwise drop or misapply the eigenstrain:

- a partial thermal support (thermal PDE on some cards only): the mechanics reads the
  temperature through the full-mesh connectivity. With the mechanics on, the domain-restricted
  thermal envelope refuses the support before the eigenstrain check, so either refusal counts;
- one-point HEX8 hourglass control on the rate-form plastic route (thermal PDE off, so the
  adiabatic temperature would drive): the stabilisation is not eigenstrain-corrected;
- ``Elastic.model: field`` (per-point stiffness) under Total Lagrangian.
"""

from __future__ import annotations

import pytest
from _helpers import eigenstrain_block as eb

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

ELASTIC_POWER_LAW = {
    "sigma0": 5.0e10,
    "eps0": 1.0e-3,
    "n": 0.3,
    "edot0": 1.0,
    "m": 0.02,
    "k": 1.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
}


# The per-point stiffness of the small-strain test in test_eigenstrain_elastic_variants.py.
C_FIELD = [
    [200.0e9, 40.0e9, 35.0e9, 4.0e9, 0.0, 0.0],
    [40.0e9, 180.0e9, 38.0e9, 0.0, 0.0, 0.0],
    [35.0e9, 38.0e9, 160.0e9, 0.0, 0.0, 0.0],
    [4.0e9, 0.0, 0.0, 60.0e9, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 55.0e9, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 50.0e9],
]


def _refused(raw, match, errors=(NotImplementedError, RuntimeError)):
    with pytest.raises(errors, match=match):
        eb.build(raw)


def _plastic_card(mid=0, **kw):
    card = eb.card(mid, kind="PowerLawModel", plastic=dict(ELASTIC_POWER_LAW), **kw)
    card["Thermal"]["QT_factor"] = 0.0
    return card


def test_partial_thermal_support_is_refused(tmp_path):
    """Refused before the eigenstrain check: no mechanical route takes a partial support."""
    owners = (7, 101)
    mesh = eb.write_bar(tmp_path / "bar.inp", owners)
    inert = eb.card(101, alpha=0.0, t_sf=None, young=1.1e11)
    inert["Thermal"] = {"enabled": False}
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [eb.card(7), inert],
        eb.dirichlet("clamped", len(owners)),
        t0=350.0,
    )
    _refused(
        raw,
        r"partial thermal support|Thermal.enabled=False requires domain-restricted thermal",
        errors=(NotImplementedError, RuntimeError, ValueError),
    )


def test_hourglass_control_on_the_adiabatic_rate_form_route_is_refused(tmp_path):
    mesh = eb.write_bar(tmp_path / "bar.inp", (0, 0))
    raw = eb.bar_config(
        mesh, tmp_path / "out", [_plastic_card()], eb.dirichlet("clamped", 2), t0=350.0
    )
    raw["physics"]["thermal"] = {"enabled": False, "initial_temperature": 350.0}
    raw["solver"].pop("thermal")
    raw["solver"].pop("damage")
    raw["mesh"]["integration"] = "reduced"
    raw["mesh"]["hourglass_control"] = "deviatoric_fluctuation"
    _refused(raw, r"hourglass control")


def test_stiffness_field_under_total_lagrangian_is_refused(tmp_path):
    card = eb.card(0)
    card["Elastic"] = {
        "model": "field",
        "C_voigt": C_FIELD,
        "rho": eb.RHO,
    }
    mesh = eb.write_bar(tmp_path / "bar.inp", (0, 0))
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [card],
        eb.dirichlet("clamped", 2),
        t0=350.0,
        formulation="total_lagrangian",
    )
    _refused(
        raw,
        r"Elastic.model='field'|per-point stiffness",
        errors=(NotImplementedError, RuntimeError, ValueError),
    )
