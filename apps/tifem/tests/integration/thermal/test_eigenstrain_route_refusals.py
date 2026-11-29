"""Routes that do not apply ``physics.mechanics.eigenstrains`` refuse it by name at build time.

Hourglass control is refused with any thermal PDE by the schema already; the integrator's own
refusal is a second guard for direct construction.
"""

from __future__ import annotations

import pytest
from _helpers import eigenstrain_block as eb

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")


def _raw(tmp_path, **kw):
    mesh = eb.write_bar(tmp_path / "bar.inp", (0, 0))
    card_kw = kw.pop("card_kw", {})
    return eb.bar_config(
        mesh, tmp_path / "out", [eb.card(0, **card_kw)], eb.dirichlet("clamped", 2), **kw
    )


def _refused(raw, match):
    with pytest.raises((NotImplementedError, RuntimeError), match=match):
        eb.build(raw)


def test_explicit_dynamics_with_the_thermal_pde_is_refused(tmp_path):
    """Explicit dynamics applies the eigenstrain only with the thermal PDE off (adiabatic drive)."""
    raw = _raw(tmp_path, analysis="explicit_dynamic")
    raw["solver"].pop("damage", None)
    raw["solver"]["time"]["dt"] = 1e-7
    raw["solver"]["time"]["total"] = 1e-7
    _refused(raw, r"analysis_type='explicit_dynamic' with physics\.thermal enabled")


def test_plastic_phase_field_route_is_refused(tmp_path):
    plastic = {
        "sigma0": 3.0e8,
        "eps0": 1.0e-3,
        "n": 0.3,
        "edot0": 1.0,
        "m": 0.02,
        "k": 1.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    }
    pf = {
        "pf_type": "spall",
        "params": {"Gc": 2.7e3, "ell": 0.5, "kappa": 1e-8, "xi": 0.0, "m": 2.0, "eta_d": 0.0},
    }
    damage = {
        "enabled": True,
        "model": "phase_field",
        "coupling": "staggered",
        "pf_type": "spall",
        "solver_approach": "history",
        "pf_viscosity": 0.0,
    }
    raw = _raw(
        tmp_path,
        t0=300.0,
        damage=damage,
        card_kw={"kind": "PowerLawModel", "plastic": plastic, "pf": pf},
    )
    _refused(raw, r"not wired for the 'disp_pf' mechanical route")
