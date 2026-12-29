"""SimConfig keys either reach a consumer or are refused at validation.

Covers the loading value types (evaluated through the manager's default loading function), and
the keys that are refused because nothing reads them: dynamic analysis, the legacy top-level
``damage_solver`` block, enabled damage without solver settings, contradictory mechanical
``type``/``nonlinear_mode`` pairs, the composite-boxel cap, ``grid.dim``, the FFT iteration
budgets, ``physics.damage.pf_viscosity`` / ``pf_type`` and the removed optimization keys.
"""

from __future__ import annotations

import math
import types
import warnings

import numpy as np
import pytest
from pydantic import ValidationError

from tifft.Sim_managers.config.schema import (
    CompositeBoxelConfig,
    MechanicalSolverConfig,
    SimConfig,
    TimeVaryingValue,
)
from tifft.Sim_managers.unified_manager import UnifiedSimManager

_VOIGT = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")


def _deck(**overrides) -> dict:
    deck = {
        "name": "surface_contract",
        # canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
        "allow_pfczm_nonconvex_onset": True,
        "grid": {"dims": (4, 4, 4), "spacing": 0.25},
        "materials": [
            {
                "id": i,
                "type": "Elastic",
                "Elastic": {"K": 17.3e3, "G": 8.0e3},
                "PF_model": {
                    "pf_type": "spall",
                    "params": {"Gc": 1.0, "ell": 0.5, "xi": 1.0, "a1": 1.0, "a2": 0.0},
                },
            }
            for i in (0, 1)
        ],
        "microstructure": {
            "type": "random_spheres",
            "params": {
                "nphases": 2,
                "volume_fraction": 0.1,
                "r_min": 1.0,
                "r_max": 2.0,
                "seed": 7,
            },
        },
        "loading": {
            "control": "strain",
            "components": [{"field": f, "value": 0.0} for f in _VOIGT],
        },
        "solver": {"time": {"total": 1.0, "n_steps": 4, "dt": 0.25}},
    }
    for path, value in overrides.items():
        node = deck
        keys = path.split("__")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    return deck


def _damage_deck() -> dict:
    deck = _deck()
    deck["physics"] = {"damage": {"enabled": True, "model": "phase_field"}}
    deck["solver"]["damage"] = {"phi_solver": {"type": "pdas_cg"}}
    return deck


def _loading_stub(cfg: SimConfig):
    """The manager's loading methods only read ``config``; bind them to a light stand-in."""
    stub = types.SimpleNamespace(config=cfg)
    stub._evaluate_loading_value = UnifiedSimManager._evaluate_loading_value
    stub._macro_strain_at = lambda t: UnifiedSimManager._macro_strain_at(stub, t)
    stub.default_loading_fn = lambda k: UnifiedSimManager._default_loading_fn(stub, k)
    return stub


def _with_eps_xx(value: dict, *, n_steps: int = 8, dt: float = 0.25) -> SimConfig:
    deck = _deck()
    deck["loading"]["components"][0] = {"field": "eps_xx", "value": value}
    deck["solver"]["time"] = {"total": n_steps * dt, "n_steps": n_steps, "dt": dt}
    return SimConfig.model_validate(deck)


# ---------------------------------------------------------------------------
# loading value types
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "closed_form"),
    [
        (
            {"type": "ramp", "start": 0.0, "end": 2e-3, "t_start": 0.5, "t_end": 1.5},
            lambda t: 0.0 if t <= 0.5 else (2e-3 if t >= 1.5 else 2e-3 * (t - 0.5)),
        ),
        (
            {"type": "cosine_ramp", "start": 1e-3, "end": 3e-3, "t_start": 0.0, "t_end": 2.0},
            lambda t: 1e-3 + 2e-3 * 0.5 * (1.0 - math.cos(math.pi * min(t, 2.0) / 2.0)),
        ),
        (
            {"type": "cyclic", "frequency": 0.5, "amplitude": 1e-3},
            lambda t: 1e-3 * math.sin(2.0 * math.pi * 0.5 * t),
        ),
        (
            {"type": "tabular", "table": [[0.0, 0.0], [0.5, 1e-3], [1.0, -1e-3], [1.75, 0.0]]},
            lambda t: float(np.interp(t, [0.0, 0.5, 1.0, 1.75], [0.0, 1e-3, -1e-3, 0.0])),
        ),
    ],
    ids=["ramp", "cosine_ramp", "cyclic", "tabular"],
)
def test_every_loading_value_type_drives_the_manager_loading(value, closed_form):
    cfg = _with_eps_xx(value)
    stub = _loading_stub(cfg)
    cumulative = np.zeros((3, 3))
    for k in range(cfg.solver.time.n_steps):
        t = (k + 1) * cfg.solver.time.dt
        cumulative += stub.default_loading_fn(k)
        assert cumulative[0, 0] == pytest.approx(closed_form(t), abs=1e-15)
        assert np.count_nonzero(cumulative - np.diag([cumulative[0, 0], 0, 0])) == 0


def test_tabular_value_holds_its_end_values_outside_the_table():
    value = TimeVaryingValue(type="tabular", table=[[1.0, 2.0], [2.0, 4.0]])
    assert value.evaluate(0.0) == 2.0
    assert value.evaluate(1.25) == pytest.approx(2.5)
    assert value.evaluate(9.0) == 4.0


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ({"type": "cyclic", "amplitude": 1.0}, "frequency and amplitude"),
        ({"type": "cyclic", "frequency": 1.0, "amplitude": 1.0, "start": 0.5}, "does not read"),
        ({"type": "ramp", "end": 1.0, "table": [[0, 0], [1, 1]]}, "does not read"),
        ({"type": "tabular"}, "non-empty table"),
        ({"type": "tabular", "table": [[0.0, 1.0], [0.0, 2.0]]}, "strictly increasing"),
        ({"type": "tabular", "table": [[0.0, 1.0, 2.0]]}, r"\[time, value\]"),
    ],
)
def test_loading_values_reject_missing_or_ignored_keys(value, match):
    with pytest.raises(ValidationError, match=match):
        TimeVaryingValue.model_validate(value)


# ---------------------------------------------------------------------------
# refused keys
# ---------------------------------------------------------------------------


def test_dynamic_analysis_is_refused():
    deck = _deck(physics__mechanics__analysis_type="dynamic")
    with pytest.raises(ValidationError, match="no inertia"):
        SimConfig.model_validate(deck)


def test_legacy_top_level_damage_solver_is_refused_with_the_new_key():
    deck = _damage_deck()
    deck["damage_solver"] = deck["solver"].pop("damage")
    with pytest.raises(ValidationError, match=r"solver\.damage"):
        SimConfig.model_validate(deck)


def test_enabled_phase_field_damage_requires_solver_settings():
    deck = _damage_deck()
    del deck["solver"]["damage"]
    with pytest.raises(ValidationError, match=r"requires a solver\.damage block"):
        SimConfig.model_validate(deck)
    SimConfig.model_validate(_damage_deck())


def test_disabled_damage_needs_no_solver_settings():
    deck = _damage_deck()
    deck["physics"]["damage"]["enabled"] = False
    del deck["solver"]["damage"]
    SimConfig.model_validate(deck)


def test_newton_krylov_type_refuses_linear_mode_and_the_linear_preconditioner():
    with pytest.raises(ValidationError, match="contradicts"):
        MechanicalSolverConfig(type="newton_krylov", nonlinear_mode="linear")
    with pytest.raises(ValidationError, match="diagonal"):
        MechanicalSolverConfig(type="newton_krylov", preconditioner="diagonal")
    MechanicalSolverConfig(type="newton_krylov", nonlinear_mode="newton")
    MechanicalSolverConfig(type="implicit_stag", nonlinear_mode="linear")


def test_enabled_composite_cap_needs_the_bulk_route():
    interface = {"t0n": 10.0, "t0t": 10.0, "GIc": 1.0, "GIIc": 1.0}
    with pytest.raises(ValidationError, match=r"needs composite_boxel\.bulk_pf"):
        CompositeBoxelConfig.model_validate({"interface": interface, "cap": {"k_cap": 0.99}})
    on = CompositeBoxelConfig.model_validate(
        {"interface": interface, "bulk_pf": {}, "cap": {"k_cap": 0.99}}
    )
    assert on.cap is not None and on.cap.enabled
    off = CompositeBoxelConfig.model_validate({"interface": interface, "cap": {"enabled": False}})
    assert off.cap is not None and not off.cap.enabled


def test_grid_dim_accepts_only_three():
    assert SimConfig.model_validate(_deck(grid__dim=3)).grid.dim == 3
    with pytest.raises(ValidationError):
        SimConfig.model_validate(_deck(grid__dim=2))


@pytest.mark.parametrize(
    ("key", "value", "working_key"),
    [("rtol", 1e-9, "solver.mechanical.rtol"), ("maxiter", 50, "krylov_maxiter")],
)
def test_fft_iteration_budgets_refuse_non_default_values(key, value, working_key):
    deck = _deck()
    deck["solver"]["fft"] = {key: value}
    with pytest.raises(ValidationError, match=working_key):
        SimConfig.model_validate(deck)
    deck["solver"]["fft"] = {"rtol": 1e-6, "maxiter": 200}
    SimConfig.model_validate(deck)


def test_physics_pf_viscosity_refuses_non_zero_and_names_solver_damage_viscosity():
    deck = _damage_deck()
    deck["physics"]["damage"]["pf_viscosity"] = 0.5
    with pytest.raises(ValidationError, match=r"solver\.damage\.viscosity"):
        SimConfig.model_validate(deck)


def test_physics_pf_type_is_deprecated_and_never_consulted():
    deck = _damage_deck()
    deck["physics"]["damage"]["pf_type"] = "asb"
    with pytest.warns(DeprecationWarning, match=r"materials\[\]\.PF_model\.pf_type"):
        cfg = SimConfig.model_validate(deck)
    assert {m.PF_model.pf_type for m in cfg.materials} == {"spall"}


def test_a_case_with_every_value_spelled_out_does_not_warn_about_pf_type():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        written = SimConfig.model_validate(_damage_deck()).model_dump(mode="json")
        assert written["physics"]["damage"]["pf_type"] is None
        caught.clear()
        SimConfig.model_validate(written)
    assert not [item for item in caught if "pf_type is deprecated" in str(item.message)]


@pytest.mark.parametrize("key", ["field_allocation", "compact_threshold"])
def test_removed_optimization_keys_are_rejected(key):
    deck = _deck()
    deck["optimization"] = {key: "global" if key == "field_allocation" else 0.3}
    with pytest.raises(ValidationError, match="Extra inputs"):
        SimConfig.model_validate(deck)
