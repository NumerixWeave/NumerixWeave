"""``physics.mechanics.eigenstrains`` and the thermal-expansion card keys: what the schema refuses."""

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import SimConfig


def _raw(*, eigenstrains=("thermal",), thermal_enabled=True, **thermal):
    card_thermal = {"thermal_expansion": 1.2e-5, "specific_heat": 460.0, "conductivity": 45.0}
    card_thermal.update(thermal)
    physics = {
        "mechanics": {"formulation": "small_strain", "analysis_type": "quasi_static"},
        "thermal": {"enabled": thermal_enabled, "coupling": "staggered"},
    }
    if eigenstrains is not None:
        physics["mechanics"]["eigenstrains"] = list(eigenstrains)
    solver = {"time": {"total": 1.0, "dt": 1.0}, "mechanical": {"type": "newton_krylov"}}
    if thermal_enabled:
        solver["thermal"] = {"type": "implicit"}
    return {
        "name": "eig",
        "mesh": {"file": "bar.inp", "element_type": "hex8"},
        "physics": physics,
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "Elastic",
                "Elastic": {"E": 2e11, "nu": 0.3, "rho": 7800.0},
                "Thermal": card_thermal,
            }
        ],
        "boundary_conditions": {"dirichlet": []},
        "solver": solver,
    }


def test_default_is_empty_and_not_dumped():
    cfg = SimConfig(**_raw(eigenstrains=None))
    assert cfg.physics.mechanics.eigenstrains == []
    assert "eigenstrains" not in cfg.model_dump()["physics"]["mechanics"]
    assert "stress_free_temperature" not in cfg.model_dump()["materials"][0]["Thermal"]


def test_thermal_with_stress_free_temperature_is_accepted():
    cfg = SimConfig(**_raw(stress_free_temperature=293.15))
    assert cfg.physics.mechanics.eigenstrains == ["thermal"]
    assert cfg.materials[0].Thermal.stress_free_temperature == 293.15
    assert cfg.model_dump()["physics"]["mechanics"]["eigenstrains"] == ["thermal"]


def test_missing_stress_free_temperature_is_an_error():
    with pytest.raises(ValidationError, match=r"no Thermal\.stress_free_temperature"):
        SimConfig(**_raw())


def test_zero_expansion_needs_no_stress_free_temperature():
    SimConfig(**_raw(thermal_expansion=0.0))


def test_unknown_eigenstrain_name_is_an_error():
    with pytest.raises(ValidationError, match="eigenstrains"):
        SimConfig(**_raw(eigenstrains=("moisture",), stress_free_temperature=293.15))


def test_duplicate_eigenstrain_is_an_error():
    with pytest.raises(ValidationError, match="twice"):
        SimConfig(**_raw(eigenstrains=("thermal", "thermal"), stress_free_temperature=293.15))


def test_thermal_eigenstrain_without_thermal_physics_needs_a_plastic_card():
    """Without the thermal PDE only the adiabatic temperature of a rate-form card can drive."""
    with pytest.raises(ValidationError, match=r"adiabatic Gauss-point temperature"):
        SimConfig(**_raw(thermal_enabled=False, stress_free_temperature=293.15))


_POWER_LAW = {
    "sigma0": 3.0e8,
    "eps0": 1.0e-3,
    "n": 0.3,
    "edot0": 1.0,
    "m": 0.02,
    "k": 1.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
}


@pytest.mark.parametrize("analysis", ["quasi_static", "implicit_dynamic", "explicit_dynamic"])
def test_adiabatic_drive_is_accepted_for_a_plastic_card(analysis):
    raw = _raw(thermal_enabled=False, stress_free_temperature=293.15)
    raw["physics"]["mechanics"]["analysis_type"] = analysis
    raw["materials"][0].update(type="PowerLawModel", Plastic=dict(_POWER_LAW))
    cfg = SimConfig(**raw)
    assert cfg.physics.mechanics.eigenstrains == ["thermal"]


def test_adiabatic_drive_needs_a_plastic_card_under_explicit_dynamics():
    raw = _raw(thermal_enabled=False, stress_free_temperature=293.15)
    raw["physics"]["mechanics"]["analysis_type"] = "explicit_dynamic"
    with pytest.raises(
        ValidationError, match=r"analysis_type='explicit_dynamic'.*without a Plastic block: \[0\]"
    ):
        SimConfig(**raw)


@pytest.mark.parametrize(
    "key, value",
    [("stress_free_temperature", 293.15), ("thermal_expansion_principal", [1e-5, 2e-5, 3e-5])],
)
def test_eigenstrain_keys_without_the_switch_are_refused(key, value):
    thermal = {key: value}
    if key == "thermal_expansion_principal":
        thermal["thermal_expansion"] = 0.0
    with pytest.raises(ValidationError, match="read only when"):
        SimConfig(**_raw(eigenstrains=(), **thermal))


def test_isotropic_and_principal_coefficients_are_exclusive():
    with pytest.raises(ValidationError, match="exclusive"):
        SimConfig(
            **_raw(stress_free_temperature=293.15, thermal_expansion_principal=[1e-5, 1e-5, 2e-5])
        )


def test_principal_coefficients_need_a_stress_free_temperature():
    with pytest.raises(ValidationError, match=r"no Thermal\.stress_free_temperature"):
        SimConfig(**_raw(thermal_expansion=0.0, thermal_expansion_principal=[1e-5, 0.0, 2e-5]))


def test_negative_expansion_is_accepted_on_both_keys():
    """Thermal contraction on heating is physical: both coefficient keys take negative values."""
    iso = SimConfig(**_raw(thermal_expansion=-3.0e-6, stress_free_temperature=293.15))
    assert iso.materials[0].Thermal.thermal_expansion == -3.0e-6
    ortho = SimConfig(
        **_raw(
            thermal_expansion=0.0,
            thermal_expansion_principal=[1e-5, -2e-6, 0.0],
            stress_free_temperature=293.15,
        )
    )
    assert ortho.materials[0].Thermal.thermal_expansion_principal == (1e-5, -2e-6, 0.0)


@pytest.mark.parametrize(
    "thermal",
    [
        {"thermal_expansion": float("nan")},
        {"thermal_expansion": float("inf")},
        {"thermal_expansion": 0.0, "thermal_expansion_principal": [1e-5, float("nan"), 0.0]},
    ],
)
def test_non_finite_expansion_is_an_error(thermal):
    with pytest.raises(ValidationError):
        SimConfig(**_raw(stress_free_temperature=293.15, **thermal))
