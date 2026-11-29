"""Field registry: Mass_phi / Mass_phi_shear allocated only for explicit PF, never swapped."""

from __future__ import annotations

import pytest

from tifem.Sim_managers.allocation.field_registry import (
    compute_required_fields,
    get_old_state_pairs,
)
from tifem.Sim_managers.config.schema import (
    DamageConfig,
    MechanicsConfig,
    PhysicsConfig,
)


def _pf_config(
    *,
    pf_type: str | None = None,
    solver_approach: str = "history",
) -> PhysicsConfig:
    """Explicit-dynamic PhysicsConfig with phase-field damage enabled."""
    return PhysicsConfig(
        mechanics=MechanicsConfig(enabled=True, analysis_type="explicit_dynamic"),
        damage=DamageConfig(
            enabled=True,
            model="phase_field",
            pf_type=pf_type,
            solver_approach=solver_approach,
        ),
    )


@pytest.mark.parametrize(
    ("pf_type", "approach", "expected"),
    [
        (None, "explicit", {"Mass_phi"}),
        ("spall", "explicit", {"Mass_phi"}),
        ("coupled", "explicit", {"Mass_phi", "Mass_phi_shear"}),
        (None, "history", set()),
        ("coupled", "history", set()),
        ("coupled", "damage_solver", set()),
    ],
)
def test_damage_mass_fields_allocated_only_for_explicit(pf_type, approach, expected):
    required = compute_required_fields(_pf_config(pf_type=pf_type, solver_approach=approach))
    assert {"Mass_phi", "Mass_phi_shear"} & set(required) == expected


def test_damage_mass_fields_are_never_swap_pairs():
    pairs = get_old_state_pairs(_pf_config(pf_type="coupled", solver_approach="explicit"))
    flat = {name for pair in pairs for name in pair}
    assert not {"Mass_phi", "Mass_phi_shear"} & flat
