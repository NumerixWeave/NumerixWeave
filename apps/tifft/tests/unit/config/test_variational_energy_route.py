"""Variational-energy manifest validation and the fail-closed route resolution."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tifft.Sim_managers.config.variational_energy import (
    EnergyRouteContext,
    SourceProvenance,
    VariationalEnergyConfig,
    VariationalEqualGcInterfaceConfig,
    legacy_route_inventory,
    resolve_variational_energy_route,
)


def _v0(**updates: object) -> VariationalEnergyConfig:
    values: dict[str, object] = {
        "profile": "V0_bulk_variational",
        "strain_scale": 1.0e-3,
        "energy_density_scale_MPa": 0.1,
    }
    values.update(updates)
    return VariationalEnergyConfig.model_validate(values)


def _context(**updates: object) -> EnergyRouteContext:
    values: dict[str, object] = {
        "provenance": SourceProvenance(
            source_revision="deadbeef",
            index_identity_sha256="1" * 64,
            worktree_identity_sha256="2" * 64,
            staged_changes=True,
            unstaged_changes=False,
            untracked_paths=(),
        ),
        "grid_dims": (4, 4, 4),
        "material_populations": ("elastic_isotropic",),
        "microstructure_kind": "pure",
    }
    values.update(updates)
    return EnergyRouteContext(**values)


def test_v1_rejects_unequal_toughness_instead_of_averaging() -> None:
    with pytest.raises(ValidationError, match="GIc == GIIc"):
        VariationalEqualGcInterfaceConfig(
            t0n_MPa=180.0,
            t0t_MPa=180.0,
            GIc_N_per_mm=0.5,
            GIIc_N_per_mm=0.9,
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"profile": "legacy_chen21"}, "literal_error"),
        ({"cap_policy": "legacy"}, "literal_error"),
        ({"mechanics_formulation": "finite_strain"}, "literal_error"),
    ],
)
def test_manifest_rejects_unknown_or_legacy_labels(
    mutation: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        _v0(**mutation)


def test_manifest_requires_an_explicit_profile() -> None:
    with pytest.raises(ValidationError, match="profile"):
        VariationalEnergyConfig.model_validate(
            {
                "strain_scale": 1.0e-3,
                "energy_density_scale_MPa": 0.1,
            }
        )


def test_route_fails_closed_on_resolved_context_and_reports_real_binding() -> None:
    config = _v0()
    with pytest.raises(ValueError, match="small-strain only"):
        resolve_variational_energy_route(
            config, _context(finite_strain=True), solver_id="energy_plbfgs"
        )
    with pytest.raises(ValueError, match="legacy candidate-dependent cap"):
        resolve_variational_energy_route(
            config, _context(legacy_cap_enabled=True), solver_id="energy_plbfgs"
        )
    with pytest.raises(ValueError, match="unsupported variational material"):
        resolve_variational_energy_route(
            config,
            _context(material_populations=("legacy_composite",)),
            solver_id="energy_plbfgs",
        )
    with pytest.raises(ValueError, match="pure or checkerboard"):
        resolve_variational_energy_route(
            config, _context(microstructure_kind="laminate"), solver_id="energy_plbfgs"
        )
    with pytest.raises(ValueError, match="unsupported variational energy solver"):
        resolve_variational_energy_route(
            config,
            _context(),
            solver_id="invented",  # type: ignore[arg-type]
        )

    binding = resolve_variational_energy_route(config, _context(), solver_id="energy_plbfgs")
    inventory = binding.inventory()
    assert inventory["route_class"].endswith("VariationalEnergyRouteBinding")
    assert inventory["model_profile"] == "V0_bulk_variational"
    assert inventory["solver_id"] == "energy_plbfgs"
    assert inventory["cap_policy"] == "none"
    assert inventory["source_provenance"]["staged_changes"] is True


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("strain_scale", float("nan")),
        ("energy_density_scale_MPa", float("inf")),
    ],
)
def test_manifest_rejects_nonfinite_scaling_fields(field: str, value: float) -> None:
    with pytest.raises(ValidationError, match="finite_number"):
        _v0(**{field: value})


@pytest.mark.parametrize("dims", [(1, 4, 4), (4.0, 4, 4), (4, float("nan"), 4)])
def test_direct_route_context_rejects_invalid_grids(dims: tuple[object, ...]) -> None:
    with pytest.raises(ValueError, match="grid_dims"):
        _context(grid_dims=dims)


def test_absent_energy_block_remains_explicitly_legacy() -> None:
    assert legacy_route_inventory() == {
        "bulk_coupling": "legacy",
        "model_profile": "legacy_chen21",
        "energy_solver": None,
    }
