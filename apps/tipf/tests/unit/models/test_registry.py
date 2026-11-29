"""Model registry name resolution, capability descriptors, and the ``SimConfig.physics`` cross-check.

The fake models registered here are Taichi-free; ``SimConfig`` rejects a model
whose declared capabilities mismatch the config's arity or anisotropy.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tipf.Models import registry

# ``tools/`` on sys.path for the legacy -> SimConfig migrator.
_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# Fakes register at import time (register_model rejects re-registering a name
# with a different class). They declare the KKS-shaped boundary fields because
# the boundary validator requires bc.fields to match the model's fields exactly.
_KKS_SHAPED_BOUNDARY_FIELDS = (
    registry.BoundaryFieldSpec("phis", "n_phases", simplex=True, unit_interval=True),
    registry.BoundaryFieldSpec("c", "n_species"),
)


@registry.register_model(
    "_test_fake_generic",
    capabilities=registry.ModelCapabilities(
        n_phases=None,
        n_species=None,
        supports_anisotropy=True,
        boundary_fields=_KKS_SHAPED_BOUNDARY_FIELDS,
    ),
)
class _FakeGenericModel:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs


@registry.register_model(
    "_test_fake_binary",
    capabilities=registry.ModelCapabilities(
        n_phases=2,
        n_species=1,
        supports_anisotropy=True,
        boundary_fields=_KKS_SHAPED_BOUNDARY_FIELDS,
    ),
)
class _FakeBinaryModel:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs


@registry.register_model(
    "_test_fake_fixed_species",
    capabilities=registry.ModelCapabilities(
        n_phases=None,
        n_species=5,
        supports_anisotropy=True,
        boundary_fields=_KKS_SHAPED_BOUNDARY_FIELDS,
    ),
)
class _FakeFixedSpeciesModel:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs


@registry.register_model(
    "_test_fake_isotropic_only",
    capabilities=registry.ModelCapabilities(
        n_phases=None,
        n_species=None,
        supports_anisotropy=False,
        boundary_fields=_KKS_SHAPED_BOUNDARY_FIELDS,
    ),
)
class _FakeIsotropicOnlyModel:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs


def _nested_config(minimal_config_dict: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    """Nested 3-phase / 1-species / 2-D ``SimConfig`` dict from the legacy fixture."""
    from tools.migrate_tipf_case import migrate

    nested = migrate(minimal_config_dict, verbose=False)
    nested["name"] = "registry_test"
    nested.update(overrides)
    return nested


class TestModelRegistry:
    def test_registry_resolution_matrix_known_names(self) -> None:
        """Eager fakes and the lazily registered ``multiphase_kks`` resolve to their classes."""
        assert registry.resolve("_test_fake_generic") is _FakeGenericModel

        from tipf.Models.kks import KKSModel

        assert registry.resolve("multiphase_kks") is KKSModel

        names = registry.registered_names()
        assert "multiphase_kks" in names
        assert "_test_fake_generic" in names
        assert "_test_fake_binary" in names

    def test_registry_unknown_name_raises_with_listing(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            registry.resolve("nonexistent_model")
        message = str(exc_info.value)
        assert "nonexistent_model" in message
        for name in registry.registered_names():
            assert name in message, f"actionable listing should mention {name!r}: {message!r}"

        with pytest.raises(ValueError) as exc_info2:
            registry.capabilities_of("nonexistent_model")
        assert "nonexistent_model" in str(exc_info2.value)
        assert "multiphase_kks" in str(exc_info2.value)

    def test_validator_capability_mismatch_n_phases(self, minimal_config_dict: dict) -> None:
        from tipf.Sim_managers.config.schema import SimConfig

        nested = _nested_config(minimal_config_dict)
        assert nested["materials"]["n_phases"] == 3
        nested["physics"] = {"model": "_test_fake_binary"}

        with pytest.raises(ValidationError) as exc_info:
            SimConfig.model_validate(nested)
        message = str(exc_info.value)
        assert "_test_fake_binary" in message
        assert "n_phases" in message

        # multiphase_kks hardcodes 3 phases: a 2-phase config is rejected up front.
        nested_kks = _nested_config(minimal_config_dict)
        nested_kks["materials"]["n_phases"] = 2
        nested_kks["physics"] = {"model": "multiphase_kks"}
        with pytest.raises(ValidationError) as exc_kks:
            SimConfig.model_validate(nested_kks)
        kks_message = str(exc_kks.value)
        assert "multiphase_kks" in kks_message
        assert "n_phases" in kks_message
        assert "3" in kks_message

    def test_validator_capability_mismatch_species_count(self, minimal_config_dict: dict) -> None:
        from tipf.Sim_managers.config.schema import SimConfig

        nested = _nested_config(minimal_config_dict)
        assert nested["materials"]["n_species"] == 1
        nested["physics"] = {"model": "_test_fake_fixed_species"}

        with pytest.raises(ValidationError) as exc_info:
            SimConfig.model_validate(nested)
        message = str(exc_info.value)
        assert "_test_fake_fixed_species" in message
        assert "species" in message

        # multiphase_kks is single-species: a 2-species config is rejected up front.
        nested_kks = _nested_config(minimal_config_dict)
        nested_kks["materials"]["n_species"] = 2
        nested_kks["physics"] = {"model": "multiphase_kks"}
        with pytest.raises(ValidationError) as exc_kks:
            SimConfig.model_validate(nested_kks)
        kks_message = str(exc_kks.value)
        assert "multiphase_kks" in kks_message
        assert "species" in kks_message
        assert "1" in kks_message

    def test_validator_capability_mismatch_anisotropy(self, minimal_config_dict: dict) -> None:
        """Non-isotropic kinds fail on capability or on missing wiring; isotropic always validates."""
        from tipf.Sim_managers.config.schema import SimConfig

        nested_ok = _nested_config(minimal_config_dict)
        nested_ok["physics"] = {"model": "_test_fake_isotropic_only"}
        cfg_ok = SimConfig.model_validate(nested_ok)
        assert cfg_ok.physics.anisotropy.kind == "isotropic"

        nested_cap = _nested_config(minimal_config_dict)
        nested_cap["physics"] = {
            "model": "_test_fake_isotropic_only",
            "anisotropy": {"kind": "cubic"},
        }
        with pytest.raises(ValidationError) as exc_cap:
            SimConfig.model_validate(nested_cap)
        cap_message = str(exc_cap.value)
        assert "_test_fake_isotropic_only" in cap_message
        assert "anisotropy" in cap_message
        assert "supports_anisotropy" in cap_message

        # multiphase_kks supports anisotropy, but cubic has no construction wiring.
        nested_wire = _nested_config(minimal_config_dict)
        nested_wire["physics"] = {
            "model": "multiphase_kks",
            "anisotropy": {"kind": "cubic"},
        }
        with pytest.raises(ValidationError) as exc_wire:
            SimConfig.model_validate(nested_wire)
        wire_message = str(exc_wire.value)
        assert "not yet wired" in wire_message
        assert "isotropic" in wire_message

        nested_iso = _nested_config(minimal_config_dict)
        nested_iso["physics"] = {"model": "multiphase_kks", "anisotropy": {"kind": "isotropic"}}
        cfg_iso = SimConfig.model_validate(nested_iso)
        assert cfg_iso.physics.anisotropy.kind == "isotropic"

    def test_default_config_smoke_manager_resolves_model(
        self,
        minimal_config_dict: dict,
        tmp_path: Path,
        taichi_initialized: Any,
    ) -> None:
        if taichi_initialized is None:
            pytest.skip("taichi not installed")

        from tipf.Models.kks import KKSModel
        from tipf.Sim_managers.config.schema import SimConfig
        from tipf.Sim_managers.unified_manager import UnifiedSimManager

        nested = _nested_config(minimal_config_dict)
        nested.setdefault("output", {})
        nested["output"]["directory"] = str(tmp_path)
        cfg = SimConfig.model_validate(nested)

        assert cfg.physics.model == "multiphase_kks"

        manager = UnifiedSimManager(cfg)
        assert isinstance(manager._legacy_model, KKSModel)


def test_boundary_metadata_resolves_binary_and_kks_component_arities():
    binary = registry.capabilities_of("binary_allen_cahn")
    kks = registry.capabilities_of("multiphase_kks")

    assert binary.boundary_fields == (registry.BoundaryFieldSpec("phis", 1, unit_interval=True),)
    assert kks.boundary_fields == _KKS_SHAPED_BOUNDARY_FIELDS

    def resolved_components(spec, capabilities):
        components = spec.components
        return components if isinstance(components, int) else getattr(capabilities, components)

    assert [resolved_components(spec, binary) for spec in binary.boundary_fields] == [1]
    assert [resolved_components(spec, kks) for spec in kks.boundary_fields] == [3, 1]


def test_capability_lookup_keeps_registry_and_config_imports_taichi_free():
    """Registry, config and package-level public names import without loading Taichi or a model."""
    probe = textwrap.dedent(
        """
        import json
        import sys

        from tipf.Models.registry import capabilities_of
        from tipf.Sim_managers.config.schema import SimConfig

        del SimConfig
        result = {
            "binary_fields": [s.name for s in capabilities_of("binary_allen_cahn").boundary_fields],
            "kks_fields": [s.name for s in capabilities_of("multiphase_kks").boundary_fields],
            "taichi_loaded": "taichi" in sys.modules,
            "binary_loaded": "tipf.Models.binary_ac" in sys.modules,
            "kks_loaded": "tipf.Models.kks" in sys.modules,
        }

        from tipf.Sim_managers import (
            ALLOWED_DIVERGENT_FIELDS,
            PrecisionInvariantError,
            UnifiedSimManager,
            assert_precision_invariant,
        )
        from tipf.bcs import DirichletApplicator, build_neighbor_map

        result["public_names"] = [
            UnifiedSimManager.__name__,
            PrecisionInvariantError.__name__,
            assert_precision_invariant.__name__,
            DirichletApplicator.__name__,
            build_neighbor_map.__name__,
        ]
        result["allow_list_type"] = type(ALLOWED_DIVERGENT_FIELDS).__name__
        print(json.dumps(result))
        """
    )
    src = str(Path(__file__).parents[3] / "src")
    pythonpath = os.pathsep.join(filter(None, (src, os.environ.get("PYTHONPATH"))))
    result = subprocess.run(
        [sys.executable, "-c", probe],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": pythonpath},
    )
    observed = json.loads(result.stdout.splitlines()[-1])
    assert observed == {
        "binary_fields": ["phis"],
        "kks_fields": ["phis", "c"],
        "taichi_loaded": False,
        "binary_loaded": False,
        "kks_loaded": False,
        "public_names": [
            "UnifiedSimManager",
            "PrecisionInvariantError",
            "assert_precision_invariant",
            "DirichletApplicator",
            "build_neighbor_map",
        ],
        "allow_list_type": "frozenset",
    }
