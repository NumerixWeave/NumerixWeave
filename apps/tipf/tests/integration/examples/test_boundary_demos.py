"""Every live ``examples/pf`` demo config validates under schema v2 with its intended
per-field face policies; legacy flat cases and the tifft handoff config are rejected.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from tipf.Sim_managers.config.loader import ConfigError, load_sim_config
from tipf.Sim_managers.config.schema import SimConfig

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[5]
_DEMOS_DIR = _REPO_ROOT / "examples" / "pf" / "demos"

# The 03 slot is a physics scaffold (three-species arity no model supports).
_SCAFFOLD_03 = _DEMOS_DIR / "03_three_phase_three_species_solidification_3d" / "config.yaml"

_FACES_2D = ("x_min", "x_max", "y_min", "y_max")
_FACES_3D = (*_FACES_2D, "z_min", "z_max")


def _face_kinds(field_config) -> dict[str, str | None]:
    return {
        name: (face.kind if (face := getattr(field_config, name)) is not None else None)
        for name in _FACES_3D
    }


def _live_demo_configs() -> list[Path]:
    configs = sorted(_DEMOS_DIR.glob("*/config*.yaml"))
    return [path for path in configs if path != _SCAFFOLD_03]


class TestBoundaryDemos:
    """Demo configs and their boundary policies."""

    @pytest.mark.integration
    def test_live_demo_configs_validate_with_field_keyed_bc(self):
        """No flat schema-v1 face keys survive in any live config."""
        live_configs = _live_demo_configs()
        # Guard against an empty glob silently passing the whole test.
        assert len(live_configs) >= 6, f"expected >=6 live demo configs, found {live_configs}"

        for config_path in live_configs:
            cfg = load_sim_config(config_path)
            assert cfg.version == "2.0", f"{config_path} is not schema version 2"
            assert cfg.bc.fields, f"{config_path} has no field-keyed bc.fields policy"

            # No flat schema-v1 face keys may remain at the top of the raw bc block.
            raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            assert set(raw.get("bc", {})) == {"fields"}, (
                f"{config_path} still carries a flat schema-v1 bc block: {raw.get('bc')}"
            )

    @pytest.mark.integration
    def test_3d_kks_demos_keep_independent_phis_c_policies(self):
        """phis and c are independent maps: Neumann x/y, periodic z."""
        expected = {
            "x_min": "neumann",
            "x_max": "neumann",
            "y_min": "neumann",
            "y_max": "neumann",
            "z_min": "periodic",
            "z_max": "periodic",
        }
        for demo in (
            "01b_three_phase_liquid_layer_gb_3d",
            "02b_three_phase_grooving_dihedral_3d",
        ):
            cfg = load_sim_config(_DEMOS_DIR / demo / "config.yaml")
            assert cfg.grid.dims == 3, demo
            # KKS exposes two independent boundary fields.
            assert set(cfg.bc.fields) == {"phis", "c"}, demo
            phis = cfg.bc.fields["phis"]
            conc = cfg.bc.fields["c"]
            assert _face_kinds(phis) == expected, f"{demo} phis policy drifted"
            assert _face_kinds(conc) == expected, f"{demo} c policy drifted"
            # Independent objects (not an aliased shared map).
            assert phis is not conc, demo

    @pytest.mark.integration
    def test_binary_mixed_bc_demo_policy(self):
        """Dirichlet on x, Neumann on y/z, one unit-interval component."""
        config_path = _DEMOS_DIR / "05_binary_allen_cahn_mixed_bc_3d" / "config.yaml"
        assert config_path.is_file(), f"missing new Binary demo: {config_path}"

        cfg = load_sim_config(config_path)
        assert cfg.version == "2.0"
        assert cfg.grid.dims == 3
        assert cfg.physics.model == "binary_allen_cahn"
        # Species-free model: phis is the only boundary field.
        assert set(cfg.bc.fields) == {"phis"}

        phis = cfg.bc.fields["phis"]
        kinds = _face_kinds(phis)
        # Mixed: Dirichlet on the x axis, Neumann on y and z.
        assert kinds["x_min"] == "dirichlet" and kinds["x_max"] == "dirichlet"
        assert kinds["y_min"] == "neumann" and kinds["y_max"] == "neumann"
        assert kinds["z_min"] == "neumann" and kinds["z_max"] == "neumann"
        assert phis.has_dirichlet()

        # Dirichlet faces carry a single unit-interval component (1 phase field).
        for face_name in ("x_min", "x_max"):
            value = getattr(phis, face_name).value
            assert value is not None and len(value) == 1, face_name
            assert 0.0 <= value[0] <= 1.0, face_name

    @pytest.mark.integration
    def test_legacy_cases_and_tifft_config_are_rejected(self):
        """The v2 loader rejects legacy flat cases; tifft configs never validate as tipf."""
        cases_dir = _REPO_ROOT / "examples" / "pf" / "legacy_analysis" / "cases"
        archived = sorted(cases_dir.glob("Case_*.yaml"))
        assert archived, f"no archived upstream cases found under {cases_dir}"

        for case_path in archived:
            with pytest.raises(ConfigError):
                load_sim_config(case_path)

        fft_config = (
            _REPO_ROOT / "examples" / "pf" / "04_grain_structure_to_fft_elasticity" / "config.yaml"
        )
        raw_fft = yaml.safe_load(fft_config.read_text(encoding="utf-8"))
        with pytest.raises(ValidationError):
            SimConfig.model_validate(raw_fft)
