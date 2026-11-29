"""tools/migrate_tipf_case.py: legacy ``Case_*.yaml`` → v2 SimConfig, pure and via the CLI."""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CASE_1_PATH = REPO_ROOT / "examples" / "pf" / "legacy_analysis" / "cases" / "Case_1.yaml"
MIGRATOR_SCRIPT = REPO_ROOT / "tools" / "migrate_tipf_case.py"
TIPF_SRC = REPO_ROOT / "apps" / "tipf" / "src"
if str(TIPF_SRC) not in sys.path:
    sys.path.insert(0, str(TIPF_SRC))

_spec = importlib.util.spec_from_file_location("migrate_tipf_case", MIGRATOR_SCRIPT)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)  # type: ignore[union-attr]
migrate = _mod.migrate
MigrationError = _mod.MigrationError


def _load_legacy(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _binary_legacy() -> dict:
    """Return a complete legacy fixture with unambiguous Binary arity."""
    legacy = _load_legacy(CASE_1_PATH)
    legacy["number_of_phases"] = 1
    legacy["number_of_species"] = 0
    dynamic_prefixes = (
        "interface_energy_",
        "mobility_",
        "Antitrapping_correction_phases_",
        "Mobility_correction_phases_",
        "diffusion_phase_",
        "slope_phase_",
    )
    return {key: value for key, value in legacy.items() if not key.startswith(dynamic_prefixes)}


def _isclose(a: float, b: float, rtol: float = 1e-10) -> bool:
    return math.isclose(a, b, rel_tol=rtol, abs_tol=0.0)


class TestMigrateTipfCase:
    @pytest.mark.unit
    def test_kks_schema_v2_policy_expands_both_fields(self):
        """A legacy KKS policy maps onto both fields and validates as v2 (Neumann: round trip)."""
        kind = "periodic"
        legacy = _load_legacy(CASE_1_PATH)
        legacy["Boundary_conditions"] = kind
        result = migrate(legacy)
        assert result["version"] == "2.0"
        assert result["physics"] == {
            "model": "multiphase_kks",
            "initial_condition": legacy["Initialization_case"],
        }
        fields = result["bc"]["fields"]
        assert set(fields) == {"phis", "c"}
        for policy in fields.values():
            assert set(policy) == {"x_min", "x_max", "y_min", "y_max"}
            assert {face["kind"] for face in policy.values()} == {kind}

        from tipf.Sim_managers.config.schema import SimConfig

        SimConfig.model_validate(result)

    @pytest.mark.unit
    @pytest.mark.parametrize("spelling", ["dirichlet", "drichlet"])
    def test_legacy_dirichlet_spellings_are_refused(self, spelling):
        """Legacy Dirichlet spellings fail rather than inventing vectors."""
        legacy = _load_legacy(CASE_1_PATH)
        legacy["Boundary_conditions"] = spelling
        with pytest.raises(MigrationError, match=r"per-field component vectors"):
            migrate(legacy)

    @pytest.mark.unit
    def test_binary_schema_v2_policy_uses_only_phis(self):
        """Binary arity selects the scalar phis policy."""
        kind = "neumann"
        legacy = _binary_legacy()
        legacy["Boundary_conditions"] = kind
        result = migrate(legacy)

        assert result["version"] == "2.0"
        assert result["physics"] == {"model": "binary_allen_cahn"}
        assert set(result["bc"]["fields"]) == {"phis"}
        assert {face["kind"] for face in result["bc"]["fields"]["phis"].values()} == {kind}

        from tipf.Sim_managers.config.schema import SimConfig

        SimConfig.model_validate(result)

    @pytest.mark.unit
    def test_three_dimensional_migration_emits_z_faces(self):
        """The v2 policy emits z faces only for three-dimensional grids."""
        legacy = _load_legacy(CASE_1_PATH)
        legacy["dimensions"] = 3
        legacy["physical_domain"] = (1.0e-6, 1.0e-7, 1.0e-7)

        fields = migrate(legacy)["bc"]["fields"]

        expected = {"x_min", "x_max", "y_min", "y_max", "z_min", "z_max"}
        assert all(set(policy) == expected for policy in fields.values())

    @pytest.mark.unit
    @pytest.mark.parametrize("n_phases,n_species", [(2, 1), (3, 0)])
    def test_unsupported_legacy_arity_requires_manual_model_choice(self, n_phases, n_species):
        """The migrator never labels an unsupported arity as KKS."""
        legacy = _binary_legacy()
        legacy["number_of_phases"] = n_phases
        legacy["number_of_species"] = n_species

        with pytest.raises(MigrationError, match=r"Cannot infer a supported physics model"):
            migrate(legacy)

    @pytest.mark.integration
    def test_case_1_round_trips_through_load_sim_config(self, tmp_path):
        """Every Case_1 field reaches the loaded SimConfig unchanged (rtol=1e-10)."""
        import yaml as _yaml

        from tipf.Sim_managers.config.loader import load_sim_config
        from tipf.Sim_managers.config.schema import SimConfig

        _make_dumper = _mod._make_dumper

        legacy = _load_legacy(CASE_1_PATH)
        migrated_dict = migrate(legacy, verbose=False)

        # The migrator's Dumper writes lists as YAML sequences that SafeLoader reads back.
        out_yaml = tmp_path / "case_1_new.yaml"
        with open(out_yaml, "w") as f:
            _yaml.dump(
                migrated_dict,
                f,
                Dumper=_make_dumper(),
                default_flow_style=False,
                sort_keys=False,
            )

        cfg: SimConfig = load_sim_config(out_yaml)

        # -- Structural checks --
        assert cfg.version == "2.0"
        assert cfg.name == legacy["folder_path"]

        # -- Grid --
        assert cfg.grid.dims == int(legacy["dimensions"])
        assert _isclose(cfg.grid.space_step, float(legacy["space_step"]))
        assert cfg.grid.stencil_scheme == int(legacy["stencil"])
        assert cfg.grid.n_cells_interface == int(legacy["number_of_cells_in_the_interface"])
        assert _isclose(cfg.grid.physical_domain[0], 1.0e-6)
        assert _isclose(cfg.grid.physical_domain[1], 1.0e-7)

        # -- Time --
        assert _isclose(cfg.time.dt, float(legacy["time_step"]))
        assert cfg.time.n_steps == int(legacy["number_of_steps"])
        assert cfg.physics.initial_condition == legacy["Initialization_case"]

        # -- Materials scalars --
        assert cfg.materials.n_phases == int(legacy["number_of_phases"])
        assert cfg.materials.n_species == int(legacy["number_of_species"])
        assert _isclose(cfg.materials.gas_constant, float(legacy["gas_constant"]))
        assert _isclose(cfg.materials.molar_volume, float(legacy["molar_volume"]))
        assert _isclose(cfg.materials.solvent_melting_temp, float(legacy["solvent_melting_temp"]))

        # -- Interactions --
        for pair in ("12", "13", "23"):
            assert pair in cfg.materials.interactions
            iparams = cfg.materials.interactions[pair]
            assert _isclose(iparams.interface_energy, float(legacy[f"interface_energy_{pair}"]))
            assert _isclose(iparams.mobility, float(legacy[f"mobility_{pair}"]))
            assert iparams.antitrapping_correction == bool(
                int(legacy[f"Antitrapping_correction_phases_{pair}"])
            )
            assert iparams.mobility_correction == bool(
                int(legacy[f"Mobility_correction_phases_{pair}"])
            )

        # -- Phase-species --
        for phase, species_suffix in [(1, "11"), (2, "11"), (3, "11")]:
            ps_key = f"{phase}_1"
            assert ps_key in cfg.materials.phase_species
            psparams = cfg.materials.phase_species[ps_key]
            assert _isclose(
                psparams.diffusion,
                float(legacy[f"diffusion_phase_{phase}_species_{species_suffix}"]),
            )
            assert _isclose(
                psparams.slope,
                float(legacy[f"slope_phase_{phase}_specie_1"]),
            )

        # -- BC: KKS fields, active 2-D faces, all Neumann --
        assert set(cfg.bc.fields) == {"phis", "c"}
        for policy in cfg.bc.fields.values():
            assert policy.z_min is None
            assert policy.z_max is None
            assert {
                getattr(policy, face).kind for face in ("x_min", "x_max", "y_min", "y_max")
            } == {"neumann"}

        # -- Solver --
        assert cfg.solver.kind == "explicit_fd"
        assert cfg.solver.newton_max_iter == int(legacy["Newton_solve_iterations"])
        assert _isclose(cfg.solver.newton_norm_tol, float(legacy["Newton_norm_tolarence"]))
        assert _isclose(cfg.solver.newton_res_tol, float(legacy["Newton_res_tolarence"]))

    @pytest.mark.integration
    def test_cli_produces_valid_simconfig(self, tmp_path):
        """Running the CLI on Case_1.yaml produces a SimConfig-loadable file."""
        out_yaml = tmp_path / "case_1_cli.yaml"
        original = CASE_1_PATH.read_bytes()
        result = subprocess.run(
            [
                sys.executable,
                str(MIGRATOR_SCRIPT),
                str(CASE_1_PATH),
                str(out_yaml),
                "--verbose",
            ],
            capture_output=True,
            text=True,
        )
        assert CASE_1_PATH.read_bytes() == original
        assert result.returncode == 0, (
            f"CLI exited with {result.returncode}.\nstdout: {result.stdout}\nstderr: {result.stderr}"
        )
        assert out_yaml.exists(), "Output file was not created by CLI."

        from tipf.Sim_managers.config.loader import load_sim_config

        cfg = load_sim_config(out_yaml)
        assert cfg.name == "Case_1"

    @pytest.mark.integration
    def test_cli_rejection_is_non_destructive(self, tmp_path):
        """Rejected Dirichlet migration preserves input and creates no output."""
        input_path = tmp_path / "legacy_dirichlet.yaml"
        output_path = tmp_path / "should_not_exist.yaml"
        legacy = _load_legacy(CASE_1_PATH)
        legacy["Boundary_conditions"] = "dirichlet"
        input_path.write_text(yaml.safe_dump(legacy), encoding="utf-8")
        original = input_path.read_bytes()

        result = subprocess.run(
            [sys.executable, str(MIGRATOR_SCRIPT), str(input_path), str(output_path)],
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        assert "per-field component vectors" in result.stderr
        assert input_path.read_bytes() == original
        assert not output_path.exists()

    @pytest.mark.integration
    def test_cli_refuses_in_place_migration(self, tmp_path):
        """The CLI never treats the input path as its output destination."""
        input_path = tmp_path / "legacy.yaml"
        input_path.write_bytes(CASE_1_PATH.read_bytes())
        original = input_path.read_bytes()

        result = subprocess.run(
            [sys.executable, str(MIGRATOR_SCRIPT), str(input_path), str(input_path)],
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        assert "in-place migration is not supported" in result.stderr
        assert input_path.read_bytes() == original

    @pytest.mark.integration
    def test_cli_refuses_hard_link_output(self, tmp_path):
        """A distinct output path may not alias the input inode."""
        input_path = tmp_path / "legacy.yaml"
        output_path = tmp_path / "hard_link.yaml"
        input_path.write_bytes(CASE_1_PATH.read_bytes())
        output_path.hardlink_to(input_path)
        original = input_path.read_bytes()

        result = subprocess.run(
            [sys.executable, str(MIGRATOR_SCRIPT), str(input_path), str(output_path)],
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        assert "in-place migration is not supported" in result.stderr
        assert input_path.read_bytes() == original

    @pytest.mark.unit
    def test_no_placeholder_blocks_are_emitted(self):
        result = migrate(_load_legacy(CASE_1_PATH))
        assert "microstructure" not in result
        assert "show_frame_frequency" not in result["time"]
        assert result["grid"]["stencil_scheme"] == 3

    @pytest.mark.unit
    def test_non_3pt_stencil_is_refused(self):
        """grid.stencil_scheme is Literal[3]; any other legacy stencil has no mapping."""
        legacy = _load_legacy(CASE_1_PATH)
        legacy["stencil"] = 5
        with pytest.raises(MigrationError, match="stencil=5"):
            migrate(legacy)

    @pytest.mark.unit
    def test_intentionally_dropped_keys_warn_without_raising(self, capsys):
        legacy = _load_legacy(CASE_1_PATH)
        dropped = ("time_factor", "length_factor", "energy_factor", "showFrameFrequency")
        assert all(key in legacy for key in dropped)

        migrate(legacy)

        err = capsys.readouterr().err
        for key in dropped:
            assert f"dropped '{key}'" in err

    @pytest.mark.unit
    def test_migrate_unknown_key_raises(self):
        """An unrecognised key not in _INTENTIONALLY_DROPPED raises MigrationError."""
        legacy = _load_legacy(CASE_1_PATH)
        legacy["a_truly_unmapped_key"] = 42
        with pytest.raises(MigrationError, match="a_truly_unmapped_key"):
            migrate(legacy)
