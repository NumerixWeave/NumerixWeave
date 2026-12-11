"""Demo 21 explicit forward-Euler coupled spall + ASB (SS304L) on a coarse 2x2x4 HEX8 plate.

Run to 3.9 us (the reflected tension spalls the plate from ~3.78 us) with CI-scale PF
thresholds: both damage fields stay in [0, 1], both activate and they differ; the seeded
per-element yield scatter is allocated. h/b ~ 5 for both drivers, so only qualitative
checks are made. The step follows the forward-Euler damage limit (diffusion of both
drivers plus the per-GP reaction tangent), about 3.5e3 steps.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from _helpers.tiny_hex8_mesh import hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEMO21_CONFIG_PATH = (
    _REPO_ROOT / "examples" / "fem" / "demos" / "21_expanding_shell_coupled" / "config.yaml"
)


# ---------------------------------------------------------------------------
# Config loading helper
# ---------------------------------------------------------------------------


# Simulated horizon: past the spall onset (~3.78 us) of the CI thresholds below.
_T_END = 3.9e-6


def load_demo21_raw_for_short_horizon(tmp_path: Path) -> dict[str, Any]:
    """Shipped demo-21 YAML to ``_T_END`` with CFL-auto steps and a near-instant rigid-wall impact.

    The spall/ASB thresholds are scaled down so the coarse-mesh stress field
    activates both drivers; the coupled code path is unchanged.
    """
    raw = yaml.safe_load(_DEMO21_CONFIG_PATH.read_text(encoding="utf-8"))

    raw["mesh"]["file"] = str(tmp_path / "tiny_ss304l_plate.inp")

    raw["solver"]["time"].pop("n_steps", None)
    raw["solver"]["time"]["dt"] = "auto"
    raw["solver"]["time"]["cfl_factor"] = 0.5
    raw["solver"]["time"]["total"] = _T_END

    # Override BCs: near-instantaneous rigid-wall impact (Demo-20-CI pattern).
    # Full plate moves at -200 m/s (-z), impact face braked to 0 in 1e-7 s.
    # This creates a large compressive pulse within the first few CFL steps.
    raw["boundary_conditions"] = {
        "initial_velocity": [
            {
                "region": "all",
                "components": ["z"],
                "value": -200.0,  # full plate moving in -z toward impact face
            }
        ],
        "dirichlet": [
            {
                "field": "velocity",
                "region": "impact_face",
                "components": ["z"],
                "value": {
                    "type": "cosine_ramp",
                    "start": -200.0,
                    "end": 0.0,
                    "t_start": 0.0,
                    "t_end": 1.0e-7,  # near-instantaneous (~first CFL step)
                },
            },
            # Lateral roller BCs (uniaxial strain, same as production config)
            {
                "field": "displacement",
                "region": "x_min",
                "components": ["x"],
                "value": 0.0,
            },
            {
                "field": "displacement",
                "region": "x_max",
                "components": ["x"],
                "value": 0.0,
            },
            {
                "field": "displacement",
                "region": "y_min",
                "components": ["y"],
                "value": 0.0,
            },
            {
                "field": "displacement",
                "region": "y_max",
                "components": ["y"],
                "value": 0.0,
            },
        ],
    }

    # CI-scale PF thresholds: scaled down from production SS304L values so the
    # coarse mesh (h = 2.5 mm >> b = 10 µm) activates both damage drivers.
    # The code path (coupled explicit sweeps + cross-coupling) is identical to
    # the production run; only activation thresholds are relaxed for CI budget.
    mat_pf = raw["materials"][0]["PF_model"]["params"]
    mat_pf["spall"]["ft"] = 0.1e9  # CI threshold: 0.1 GPa << 2 GPa production
    mat_pf["spall"]["Gf"] = 50.0  # CI scale (matched to CI ft/b ratio)
    mat_pf["asb"]["Gc"] = 500.0  # CI scale (matched to CI geometry)
    mat_pf["asb"]["ell"] = 5.0e-4  # CI length scale: 0.5 mm (h/b ~ 5, manageable)
    # CI spall length 0.5 mm as well: at b = 10 um the Zhang a_t ~ 90 makes the PF-CZM reaction
    # tangent (omega''(0) ~ 2 a_t^2) so stiff that the forward-Euler step falls to ~1e-12 s
    # once spall starts; at h/b ~ 5 it stays ~5e-11 s.
    mat_pf["spall"]["b"] = 5.0e-4
    raw["allow_pfczm_nonconvex_onset"] = True  # b = 5e-4 is above the onset-convexity limit
    # The shipped config pins the elastic shear drive this CI Gc is scaled against; under the
    # plastic-work default phi_shear saturates within a few steps (test_pf_drive_smoke covers it).
    # The zhang_spall_pfczm normalization (a_t = 4 l_ch/(pi b)) is exercised unchanged.

    raw["output"]["directory"] = str(tmp_path / "out_demo21_coupled")
    raw["output"]["mode"] = "step_count"
    raw["output"]["frequency"] = 50  # ~70 frames for the bounds/pattern checks
    raw["output"]["format"] = "vtu"

    raw.pop("debug", None)
    return raw


# ---------------------------------------------------------------------------
# Run helper
# ---------------------------------------------------------------------------


def run_demo21_short_horizon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Run the short horizon and capture each ``_get_output_fields`` payload."""
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    # Free the previous program's cyclic garbage before the reset (see lesson L507).
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)

    raw = load_demo21_raw_for_short_horizon(tmp_path)
    config = SimConfig(**raw)

    tiny_mesh = hex8_box(
        (2, 2, 4),
        (5.0e-3, 5.0e-3, 10.0e-3),
        {
            "impact_face": "z-",
            "free_face": "z+",
            "x_min": "x-",
            "x_max": "x+",
            "y_min": "y-",
            "y_max": "y+",
        },
    )
    monkeypatch.setattr(
        MeshFactory,
        "create",
        staticmethod(lambda _config: tiny_mesh),
    )

    manager = UnifiedSimManager(config=config)

    captured_steps: list[dict[str, np.ndarray]] = []
    original_get_output = manager.strategy._get_output_fields

    def recording_get_output() -> dict[str, np.ndarray]:
        fields = original_get_output()
        captured_steps.append({k: np.asarray(v).copy() for k, v in fields.items()})
        return fields

    manager.strategy._get_output_fields = recording_get_output

    manager.run()

    return {
        "config": config,
        "manager": manager,
        "steps": captured_steps,
        "strategy": manager.strategy,
    }


# ---------------------------------------------------------------------------
# Module-scoped fixture — run once, share across all tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def demo21_coupled_run(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Any]:
    tmp_path = tmp_path_factory.mktemp("demo21_coupled_short")
    with pytest.MonkeyPatch.context() as monkeypatch:
        result = run_demo21_short_horizon(tmp_path, monkeypatch)
    return result


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _damage_fields(run: dict[str, Any], fields: dict[str, np.ndarray]):
    """``(phi_spall, phi_shear)`` from an output payload, falling back to the sim fields."""
    sim = getattr(run["strategy"], "_sim", None)

    def _pick(keys, sim_attr):
        for key in keys:
            if key in fields:
                return np.asarray(fields[key]).reshape(-1)
        field = getattr(sim, sim_attr, None) if sim is not None else None
        return None if field is None else field.to_numpy().reshape(-1)

    return (
        _pick(["phi_spall", "phi", "phase_field"], "Phi"),
        _pick(["phi_shear", "phi_asb"], "Phi_shear"),
    )


class TestDemo21CoupledExplicit:
    def test_demo21_config_validates_as_explicit_coupled(self) -> None:
        import warnings

        from tifem.Sim_managers.config.schema import CoupledPFParams, SimConfig

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cfg = SimConfig.model_validate(
                yaml.safe_load(_DEMO21_CONFIG_PATH.read_text(encoding="utf-8"))
            )

        dmg = cfg.physics.damage
        assert dmg is not None and dmg.enabled
        assert dmg.solver_approach == "explicit"
        assert dmg.pf_type == "coupled"
        assert dmg.pf_coupling == "coupled"
        assert dmg.pf_viscosity > 0 and dmg.pf_viscosity_asb > 0
        assert cfg.physics.mechanics.analysis_type == "explicit_dynamic"
        assert cfg.solver.damage is None, "explicit PF has no inner stagger solve"
        mat = cfg.materials[0]
        assert isinstance(mat.PF_model.params, CoupledPFParams)
        assert mat.PF_model.params.spall.model == "zhang_spall_pfczm"
        assert mat.PF_model.params.asb.model == "canonical"
        # Elastic bulk, no EOS (the EOS shell is demo fem/26); the elastic ASB drive is pinned.
        assert mat.EOS is None
        assert mat.PF_model.params.spall.volumetric_tangent == "elastic_bulk"
        drive = mat.PF_model.params.asb.drive
        assert drive is not None and drive.elastic is True and drive.plastic is False
        assert mat.yield_scatter_std > 0 and mat.yield_scatter_seed is not None

    def test_both_damage_fields_bounded_zero_one(self, demo21_coupled_run: dict[str, Any]) -> None:
        steps = demo21_coupled_run["steps"]
        assert steps, "no output steps captured"
        for idx, fields in enumerate(steps):
            phi_t, phi_s = _damage_fields(demo21_coupled_run, fields)
            for name, phi in (("spall", phi_t), ("shear", phi_s)):
                assert phi is not None, f"step {idx}: {name} damage field missing"
                assert np.all(np.isfinite(phi)), f"step {idx}: non-finite {name} phi"
                assert phi.min() >= -1.0e-12 and phi.max() <= 1.0 + 1.0e-12, (
                    f"step {idx}: {name} phi in [{phi.min():.3e}, {phi.max():.3e}]"
                )

    def test_spall_and_asb_localize_distinctly(self, demo21_coupled_run: dict[str, Any]) -> None:
        """Both drivers activate and the fields differ (relative L2 > 1e-6), so neither saturates the other."""
        phi_t, phi_s = _damage_fields(demo21_coupled_run, demo21_coupled_run["steps"][-1])
        assert phi_t is not None and phi_s is not None
        diagnostic = (
            f"spall max={phi_t.max():.4e} std={phi_t.std():.4e}; "
            f"shear max={phi_s.max():.4e} std={phi_s.std():.4e}"
        )
        assert phi_t.max() > 0.0, "spall driver never activated; " + diagnostic
        assert phi_s.max() > 0.0, "ASB driver never activated; " + diagnostic
        l2_ref = max(float(np.linalg.norm(phi_t)), float(np.linalg.norm(phi_s)), 1.0e-30)
        assert float(np.linalg.norm(phi_t - phi_s)) / l2_ref > 1.0e-6, diagnostic

    def test_yield_scatter_field_allocated_and_nondegenerate(
        self, demo21_coupled_run: dict[str, Any]
    ) -> None:
        sim = getattr(demo21_coupled_run["strategy"], "_sim", None)
        assert sim is not None
        field = getattr(sim, "yield_scale_by_elem", None)
        assert field is not None, "yield_scale_by_elem not allocated despite yield_scatter_std > 0"
        ys = field.to_numpy().reshape(-1)
        assert ys.shape[0] == sim.domain_manager.NELM
        assert np.all(np.isfinite(ys))
        assert float(ys.min()) >= 0.05 - 1e-12 and float(ys.max()) <= 3.0 + 1e-12
        assert float(ys.std()) > 0.0
