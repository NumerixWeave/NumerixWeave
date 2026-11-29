"""Demo 12 coupled PFF: phi_spall and phi_shear are both emitted and evolve independently.

The shipped config runs ~60 explicit steps on an in-memory 2x2x2 HEX8 cube
with a 100 ns rigid-wall impact ramp.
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
_DEMO12_CONFIG_PATH = (
    _REPO_ROOT / "examples" / "fem" / "demos" / "12_expdyn_tl_jc_coupled_pff" / "config.yaml"
)


def _load_demo12_raw_for_short_horizon(tmp_path: Path) -> dict[str, Any]:
    """Shipped demo-12 YAML with a 60-step fixed-dt horizon and per-step output."""
    raw = yaml.safe_load(_DEMO12_CONFIG_PATH.read_text(encoding="utf-8"))

    raw["mesh"]["file"] = str(tmp_path / "tiny_hex8.inp")

    # Short-horizon override: ~60 explicit-dynamic steps with a dt sized
    # for the 1 mm tiny-mesh CFL bound (h=0.5mm element edge, c≈5050 m/s
    # in AISI 4340 → CFL dt ≈ 1.0e-7 s; take 1e-8 s ≈ 0.1·CFL for safety).
    # 60 steps × 1e-8 s = 600 ns total — enough for a longitudinal wave
    # to traverse the 1 mm cube ~3 times and drive both PF residuals
    # past their activation thresholds under the 200 m/s impact BC.
    raw["solver"]["time"]["n_steps"] = 60
    raw["solver"]["time"]["dt"] = 1.0e-8
    raw["solver"]["time"]["total"] = 1.0e-3  # ignored when n_steps is set
    raw["solver"]["damage"]["max_stagger"] = 2  # 2 PF inner iterations
    raw["physics"]["damage"].pop("erosion", None)
    raw["materials"][0]["PF_model"]["params"]["asb"]["Gc"] = 1.0e3

    # Aggressive test-only impact: the demo's canonical 5 µs cosine ramp
    # decelerates gradually; the first 600 ns barely touches the BC.
    # For the short-horizon regression we shorten t_end to ~0.1 µs so
    # the deceleration generates a real compressive shock within the
    # window. Initial velocity unchanged (200 m/s downward) — this just
    # makes the wall feel "rigid" sooner.
    for d_bc in raw["boundary_conditions"].get("dirichlet", []):
        val = d_bc.get("value")
        if isinstance(val, dict) and val.get("type") == "cosine_ramp":
            val["t_end"] = 1.0e-7  # 100 ns rigid-wall transition

    raw["output"]["directory"] = str(tmp_path / "out_demo12_coupled")
    raw["output"]["mode"] = "step_count"
    raw["output"]["frequency"] = 1  # write every step
    raw["output"]["format"] = "vtu"
    raw.pop("debug", None)
    return raw


def _run_demo12_short_horizon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Run the short horizon and capture each ``_get_output_fields`` payload."""
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)

    raw = _load_demo12_raw_for_short_horizon(tmp_path)
    config = SimConfig(**raw)

    scale = 1.0e-3  # 1 mm cube
    monkeypatch.setattr(
        MeshFactory,
        "create",
        staticmethod(
            lambda _config: hex8_box(
                (2, 2, 2), (scale, scale, scale), {"impact_face": "z-", "free_face": "z+"}
            )
        ),
    )

    manager = UnifiedSimManager(config=config)

    captured_steps: list[dict[str, np.ndarray]] = []
    original_get_output = manager.strategy._get_output_fields

    def recording_get_output() -> dict[str, np.ndarray]:
        fields = original_get_output()
        # Deep-copy arrays — strategy may overwrite the underlying buffers.
        captured_steps.append({k: np.asarray(v).copy() for k, v in fields.items()})
        return fields

    manager.strategy._get_output_fields = recording_get_output

    manager.run()

    return {
        "config": config,
        "manager": manager,
        "steps": captured_steps,
    }


@pytest.fixture(scope="module")
def demo12_coupled_run(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Any]:
    tmp_path = tmp_path_factory.mktemp("demo12_coupled_short")
    with pytest.MonkeyPatch.context() as monkeypatch:
        result = _run_demo12_short_horizon(tmp_path, monkeypatch)
    return result


@pytest.mark.gpu
class TestDemo12Coupled:
    def test_demo12_config_validates_as_coupled(self):
        """The shipped YAML validates as coupled PFF with ``CoupledPFParams{asb, spall}``."""
        from tifem.Sim_managers.config.schema import (
            CoupledPFParams,
            SimConfig,
        )

        raw = yaml.safe_load(_DEMO12_CONFIG_PATH.read_text(encoding="utf-8"))
        cfg = SimConfig.model_validate(raw)

        assert cfg.physics.damage is not None
        assert cfg.physics.damage.enabled is True
        assert cfg.physics.damage.pf_type == "coupled", (
            f"expected physics.damage.pf_type='coupled', got {cfg.physics.damage.pf_type!r}"
        )
        assert cfg.physics.damage.solver_approach == "damage_solver", (
            "solver_approach stays 'damage_solver' (FISTA)"
        )

        pf = cfg.materials[0].PF_model
        assert pf is not None
        assert pf.pf_type == "coupled"
        assert isinstance(pf.params, CoupledPFParams), (
            f"expected CoupledPFParams, got {type(pf.params).__name__}"
        )
        # asb sub-section sanity (canonical preset requires Gc + ell).
        assert pf.params.asb.Gc is not None and pf.params.asb.Gc > 0
        assert pf.params.asb.ell is not None and pf.params.asb.ell > 0
        # spall sub-section sanity (zhang_spall_pfczm requires Gf, ft, b).
        assert pf.params.spall.Gf is not None and pf.params.spall.Gf > 0
        assert pf.params.spall.ft is not None and pf.params.spall.ft > 0
        assert pf.params.spall.b is not None and pf.params.spall.b > 0

    def test_demo12_coupled_emits_both_phi_fields(self, demo12_coupled_run):
        """Every step emits ``phi_spall`` and ``phi_shear`` and no single-mode ``phi``."""
        steps = demo12_coupled_run["steps"]
        assert steps, "no output steps captured"

        for idx, fields in enumerate(steps):
            assert "phi_spall" in fields, (
                f"step {idx}: 'phi_spall' missing from output fields. Got keys: {sorted(fields)}"
            )
            assert "phi_shear" in fields, (
                f"step {idx}: 'phi_shear' missing from output fields. Got keys: {sorted(fields)}"
            )
            # Single-mode aliases must NOT appear in coupled mode.
            assert "phi" not in fields, (
                f"step {idx}: single-mode 'phi' key leaked into coupled output"
            )

    def test_demo12_coupled_fields_evolve_independently(self, demo12_coupled_run):
        """``phi_shear`` activates and differs from ``phi_spall`` at some step."""
        steps = demo12_coupled_run["steps"]
        assert steps, "no output steps captured"

        max_diff_per_step: list[float] = []
        max_shear_per_step: list[float] = []
        for fields in steps:
            phi_s = np.asarray(fields["phi_spall"])
            phi_sh = np.asarray(fields["phi_shear"])
            max_diff_per_step.append(float(np.max(np.abs(phi_s - phi_sh))))
            max_shear_per_step.append(float(np.max(phi_sh)))

        overall_max_shear = max(max_shear_per_step)
        overall_max_diff = max(max_diff_per_step)

        diagnostic = (
            "demo12 coupled-PFF independence trace:\n"
            f"  steps captured = {len(steps)}\n"
            f"  max(phi_shear)         per step = {max_shear_per_step}\n"
            f"  max|phi_spall-phi_shear| per step = {max_diff_per_step}\n"
            f"  overall max(phi_shear)  = {overall_max_shear:.6e}\n"
            f"  overall max|phi_spall-phi_shear| = {overall_max_diff:.6e}\n"
        )

        assert overall_max_shear > 0.0, (
            "degenerate-pass guard: phi_shear is zero everywhere "
            "across all captured steps — shear PF driver never activated. "
            "Tune material.PF_model.params.asb.{Gc,ell} downward.\n" + diagnostic
        )
        assert overall_max_diff > 0.0, (
            "max|phi_spall - phi_shear| == 0 across all captured steps "
            "— the two damage fields did not evolve independently.\n" + diagnostic
        )
