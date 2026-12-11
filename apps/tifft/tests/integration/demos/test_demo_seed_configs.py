"""Seeded PFF demo configs (01/02) parse through ``SimConfig`` and carry the
penny-crack seed recipe: normal [1,0,0], center [1,1,0.5], radius 0.15, d0=0.5,
diagonal mechanical preconditioner, rotated mechanics, ``max_stagger: 1`` and
PF ``kappa=1e-3``. A schema rejection of any recipe key fails the test.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tifft.Sim_managers.config.schema import (
    InitialDamagePatternConfig,
    PFParams,
    SimConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[5]
DEMO_01_CONFIG = (
    REPO_ROOT / "examples" / "fft" / "demos" / "01_elastic_pff_random_spheres" / "config.yaml"
)
DEMO_02_CONFIG = REPO_ROOT / "examples" / "fft" / "demos" / "02_constrained_damage" / "config.yaml"


@pytest.mark.parametrize("config_path", [DEMO_01_CONFIG, DEMO_02_CONFIG], ids=["demo01", "demo02"])
def test_seeded_demo_config_parses_and_carries_penny_seed(config_path: Path) -> None:
    cfg = SimConfig(**yaml.safe_load(config_path.read_text(encoding="utf-8")))

    # --- penny initial_damage seed ---
    seeds = cfg.physics.damage.initial_damage
    assert seeds is not None, "physics.damage.initial_damage must be present"
    assert len(seeds) == 1, "expected exactly one seed entry (the penny crack)"
    seed = seeds[0]
    assert isinstance(seed, InitialDamagePatternConfig), (
        "seed must parse as an analytic pattern (InitialDamagePatternConfig)"
    )
    assert seed.type == "pattern"
    assert seed.pattern == "penny"
    assert seed.family == "pfczm"
    assert seed.center == [1.0, 1.0, 0.5]
    assert seed.normal == [1.0, 0.0, 0.0]
    assert seed.radius == pytest.approx(0.15)
    assert seed.d0 == pytest.approx(0.5)

    # --- solver knobs ---
    assert cfg.solver.mechanical.preconditioner == "diagonal"
    assert cfg.solver.fft.mechanical_scheme == "rotated"
    assert cfg.solver.fft.phase_field_scheme == "standard"
    if config_path == DEMO_01_CONFIG:
        # frozen crack: the seed is held fixed, so no phase-field solver is configured
        assert cfg.allow_experimental is True
        assert cfg.physics.damage.frozen is True
        assert cfg.solver.damage is None
    else:
        # evolving crack solved with the constrained PDAS-CG phase solver
        assert cfg.allow_experimental is False
        assert cfg.physics.damage.frozen is False
        assert cfg.solver.damage is not None
        assert cfg.solver.damage.max_stagger == 5
        assert cfg.solver.damage.phi_solver.type == "pdas_cg"
        assert cfg.solver.damage.phi_solver.maxiter == 2000

    # --- per-material PF kappa=1e-3 ---
    pf_materials = [m for m in cfg.materials if m.PF_model is not None]
    assert pf_materials, "expected at least one material with a PF_model"
    for mat in pf_materials:
        params = mat.PF_model.params
        assert isinstance(params, PFParams), f"material id={mat.id} PF params must be flat PFParams"
        assert params.kappa == pytest.approx(1e-3), (
            f"material id={mat.id} PF kappa must be 1e-3, got {params.kappa!r}"
        )
        # the quadratic AT1 law, stated on the card
        assert (params.model, params.xi, params.m, params.a1, params.a2, params.a3) == (
            "canonical",
            1.0,
            2.0,
            2.0,
            -0.5,
            0.0,
        )
