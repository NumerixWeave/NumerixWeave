"""assert_precision_invariant: fields must match optimization.ti_type unless allow-listed."""

from __future__ import annotations

import pytest
import taichi as ti

import tipf.Sim_managers.precision as prec_mod
from tipf.Sim_managers.config.schema import SimConfig
from tipf.Sim_managers.precision import PrecisionInvariantError, assert_precision_invariant


def _make_cfg(ti_type: str) -> SimConfig:
    return SimConfig(
        name="precision_test",
        grid={
            "dims": 2,
            "physical_domain": (1.0, 1.0),
            "space_step": 0.1,
            "n_cells_interface": 4,
        },
        materials={
            "n_phases": 3,
            "n_species": 1,
            "molar_volume": 1e-5,
            "solvent_melting_temp": 1000.0,
        },
        time={"dt": 1e-9, "n_steps": 10},
        optimization={"ti_type": ti_type},
    )


def test_mismatched_dtype_raises_and_matching_dtypes_pass(taichi_initialized):
    cfg = _make_cfg("f64")
    assert_precision_invariant(
        cfg,
        {
            "tipf.Sim_managers.unified_manager.UnifiedSimManager.phi": ti.field(ti.f64, shape=()),
            "tipf.Sim_managers.unified_manager.UnifiedSimManager.c": ti.field(ti.f64, shape=(4,)),
        },
    )

    name = "tipf.test.some_manager.SomeManager.bad_field"
    assert name not in prec_mod.ALLOWED_DIVERGENT_FIELDS
    with pytest.raises(PrecisionInvariantError) as exc_info:
        assert_precision_invariant(cfg, {name: ti.field(dtype=ti.f32, shape=())})
    assert name in str(exc_info.value)
    assert "f64" in str(exc_info.value)


def test_allow_listed_field_may_diverge(taichi_initialized, monkeypatch):
    name = "tipf.Sim_managers.unified_manager.UnifiedSimManager._test_exempt_field"
    monkeypatch.setattr(
        prec_mod,
        "ALLOWED_DIVERGENT_FIELDS",
        prec_mod.ALLOWED_DIVERGENT_FIELDS | frozenset({name}),
    )
    assert_precision_invariant(_make_cfg("f64"), {name: ti.field(dtype=ti.f32, shape=())})


def test_default_fp_must_be_the_working_dtype(taichi_initialized):
    # The session runs under default_fp=f64 (tests/conftest.py).
    prec_mod.assert_default_fp_matches("f64")
    with pytest.raises(ValueError, match=r"ti_type='f32'.*default_fp=f64") as refused:
        prec_mod.assert_default_fp_matches("f32")
    assert "init_taichi_from_env" in str(refused.value)


def test_manager_refuses_a_default_fp_other_than_the_working_dtype(taichi_initialized, tmp_path):
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    cfg = _make_cfg("f32").model_copy(
        update={"output": _make_cfg("f32").output.model_copy(update={"directory": str(tmp_path)})}
    )
    with pytest.raises(ValueError, match=r"ti_type='f32' needs Taichi's default_fp=f32"):
        UnifiedSimManager(cfg)
    # Refused before anything was allocated or written.
    assert not any(tmp_path.iterdir())
