"""tipf.backend: TI_BACKEND -> working precision, and the Metal scope check (no Metal needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tipf.backend import (
    backend_from_env,
    check_metal_scope,
    with_working_precision,
    working_precision,
)
from tipf.Sim_managers.config.loader import load_sim_config

DEMO_01A = (
    Path(__file__).resolve().parents[5]
    / "examples"
    / "pf"
    / "demos"
    / "01a_three_phase_liquid_layer_gb_2d"
    / "config.yaml"
)


def test_metal_forces_f32_and_cpu_cuda_keep_f64():
    assert working_precision("metal") == "f32"
    assert working_precision("cpu") == "f64"
    assert working_precision("cuda") == "f64"
    assert working_precision("cpu", "f32") == "f32"


def test_backend_from_env(monkeypatch):
    monkeypatch.delenv("TI_BACKEND", raising=False)
    assert backend_from_env() == "cpu"
    monkeypatch.setenv("TI_BACKEND", " Metal ")
    assert backend_from_env() == "metal"
    monkeypatch.setenv("TI_BACKEND", "opengl")
    with pytest.raises(ValueError, match="TI_BACKEND='opengl'"):
        backend_from_env()


def test_with_working_precision_revalidates_only_on_change():
    cfg = load_sim_config(DEMO_01A)
    assert cfg.optimization.ti_type == "f64"
    assert with_working_precision(cfg, "f64") is cfg
    f32 = with_working_precision(cfg, "f32")
    assert f32.optimization.ti_type == "f32"
    assert f32.model_dump(exclude={"optimization"}) == cfg.model_dump(exclude={"optimization"})


def test_metal_scope_check():
    check_metal_scope("f64", "implicit_fd", arch_name="x64")  # not Metal: no-op
    check_metal_scope("f32", "explicit_fd", arch_name="metal")
    check_metal_scope("f32", "imex_fd", arch_name="metal")
    with pytest.raises(ValueError, match="f32 only"):
        check_metal_scope("f64", "explicit_fd", arch_name="metal")
    with pytest.raises(ValueError, match="implicit_fd"):
        check_metal_scope("f32", "implicit_fd", arch_name="metal")
