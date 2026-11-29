"""Reduced smoke test for the grain-structure to FFT elasticity demo."""

from __future__ import annotations

import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEMO_RUN = _REPO_ROOT / "examples/pf/04_grain_structure_to_fft_elasticity/run.py"


def _load_demo_module():
    spec = importlib.util.spec_from_file_location("grain_structure_to_fft_demo", _DEMO_RUN)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_pvd_references_existing_vti(pvd_path: Path) -> None:
    tree = ET.parse(pvd_path)
    datasets = tree.findall(".//DataSet")
    assert datasets, f"manifest has no DataSet entries: {pvd_path}"
    for dataset in datasets:
        rel_path = dataset.attrib["file"]
        assert rel_path.endswith(".vti")
        assert (pvd_path.parent / rel_path).exists()


@pytest.mark.unit
def test_effective_summary_uses_tensor_shear_convention(tmp_path: Path) -> None:
    demo = _load_demo_module()
    stress = np.zeros((2, 2, 3, 3), dtype=float)
    strain = np.zeros((2, 2, 3, 3), dtype=float)
    stress[..., 0, 1] = 20.0
    strain[..., 0, 1] = 0.001
    result = SimpleNamespace(fields={"stress": stress, "strain": strain})

    summary = demo._write_effective_summary(
        [result],
        tmp_path / "effective_stiffness.json",
        applied_eps_xy=0.004,
        elapsed_seconds=1.25,
    )

    assert summary["applied_eps_xy"] == 0.004
    assert summary["effective_shear_xy"] == pytest.approx(10_000.0)
    assert summary["stress_over_applied_eps_xy"] == pytest.approx(5_000.0)


@pytest.mark.unit
def test_loading_component_reads_configured_eps_xy() -> None:
    demo = _load_demo_module()
    raw = {"loading": {"components": [{"field": "eps_xy", "value": 0.003}]}}

    assert demo._loading_component(raw, "eps_xy") == pytest.approx(0.003)


@pytest.mark.e2e
@pytest.mark.slow
def test_grain_structure_to_fft_elasticity_smoke(tmp_path: Path) -> None:
    demo = _load_demo_module()
    result = demo.run_workflow(output_root=tmp_path, tipf_steps=80, fft_depth=3)

    effective = Path(result["effective_stiffness"])
    tipf_pvd = Path(result["tipf_pvd"])
    tifft_pvd = Path(result["tifft_pvd"])
    assert effective.exists()
    assert tipf_pvd.exists()
    assert tifft_pvd.exists()
    _assert_pvd_references_existing_vti(tipf_pvd)
    _assert_pvd_references_existing_vti(tifft_pvd)
    # The homogenized shear modulus must sit inside the Reuss/Voigt bounds
    # of the three phase moduli (config.yaml: G = 8.0 / 11.0 / 14.0) — this
    # is what catches a reintroduced tensor-vs-engineering factor-2 error.
    effective_shear = result["summary"]["effective_shear_xy"]
    assert 8.0 <= effective_shear <= 14.0, effective_shear
    assert result["summary"]["elapsed_seconds"] < 300.0
