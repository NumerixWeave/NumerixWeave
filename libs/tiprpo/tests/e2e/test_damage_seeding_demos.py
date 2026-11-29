"""Damage-seeding demos 02 (penny crack) and 03 (curved band) end to end, explicit and implicit.

The implicit config injects the demo layer's ``TisolversFistaBridge``.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest
import vtk
import yaml
from vtk.util import numpy_support as vtk_np

_DEMOS = Path(__file__).resolve().parents[4] / "examples" / "damage_seeding"
_PENNY = _DEMOS / "02_pf_czm_penny_crack"
_CURVED = _DEMOS / "03_pf_czm_curved_band"


def _load_demo_module(demo_dir: Path):
    run_path = demo_dir / "run.py"
    spec = importlib.util.spec_from_file_location(f"damage_seeding_demo_{demo_dir.name}", run_path)
    assert spec is not None and spec.loader is not None, f"Could not load {run_path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_vti_cell_field(path: Path, name: str, dims: tuple[int, int, int]) -> np.ndarray:
    reader = vtk.vtkXMLImageDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    array = reader.GetOutput().GetCellData().GetArray(name)
    assert array is not None, f"{path} has no {name!r} cell array"
    return vtk_np.vtk_to_numpy(array).reshape(dims, order="F")


@pytest.mark.slow
@pytest.mark.parametrize(
    ("demo_dir", "config_name", "method"),
    [
        (_PENNY, "config.yaml", "explicit_fft"),
        (_CURVED, "config.yaml", "explicit_fft"),
        (_PENNY, "config_implicit.yaml", "implicit"),
    ],
    ids=["penny-explicit", "curved-explicit", "penny-implicit"],
)
def test_demo_seeds_an_admissible_crack(
    capsys: pytest.CaptureFixture[str], demo_dir: Path, config_name: str, method: str
) -> None:
    config = demo_dir / config_name
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert raw["seeding"]["equilibrium"]["method"] == method
    dims = tuple(int(n) for n in raw["run"]["grid_size"])

    out_path = _load_demo_module(demo_dir).main(config)
    try:
        assert out_path.exists()
        # A no-op equilibration would still return the (bounded, finite) seed cap.
        match = re.search(r"iterations=(\d+)", capsys.readouterr().out)
        assert match is not None
        assert int(match.group(1)) > 0

        damage = _read_vti_cell_field(out_path, "damage", dims)
        assert np.all(np.isfinite(damage))
        assert np.all(damage >= -1e-6)
        assert np.all(damage <= 1.0 + 1e-6)
        assert float(damage.max()) > 0.5
        if method == "explicit_fft":
            assert np.all(np.isfinite(_read_vti_cell_field(out_path, "history", dims)))
    finally:
        out_path.unlink(missing_ok=True)
