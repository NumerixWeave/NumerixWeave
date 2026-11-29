"""Regression guard for demo 13 load magnitude after mesh scaling.

The real demo 13 mesh is stored in millimetres and scaled to metres via
``mesh.scale_factor = 1e-3``. The top-face displacement ramp must therefore be
specified in metres as well. A previous config used ``end = 0.01`` while also
documenting that value as a 1% nominal strain, which actually imposed 1000%
total strain on the 1 mm tall scaled specimen and caused immediate Newton
nonconvergence on the very first step.
"""

from __future__ import annotations

from pathlib import Path

import meshio
import pytest
import yaml


@pytest.mark.unit
def test_demo13_top_ramp_matches_documented_nominal_strain(demo_meshes):
    demo_meshes("fem13_notched_bar")
    demo_dir = Path(__file__).parent.parent / "demos" / "13_qs_tl_powerlaw_volumetric_pff"
    config_path = demo_dir / "config.yaml"

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    mesh = meshio.read(demo_dir / raw["mesh"]["file"])
    scale = float(raw["mesh"].get("scale_factor", 1.0))
    points = mesh.points * scale
    span_y = float(points[:, 1].max() - points[:, 1].min())

    top_ramp = next(
        dbc
        for dbc in raw["boundary_conditions"]["dirichlet"]
        if dbc["field"] == "displacement" and dbc["region"] == "top" and dbc["components"] == ["y"]
    )
    end_disp = float(top_ramp["value"]["end"])

    assert span_y > 0.0
    assert end_disp / span_y == pytest.approx(0.01, rel=0.0, abs=1e-12)
