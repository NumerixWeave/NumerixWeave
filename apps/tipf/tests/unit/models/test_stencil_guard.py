"""Both models reject a non-3-point neighbor-map grid at construction.

Their dispatched stencils hardcode a 3-wide map (center index 1); a wider map
would be read silently with shifted neighbors.
"""

from __future__ import annotations

from typing import Any

import pytest
import taichi as ti


@pytest.mark.taichi
def test_kks_rejects_non_3pt_stencil_grid(
    minimal_config_dict: dict[str, Any], tmp_path, taichi_initialized: Any, uniform_boundary_plan
) -> None:
    if taichi_initialized is None:
        pytest.skip("taichi not installed")

    from tipf.grid import grid_2D
    from tipf.Models.kks import KKSModel

    cfg = dict(minimal_config_dict)
    cfg["stencil"] = 5
    grid = grid_2D(cfg)
    with pytest.raises(ValueError, match=r"grid\.stencil == 3"):
        KKSModel(
            cfg,
            grid,
            str(tmp_path / "kks_stencil5") + "/",
            dtype=ti.f64,
            boundary_plan=uniform_boundary_plan(grid, fields={"phis": 3, "c": 1}),
        )


@pytest.mark.taichi
def test_binary_ac_rejects_non_3pt_stencil_grid(
    tmp_path, taichi_initialized: Any, uniform_boundary_plan
) -> None:
    if taichi_initialized is None:
        pytest.skip("taichi not installed")

    from tipf.grid import grid_2D
    from tipf.Models.binary_ac import BinaryAllenCahn

    cfg = {
        "dimensions": 2,
        "space_step": 1.0,
        "length_factor": 1.0,
        "physical_domain": (6.0, 4.0),
        "stencil": 5,
        "number_of_cells_in_the_interface": 4,
        "interface_energy_01": 1.0,
        "mobility_01": 1.0,
    }
    grid = grid_2D(cfg)
    with pytest.raises(ValueError, match=r"grid\.stencil == 3"):
        BinaryAllenCahn(
            cfg,
            grid,
            str(tmp_path / "binary_stencil5"),
            dtype=ti.f64,
            boundary_plan=uniform_boundary_plan(grid),
        )
