"""grid_2D / grid_3D: geometry from the config, boundary-policy-neutral construction,
and a reusable primary neighbor map that drives the free stencils."""

import numpy as np
import pytest


class _BoundaryPolicyTrap(dict):
    """Config mapping that fails if grid construction reads legacy BC state."""

    def __getitem__(self, key):
        if key == "Boundary_conditions":
            raise AssertionError("uniform-grid construction selected a boundary policy")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key == "Boundary_conditions":
            raise AssertionError("uniform-grid construction selected a boundary policy")
        return super().get(key, default)


def _trap_config(dims):
    return _BoundaryPolicyTrap(
        space_step=1.0,
        length_factor=1.0,
        physical_domain=(4.0,) * dims,
        stencil=3,
        Boundary_conditions="must-not-be-read",
    )


@pytest.mark.taichi
def test_grid_geometry_follows_config(
    skip_if_no_taichi, minimal_config_dict, minimal_3d_config_dict
):
    from tipf.grid import grid_2D, grid_3D

    for grid_type, cfg in ((grid_2D, minimal_config_dict), (grid_3D, minimal_3d_config_dict)):
        g = grid_type(cfg)
        expected = tuple(round(d / cfg["space_step"] + 1) for d in cfg["physical_domain"])
        assert g.d_size == expected
        assert g.dx == pytest.approx(cfg["space_step"] / cfg["length_factor"], abs=1e-14)

    g3 = grid_3D(minimal_3d_config_dict)
    assert (g3.nx, g3.ny, g3.nz) == tuple(n - 1 for n in g3.d_size)


@pytest.mark.taichi
def test_construction_is_bc_neutral_and_allocates_unfilled_int32_maps(
    skip_if_no_taichi, taichi_initialized
):
    from tipf.grid import grid_2D, grid_3D

    for grid, dims in ((grid_2D(_trap_config(2)), 2), (grid_3D(_trap_config(3)), 3)):
        assert grid.d_size == (5,) * dims
        primary = grid.primary_neighbor_map
        secondary = grid.allocate_neighbor_map()
        assert secondary is not primary
        for nmap in (primary, secondary):
            assert nmap.field.shape == grid.d_size
            arrays = nmap.field.to_numpy()
            assert all(values.dtype == np.int32 for values in arrays.values())
        assert all(not values.any() for values in primary.field.to_numpy().values())


@pytest.mark.taichi
def test_periodic_fill_wraps_boundaries_and_reuses_primary_map(
    skip_if_no_taichi, taichi_initialized
):
    import taichi as ti

    from tipf.grid import grid_2D, grid_3D

    grid_2d = grid_2D(_trap_config(2))
    grid_3d = grid_3D(_trap_config(3))
    primary_2d = grid_2d.primary_neighbor_map
    primary_3d = grid_3d.primary_neighbor_map

    @ti.kernel
    def fill():
        primary_2d.set_neighbors_periodic()
        primary_3d.set_neighbors_periodic()

    fill()
    fill()

    assert grid_2d.primary_neighbor_map is primary_2d
    assert grid_3d.primary_neighbor_map is primary_3d
    x_2d = primary_2d.field.to_numpy()["x"]
    assert x_2d[0, 0, 0] == grid_2d.d_size[0] - 1
    mid = grid_2d.d_size[0] // 2
    assert tuple(x_2d[mid, mid]) == (mid - 1, mid, mid + 1)
    assert primary_3d.field.to_numpy()["z"][0, 0, 0, 0] == grid_3d.d_size[2] - 1


@pytest.mark.taichi
def test_laplacian_of_quadratic_through_grid_neighbor_map(skip_if_no_taichi, taichi_initialized):
    """The 3-point Laplacian of x^2 + y^2 is 4/dx^2 at an interior point."""
    import taichi as ti

    from tipf.grid import grid_2D
    from tipf.stencils.laplacian import iso_laplacian_compact_karma

    N = 32
    g = grid_2D(
        {
            "space_step": 1.0,
            "physical_domain": (float(N - 1), float(N - 1)),
            "length_factor": 1.0,
            "stencil": 3,
        }
    )
    f = ti.Vector.field(1, dtype=ti.f64, shape=g.d_size)  # the stencil indexes f[I][comp]
    lap = ti.field(dtype=ti.f64, shape=g.d_size)
    neighbors = g.primary_neighbor_map.field
    dx = g.dx

    @ti.kernel
    def init_and_setup():
        g.primary_neighbor_map.set_neighbors_periodic()
        for i, j in f:
            f[i, j][0] = float(i * i + j * j)

    @ti.kernel
    def compute_laplacian():
        for i, j in lap:
            lap[i, j] = iso_laplacian_compact_karma(f, ti.Vector([i, j]), neighbors, dx, 0)

    init_and_setup()
    compute_laplacian()

    mid = N // 2  # periodic wrap of a quadratic breaks the boundary values
    assert lap[mid, mid] == pytest.approx(4.0 / (dx * dx), rel=0.05)
