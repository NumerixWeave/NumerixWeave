"""Neighbor maps built per face from boundary policies: periodic wraps, Neumann clamps,
Dirichlet reflects inward, and identical policies share storage."""

from itertools import combinations, product

import pytest


def _grid_config(dims: int, stencil: int) -> dict[str, object]:
    domains = {2: (6.0, 8.0), 3: (6.0, 8.0, 10.0)}
    return {
        "space_step": 1.0,
        "length_factor": 1.0,
        "physical_domain": domains[dims],
        "stencil": stencil,
    }


def _expected_index(
    index: int,
    tap: int,
    stencil: int,
    size: int,
    lower_kind: str,
    upper_kind: str,
) -> int:
    raw = index - ((stencil - 1) // 2 - tap)
    if raw < 0:
        if lower_kind == "periodic":
            return size + raw
        if lower_kind == "neumann":
            return 0
        return -raw
    if raw >= size:
        if upper_kind == "periodic":
            return raw - size
        if upper_kind == "neumann":
            return size - 1
        return 2 * (size - 1) - raw
    return raw


def _mixed_3d_policy():
    from tipf.bcs.schema import FieldBCConfig

    return FieldBCConfig.model_validate(
        {
            "x_min": {"kind": "periodic"},
            "x_max": {"kind": "periodic"},
            "y_min": {"kind": "neumann"},
            "y_max": {"kind": "dirichlet", "value": [1.0]},
            "z_min": {"kind": "dirichlet", "value": [2.0]},
            "z_max": {"kind": "neumann"},
        }
    )


class TestNeighborBuilder:
    @pytest.mark.unit
    @pytest.mark.taichi
    def test_all_periodic_and_all_neumann_maps_in_2d_and_3d(
        self, skip_if_no_taichi, taichi_initialized
    ):
        """Uniform 2-D/3-D policies preserve 3- and 5-point layouts."""
        from tipf.bcs.neighbor_builder import build_neighbor_map
        from tipf.bcs.schema import FieldBCConfig
        from tipf.grid import grid_2D, grid_3D

        for dims, grid_type in ((2, grid_2D), (3, grid_3D)):
            for stencil, kind in product((3, 5), ("periodic", "neumann")):
                grid = grid_type(_grid_config(dims, stencil))
                policy = FieldBCConfig.uniform(kind, dims)
                nmap = build_neighbor_map(grid, policy)
                arrays = nmap.field.to_numpy()
                assert len(set(grid.d_size)) == dims

                for axis_name, size in zip("xyz"[:dims], grid.d_size, strict=True):
                    assert arrays[axis_name].shape == (*grid.d_size, stencil)
                    lower = arrays[axis_name][(0,) * dims + (0,)]
                    upper = arrays[axis_name][(*tuple(size - 1 for size in grid.d_size), -1)]
                    if kind == "periodic":
                        assert lower == size - (stencil - 1) // 2
                        assert upper == (stencil - 1) // 2 - 1
                    else:
                        assert lower == 0
                        assert upper == size - 1

    @pytest.mark.unit
    @pytest.mark.taichi
    def test_mixed_dirichlet_and_neumann_axes_never_wrap_dirichlet(
        self, skip_if_no_taichi, taichi_initialized
    ):
        """Dirichlet reflects inward while Neumann omits exterior links."""
        from tipf.bcs.neighbor_builder import build_neighbor_map
        from tipf.grid import grid_3D

        for stencil in (3, 5):
            grid = grid_3D(_grid_config(3, stencil))
            arrays = build_neighbor_map(grid, _mixed_3d_policy()).field.to_numpy()
            last_x, last_y, last_z = (size - 1 for size in grid.d_size)
            radius = (stencil - 1) // 2

            assert arrays["x"][0, 0, 0, 0] == last_x + 1 - radius  # periodic wraps
            assert arrays["y"][0, 0, 0, 0] == 0  # Neumann clamps
            assert arrays["z"][0, 0, 0, 0] == radius  # Dirichlet reflects inward
            assert arrays["z"][0, 0, 0, 0] != last_z
            assert arrays["y"][last_x, last_y, last_z, -1] == last_y - radius
            assert arrays["z"][last_x, last_y, last_z, -1] == last_z
            for axis_name, size in zip("xyz", grid.d_size, strict=True):
                assert arrays[axis_name].min() >= 0
                assert arrays[axis_name].max() < size

    @pytest.mark.unit
    @pytest.mark.taichi
    def test_2d_mixed_policy_follows_per_face_rules(self, skip_if_no_taichi, taichi_initialized):
        """Neumann on x and periodic on y resolve independently at every 2-D tap."""
        from tipf.bcs.neighbor_builder import build_neighbor_map
        from tipf.bcs.schema import FieldBCConfig
        from tipf.grid import grid_2D

        grid = grid_2D(_grid_config(2, 3))
        policy = FieldBCConfig.model_validate(
            {
                "x_min": {"kind": "neumann"},
                "x_max": {"kind": "neumann"},
                "y_min": {"kind": "periodic"},
                "y_max": {"kind": "periodic"},
            }
        )
        arrays = build_neighbor_map(grid, policy).field.to_numpy()
        kinds = {"x": ("neumann", "neumann"), "y": ("periodic", "periodic")}
        for axis, axis_name in enumerate("xy"):
            for point in product(*(range(size) for size in grid.d_size)):
                for tap in range(grid.stencil):
                    expected = _expected_index(
                        point[axis], tap, grid.stencil, grid.d_size[axis], *kinds[axis_name]
                    )
                    assert arrays[axis_name][(*point, tap)] == expected

    @pytest.mark.unit
    @pytest.mark.taichi
    def test_all_periodic_bcconfig_reuses_primary_map(self, skip_if_no_taichi, taichi_initialized):
        from tipf.bcs.neighbor_builder import build_neighbor_map
        from tipf.bcs.schema import BCConfig
        from tipf.grid import grid_3D

        grid = grid_3D(_grid_config(3, 3))
        assert build_neighbor_map(grid, BCConfig()) is grid.primary_neighbor_map

    @pytest.mark.unit
    @pytest.mark.taichi
    def test_3d_faces_edges_and_corners_follow_incident_face_kinds(
        self, skip_if_no_taichi, taichi_initialized
    ):
        """All 6 face centers, 12 edge centers, and 8 corners are order independent."""
        from tipf.bcs.neighbor_builder import build_neighbor_map
        from tipf.grid import grid_3D

        grid = grid_3D(_grid_config(3, 3))
        policy = _mixed_3d_policy()
        arrays = build_neighbor_map(grid, policy).field.to_numpy()
        assert grid.d_size == (7, 9, 11)
        lasts = tuple(size - 1 for size in grid.d_size)
        mids = tuple(last // 2 for last in lasts)

        face_centers = {
            tuple(0 if axis == fixed else mids[axis] for axis in range(3)) for fixed in range(3)
        } | {
            tuple(lasts[axis] if axis == fixed else mids[axis] for axis in range(3))
            for fixed in range(3)
        }
        edge_centers = {
            tuple(bounds.get(axis, mids[axis]) for axis in range(3))
            for axes in combinations(range(3), 2)
            for upper_sides in product((False, True), repeat=2)
            for bounds in (
                {
                    axes[0]: lasts[axes[0]] if upper_sides[0] else 0,
                    axes[1]: lasts[axes[1]] if upper_sides[1] else 0,
                },
            )
        }
        corners = set(product(*((0, last) for last in lasts)))

        assert len(face_centers) == 6
        assert len(edge_centers) == 12
        assert len(corners) == 8

        axis_faces = (
            ("x", "x_min", "x_max"),
            ("y", "y_min", "y_max"),
            ("z", "z_min", "z_max"),
        )
        for point in face_centers | edge_centers | corners:
            for axis, (axis_name, lower_name, upper_name) in enumerate(axis_faces):
                lower_kind = getattr(policy, lower_name).kind
                upper_kind = getattr(policy, upper_name).kind
                for tap in range(grid.stencil):
                    expected = _expected_index(
                        point[axis],
                        tap,
                        grid.stencil,
                        grid.d_size[axis],
                        lower_kind,
                        upper_kind,
                    )
                    assert arrays[axis_name][(*point, tap)] == expected

    @pytest.mark.unit
    @pytest.mark.taichi
    def test_field_specific_maps_are_reused_only_for_identical_policies(
        self, skip_if_no_taichi, taichi_initialized
    ):
        """Equal face-kind signatures share storage; differing kinds do not."""
        from tipf.bcs.neighbor_builder import build_field_neighbor_maps
        from tipf.bcs.schema import FieldBCConfig
        from tipf.grid import grid_2D

        periodic = FieldBCConfig.uniform("periodic", 2)
        same_grid = grid_2D(_grid_config(2, 3))
        same = build_field_neighbor_maps(
            same_grid,
            {"phis": periodic, "c": periodic.model_copy(deep=True)},
        )
        assert same["phis"] is same_grid.primary_neighbor_map
        assert same["c"] is same["phis"]

        mixed = FieldBCConfig.model_validate(
            {
                "x_min": {"kind": "neumann"},
                "x_max": {"kind": "neumann"},
                "y_min": {"kind": "periodic"},
                "y_max": {"kind": "periodic"},
            }
        )
        split_grid = grid_2D(_grid_config(2, 3))
        split = build_field_neighbor_maps(split_grid, {"phis": periodic, "c": mixed})
        assert split["phis"] is split_grid.primary_neighbor_map
        assert split["c"] is not split["phis"]
        assert split["c"].field.to_numpy()["x"][0, 0, 0] == 0
        assert split["phis"].field.to_numpy()["x"][0, 0, 0] == split_grid.d_size[0] - 1
