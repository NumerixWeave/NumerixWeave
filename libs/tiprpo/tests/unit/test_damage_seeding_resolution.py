"""Pattern-seed admission: the mesh must resolve ell0 and the seed family must be the material's."""

from __future__ import annotations

import numpy as np
import pytest

from tiprpo.pre.damage_seeding import (
    MIN_SEED_ELL_OVER_H,
    DamagePatterns3D,
    check_seed_family,
    check_seed_resolution,
    seed_node_spacing,
)


class TestResolution:
    def test_threshold_is_one_node_spacing(self):
        assert MIN_SEED_ELL_OVER_H == 1.0

    @pytest.mark.parametrize(
        ("ell0", "h"),
        [
            pytest.param(1.0e-3, 0.78125e-3, id="demo15-redesign-1.28"),
            pytest.param(5.0e-4, 5.0e-4, id="exactly-1"),
            pytest.param(5.0e-4, 5.0e-4 * (1.0 + 5.0e-4), id="rounded-coordinates"),
            pytest.param(5.0e-4, 1.923e-4, id="poc-2.6"),
        ],
    )
    def test_accepts_resolved(self, ell0, h):
        assert check_seed_resolution(ell0, h) == pytest.approx(ell0 / h)

    @pytest.mark.parametrize(
        ("ell0", "h", "ratio"),
        [
            pytest.param(5.0e-4, 25.0e-3 / 12.0, "0.24", id="demo15-as-shipped"),
            pytest.param(5.0e-5, 1.0e-4, "0.5", id="half-an-element"),
            pytest.param(1.0e-3, 25.0e-3 / 24.0, "0.96", id="just-below"),
        ],
    )
    def test_refuses_unresolved_with_the_numbers(self, ell0, h, ratio):
        with pytest.raises(ValueError, match="does not resolve") as exc:
            check_seed_resolution(ell0, h, what="initial_damage[0]")
        msg = str(exc.value)
        assert msg.startswith("initial_damage[0]")
        assert f"ell0/h = {ratio} < 1" in msg
        assert f"ell0 = {ell0:.4g}" in msg
        assert f"h = {h:.4g}" in msg

    def test_custom_minimum(self):
        with pytest.raises(ValueError, match=r"< 2\.6"):
            check_seed_resolution(1.0, 0.5, min_ratio=2.6)

    @pytest.mark.parametrize(("ell0", "h"), [(0.0, 1.0), (1.0, 0.0), (float("nan"), 1.0)])
    def test_rejects_degenerate_input(self, ell0, h):
        with pytest.raises(ValueError, match="finite and > 0"):
            check_seed_resolution(ell0, h)

    @pytest.mark.parametrize(("ratio", "expected"), [(0.24, False), (0.5, False), (1.0, True)])
    def test_threshold_tracks_worst_case_nodal_peak(self, ratio, expected):
        """A plane seed midway between node layers keeps >= 0.75 of its peak from ell0/h = 1."""
        ell0 = 1.0
        h = ell0 / ratio
        pattern = DamagePatterns3D.penny_shaped_crack(
            center=np.zeros(3),
            normal=np.array([0.0, 0.0, 1.0]),
            radius=50.0,
            ell0=ell0,
            profile="gaussian",
        )
        z = (np.arange(-4, 5) + 0.5) * h  # node layers straddle the crack plane
        nodes = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
        assert bool(pattern.eval(nodes).max() >= 0.75) is expected


def _box_mesh(cells, lengths):
    """Structured HEX8 mesh: ``cells`` per axis over a box of ``lengths``, as (nodes, icon)."""
    nx, ny, nz = cells
    axes = [np.linspace(0.0, length, k + 1) for k, length in zip(cells, lengths, strict=True)]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    node = np.arange(nodes.shape[0]).reshape(nx + 1, ny + 1, nz + 1)
    i, j, k = (a.ravel() for a in np.meshgrid(*map(np.arange, cells), indexing="ij"))
    icon = np.stack(
        [
            node[i, j, k], node[i + 1, j, k], node[i + 1, j + 1, k], node[i, j + 1, k],
            node[i, j, k + 1], node[i + 1, j, k + 1], node[i + 1, j + 1, k + 1],
            node[i, j + 1, k + 1],
        ],
        axis=1,
    )  # fmt: skip
    return nodes, icon


# fem/14/17 base mesh: 0.5 x 0.5 x 1.0 mm elements.
_NODES, _ICON = _box_mesh((20, 20, 10), (10.0, 10.0, 10.0))


class TestSeedNodeSpacing:
    """``h`` is the spacing the seed band is sampled at, not the smallest node distance."""

    NODES, ICON = _NODES, _ICON

    @property
    def BOX(self):
        return {"center": np.full(3, 5.0), "half_widths": np.full(3, 4.0)}

    def test_along_the_long_axis_normal(self):
        h = seed_node_spacing(self.NODES, self.ICON, normal=[0.0, 0.0, 1.0], **self.BOX)
        assert h == pytest.approx(1.0)
        with pytest.raises(ValueError, match=r"ell0/h = 0.5 < 1"):
            check_seed_resolution(0.5, h)

    def test_along_a_short_axis_normal(self):
        h = seed_node_spacing(self.NODES, self.ICON, normal=[0.0, 2.0, 0.0], **self.BOX)
        assert h == pytest.approx(0.5)
        assert check_seed_resolution(0.5, h) == pytest.approx(1.0)

    def test_oblique_normal_reads_the_element_extent(self):
        n = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
        h = seed_node_spacing(self.NODES, self.ICON, normal=n, **self.BOX)
        assert h == pytest.approx((0.5 + 1.0) / np.sqrt(2.0))

    def test_without_a_normal_the_largest_edge(self):
        assert seed_node_spacing(self.NODES, self.ICON, **self.BOX) == pytest.approx(1.0)

    def test_nearest_node_distance_would_have_passed(self):
        """The old measure (median nearest-node distance) reads the short edge."""
        from scipy.spatial import cKDTree

        dist, _ = cKDTree(self.NODES).query(self.NODES, k=2)
        assert np.median(dist[:, 1]) == pytest.approx(0.5)

    def test_quadratic_elements_halve_the_spacing(self):
        nodes, icon = _box_mesh((4, 4, 4), (4.0, 4.0, 4.0))
        icon20 = np.concatenate([icon, icon[:, :8], icon[:, :4]], axis=1)  # 20 columns
        box = {"center": np.full(3, 2.0), "half_widths": np.full(3, 2.0)}
        assert seed_node_spacing(nodes, icon20, normal=[0, 0, 1], **box) == pytest.approx(0.5)

    def test_only_elements_in_the_box_count(self):
        # Coarse half (z > 5) outside the box; the box sees the fine 0.5 mm layers only.
        nodes, icon = _box_mesh((10, 10, 20), (10.0, 10.0, 10.0))
        nodes[:, 2] = np.where(nodes[:, 2] > 5.0, 5.0 + 4.0 * (nodes[:, 2] - 5.0), nodes[:, 2])
        box = {"center": np.array([5.0, 5.0, 2.5]), "half_widths": np.array([5.0, 5.0, 2.5])}
        assert seed_node_spacing(nodes, icon, normal=[0, 0, 1], **box) == pytest.approx(0.5)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            pytest.param({"normal": [0.0, 0.0, 0.0]}, "finite and nonzero", id="zero-normal"),
            pytest.param({"center": np.full(3, 50.0)}, "no element centroid", id="off-mesh"),
        ],
    )
    def test_refuses_degenerate_input(self, kwargs, match):
        args = {**self.BOX, **kwargs}
        with pytest.raises(ValueError, match=match):
            seed_node_spacing(self.NODES, self.ICON, **args)

    def test_refuses_unknown_connectivity(self):
        with pytest.raises(ValueError, match="unsupported connectivity"):
            seed_node_spacing(self.NODES, self.ICON[:, :5], **self.BOX)


class TestFamily:
    @pytest.mark.parametrize("family", ["at1", "at2", "pfczm"])
    def test_matching_family_passes(self, family):
        check_seed_family(family, family)

    def test_unknown_material_family_passes(self):
        check_seed_family("at2", None)

    def test_mismatch_refused(self):
        with pytest.raises(ValueError, match=r"'at2' does not match .* 'at1'") as exc:
            check_seed_family("at2", "at1", what="initial_damage[1]")
        assert "family: at1" in str(exc.value)
        assert "allow_family_mismatch" in str(exc.value)

    def test_mismatch_allowed_explicitly(self):
        check_seed_family("at2", "pfczm", allow_mismatch=True)

    def test_unknown_seed_family_refused(self):
        with pytest.raises(ValueError, match="unknown seed family"):
            check_seed_family("at3", "at1")
