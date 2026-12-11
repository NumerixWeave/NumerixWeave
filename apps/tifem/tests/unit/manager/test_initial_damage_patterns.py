"""InitialDamagePatternConfig validates the pore/penny pattern geometry and warns on AT2
settings the seeder cannot honour; _apply_pattern dispatches each pattern to the matching
PF_PatternSeeder run method."""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec, patch

import numpy as np
import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import InitialDamagePatternConfig
from tifem.Sim_managers.initial_damage import _apply_pattern
from tiprpo.pre.damage_seeding import PF_PatternSeeder

ELLIPSOID_AXES = [1.0, 0.8, 0.5]


def _base_kwargs(**overrides):
    payload = {
        "type": "pattern",
        "pattern": "sphere",
        "family": "at2",
        "center": [0.0, 0.0, 0.0],
        "Gf": 2.7e3,
        "ft": 1.0e9,
        "E0": 210.0e9,
        "ell0": 5.0e-4,
        "d0": 0.999,
        "profile": "exp",
    }
    payload.update(overrides)
    return payload


def _cfg(**overrides) -> InitialDamagePatternConfig:
    return InitialDamagePatternConfig(**_base_kwargs(**overrides))


class TestSchema:
    @pytest.mark.parametrize(
        "overrides, expected",
        [
            pytest.param({"radius": 1.0}, {"radius": 1.0, "semi_axes": None}, id="sphere"),
            pytest.param(
                {"pattern": "ellipsoid", "semi_axes": ELLIPSOID_AXES},
                {"semi_axes": ELLIPSOID_AXES, "radius": None},
                id="ellipsoid",
            ),
            pytest.param(
                {"pattern": "superellipsoid", "semi_axes": ELLIPSOID_AXES, "exponent": 3},
                {"exponent": 3},
                id="superellipsoid",
            ),
            pytest.param(
                {"pattern": "superellipsoid", "semi_axes": ELLIPSOID_AXES},
                {"exponent": None},
                id="superellipsoid-omitted-exponent",
            ),
            pytest.param(
                {
                    "pattern": "penny",
                    "center": [0.0, 0.0, 25.0e-3],
                    "normal": [0.0, 0.0, 1.0],
                    "radius": 1.5e-3,
                    "profile": "gaussian",
                },
                {"pattern": "penny", "semi_axes": None},
                id="penny",
            ),
            pytest.param(
                {"radius": 1.0, "surface_eps": 0.0, "fd_grad": True},
                {"surface_eps": 0.0, "fd_grad": True},
                id="surface_eps-fd_grad",
            ),
        ],
    )
    def test_accepts(self, overrides, expected):
        cfg = _cfg(**overrides)
        for key, value in expected.items():
            assert getattr(cfg, key) == value

    @pytest.mark.parametrize(
        "overrides",
        [
            pytest.param({"radius": 1.0, "semi_axes": [1.0, 1.0, 1.0]}, id="semi_axes-on-sphere"),
            pytest.param({"radius": 1.0, "normal": [0.0, 0.0, 1.0]}, id="normal-on-sphere"),
            pytest.param(
                {"pattern": "ellipsoid", "semi_axes": ELLIPSOID_AXES, "radius": 1.0},
                id="radius-on-ellipsoid",
            ),
        ],
    )
    def test_unused_geometry_keys_are_kept_not_rejected(self, overrides):
        cfg = _cfg(**overrides)
        for key, value in overrides.items():
            assert getattr(cfg, key) == value

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"pattern": "box"}, "pattern"),
            ({}, "requires 'radius'"),
            ({"pattern": "ellipsoid"}, "requires 'semi_axes'"),
            ({"pattern": "penny", "normal": [0.0, 0.0, 1.0]}, "requires 'radius'"),
            ({"pattern": "ellipsoid", "semi_axes": [1.0, 0.0, 1.0]}, r"semi_axes|> 0"),
            ({"radius": 1.0, "exponent": 1.5}, "exponent"),
            ({"radius": 1.0, "exponent": 25.0}, "exponent"),
            ({"radius": 1.0, "surface_eps": -0.1}, "surface_eps"),
            ({"radius": 0}, "radius"),
            ({"radius": 1.0, "rotation": [0.0, 0.0, 1.0]}, "Extra inputs are not permitted"),
        ],
    )
    def test_rejects(self, overrides, match):
        with pytest.raises(ValidationError, match=match):
            _cfg(**overrides)

    @pytest.mark.parametrize(
        "overrides, match",
        [
            pytest.param({"profile": "gaussian", "radius": 1.0}, "profile", id="non-exp-pore"),
            pytest.param(
                {"pattern": "superellipsoid", "exponent": 8.0, "semi_axes": [1, 1, 1]},
                "frac_need_clamp",
                id="superellipsoid-n-gt-3",
            ),
            pytest.param(
                {"pattern": "ellipsoid", "semi_axes": ELLIPSOID_AXES, "exponent": 8.0},
                "ignores 'exponent'",
                id="ellipsoid-unused-exponent",
            ),
        ],
    )
    def test_at2_warnings(self, overrides, match):
        with pytest.warns(UserWarning, match=match):
            _cfg(**overrides)

    @pytest.mark.parametrize(
        "overrides",
        [
            pytest.param({"radius": 1.0}, id="at2-exp-sphere"),
            pytest.param(
                {"pattern": "superellipsoid", "exponent": 3.0, "semi_axes": ELLIPSOID_AXES},
                id="at2-superellipsoid-n-eq-3",
            ),
            pytest.param(
                {
                    "pattern": "superellipsoid",
                    "family": "pfczm",
                    "exponent": 8.0,
                    "semi_axes": ELLIPSOID_AXES,
                },
                id="pfczm-superellipsoid-n-gt-3",
            ),
            pytest.param(
                {
                    "pattern": "penny",
                    "profile": "gaussian",
                    "radius": 1.0,
                    "normal": [0.0, 0.0, 1.0],
                },
                id="at2-gaussian-penny",
            ),
        ],
    )
    def test_no_warning(self, overrides):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            _cfg(**overrides)
        user = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        assert user == []


def _mock_run(n_pts: int = 16) -> MagicMock:
    run = MagicMock()
    run.result.d_points = np.zeros(n_pts)
    run.result.H_seed_floor_points = np.zeros(n_pts)
    run.result.ok = True
    run.result.message = ""
    run.result.residual_inf_points_clamped = 0.0
    return run


class _Position:
    def to_numpy(self):
        return np.zeros((8, 3))


@pytest.fixture
def seeder():
    """Autospec PF_PatternSeeder with every FFT seeder patched out."""
    with (
        patch("tiprpo.pre.damage_seeding.PFCZMSeederFFT"),
        patch("tiprpo.pre.damage_seeding.PFAT1SeederFFT"),
        patch("tiprpo.pre.damage_seeding.PFAT2SeederFFT"),
        patch("tiprpo.pre.damage_seeding.PF_PatternSeeder") as seeder_cls,
        patch(
            "tifem.Sim_managers.initial_damage._compute_gp_xyz",
            return_value=np.zeros((8, 3)),
        ),
    ):
        instance = create_autospec(PF_PatternSeeder, instance=True)
        for name in (
            "run_penny",
            "run_cylinder_conic",
            "run_sphere",
            "run_ellipsoid",
            "run_superellipsoid",
            "run_curved_band",
        ):
            getattr(instance, name).return_value = _mock_run()
        seeder_cls.return_value = instance
        yield instance


def _apply(cfg):
    # hasattr(sim, "History") must be False, so not a MagicMock.
    _apply_pattern(cfg, SimpleNamespace(position=_Position()))


class TestDispatch:
    def test_sphere_calls_run_sphere(self, seeder):
        _apply(_cfg(radius=1.0, surface_eps=None))
        kwargs = seeder.run_sphere.call_args.kwargs
        assert "center" in kwargs
        assert "surface_eps" in kwargs
        assert kwargs["radius"] == 1.0
        assert kwargs["profile"] == "exp"
        assert kwargs["fd_grad"] is False
        seeder.run_curved_band.assert_not_called()

    def test_ellipsoid_calls_run_ellipsoid(self, seeder):
        _apply(_cfg(pattern="ellipsoid", semi_axes=ELLIPSOID_AXES))
        kwargs = seeder.run_ellipsoid.call_args.kwargs
        assert "center" in kwargs
        assert kwargs["semi_axes"].shape == (3,)
        assert "radius" not in kwargs
        seeder.run_curved_band.assert_not_called()

    def test_superellipsoid_omitted_exponent_dispatches_2(self, seeder):
        _apply(_cfg(pattern="superellipsoid", semi_axes=ELLIPSOID_AXES))
        kwargs = seeder.run_superellipsoid.call_args.kwargs
        assert kwargs["exponent"] == 2.0
        np.testing.assert_array_equal(kwargs["semi_axes"], np.array(ELLIPSOID_AXES))

    def test_penny_calls_run_penny(self, seeder):
        _apply(_cfg(pattern="penny", radius=1.5e-3, normal=[0.0, 0.0, 1.0], profile="gaussian"))
        assert seeder.run_penny.call_args.kwargs["fd_grad"] is False
        seeder.run_sphere.assert_not_called()
        seeder.run_curved_band.assert_not_called()


class _Field:
    def __init__(self, values):
        self._values = np.asarray(values)

    def to_numpy(self):
        return self._values


def _grid_nodes(n, edge: float = 25.0e-3) -> np.ndarray:
    """Nodes of a structured ``n`` (or ``(nx, ny, nz)``) cell grid over a cube of ``edge``."""
    nx, ny, nz = (n, n, n) if np.isscalar(n) else n
    axes = [np.linspace(0.0, edge, k + 1) for k in (nx, ny, nz)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _grid_hex8(n) -> np.ndarray:
    """HEX8 connectivity of the ``_grid_nodes(n)`` grid (corner order 0-1-2-3 / 4-5-6-7)."""
    nx, ny, nz = (n, n, n) if np.isscalar(n) else n
    node = np.arange((nx + 1) * (ny + 1) * (nz + 1)).reshape(nx + 1, ny + 1, nz + 1)
    i, j, k = (a.ravel() for a in np.meshgrid(*map(np.arange, (nx, ny, nz)), indexing="ij"))
    corners = [
        node[i, j, k], node[i + 1, j, k], node[i + 1, j + 1, k], node[i, j + 1, k],
        node[i, j, k + 1], node[i + 1, j, k + 1], node[i + 1, j + 1, k + 1], node[i, j + 1, k + 1],
    ]  # fmt: skip
    return np.stack(corners, axis=1)


def _pf_config(*params, pf_type="spall"):
    materials = [SimpleNamespace(PF_model=SimpleNamespace(params=p)) for p in params]
    return SimpleNamespace(
        physics=SimpleNamespace(damage=SimpleNamespace(pf_type=pf_type)), materials=materials
    )


def _ring(**overrides):
    payload = {
        "pattern": "curved_band",
        "family": "at1",
        "center": [12.5e-3, 12.5e-3, 12.5e-3],
        "normal": [1.0, 0.0, 0.0],
        "radius": 5.0e-3,
        "tx": 2.0e-3,
        "ty": 2.0e-3,
        "tz": 2.0e-3,
        "use_anisotropic_metric": False,
        "profile": "gaussian",
        "ell0": 1.0e-3,
        "grid_size": [96, 144, 144],
        "spacing": 2.0e-4,
    }
    payload.update(overrides)
    return _cfg(**payload)


class TestAdmission:
    """check_pattern_seeds refuses unresolved seeds and seed/material family mismatches."""

    @staticmethod
    def _sim(n, *params, pf_type="spall"):
        from tifem.Sim_managers.config.schema import PFParams

        if not params:
            params = (PFParams(Gc=2.7e3, ell=1.0e-3, a1=1.0, a2=0.0, xi=1.0),)
        return SimpleNamespace(
            position=_Field(_grid_nodes(n)),
            ICON=_Field(_grid_hex8(n)),
            config=_pf_config(*params, pf_type=pf_type),
        )

    def test_resolved_matching_seed_passes(self):
        from tifem.Sim_managers.initial_damage import check_pattern_seeds

        check_pattern_seeds([_ring()], self._sim(32))  # ell0/h = 1.28

    def test_unresolved_seed_refused_with_ratio(self):
        from tifem.Sim_managers.initial_damage import check_pattern_seeds

        seed = _ring(ell0=5.0e-4, spacing=1.5e-4, grid_size=[128, 128, 128])
        with pytest.raises(ValueError, match=r"initial_damage\[0\].*ell0/h = 0.24 < 1"):
            check_pattern_seeds([seed], self._sim(12))

    def test_spacing_along_the_normal_decides_on_a_stretched_mesh(self):
        """32 x 32 x 16 cells: 0.78 mm in x/y, 1.56 mm in z; the nearest-node h reads 0.78."""
        from tifem.Sim_managers.initial_damage import check_pattern_seeds

        sim = self._sim((32, 32, 16))
        check_pattern_seeds([_ring(normal=[1.0, 0.0, 0.0])], sim)  # ell0/h_x = 1.28
        with pytest.raises(ValueError, match=r"along the seed normal.*ell0/h = 0.64 < 1"):
            check_pattern_seeds([_ring(normal=[0.0, 0.0, 1.0])], sim)

    def test_patterns_without_a_normal_use_the_largest_edge(self):
        from tifem.Sim_managers.initial_damage import check_pattern_seeds

        sphere = {"pattern": "sphere", "radius": 2.0e-3, "normal": None}
        check_pattern_seeds([_ring(**sphere)], self._sim(32))
        with pytest.raises(ValueError, match=r"largest element edge.*ell0/h = 0.64 < 1"):
            check_pattern_seeds([_ring(**sphere)], self._sim((32, 32, 16)))

    def test_seed_grid_off_the_mesh_refused(self):
        from tifem.Sim_managers.initial_damage import check_pattern_seeds

        seed = _ring(center=[0.1, 0.1, 0.1])
        with pytest.raises(ValueError, match="contains 0 mesh node"):
            check_pattern_seeds([seed], self._sim(32))

    def test_family_mismatch_refused_unless_allowed(self):
        from tifem.Sim_managers.initial_damage import check_pattern_seeds

        sim = self._sim(32)
        with pytest.raises(ValueError, match=r"'at2' does not match .* 'at1'"):
            check_pattern_seeds([_ring(family="at2")], sim)
        check_pattern_seeds([_ring(family="at2", allow_family_mismatch=True)], sim)

    def test_only_pattern_entries_are_checked(self):
        from tifem.Sim_managers.initial_damage import check_pattern_seeds

        check_pattern_seeds([SimpleNamespace(type="voxel")], SimpleNamespace())

    @pytest.mark.parametrize(
        ("params", "family"),
        [
            pytest.param({"Gc": 1.0, "ell": 1.0, "a1": 1.0, "a2": 0.0, "xi": 0.0}, "at2", id="xi0"),
            pytest.param({"Gc": 1.0, "ell": 1.0, "a1": 1.0, "a2": 0.0, "xi": 1.0}, "at1", id="xi1"),
            pytest.param(
                {"Gc": 1.0, "ell": 1.0, "a1": 1.0, "a2": 0.0, "xi": 2.0}, "pfczm", id="xi2"
            ),
            pytest.param({"model": "at2_miehe", "Gc": 1.0, "ell": 1.0}, "at2", id="at2_miehe"),
            pytest.param(
                {"model": "wu_pfczm", "Gc": 1.0, "ell": 1.0, "ft": 1.0}, "pfczm", id="wu_pfczm"
            ),
            pytest.param(
                {"model": "zhang_spall_pfczm", "Gf": 1.0, "ft": 1.0, "b": 1.0},
                "pfczm",
                id="zhang",
            ),
        ],
    )
    def test_material_family(self, params, family):
        from tifem.Sim_managers.config.schema import PFParams
        from tifem.Sim_managers.initial_damage import _material_pf_family

        assert _material_pf_family(_pf_config(PFParams(**params))) == family

    def test_coupled_material_family_is_the_spall_driver(self):
        from tifem.Sim_managers.config.schema import CoupledPFParams, PFParams
        from tifem.Sim_managers.initial_damage import _material_pf_family

        coupled = CoupledPFParams(
            asb=PFParams(Gc=1.0, ell=1.0, a1=1.0, a2=0.0, xi=0.0),
            spall=PFParams(model="zhang_spall_pfczm", Gf=1.0, ft=1.0, b=1.0),
        )
        assert _material_pf_family(_pf_config(coupled, pf_type="coupled")) == "pfczm"

    def test_disagreeing_materials_give_no_family(self):
        from tifem.Sim_managers.config.schema import PFParams
        from tifem.Sim_managers.initial_damage import _material_pf_family

        a = PFParams(Gc=1.0, ell=1.0, a1=1.0, a2=0.0, xi=0.0)
        b = PFParams(Gc=1.0, ell=1.0, a1=1.0, a2=0.0, xi=1.0)
        assert _material_pf_family(_pf_config(a, b)) is None

    def test_apply_initial_damage_refuses_before_seeding(self):
        from tifem.Sim_managers import initial_damage

        sim = self._sim(12)
        sim.Phi = _Field(np.zeros(13**3))
        seed = _ring(ell0=5.0e-4, spacing=1.5e-4, grid_size=[128, 128, 128])
        with (
            patch.object(initial_damage, "_apply_pattern") as apply_pattern,
            pytest.raises(ValueError, match="does not resolve"),
        ):
            initial_damage.apply_initial_damage([seed], sim)
        apply_pattern.assert_not_called()
