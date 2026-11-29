"""``InitialDamagePatternConfig`` validation and its dispatch onto ``PF_PatternSeeder``."""

from __future__ import annotations

import warnings
from unittest.mock import MagicMock, create_autospec, patch

import numpy as np
import pytest
from pydantic import ValidationError

from tifft.Sim_managers.config.schema import InitialDamagePatternConfig
from tifft.Sim_managers.initial_damage import _evaluate_pattern_on_grid
from tiprpo.pre.damage_seeding import PF_PatternSeeder

_PENNY = {
    "pattern": "penny",
    "family": "pfczm",
    "radius": 0.15,
    "normal": [1.0, 0.0, 0.0],
    "profile": "gaussian",
}


def _cfg(**overrides) -> InitialDamagePatternConfig:
    payload = {
        "type": "pattern",
        "pattern": "sphere",
        "family": "at2",
        "center": [0.0, 0.0, 0.0],
        "Gf": 4.7,
        "ft": 100.0,
        "E0": 20800.0,
        "ell0": 0.125,
        "d0": 0.999,
        "profile": "exp",
    }
    payload.update(overrides)
    return InitialDamagePatternConfig(**payload)


class TestSchema:
    def test_each_pattern_takes_its_own_geometry(self):
        sphere = _cfg(radius=1.0)
        assert (sphere.radius, sphere.semi_axes) == (1.0, None)
        ellipsoid = _cfg(pattern="ellipsoid", semi_axes=[1.0, 0.8, 0.5])
        assert (ellipsoid.semi_axes, ellipsoid.radius) == ([1.0, 0.8, 0.5], None)
        assert _cfg(pattern="superellipsoid", semi_axes=[1.0, 0.8, 0.5], exponent=3).exponent == 3
        assert _cfg(**_PENNY).pattern == "penny"

    def test_unused_geometry_fields_are_accepted(self):
        assert _cfg(radius=1.0, semi_axes=[1.0, 1.0, 1.0]).semi_axes == [1.0, 1.0, 1.0]
        assert _cfg(pattern="ellipsoid", semi_axes=[1.0, 0.8, 0.5], radius=1.0).radius == 1.0
        assert _cfg(radius=1.0, normal=[0.0, 0.0, 1.0]).normal == [0.0, 0.0, 1.0]
        cfg = _cfg(radius=1.0, surface_eps=0.0, fd_grad=True)
        assert (cfg.surface_eps, cfg.fd_grad) == (0.0, True)

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"pattern": "box"}, "pattern"),
            ({}, "requires 'radius'"),
            ({"pattern": "ellipsoid"}, "requires 'semi_axes'"),
            ({"pattern": "ellipsoid", "semi_axes": [1.0, 0.0, 1.0]}, r"semi_axes|> 0"),
            ({"radius": 1.0, "exponent": 1.5}, "exponent"),
            ({"radius": 1.0, "surface_eps": -0.1}, "surface_eps"),
            ({"radius": 0}, "radius"),
            ({"radius": 1.0, "rotation": [0.0, 0.0, 1.0]}, "Extra inputs are not permitted"),
        ],
    )
    def test_reject_rows(self, overrides, match):
        with pytest.raises(ValidationError, match=match):
            _cfg(**overrides)

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"profile": "gaussian", "radius": 1.0}, "profile"),
            (
                {"pattern": "superellipsoid", "exponent": 8.0, "semi_axes": [1, 1, 1]},
                "frac_need_clamp",
            ),
            (
                {"pattern": "ellipsoid", "semi_axes": [1.0, 0.8, 0.5], "exponent": 8.0},
                "ignores 'exponent'",
            ),
        ],
        ids=["non_exp_profile", "superellipsoid_n_gt_3", "unused_exponent"],
    )
    def test_at2_pore_warnings(self, overrides, match):
        with pytest.warns(UserWarning, match=match):
            _cfg(family="at2", **overrides)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"family": "at2", "profile": "exp", "radius": 1.0},
            {
                "family": "at2",
                "pattern": "superellipsoid",
                "exponent": 3.0,
                "semi_axes": [1.0, 0.8, 0.5],
            },
            {
                "family": "pfczm",
                "pattern": "superellipsoid",
                "exponent": 8.0,
                "semi_axes": [1.0, 0.8, 0.5],
            },
            {
                "family": "at2",
                "pattern": "penny",
                "profile": "gaussian",
                "radius": 1.0,
                "normal": [0.0, 0.0, 1.0],
            },
        ],
        ids=["at2_exp_sphere", "at2_n_eq_3", "pfczm_n_gt_3", "at2_gaussian_penny"],
    )
    def test_supported_pores_do_not_warn(self, overrides):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            _cfg(**overrides)
        user = [w for w in caught if issubclass(w.category, UserWarning)]
        assert user == [], [str(w.message) for w in user]


def _mock_run(n_vox: int = 8) -> MagicMock:
    run = MagicMock()
    run.result.d_points = np.zeros(n_vox)
    run.result.H_seed_floor_points = np.zeros(n_vox)
    run.result.ok = True
    run.result.message = ""
    run.result.residual_inf_points_clamped = 0.0
    return run


@pytest.fixture
def evaluate():
    """Run ``_evaluate_pattern_on_grid`` against an autospec seeder and return it."""
    with (
        patch("tiprpo.pre.damage_seeding.PF_PatternSeeder") as seeder_cls,
        patch("tiprpo.pre.damage_seeding.PFAT2SeederFFT"),
        patch("tiprpo.pre.damage_seeding.PFAT1SeederFFT"),
        patch("tiprpo.pre.damage_seeding.PFCZMSeederFFT"),
    ):

        def run(cfg):
            seeder = create_autospec(PF_PatternSeeder, instance=True)
            for name in (
                "run_penny",
                "run_cylinder_conic",
                "run_sphere",
                "run_ellipsoid",
                "run_superellipsoid",
                "run_curved_band",
            ):
                getattr(seeder, name).return_value = _mock_run()
            seeder_cls.return_value = seeder
            _evaluate_pattern_on_grid(
                cfg, grid_dims=(2, 2, 2), spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)
            )
            return seeder

        yield run


class TestDispatch:
    def test_sphere_calls_run_sphere(self, evaluate):
        seeder = evaluate(_cfg(radius=1.0, surface_eps=None))
        seeder.run_sphere.assert_called_once()
        kwargs = seeder.run_sphere.call_args.kwargs
        assert "center" in kwargs and "surface_eps" in kwargs
        assert kwargs["radius"] == 1.0
        assert kwargs["profile"] == "exp"
        assert kwargs["fd_grad"] is False
        seeder.run_curved_band.assert_not_called()

    def test_ellipsoid_calls_run_ellipsoid(self, evaluate):
        seeder = evaluate(_cfg(pattern="ellipsoid", semi_axes=[1.0, 0.8, 0.5]))
        seeder.run_ellipsoid.assert_called_once()
        kwargs = seeder.run_ellipsoid.call_args.kwargs
        assert kwargs["semi_axes"].shape == (3,)
        assert "radius" not in kwargs

    def test_superellipsoid_without_exponent_dispatches_two(self, evaluate):
        cfg = _cfg(pattern="superellipsoid", semi_axes=[1.0, 0.8, 0.5])
        assert cfg.exponent is None
        seeder = evaluate(cfg)
        kwargs = seeder.run_superellipsoid.call_args.kwargs
        assert kwargs["exponent"] == 2.0
        np.testing.assert_array_equal(kwargs["semi_axes"], np.array([1.0, 0.8, 0.5]))

    def test_penny_calls_run_penny(self, evaluate):
        seeder = evaluate(_cfg(**_PENNY))
        seeder.run_penny.assert_called_once()
        assert seeder.run_penny.call_args.kwargs["fd_grad"] is False
        seeder.run_sphere.assert_not_called()
        seeder.run_curved_band.assert_not_called()
