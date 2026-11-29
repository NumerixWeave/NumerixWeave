"""``DamageSeedingConfig``: pattern/law/equilibrium validators and YAML round trips."""

from __future__ import annotations

import pydantic
import pytest
import yaml

from tiprpo.pre.damage_seeding import DamageSeedingConfig
from tiprpo.pre.damage_seeding.contracts import PFCanonicalParams
from tiprpo.pre.damage_seeding.schema import (
    CanonicalLawConfig,
    EllipsoidParams,
    EquilibriumConfig,
    SphereParams,
    SuperellipsoidParams,
)

_PENNY_PATTERN = {
    "type": "penny",
    "center": (32.0, 32.0, 32.0),
    "normal": (0.0, 0.0, 1.0),
    "radius": 12.0,
    "ell0": 1.0,
}

_BLOBS_PATTERN = {
    "type": "gaussian_blobs",
    "count": 8,
    "min_corner": (0.0, 0.0, 0.0),
    "max_corner": (10.0, 10.0, 10.0),
    "min_distance": 1.0,
    "cutoff_range": (0.5, 1.5),
    "decay_range": (0.2, 0.8),
    "grid_cell_size": 0.5,
    "seed": 42,
}

_PORE_LAW = {"name": "at2", "Gf": 100.0, "ell0": 0.5e-3, "ft": 3.0e5, "E0": 30.0e9}

_PORE_BLOCKS = {
    "sphere": (
        {"type": "sphere", "center": (1.0, 2.0, 3.0), "radius": 4.0, "ell0": 0.5},
        SphereParams,
    ),
    "ellipsoid": (
        {
            "type": "ellipsoid",
            "center": (1.0, 2.0, 3.0),
            "semi_axes": (4.0, 2.0, 1.0),
            "ell0": 0.5,
            "profile": "exp",
        },
        EllipsoidParams,
    ),
    "superellipsoid": (
        {
            "type": "superellipsoid",
            "center": (1.0, 2.0, 3.0),
            "semi_axes": (4.0, 2.0, 1.0),
            "exponent": 4.0,
            "ell0": 0.5,
            "surface_eps": 0.0,
        },
        SuperellipsoidParams,
    ),
}


def _round_trip(cfg: DamageSeedingConfig) -> DamageSeedingConfig:
    return DamageSeedingConfig.model_validate(yaml.safe_load(yaml.safe_dump(cfg.model_dump())))


class TestDamageSeedingConfig:
    def test_every_pattern_law_and_equilibrium_combination_is_accepted(self) -> None:
        pattern_blocks = [
            _PENNY_PATTERN,
            {
                "type": "cylinder_conic",
                "center": (0.0, 0.0, 0.0),
                "axis": (0.0, 0.0, 1.0),
                "radius": 5.0,
                "length": 20.0,
                "cone_length": 4.0,
                "ell0": 1.0,
            },
            {
                "type": "curved_band",
                "center": (0.0, 0.0, 0.0),
                "normal": (0.0, 0.0, 1.0),
                "radius": 10.0,
                "tx": 1.0,
                "ty": 2.0,
                "tz": 1.0,
                "ell0": 1.0,
            },
            _BLOBS_PATTERN,
        ]
        law_blocks = [{"name": "at2"}, {"Gc": 1.0, "ell": 0.5}]
        equilibrium_blocks = [
            None,
            {"method": "explicit_fft", "explicit_fft": {"max_iterations": 10}},
            {"method": "implicit", "implicit": {"max_iter": 200, "tol": 1.0e-6}},
        ]
        for pattern in pattern_blocks:
            for law in law_blocks:
                for equilibrium in equilibrium_blocks:
                    kwargs = {"pattern": pattern, "law": law}
                    if equilibrium is not None:
                        kwargs["equilibrium"] = equilibrium
                    cfg = DamageSeedingConfig(**kwargs)
                    assert cfg.pattern.type == pattern["type"]
                    expected = equilibrium["method"] if equilibrium else "explicit_fft"
                    assert cfg.equilibrium.method == expected

    @pytest.mark.parametrize(
        ("pattern", "law", "match"),
        [
            ({**_PENNY_PATTERN, "type": "sphere"}, {"name": "at2"}, None),
            (_PENNY_PATTERN, {"name": "bogus_law"}, None),
            (_PENNY_PATTERN, {"name": "at2", "Gc": 1.0}, None),
            (_PENNY_PATTERN, {"Gc": 1.0}, None),
            (
                {
                    "type": "cylinder_conic",
                    "center": (0.0, 0.0, 0.0),
                    "axis": (0.0, 0.0, 1.0),
                    "radius": 5.0,
                    "length": 10.0,
                    "cone_length": 8.0,
                    "ell0": 1.0,
                },
                {"name": "at2"},
                None,
            ),
            ({**_BLOBS_PATTERN, "cutoff_range": (1.5, 0.5)}, {"name": "at2"}, None),
            ({**_BLOBS_PATTERN, "cutoff_range": (-1.0, 0.5)}, {"name": "at2"}, "strictly positive"),
            (
                {**_BLOBS_PATTERN, "decay_range_xyz": ((0.1, 0.4), (0.0, 0.6), (0.3, 0.9))},
                {"name": "at2"},
                "strictly positive",
            ),
        ],
        ids=[
            "unknown-pattern",
            "unknown-law",
            "named-and-canonical-law",
            "canonical-law-missing-ell",
            "cone-longer-than-half-length",
            "inverted-range",
            "negative-length-range",
            "zero-per-axis-range",
        ],
    )
    def test_invalid_combinations_are_rejected(self, pattern, law, match) -> None:
        with pytest.raises(pydantic.ValidationError, match=match):
            DamageSeedingConfig(pattern=pattern, law=law)

    def test_inactive_options_block_warns_instead_of_failing(self) -> None:
        """A dumped config always carries both blocks, so a mismatch must stay valid."""
        with pytest.warns(UserWarning, match="implicit"):
            cfg = DamageSeedingConfig(
                pattern=_PENNY_PATTERN,
                law={"name": "at2"},
                equilibrium={"method": "explicit_fft", "implicit": {"max_iter": 50, "tol": 1e-5}},
            )
        assert cfg.equilibrium.method == "explicit_fft"

        with pytest.warns(UserWarning, match="explicit_fft"):
            cfg = DamageSeedingConfig(
                pattern=_PENNY_PATTERN,
                law={"name": "at2"},
                equilibrium={"method": "implicit", "explicit_fft": {"max_iterations": 5}},
            )
        assert cfg.equilibrium.method == "implicit"

    def test_yaml_round_trip(self) -> None:
        cfg = DamageSeedingConfig(
            pattern=_PENNY_PATTERN,
            law={"name": "at2"},
            equilibrium={"method": "implicit", "implicit": {"max_iter": 200, "tol": 1.0e-6}},
        )
        reloaded = _round_trip(cfg)

        assert reloaded.model_dump() == cfg.model_dump()
        assert reloaded.equilibrium.implicit.max_iter == 200
        assert reloaded.equilibrium.implicit.tol == 1.0e-6

    def test_method_literals_are_lowercase_only(self) -> None:
        for method in ("implicit", "explicit_fft"):
            assert EquilibriumConfig(method=method).method == method
        for bad_method in ("IMPLICIT", "Explicit_FFT"):
            with pytest.raises(pydantic.ValidationError, match=r"explicit_fft.*implicit"):
                EquilibriumConfig(method=bad_method)

    def test_gaussian_blobs_per_axis_ranges(self) -> None:
        cfg = DamageSeedingConfig(pattern=_BLOBS_PATTERN, law={"name": "at2"})
        assert cfg.pattern.cutoff_range_xyz is None
        assert cfg.pattern.decay_range_xyz is None

        cfg = DamageSeedingConfig(
            pattern={
                **_BLOBS_PATTERN,
                "cutoff_range_xyz": ((0.3, 1.0), (0.5, 1.5), (0.8, 2.0)),
                "decay_range_xyz": ((0.1, 0.4), (0.2, 0.6), (0.3, 0.9)),
            },
            law={"name": "at2"},
        )
        reloaded = _round_trip(cfg)
        assert reloaded.pattern.cutoff_range_xyz == ((0.3, 1.0), (0.5, 1.5), (0.8, 2.0))
        assert reloaded.pattern.decay_range_xyz == ((0.1, 0.4), (0.2, 0.6), (0.3, 0.9))

        for key, value in (
            ("cutoff_range_xyz", ((0.3, 1.0), (1.5, 0.5), (0.8, 2.0))),
            ("decay_range_xyz", ((0.1, 0.4), (0.2, 0.6), (0.9, 0.3))),
        ):
            with pytest.raises(pydantic.ValidationError):
                DamageSeedingConfig(pattern={**_BLOBS_PATTERN, key: value}, law={"name": "at2"})

    def test_canonical_law_config_bridges_to_canonical_params(self) -> None:
        law_cfg = CanonicalLawConfig(Gc=2.5, ell=0.75, xi=0.0, m=2.0, a1=2.0, a2=-0.5, c_alpha=2.0)
        params = law_cfg.to_canonical_params()

        assert isinstance(params, PFCanonicalParams)
        for field in ("Gc", "ell", "xi", "a1", "a2", "c_alpha"):
            assert getattr(params, field) == getattr(law_cfg, field)


class TestPorePatternParams:
    def test_pore_blocks_discriminate_and_round_trip(self) -> None:
        for name, (block, model) in _PORE_BLOCKS.items():
            cfg = DamageSeedingConfig(pattern=block, law=_PORE_LAW)
            assert isinstance(cfg.pattern, model), name
            assert _round_trip(cfg).model_dump() == cfg.model_dump(), name

    @pytest.mark.parametrize(
        ("model", "kwargs", "match"),
        [
            (SphereParams, {"radius": 0.0, "ell0": 1.0}, "radius"),
            (SphereParams, {"radius": 1.0, "ell0": -1.0}, "ell0"),
            (SphereParams, {"radius": 1.0, "ell0": 1.0, "surface_eps": -1.0}, "surface_eps"),
            (EllipsoidParams, {"semi_axes": (1.0, 0.0, 1.0), "ell0": 1.0}, r"semi_axes\[b\]"),
            (
                SuperellipsoidParams,
                {"semi_axes": (1.0, 1.0, 1.0), "exponent": 1.5, "ell0": 1.0},
                "exponent",
            ),
            (
                SuperellipsoidParams,
                {"semi_axes": (1.0, 1.0, 1.0), "exponent": 25.0, "ell0": 1.0},
                "exponent",
            ),
        ],
        ids=["radius", "ell0", "surface_eps", "semi_axis", "exponent-low", "exponent-high"],
    )
    def test_degenerate_geometry_is_rejected(self, model, kwargs, match) -> None:
        pore_type = {
            SphereParams: "sphere",
            EllipsoidParams: "ellipsoid",
            SuperellipsoidParams: "superellipsoid",
        }[model]
        with pytest.raises(pydantic.ValidationError, match=match):
            model(type=pore_type, center=(0.0, 0.0, 0.0), **kwargs)

    def test_pores_are_orientation_free(self) -> None:
        with pytest.raises(pydantic.ValidationError, match="normal"):
            SphereParams(
                type="sphere",
                center=(0.0, 0.0, 0.0),
                radius=1.0,
                ell0=1.0,
                normal=(0.0, 0.0, 1.0),
            )
        with pytest.raises(pydantic.ValidationError, match="axis"):
            EllipsoidParams(
                type="ellipsoid",
                center=(0.0, 0.0, 0.0),
                semi_axes=(1.0, 1.0, 1.0),
                ell0=1.0,
                axis=(0.0, 0.0, 1.0),
            )
