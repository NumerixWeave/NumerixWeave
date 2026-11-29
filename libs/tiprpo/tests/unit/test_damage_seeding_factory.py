"""``SeederFactory.create``: seeder class, engine and material scale from a ``DamageSeedingConfig``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from tiprpo.pre.damage_seeding import (
    PF_PatternSeeder,
    PFAT1SeederFFT,
    PFAT2SeederFFT,
    PFCZMSeederFFT,
    SeederFactory,
)
from tiprpo.pre.damage_seeding.factory import _MISSING_IMPLICIT_SOLVER
from tiprpo.pre.damage_seeding.relaxation import ExplicitSpectralRelaxation
from tiprpo.pre.damage_seeding.schema import DamageSeedingConfig

# The factory ignores config.pattern, but the schema requires one.
_PENNY_PATTERN = {
    "type": "penny",
    "center": (32.0, 32.0, 32.0),
    "normal": (0.0, 0.0, 1.0),
    "radius": 12.0,
    "ell0": 1.0,
}

# Concrete-like constants (as in examples/damage_seeding/02_pf_czm_penny_crack).
_ELL0 = 0.5e-3
_GF = 100.0
_FT = 3.0e6
_E0 = 30.0e9


def _named_law(name: str, **overrides) -> dict:
    law = {"name": name, "Gf": _GF, "ell0": _ELL0, "ft": _FT, "E0": _E0}
    law.update(overrides)
    return law


def _canonical_law(**overrides) -> dict:
    law = {"Gc": _GF, "ell": _ELL0, "xi": 0.0, "m": 2.0, "a1": 2.0, "a2": -0.5, "c_alpha": 2.0}
    law.update(overrides)
    return law


@dataclass(frozen=True)
class _FakeCustomLaw:
    """A duck-typed PFLawCallables that is deliberately *not* PFCanonicalParams."""

    c_alpha: float = 2.0

    def dalpha(self, d: np.ndarray) -> np.ndarray:
        return np.ones_like(d)

    def domega(self, d: np.ndarray) -> np.ndarray:
        return -2.0 * (1.0 - np.asarray(d, dtype=float))


class _FakeConstrainedSolver:
    """Minimal ConstrainedRelaxationSolver double (tiprpo cannot import tisolvers)."""

    def __init__(self) -> None:
        self.operator = None
        self.rhs = None

    def set_operator(self, apply_A) -> None:
        self.operator = apply_A

    def set_rhs(self, rhs) -> None:
        self.rhs = rhs

    def solve(self, d, d_old, *, ub_scalar: float = 1.0, **kwargs) -> dict:
        return {"converged": True, "iterations": 1}


def _law_sources() -> list[tuple[str, dict, object | None]]:
    """(case name, config.law block, injected `law=` kwarg) for the creation matrix."""
    return [
        ("named_czm_linear", _named_law("czm_linear"), None),
        ("named_at1", _named_law("at1"), None),
        ("named_at2", _named_law("at2"), None),
        ("canonical", _canonical_law(ft=_FT, E0=_E0), None),
        ("injected_callable", _named_law("at2"), _FakeCustomLaw()),
    ]


_EXPECTED_SEEDER_TYPE = {
    "named_czm_linear": PFCZMSeederFFT,
    "named_at1": PFAT1SeederFFT,
    "named_at2": PFAT2SeederFFT,
    "canonical": PFAT2SeederFFT,  # subclass-carrier, see factory.py
    "injected_callable": PFCZMSeederFFT,  # base class, non-PFCanonicalParams law
}


class TestSeederFactory:
    def test_explicit_fft_for_every_law_source(self):
        for case_name, law_block, injected_law in _law_sources():
            config = DamageSeedingConfig(pattern=_PENNY_PATTERN, law=law_block)
            pat = SeederFactory.create(config, law=injected_law)

            assert isinstance(pat, PF_PatternSeeder), case_name
            assert isinstance(pat.seeder, _EXPECTED_SEEDER_TYPE[case_name]), case_name
            assert isinstance(pat.engine, ExplicitSpectralRelaxation), case_name
            assert pat.seeder.ell0 == pytest.approx(_ELL0), case_name
            assert pat.seeder.Gf == pytest.approx(_GF), case_name
            assert pat.seeder.ft == pytest.approx(_FT), case_name
            assert pytest.approx(_E0) == pat.seeder.E0, case_name

    def test_implicit_uses_the_injected_solver_for_every_law_source(self):
        for case_name, law_block, injected_law in _law_sources():
            config = DamageSeedingConfig(
                pattern=_PENNY_PATTERN, law=law_block, equilibrium={"method": "implicit"}
            )
            solver = _FakeConstrainedSolver()
            pat = SeederFactory.create(config, solver=solver, law=injected_law)

            assert isinstance(pat, PF_PatternSeeder), case_name
            assert isinstance(pat.seeder, _EXPECTED_SEEDER_TYPE[case_name]), case_name
            assert pat.engine is solver, case_name

    def test_implicit_without_solver_points_at_tisolvers(self):
        config = DamageSeedingConfig(
            pattern=_PENNY_PATTERN,
            law=_named_law("czm_linear"),
            equilibrium={"method": "implicit"},
        )

        with pytest.raises(ValueError, match=r"implicit") as excinfo:
            SeederFactory.create(config, solver=None)

        assert str(excinfo.value) == _MISSING_IMPLICIT_SOLVER
        assert "tisolvers" in str(excinfo.value)

    def test_default_config_matches_direct_construction(self):
        config = DamageSeedingConfig(pattern=_PENNY_PATTERN, law=_named_law("czm_linear"))

        pat = SeederFactory.create(config)
        legacy = PFCZMSeederFFT(ell0=_ELL0, Gf=_GF, ft=_FT, E0=_E0)

        assert isinstance(pat.seeder, PFCZMSeederFFT)
        assert type(pat.seeder) is type(legacy)
        assert pat.seeder.ell0 == legacy.ell0
        assert pat.seeder.Gf == legacy.Gf
        assert pat.seeder.ft == legacy.ft
        assert pat.seeder.E0 == legacy.E0
        assert pat.seeder.c_alpha == legacy.c_alpha
        assert pat.seeder.Y0 == legacy.Y0
        assert pat.seeder.enforce_Y0 == legacy.enforce_Y0

        # End-to-end parity: identical seeding output on a small grid.
        xyz = np.array([0.0, 0.0, 0.0])
        Npoints = np.array([[0.0, 0.0, 0.0], [0.1e-3, 0.0, 0.0]])
        grid_size = (8, 8, 8)
        spacing = _ELL0 / 3.0

        factory_out = pat.run_penny(
            d0=0.98,
            xyz=xyz,
            Npoints=Npoints,
            center=xyz,
            normal=[0.0, 0.0, 1.0],
            radius=3.0 * _ELL0,
            ell0=_ELL0,
            grid_size=grid_size,
            spacing=spacing,
            residual_tol=1e-4,
        )
        legacy_pat = PF_PatternSeeder(legacy)
        legacy_out = legacy_pat.run_penny(
            d0=0.98,
            xyz=xyz,
            Npoints=Npoints,
            center=xyz,
            normal=[0.0, 0.0, 1.0],
            radius=3.0 * _ELL0,
            ell0=_ELL0,
            grid_size=grid_size,
            spacing=spacing,
            residual_tol=1e-4,
        )

        np.testing.assert_array_equal(factory_out.result.d_points, legacy_out.result.d_points)
        np.testing.assert_array_equal(factory_out.result.H_points, legacy_out.result.H_points)

    def test_named_law_without_material_scale_names_the_missing_fields(self):
        config = DamageSeedingConfig(pattern=_PENNY_PATTERN, law={"name": "at2"})

        with pytest.raises(ValueError, match=r"Gf.*ell0|ell0.*Gf"):
            SeederFactory.create(config)

        config_missing_ft = DamageSeedingConfig(
            pattern=_PENNY_PATTERN, law=_named_law("at1", ft=None, E0=None)
        )
        with pytest.raises(ValueError, match=r"ft.*E0|E0.*ft"):
            SeederFactory.create(config_missing_ft)

    def test_canonical_law_still_requires_ft_and_e0(self):
        config = DamageSeedingConfig(pattern=_PENNY_PATTERN, law=_canonical_law())

        with pytest.raises(ValueError, match=r"ft.*E0|E0.*ft"):
            SeederFactory.create(config)

    def test_injected_law_overrides_shape_not_material_scale(self):
        config = DamageSeedingConfig(pattern=_PENNY_PATTERN, law=_named_law("at2"))
        custom = _FakeCustomLaw(c_alpha=5.0)

        pat = SeederFactory.create(config, law=custom)

        assert pat.seeder.law is custom
        assert pat.seeder.c_alpha == pytest.approx(5.0)
        assert pat.seeder.ell0 == pytest.approx(_ELL0)
        assert pat.seeder.Gf == pytest.approx(_GF)
