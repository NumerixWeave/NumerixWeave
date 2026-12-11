"""PFParams accepts xi in {0, 1, 2} (AT2, AT1, Wu) and rejects every other value (issue #264).

Wu PF-CZM requires ``ft`` and xi=2; the canonical model rejects ``ft``.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ticonstit.PFF.normalize_pf_params import normalize_pf_params
from tifft.Sim_managers.config.schema import (
    _PF_DERIVED_COEFFICIENTS,
    CompositeBoxelPFParams,
    PFParams,
    pf_params_for_builder,
)


class TestSupportedXiFamilies:
    def test_canonical_states_its_xi(self):
        with pytest.raises(ValidationError, match="does not state xi"):
            PFParams(Gc=1.0, ell=1.0, a1=1.0, a2=0.0)

    @pytest.mark.parametrize("xi", [0.0, 1.0, 2.0])
    def test_supported_xi_accepted(self, xi):
        pf = PFParams(Gc=1.0, ell=1.0, xi=xi, a1=1.0, a2=0.0)
        assert pf.xi == xi

    @pytest.mark.parametrize("bad_xi", [0.5, 1.999, 2.1])
    def test_unsupported_xi_rejected(self, bad_xi):
        with pytest.raises(ValidationError) as excinfo:
            PFParams(Gc=1.0, ell=1.0, xi=bad_xi)
        assert "xi" in str(excinfo.value)

    def test_wu_defaults_xi_to_two(self):
        pf = PFParams(model="wu_pfczm", Gc=1.0, ell=1.0, ft=2.0, softening="linear")
        assert pf.xi == 2.0

    def test_wu_requires_strength(self):
        with pytest.raises(ValidationError, match="requires ft"):
            PFParams(model="wu_pfczm", Gc=1.0, ell=1.0)

    def test_wu_rejects_xi_one(self):
        with pytest.raises(ValidationError, match="requires xi=2"):
            PFParams(model="wu_pfczm", Gc=1.0, ell=1.0, ft=2.0, xi=1.0)

    def test_wu_rejects_low_level_override(self):
        with pytest.raises(ValidationError, match="derives its low-level"):
            PFParams(model="wu_pfczm", Gc=1.0, ell=1.0, ft=2.0, a2=-0.5)

    def test_canonical_rejects_strength(self):
        with pytest.raises(ValidationError, match="requires model='wu_pfczm'"):
            PFParams(Gc=1.0, ell=1.0, ft=2.0)


_FAMILIES = {
    "canonical": (
        PFParams,
        {"Gc": 1.0, "ell": 1.0, "xi": 1.0, "m": 3.0, "c_alpha": 2.5, "a1": 4.0, "a2": 0.0},
        {},
    ),
    "at2_miehe": (PFParams, {"model": "at2_miehe", "Gc": 1.0, "ell": 1.0}, {}),
    "wu_pfczm": (
        PFParams,
        {"model": "wu_pfczm", "Gc": 1.0, "ell": 1.0, "ft": 2.0},
        {"elastic_E": 100.0},
    ),
    "smeared_cohesive_yarn": (
        PFParams,
        {
            "model": "smeared_cohesive",
            "Gc": 1.0,
            "ell": 1.0,
            "yarn_cohesive": {"normal": (0.0, 1.0, 0.0), "sigma_n": 50.0},
        },
        {"elastic_E": 100.0},
    ),
    "composite_at2_miehe": (
        CompositeBoxelPFParams,
        {"model": "at2_miehe", "Gc": 1.0, "ell": 1.0},
        {},
    ),
    "composite_wu_pfczm": (
        CompositeBoxelPFParams,
        {"model": "wu_pfczm", "Gc": 1.0, "ell": 1.0, "ft": 2.0, "E": 100.0},
        {"elastic_E": 100.0},
    ),
    "composite_smeared_cohesive": (
        CompositeBoxelPFParams,
        {"model": "smeared_cohesive", "Gc": 1.0, "ell": 1.0, "sigma_n": 5.0, "E": 100.0},
        {"elastic_E": 100.0},
    ),
}


class TestDumpRoundTrip:
    """A dump re-parses as the same instance: derived coefficients are omitted off canonical."""

    @pytest.mark.parametrize("mode", ["python", "json"])
    @pytest.mark.parametrize("family", sorted(_FAMILIES))
    def test_dump_round_trips(self, family, mode):
        cls, kwargs, _ = _FAMILIES[family]
        params = cls(**kwargs)
        dumped = params.model_dump(mode=mode)
        again = cls.model_validate(dumped)
        assert again == params
        assert again.model_dump(mode=mode) == dumped
        present = _PF_DERIVED_COEFFICIENTS.intersection(dumped)
        if params.model == "canonical":
            assert present == _PF_DERIVED_COEFFICIENTS
        else:
            assert not present

    @pytest.mark.parametrize("family", sorted(_FAMILIES))
    def test_builder_argpack_is_unchanged_by_the_omission(self, family):
        cls, kwargs, extra = _FAMILIES[family]
        params = cls(**kwargs)
        raw = pf_params_for_builder(params)
        full = {**raw, **{k: getattr(params, k) for k in _PF_DERIVED_COEFFICIENTS}}
        full = {k: v for k, v in full.items() if v is not None}
        assert normalize_pf_params(raw, **extra) == normalize_pf_params(full, **extra)

    def test_explicit_coefficients_stay_rejected_off_canonical(self):
        with pytest.raises(ValidationError, match="derives its low-level"):
            PFParams(model="at2_miehe", Gc=1.0, ell=1.0, m=2.0)
