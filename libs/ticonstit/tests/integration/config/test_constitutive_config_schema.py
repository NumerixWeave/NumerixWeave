"""tifem/tifft ``MaterialConfig`` Behaviour/Criterion blocks dump into dicts the
ticonstit behaviour factory resolves, normalizes and validates."""

import pytest
import taichi as ti
from pydantic import ValidationError

# Importing ticonstit.bricks registers the shipping EVP behaviour bricks
# (J2RadialReturn, AssociativeAnisotropicPlasticity) into the global registry.
import ticonstit.bricks  # noqa: F401 (intentional)
from ticonstit.bricks.behaviour_factory import (
    DEFAULT_EVP_BEHAVIOUR_BY_CRITERION,
    _criterion_name_from_material,
    _normalize_evp_behaviour_options,
    build_evp_behaviour,
    infer_evp_behaviour_name,
)
from tifem.Sim_managers.config.schema import MaterialConfig as TifemMaterialConfig
from tifft.Sim_managers.config.schema import MaterialConfig as TifftMaterialConfig


class _Ctx:
    ti_type = ti.f64


def _tifem(**kw) -> TifemMaterialConfig:
    base = {"id": 0, "regions": [1], "type": "SwiftVoce"}
    base.update(kw)
    return TifemMaterialConfig(**base)


def _tifft(**kw) -> TifftMaterialConfig:
    base = {"id": 0, "type": "SwiftVoce"}
    base.update(kw)
    return TifftMaterialConfig(**base)


# Full explicit Behaviour+Criterion block mirroring the public contract.
_EXPLICIT = {
    "Criterion": {
        "model": "yld2011_27p",
        "params": {"exponent": 12.0, "coefficients": [0.0] * 27},
    },
    "Behaviour": {
        "model": "AssociativeAnisotropicPlasticity",
        "options": {
            "max_iter": 30,
            "rel_tol": 1.0e-10,
            "abs_tol": 1.0e-8,
            "derivative_mode": "analytic_grad_numeric_hess",
            "substepping": {"max_substeps": 16, "cut_factor": 2},
        },
    },
}


class TestConstitutiveConfigSchema:
    def test_optional_behaviour_criterion_config_resolves(self):
        for material in (_tifem(**_EXPLICIT), _tifft(**_EXPLICIT)):
            config = material.model_dump()

            assert config["Criterion"]["model"] == "yld2011_27p"
            assert infer_evp_behaviour_name(config) == "AssociativeAnisotropicPlasticity"
            assert _criterion_name_from_material(config) == "yld2011_27p"

            options = _normalize_evp_behaviour_options(
                config, behaviour_name="AssociativeAnisotropicPlasticity"
            )
            assert options["max_iter"] == 30
            assert options["rel_tol"] == pytest.approx(1.0e-10)
            assert options["derivative_mode"] == "analytic_grad_numeric_hess"
            # The nested substepping block is normalized to a SubstepPolicy.
            policy = options["substep_policy"]
            assert policy.max_substeps == 16
            assert policy.cut_factor == 2

        # Criterion-only (no explicit Behaviour): the factory infers the
        # criterion-compatible default behaviour.
        for material in (
            _tifem(Criterion={"model": "yld2011_27p"}),
            _tifft(Criterion={"model": "yld2011_27p"}),
        ):
            config = material.model_dump()
            assert (
                infer_evp_behaviour_name(config)
                == DEFAULT_EVP_BEHAVIOUR_BY_CRITERION["yld2011_27p"]
            )

    def test_legacy_omission_stays_j2_compatible(self):
        for material in (_tifem(type="VoceHardening"), _tifft(type="Elastic")):
            config = material.model_dump()

            assert config.get("Behaviour") is None
            assert config.get("Criterion") is None
            # Resolved triple is exactly the J2 default.
            assert infer_evp_behaviour_name(config) == "J2RadialReturn"
            assert _criterion_name_from_material(config) == "j2"
            # Family routing key (``type``) is untouched by the absent overrides.
            assert config["type"] in ("VoceHardening", "Elastic")

        # An options-less explicit Behaviour dumps ``options: None``, which the
        # factory normalizes to an empty option set.
        options_none = _tifem(Behaviour={"model": "J2RadialReturn"}).model_dump()
        assert options_none["Behaviour"]["options"] is None
        assert _normalize_evp_behaviour_options(options_none, behaviour_name="J2RadialReturn") == {}

    def test_invalid_or_incompatible_config_is_rejected(self):
        # (a) Unknown criterion model — rejected at schema load in both apps.
        for factory in (_tifem, _tifft):
            with pytest.raises(ValidationError):
                factory(Criterion={"model": "not_a_criterion"})

        # (b) Unsupported behaviour option — the schema keeps ``options`` opaque;
        # the resolver rejects a key outside the brick's allowed set.
        for material in (
            _tifem(
                Behaviour={
                    "model": "AssociativeAnisotropicPlasticity",
                    "options": {"bogus_option": 1},
                }
            ),
            _tifft(
                Behaviour={
                    "model": "AssociativeAnisotropicPlasticity",
                    "options": {"bogus_option": 1},
                }
            ),
        ):
            config = material.model_dump()
            with pytest.raises(ValueError, match="Unsupported"):
                _normalize_evp_behaviour_options(
                    config, behaviour_name="AssociativeAnisotropicPlasticity"
                )

        # (c) Explicit incompatible behaviour/criterion pair — rejected by the
        # resolver's compatibility check before construction (J2 brick cannot
        # consume an anisotropic criterion component).
        config = _tifem(
            Behaviour={"model": "J2RadialReturn"}, Criterion={"model": "j2"}
        ).model_dump()
        with pytest.raises(ValueError, match="not compatible"):
            build_evp_behaviour(
                config,
                stress_model=object(),
                criterion={"model": "yld2011_27p"},
                context=_Ctx(),
            )

        # (d) A correct config still resolves — Behaviour/Criterion are not
        # family-routing keys, so a valid pair threads through unaffected.
        ok = _tifem(
            Criterion={
                "model": "hill48",
                "params": {"F": 0.5, "G": 0.5, "H": 0.5, "L": 1.5, "M": 1.5, "N": 1.5},
            }
        ).model_dump()
        assert infer_evp_behaviour_name(ok) == "AssociativeAnisotropicPlasticity"
