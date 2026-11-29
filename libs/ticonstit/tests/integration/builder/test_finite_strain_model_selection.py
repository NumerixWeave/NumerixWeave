"""Finite-strain ``HyperElastic`` model names resolve through the authoritative table;
unknown, unbuildable or malformed configurations fail with a clear ``ValueError``."""

import pytest

from ticonstit.HyperElastic import HyperElasticNeoHookean
from ticonstit.Mat_Obj_builder import (
    FINITE_STRAIN_MODEL_TABLE,
    _build_hgo,
    _resolve_finite_strain_cls,
    build_hyperelastic_objects,
)
from ticonstit.registry import (
    LawSpec,
    register,
    restore_registry_for_tests,
    snapshot_registry_for_tests,
)


@pytest.fixture(autouse=True)
def _isolate_registry():
    saved = snapshot_registry_for_tests()
    yield
    restore_registry_for_tests(saved)


def _mat(model, **params):
    return {"id": "m1", "HyperElastic": {"model": model, **params}}


class TestFiniteStrainModelSelection:
    def test_unknown_model_name_lists_available_models_and_material(self):
        with pytest.raises(ValueError, match="not recognized") as exc_info:
            build_hyperelastic_objects([_mat("mooney_rivlin", mu=1.0, kappa=10.0)])
        msg = str(exc_info.value)
        assert "Available" in msg
        assert "m1" in msg
        for name in FINITE_STRAIN_MODEL_TABLE:
            assert name in msg, f"model {name!r} missing from error message: {msg!r}"

    def test_neo_hookean_is_the_default_and_names_are_case_normalized(self):
        materials = [
            {"id": "default", "HyperElastic": {"mu": 10.0, "kappa": 100.0}},
            {"id": "upper", "HyperElastic": {"model": "Neo_Hookean", "mu": 10.0, "kappa": 100.0}},
        ]
        built = build_hyperelastic_objects(materials)
        assert isinstance(built["default"], HyperElasticNeoHookean)
        assert isinstance(built["upper"], HyperElasticNeoHookean)

    def test_missing_params_raises_valueerror_naming_the_model(self):
        with pytest.raises(ValueError, match="neo_hookean"):
            build_hyperelastic_objects([_mat("neo_hookean", mu=5.0)])
        with pytest.raises(ValueError, match="stvenant_kirchhoff"):
            build_hyperelastic_objects([_mat("stvenant_kirchhoff", mu=40.0)])
        with pytest.raises(ValueError, match="log_strain_j2"):
            build_hyperelastic_objects([_mat("log_strain_j2", K=100.0, mu=30.0, H=1.0)])

    def test_finite_strain_registry_does_not_override_table(self):
        class _HijackFinite:
            pass

        register(LawSpec(name="neo_hookean", kind="finite_strain", cls=_HijackFinite))
        assert _resolve_finite_strain_cls("neo_hookean") is HyperElasticNeoHookean

    def test_finite_strain_registered_but_not_in_table_is_rejected(self):
        class _UnbuildableFinite:
            pass

        register(LawSpec(name="custom_finite", kind="finite_strain", cls=_UnbuildableFinite))
        with pytest.raises(ValueError, match="registered but not yet buildable"):
            _resolve_finite_strain_cls("custom_finite")
        with pytest.raises(ValueError, match=r"(?i)available") as exc:
            _resolve_finite_strain_cls("custom_finite", material_id="m2")
        assert "m2" in str(exc.value)

    def test_hgo_malformed_fibre_raises_clear_valueerror(self):
        with pytest.raises(ValueError, match="fibre family"):
            _build_hgo(
                {"model": "hgo", "mu": 1.0, "kappa": 2.0, "fibers": [{"k1": 3.0, "k2": 4.0}]}
            )
        with pytest.raises(ValueError, match="missing required key"):
            _build_hgo(
                {
                    "model": "hgo",
                    "mu": 1.0,
                    "kappa": 2.0,
                    "fibers": [{"a0": [1.0, 0.0, 0.0], "k2": 4.0}],
                }
            )
