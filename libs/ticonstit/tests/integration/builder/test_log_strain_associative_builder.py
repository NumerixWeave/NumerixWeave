"""The ``log_strain_associative`` table entry builds the registered Hencky finite-strain
brick through ``build_finite_strain_behaviour``, with every supported criterion card."""

from unittest.mock import patch

import numpy as np
import pytest
import taichi as ti

from ticonstit import Mat_Obj_builder, registry
from ticonstit.bricks.hencky_anisotropic import HenckyAssociativePlasticityBlock
from ticonstit.criteria import (
    Yld2004Criterion,
    Yld2004Params,
    Yld2011Criterion,
    Yld2011Params,
)
from ticonstit.criteria.yld_common import make_stress_transformation
from ticonstit.HyperElastic import (
    HyperElasticHGO,
    HyperElasticNeoHookean,
    StVenantKirchhoff,
)
from ticonstit.HyperElasticNeoHookeanLogJ import HyperElasticNeoHookeanLogJ
from ticonstit.LogStrainAssociative import (
    FINITE_STRAIN_BEHAVIOUR_NAME,
    SUPPORTED_CRITERIA,
    LogStrainAssociative,
)
from ticonstit.LogStrainHill import LogStrainHill
from ticonstit.LogStrainJ2 import LogStrainJ2
from ticonstit.Mat_Obj_builder import (
    _FINITE_STRAIN_PARAMS,
    FINITE_STRAIN_MODEL_TABLE,
    _resolve_finite_strain_cls,
    build_hyperelastic_objects,
    build_material,
)
from ticonstit.Stress_models.PlasticityModels import PowerLawModel

_BRIDGE_MODEL = "log_strain_associative"

# the public contract "Do not add" list — criterion-specific finite-strain table names.
_FORBIDDEN_MODELS = ("log_strain_yld2004", "log_strain_yld2011", "log_strain_nixon")

_EXPECTED_TABLE = {
    "neo_hookean": HyperElasticNeoHookean,
    "neo_hookean_logj": HyperElasticNeoHookeanLogJ,
    "stvenant_kirchhoff": StVenantKirchhoff,
    "log_strain_j2": LogStrainJ2,
    "hgo": HyperElasticHGO,
    "log_strain_hill": LogStrainHill,
    _BRIDGE_MODEL: LogStrainAssociative,
}

_EXPECTED_PARAMS = {
    "neo_hookean": ("mu", "kappa"),
    "neo_hookean_logj": None,  # special-cased builder: (lam, mu) OR (E, nu)
    "stvenant_kirchhoff": ("K", "mu"),
    "log_strain_j2": ("K", "mu", "H", "tauy0"),
    "hgo": None,
    "log_strain_hill": None,
    _BRIDGE_MODEL: None,
}

_K = 1.6667e5
_MU = 7.6923e4

_HILL_COEFFS = (0.4, 0.5, 0.6, 1.4, 1.5, 1.6)

# Yld source cards with a DISTINCT value in every one of the 18 / 27 slots
# (per transformation: c12, c13, c21, c23, c31, c32, c44, c55, c66), so a dropped
# ``exponent``, a permuted group, or a swapped shear slot changes an asserted value.
_YLD_EXPONENT = 6.0
_YLD2004_COEFFS = tuple(round(1.0 + 0.01 * i, 2) for i in range(18))
_YLD2011_COEFFS = tuple(round(1.0 + 0.01 * i, 2) for i in range(27))
# Non-default Yld2004 derivative backend, so a dropped optional-kwarg pass-through
# is visible; the guard keeps the probe from silently matching the class default.
_YLD2004_NON_DEFAULT_BACKEND = "source_numeric"
assert Yld2004Criterion.derivative_backend != _YLD2004_NON_DEFAULT_BACKEND, (
    "the kwarg-passthrough probe needs a value that is NOT the class default, "
    "or a dropped kwarg would still satisfy it"
)

# Six-knot Nixon card: first knot exactly 0, strictly increasing, and every
# other value distinct so a permuted/dropped series changes an asserted value.
_NIXON_CARD = {
    "peeq_knots": (0.0, 0.1, 0.25, 0.4, 0.65, 0.9),
    "a2_values": (1.0, 1.1, 1.2, 1.3, 1.4, 1.5),
    "a3_values": (0.01, 0.02, 0.03, 0.04, 0.05, 0.06),
    "a4_values": (0.11, 0.12, 0.13, 0.14, 0.15, 0.16),
    "c_values": (1.05, 1.25, 1.45, 1.65, 1.85, 2.05),
    "a1": 1.5,
    "a5": 0.25,
    "a6": 0.75,
}


def _source_shear_slots(transformation):
    """Return the (xy, xz, yz) diagonal entries of one Yld linear transformation.

    ``criteria/yld_common.py`` builds each transformation in raw tensorial Voigt
    ``(xx, yy, zz, xy, xz, yz)``, placing the physical source shear coefficients
    on the diagonal as ``c44 -> [3][3]`` (xy), ``c55 -> [4][4]`` (xz) and
    ``c66 -> [5][5]`` (yz). Reading them back is the only host-visible proof that
    the bridge handed the card over in SOURCE order and did not pre-map (or
    swap) the shear components.
    """

    matrix = np.asarray(transformation)
    assert matrix.shape == (6, 6)
    return (matrix[3, 3], matrix[4, 4], matrix[5, 5])


def _plastic_block():
    """A complete ``PowerLawModel`` hardening card (registry law + params)."""

    return {
        "type": "PowerLawModel",
        "sigma0": 200.0,
        "eps0": 1.0e-3,
        "n": 0.1,
        "edot0": 1.0,
        "m": 0.0,
        "k": 0.0,
        "T_melt": 1800.0,
    }


def _bridge_block(**overrides):
    """A ``HyperElastic:`` block for the ``log_strain_associative`` bridge."""

    block = {
        "model": _BRIDGE_MODEL,
        "K": _K,
        "mu": _MU,
        "Plastic": _plastic_block(),
    }
    block.update(overrides)
    return block


def _bridge_material(material_id=1, **overrides):
    return {"id": material_id, "HyperElastic": _bridge_block(**overrides)}


def _hill48_criterion_block():
    """Palette-schema Hill48 column names (F, G, H, L, M, N)."""

    return dict(zip(("F", "G", "H", "L", "M", "N"), _HILL_COEFFS))


class TestLogStrainAssociativeBuilder:
    def test_single_table_entry_log_strain_associative_resolves(self):
        # The bridge is the one log-strain plasticity entry in the table.
        assert dict(FINITE_STRAIN_MODEL_TABLE) == _EXPECTED_TABLE
        assert dict(_FINITE_STRAIN_PARAMS) == _EXPECTED_PARAMS

        # The table class is the marker from ticonstit.LogStrainAssociative, and
        # the entry carries no scalar-param tuple (special-cased builder).
        assert FINITE_STRAIN_MODEL_TABLE[_BRIDGE_MODEL] is LogStrainAssociative
        assert _FINITE_STRAIN_PARAMS[_BRIDGE_MODEL] is None

        # Table-authoritative resolution: the TABLE is consulted first and
        # the finite_strain registry bucket stays empty/non-authoritative.
        assert _resolve_finite_strain_cls(_BRIDGE_MODEL) is LogStrainAssociative
        assert _BRIDGE_MODEL not in registry.list_laws("finite_strain")

        # End-to-end build: the object returned is the REGISTERED behaviour brick,
        # never the table marker.
        material = _bridge_material()
        built = build_hyperelastic_objects([material])
        assert set(built) == {1}
        law = built[1]
        assert type(law) is HenckyAssociativePlasticityBlock
        assert not isinstance(law, LogStrainAssociative)

        # The brick the table name maps to is the registered one.
        spec = registry.get("brick", FINITE_STRAIN_BEHAVIOUR_NAME)
        assert spec.cls is HenckyAssociativePlasticityBlock
        assert LogStrainAssociative.BEHAVIOUR_NAME == FINITE_STRAIN_BEHAVIOUR_NAME
        assert LogStrainAssociative.BEHAVIOUR_CLASS is HenckyAssociativePlasticityBlock

        # The forwarded config keeps every user key and only rewrites ``model``.
        assert law.model_config["model"] == FINITE_STRAIN_BEHAVIOUR_NAME
        assert law.model_config["K"] == _K
        assert law.model_config["mu"] == _MU
        # The caller's dict is never mutated by the rewrite.
        assert material["HyperElastic"]["model"] == _BRIDGE_MODEL

        # The marker is a declarative table entry, not a constitutive law: a
        # regression that fell through to the generic ``cls(**params)`` path
        # fails loudly instead of yielding an inert stand-in.
        with pytest.raises(TypeError, match="table marker"):
            LogStrainAssociative()

    def test_special_builder_delegates_to_registered_behaviour_factory(self):
        sentinel = object()
        material = _bridge_material()

        def _never_construct(self, *args, **kwargs):
            raise AssertionError(
                "the builder must delegate construction to "
                "build_finite_strain_behaviour, never construct the brick inline"
            )

        with (
            patch.object(
                Mat_Obj_builder,
                "build_finite_strain_behaviour",
                return_value=sentinel,
            ) as factory,
            patch.object(HenckyAssociativePlasticityBlock, "__init__", _never_construct),
        ):
            result = Mat_Obj_builder._build_log_strain_associative(
                material["HyperElastic"], ti_type=ti.f64
            )
            # The family builder routes through the SAME delegation seam, so the
            # public entry point returns the factory result too.
            shim_result = build_hyperelastic_objects([_bridge_material(7)])

        assert result is sentinel
        assert shim_result == {7: sentinel}
        assert factory.call_count == 2

        args, kwargs = factory.call_args_list[0]
        assert len(args) == 1
        assert set(kwargs) == {"criterion", "hardening", "context"}

        forwarded_config = args[0]
        assert forwarded_config["model"] == FINITE_STRAIN_BEHAVIOUR_NAME
        assert forwarded_config["K"] == _K
        assert forwarded_config["mu"] == _MU
        assert material["HyperElastic"]["model"] == _BRIDGE_MODEL

        # The components are real, built objects — not names, dicts, or the raw
        # config blocks.
        criterion = kwargs["criterion"]
        assert type(criterion).__name__ == "J2Criterion"
        assert criterion.name == "j2"

        hardening = kwargs["hardening"]
        assert type(hardening) is PowerLawModel
        assert hardening.sigma0 == 200.0
        assert hardening.eps0 == 1.0e-3
        assert hardening.n == 0.1
        assert hardening.float_ti is ti.f64

        context = kwargs["context"]
        assert context.ti_type is ti.f64
        assert isinstance(context, Mat_Obj_builder._BuildContext)

        # ``Plastic['type']`` is the ONE accepted hardening-name spelling. A Plastic block without it must RAISE with the registered-law
        # list — never build silently off some other key — and an unregistered
        # name must surface the registry's own diagnostic.
        # A sibling ``HyperElastic.type`` key is NOT a fallback source for the
        # hardening name: the block below carries one and must still raise.
        untyped = _bridge_block(type="PowerLawModel")
        del untyped["Plastic"]["type"]
        with pytest.raises(ValueError) as untyped_error:
            build_material({"id": 2, "HyperElastic": untyped})
        untyped_message = str(untyped_error.value)
        assert "Plastic['type']" in untyped_message
        assert f"Available: {registry.list_laws('plasticity')}" in untyped_message

        with pytest.raises(ValueError, match="Unknown plasticity law 'Bogus'"):
            build_material(
                {
                    "id": 3,
                    "HyperElastic": _bridge_block(Plastic={**_plastic_block(), "type": "Bogus"}),
                }
            )

        # A missing Plastic block is likewise a loud error (the registered brick
        # declares requires_hardening=True).
        no_plastic = _bridge_block()
        del no_plastic["Plastic"]
        with pytest.raises(ValueError, match="requires a 'Plastic' hardening block"):
            build_material({"id": 4, "HyperElastic": no_plastic})

        # dtype selection reaches the composed carriers through the unified entry
        # while the historical shim keeps the ti.f64 default above.
        with patch.object(
            Mat_Obj_builder, "build_finite_strain_behaviour", return_value=sentinel
        ) as f32_factory:
            assert build_material(_bridge_material(), ti_type=ti.f32) is sentinel
        f32_kwargs = f32_factory.call_args.kwargs
        assert f32_kwargs["context"].ti_type is ti.f32
        assert f32_kwargs["hardening"].float_ti is ti.f32

        # ... and it reaches the CRITERION too, for every dtype-sensitive
        # criterion — not just the context and the hardening carrier. A
        # hardcoded dtype inside a criterion constructor is a NUMERICAL defect,
        # not a cosmetic one: the Yld criteria derive their finite-difference
        # stress steps and their eigenvalue-gap tolerance from ``ti_type``
        # (criteria/yld2004.py), so an f32 simulation would silently run with
        # f64 derivative steps.
        f32_criterion_blocks = {
            "hill48": {"model": "hill48", **_hill48_criterion_block()},
            "yld2004_18p": {
                "model": "yld2004_18p",
                "exponent": _YLD_EXPONENT,
                "coefficients": _YLD2004_COEFFS,
            },
            "yld2011_27p": {
                "model": "yld2011_27p",
                "exponent": _YLD_EXPONENT,
                "coefficients": _YLD2011_COEFFS,
            },
            "nixon_j2j3": {"model": "nixon_j2j3", **_NIXON_CARD},
        }
        # Drift guard: the sweep must cover EVERY bridge criterion except the
        # parameter-free J2 (which takes no dtype at all). Without this tie to
        # ``SUPPORTED_CRITERIA``, silently dropping an entry here — or adding a
        # sixth criterion to the bridge — would leave it with no dtype coverage
        # while this test still passed.
        assert set(f32_criterion_blocks) == SUPPORTED_CRITERIA - {"j2"}
        criteria_by_dtype = {}
        for dtype in (ti.f32, ti.f64):
            for criterion_name, block in f32_criterion_blocks.items():
                with patch.object(
                    Mat_Obj_builder,
                    "build_finite_strain_behaviour",
                    return_value=sentinel,
                ) as dtype_factory:
                    assert (
                        build_material(_bridge_material(Criterion=block), ti_type=dtype) is sentinel
                    )
                built = dtype_factory.call_args.kwargs["criterion"]
                assert built.name == criterion_name
                assert built.float_ti is dtype, (
                    f"{criterion_name} criterion was built with "
                    f"{built.float_ti} instead of the requested {dtype}"
                )
                criteria_by_dtype[criterion_name, dtype] = built

        # The numerical consequence, pinned RELATIONALLY on the criteria that
        # derive precision-dependent derivative controls from the dtype: a
        # single-precision criterion must end up with coarser finite-difference
        # steps and a looser degeneracy tolerance than its double-precision
        # sibling. The actual constants are ``criteria/``'s own tuning (already
        # pinned by the criterion unit tests), so a legitimate
        # FD retune there must not break this bridge test.
        for criterion_name in ("yld2004_18p", "yld2011_27p"):
            single = criteria_by_dtype[criterion_name, ti.f32]
            double = criteria_by_dtype[criterion_name, ti.f64]
            assert single.stress_relative_step > double.stress_relative_step
            assert single.stress_absolute_step > double.stress_absolute_step
            assert single.eigenvalue_gap_tolerance > double.eigenvalue_gap_tolerance

    def test_forbidden_criterion_specific_table_entries_absent(self):
        available = sorted(_EXPECTED_TABLE)

        for name in _FORBIDDEN_MODELS:
            assert name not in FINITE_STRAIN_MODEL_TABLE
            assert name not in _FINITE_STRAIN_PARAMS
            assert not hasattr(Mat_Obj_builder, f"_build_{name}")
            # Nor a criterion-specific behaviour smuggled into the brick bucket.
            assert name not in registry.list_laws("brick")

            with pytest.raises(ValueError) as excinfo:
                build_hyperelastic_objects([{"id": name, "HyperElastic": {"model": name}}])
            message = str(excinfo.value)
            assert f"{name!r} (material {name!r}) is not recognized" in message
            assert f"Available: {available}" in message
            # The one supported bridge is advertised in its place.
            assert _BRIDGE_MODEL in message

        # Exactly ONE finite-strain behaviour brick exists — no
        # ``HenckyYld2004Plasticity``-style criterion-specific sibling.
        finite_strain_bricks = sorted(
            name
            for name in registry.list_laws("brick")
            if registry.get("brick", name).contract == "FiniteStrainBehaviour_v1"
        )
        assert finite_strain_bricks == [FINITE_STRAIN_BEHAVIOUR_NAME]

    def test_criterion_defaults_to_j2_when_criterion_block_omitted(self):
        omitted = build_material(_bridge_material()).criterion
        explicit_none = build_material(_bridge_material(Criterion=None)).criterion
        empty_block = build_material(_bridge_material(Criterion={})).criterion
        # A schema dumped without ``exclude_none`` yields ``model: None``; that
        # is an omitted model, not an unknown one (same convention as
        # ``bricks/behaviour_factory.py``'s ``_config_block``).
        none_model = build_material(_bridge_material(Criterion={"model": None})).criterion

        for criterion in (omitted, explicit_none, empty_block, none_model):
            assert type(criterion).__name__ == "J2Criterion"
            assert criterion.name == "j2"

        # The default is gated on ``is None`` / emptiness, NEVER on truthiness: a
        # present-but-malformed block must raise instead of silently running von
        # Mises. Falsy non-mappings are the trap — they would sail through an
        # ``or DEFAULT`` gate.
        for malformed in ([], 0, "", 0.0, [1, 2], "hill48"):
            with pytest.raises(TypeError, match="must be a mapping"):
                build_material(_bridge_material(Criterion=malformed))
        # A malformed nested ``params`` is rejected on the same rule.
        with pytest.raises(TypeError, match="'params' must be a mapping"):
            build_material(_bridge_material(Criterion={"model": "hill48", "params": [1, 2]}))

        # An explicit anisotropic criterion is HONOURED, not overridden by j2.
        hill = build_material(
            _bridge_material(Criterion={"model": "hill48", **_hill48_criterion_block()})
        ).criterion
        assert type(hill).__name__ == "Hill48Criterion"
        assert hill.name == "hill48"
        assert not isinstance(hill, type(omitted))
        # Palette column order (F, G, H, L, M, N) reaches the criterion intact;
        # classic Hill shear convention L->yz, M->xz, N->xy in raw Voigt.
        np.testing.assert_allclose(hill.coeffs, _HILL_COEFFS, rtol=1e-12)
        # A material-frame criterion owns no orientation.
        for attribute in ("R", "rotation", "orient_id", "R_palette"):
            assert not hasattr(hill, attribute)

        # The application-normalized spelling ({model, params}) — the only shape
        # tifem/tifft's ``CriterionConfig`` (extra="forbid") can emit — reaches
        # the same criterion as the flat spelling.
        nested = build_material(
            _bridge_material(Criterion={"model": "hill48", "params": _hill48_criterion_block()})
        ).criterion
        assert type(nested) is type(hill)
        np.testing.assert_allclose(nested.coeffs, _HILL_COEFFS, rtol=1e-12)
        # A coefficient spelled BOTH inline and under ``params`` is rejected
        # rather than letting one spelling silently win.
        with pytest.raises(ValueError, match="exactly once"):
            build_material(
                _bridge_material(
                    Criterion={
                        "model": "hill48",
                        "F": 9.0,
                        "params": _hill48_criterion_block(),
                    }
                )
            )

        # An unknown criterion RAISES instead of silently running von Mises.
        with pytest.raises(ValueError) as excinfo:
            build_material(_bridge_material(Criterion={"model": "tresca"}))
        message = str(excinfo.value)
        assert "'tresca' is not recognized" in message
        assert f"Available: {sorted(SUPPORTED_CRITERIA)}" in message

        # A misspelt/unsupported coefficient is rejected instead of silently
        # changing the yield surface (``Hc`` is the log_strain_hill spelling).
        hill_typo = _hill48_criterion_block()
        hill_typo["Hc"] = hill_typo.pop("H")
        with pytest.raises(ValueError, match="missing required parameter"):
            build_material(_bridge_material(Criterion={"model": "hill48", **hill_typo}))

        # Every REMAINING supported criterion is actually BUILT through the
        # bridge (not merely listed): a mis-plumbed card — wrong Params class,
        # dropped exponent, permuted/pre-mapped coefficients, mistyped optional
        # kwarg — must fail here; the Yld and Nixon certification suites assume
        # a correct constructor.
        yld2004 = build_material(
            _bridge_material(
                Criterion={
                    "model": "yld2004_18p",
                    "exponent": _YLD_EXPONENT,
                    "coefficients": _YLD2004_COEFFS,
                    "derivative_backend": _YLD2004_NON_DEFAULT_BACKEND,
                }
            )
        ).criterion
        assert type(yld2004) is Yld2004Criterion
        assert yld2004.name == "yld2004_18p"
        assert isinstance(yld2004.params, Yld2004Params)
        assert yld2004.params.exponent == _YLD_EXPONENT
        assert yld2004.params.coefficients == _YLD2004_COEFFS
        assert len(yld2004.params.coefficients) == 18
        # Optional constructor knobs are forwarded, not silently dropped (this
        # discriminates only because the value is not the class default -- see
        # the module-level guard on _YLD2004_NON_DEFAULT_BACKEND).
        assert yld2004.derivative_backend == _YLD2004_NON_DEFAULT_BACKEND
        assert yld2004.float_ti is ti.f64
        # The device row is (exponent, coefficients); each group of nine builds one
        # linear transformation carrying its own source shear triple at the raw
        # tensorial (xy, xz, yz) slots — CP55 is xz, CP66 is yz.
        assert yld2004.param_row == (_YLD_EXPONENT, *_YLD2004_COEFFS)
        for group in range(2):
            transformation = make_stress_transformation(
                yld2004.param_row[1 + 9 * group : 10 + 9 * group]
            )
            expected = _YLD2004_COEFFS[9 * group + 6 : 9 * group + 9]
            np.testing.assert_allclose(_source_shear_slots(transformation), expected, rtol=1e-12)
            assert len(set(expected)) == 3

        yld2011 = build_material(
            _bridge_material(
                Criterion={
                    "model": "yld2011_27p",
                    "exponent": _YLD_EXPONENT,
                    "coefficients": _YLD2011_COEFFS,
                }
            )
        ).criterion
        assert type(yld2011) is Yld2011Criterion
        assert yld2011.name == "yld2011_27p"
        assert isinstance(yld2011.params, Yld2011Params)
        assert yld2011.params.exponent == _YLD_EXPONENT
        assert yld2011.params.coefficients == _YLD2011_COEFFS
        assert len(yld2011.params.coefficients) == 27
        # Three linear transformations for Yld2011-27p, same source ordering.
        assert yld2011.param_row == (_YLD_EXPONENT, *_YLD2011_COEFFS)
        for group in range(3):
            transformation = make_stress_transformation(
                yld2011.param_row[1 + 9 * group : 10 + 9 * group]
            )
            expected = _YLD2011_COEFFS[9 * group + 6 : 9 * group + 9]
            np.testing.assert_allclose(_source_shear_slots(transformation), expected, rtol=1e-12)
            assert len(set(expected)) == 3

        # Nixon remains a recognized criterion card, but the finite-strain
        # behaviour is deliberately fail-closed until its knot-splitting and
        # consistent-tangent contract is implemented.
        with pytest.raises(NotImplementedError, match=r"nixon_j2j3.*not ready"):
            build_material(_bridge_material(Criterion={"model": "nixon_j2j3", **_NIXON_CARD}))

        # A missing card entry raises rather than constructing a partial card.
        for dropped in ("exponent", "coefficients"):
            partial = {
                "model": "yld2011_27p",
                "exponent": _YLD_EXPONENT,
                "coefficients": _YLD2011_COEFFS,
            }
            del partial[dropped]
            with pytest.raises(ValueError, match="missing required parameter"):
                build_material(_bridge_material(Criterion=partial))
        nixon_partial = {"model": "nixon_j2j3", **_NIXON_CARD}
        del nixon_partial["peeq_knots"]
        with pytest.raises(ValueError, match="missing required parameter"):
            build_material(_bridge_material(Criterion=nixon_partial))

        # The registry still advertises the complete criterion family. All
        # currently enabled members are exercised above by an actual build;
        # Nixon is recognized but stopped by the explicit readiness guard.
        assert SUPPORTED_CRITERIA is not HenckyAssociativePlasticityBlock.compatibility.criteria
        assert (
            frozenset(HenckyAssociativePlasticityBlock.compatibility.criteria) == SUPPORTED_CRITERIA
        )
        assert (
            frozenset({"j2", "hill48", "yld2004_18p", "yld2011_27p", "nixon_j2j3"})
            == SUPPORTED_CRITERIA
        )
        built_criteria = {
            omitted.name,
            explicit_none.name,
            empty_block.name,
            hill.name,
            nested.name,
            yld2004.name,
            yld2011.name,
        }
        assert built_criteria == SUPPORTED_CRITERIA - {"nixon_j2j3"}
