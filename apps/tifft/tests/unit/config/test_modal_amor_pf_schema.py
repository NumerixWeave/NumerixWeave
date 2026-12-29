"""``PFParams`` / ``PFModelParams`` gates: crack families, splits, modal-Amor pairing,
yarn cohesive, and the run-manifest labels every modal-Amor run carries.

``modal_amor`` is a MATCHED PAIR (drive and mechanics read one stiffness
decomposition); half-selections and knobs a split cannot apply are rejected at
parse time rather than discovered in a diverging run.
"""

import numpy as np
import pytest
from pydantic import ValidationError

from tifft.Sim_managers.config.schema import (
    CompositeBoxelPFParams,
    CoupledPFParams,
    ElasticAnisotropicParams,
    MaterialConfig,
    PFModelParams,
    PFParams,
    validate_displacement_jfft_compatibility,
)
from tifft.Sim_managers.unified_manager import _modal_amor_manifest_labels

C_VOIGT = np.diag([30.0, 20.0, 10.0, 8.0, 7.0, 6.0]).tolist()
ORIENTATION = {
    "palette": [{"input_form": "axis_angle", "axis": [0.0, 0.0, 1.0], "angle": 0.5}],
    "assignments": [{"orient_id": 0, "mat_ids": [0]}],
}
ELL0 = 0.065
ELL_Z = 0.178


def _params(**over) -> PFParams:
    return PFParams(model="at2_miehe", Gc=4.7, ell=0.125, kappa=1.0e-6, **over)


def _modal_pair(**over) -> PFModelParams:
    return PFModelParams(pf_type="modal_amor", mechanical_degradation="modal_amor", **over)


class TestPFParams:
    def test_at2_miehe_preset_sets_xi_zero(self):
        assert PFParams(model="at2_miehe", Gc=2.7, ell=0.4).xi == 0.0
        assert PFParams(model="canonical", Gc=2.7, ell=0.4, a1=1.0, a2=0.0, xi=0.0).xi == 0.0
        with pytest.raises(ValidationError, match=r"requires xi=0\.0"):
            PFParams(model="at2_miehe", Gc=2.7, ell=0.4, xi=1.0)

    @pytest.mark.parametrize(
        "axes", [(ELL0, ELL0, ELL_Z), (ELL0, ELL0, ELL0)], ids=["aniso", "equal"]
    )
    def test_valid_ell_axes_are_accepted_on_at1(self, axes):
        assert PFParams(Gc=1.0, ell=ELL0, xi=1.0, a1=1.0, a2=0.0, ell_axes=axes).ell_axes == tuple(
            axes
        )

    @pytest.mark.parametrize(
        "kwargs",
        [{"ell_axes": (0.0, ELL0, ELL_Z)}, {"xi": 0.0, "ell_axes": (ELL0, ELL0, ELL_Z)}],
        ids=["non_positive", "non_at1"],
    )
    def test_ell_axes_shape_and_family_errors_stay_value_errors(self, kwargs):
        with pytest.raises(ValueError) as excinfo:
            PFParams(**{"Gc": 1.0, "ell": ELL0, "xi": 1.0, "a1": 1.0, "a2": 0.0, **kwargs})
        assert "ell_axes" in str(excinfo.value)

    def test_non_positive_dev_degradation_beta_is_rejected(self):
        with pytest.raises(ValidationError):
            PFParams(Gc=4.7, ell=0.125, xi=1.0, a1=1.0, a2=0.0, dev_degradation_beta=0.0)

    @pytest.mark.parametrize("value", [float("inf"), float("nan")])
    @pytest.mark.parametrize("name", ["Gc", "ell", "dev_degradation_beta"])
    def test_non_finite_parameters_are_rejected(self, name, value):
        kwargs = {"Gc": 4.7, "ell": 0.125, "xi": 1.0, "a1": 1.0, "a2": 0.0, name: value}
        with pytest.raises(ValidationError, match="finite_number"):
            PFParams(**kwargs)

    def test_extreme_dev_degradation_beta_warns_but_is_accepted(self):
        with pytest.warns(UserWarning, match="dev_degradation_beta"):
            params = PFParams(Gc=4.7, ell=0.125, xi=1.0, a1=1.0, a2=0.0, dev_degradation_beta=8.0)
        assert params.dev_degradation_beta == 8.0


class TestSpectralSplit:
    def test_spectral_drive_takes_flat_params(self):
        params = PFParams(Gc=4.7, ell=0.125, xi=1.0, a1=1.0, a2=0.0)
        assert PFModelParams(pf_type="spectral", params=params).params is params
        coupled = CoupledPFParams(
            asb=PFParams(Gc=1.0, ell=0.1, xi=1.0, a1=1.0, a2=0.0),
            spall=PFParams(Gc=2.0, ell=0.2, xi=1.0, a1=1.0, a2=0.0),
        )
        with pytest.raises(ValidationError, match="requires flat PFParams"):
            PFModelParams(pf_type="spectral", params=coupled)

    def test_spectral_drive_does_not_infer_spectral_mechanical_degradation(self):
        assert PFModelParams(pf_type="spectral").mechanical_degradation == "isotropic"
        full_split = PFModelParams(pf_type="spectral", mechanical_degradation="spectral")
        assert full_split.mechanical_degradation == "spectral"

    @pytest.mark.parametrize(
        ("mechanics", "allow"), [("spectral", False), ("modal_amor", False), ("modal_amor", True)]
    )
    def test_coupled_damage_rejects_a_stress_split_even_under_the_override(self, mechanics, allow):
        with pytest.raises(ValueError, match="one phase-field damage variable"):
            PFModelParams(
                pf_type="coupled", mechanical_degradation=mechanics, allow_split_mismatch=allow
            )


class TestModalAmorPair:
    def test_matched_pair_is_accepted(self):
        model = _modal_pair(params=_params())
        assert (model.pf_type, model.mechanical_degradation) == ("modal_amor", "modal_amor")
        assert model.allow_split_mismatch is False

    def test_drive_alone_raises_because_mechanics_defaults_to_isotropic(self):
        with pytest.raises(ValidationError, match="set mechanical_degradation='modal_amor'"):
            PFModelParams(pf_type="modal_amor", params=_params())

    @pytest.mark.parametrize("drive", ["spall", "spectral"])
    def test_modal_amor_mechanics_under_another_drive_raises(self, drive: str):
        with pytest.raises(ValidationError, match="set pf_type='modal_amor'"):
            PFModelParams(pf_type=drive, mechanical_degradation="modal_amor", params=_params())

    def test_allow_split_mismatch_opens_the_experimental_override(self):
        drive_only = PFModelParams(
            pf_type="modal_amor", allow_split_mismatch=True, params=_params()
        )
        mechanics_only = PFModelParams(
            pf_type="spectral",
            mechanical_degradation="modal_amor",
            allow_split_mismatch=True,
            params=_params(),
        )
        assert drive_only.mechanical_degradation == "isotropic"
        assert mechanics_only.pf_type == "spectral"
        assert drive_only.params.dev_degradation_beta == 1.0

    def test_oriented_material_is_rejected_only_for_modal_amor(self):
        elastic = ElasticAnisotropicParams(model="anisotropic", C_voigt=C_VOIGT)
        modal = _modal_pair(params=_params())
        assert MaterialConfig(id=0, type="Elastic", Elastic=elastic, PF_model=modal).id == 0
        with pytest.raises(ValidationError, match="runtime orientation palette"):
            MaterialConfig(
                id=0, type="Elastic", Elastic=elastic, PF_model=modal, orientation=ORIENTATION
            )
        spall = PFModelParams(pf_type="spall", params=_params())
        oriented = MaterialConfig(
            id=0, type="Elastic", Elastic=elastic, PF_model=spall, orientation=ORIENTATION
        )
        assert oriented.orientation is not None

    def test_combo_scalar_fallback_is_accepted_on_the_matched_pair(self):
        assert (
            _modal_pair(combo_scalar_fallback=True, params=_params()).combo_scalar_fallback is True
        )

    @pytest.mark.parametrize(
        ("pf_type", "mechanics", "allow"),
        [("spectral", "spectral", False), ("modal_amor", "isotropic", True)],
        ids=["miehe_pair", "mismatched_modal_drive"],
    )
    def test_combo_scalar_fallback_is_rejected_off_modal_amor_mechanics(
        self, pf_type, mechanics, allow
    ):
        with pytest.raises(ValidationError, match="combo_scalar_fallback=True requires"):
            PFModelParams(
                pf_type=pf_type,
                mechanical_degradation=mechanics,
                allow_split_mismatch=allow,
                combo_scalar_fallback=True,
                params=_params(),
            )

    def test_dev_degradation_beta_is_accepted_on_the_matched_pair(self):
        assert (
            _modal_pair(params=_params(dev_degradation_beta=1.3)).params.dev_degradation_beta == 1.3
        )

    def test_dev_degradation_beta_is_rejected_off_modal_amor_mechanics(self):
        with pytest.raises(ValidationError, match="dev_degradation_beta"):
            PFModelParams(
                pf_type="spall",
                mechanical_degradation="isotropic",
                params=PFParams(
                    Gc=4.7, ell=0.125, xi=1.0, a1=1.0, a2=0.0, dev_degradation_beta=1.3
                ),
            )

    @pytest.mark.parametrize(
        ("pf_type", "mechanics"), [("modal_amor", "isotropic"), ("spectral", "modal_amor")]
    )
    def test_dev_degradation_beta_needs_the_pair_even_under_the_override(self, pf_type, mechanics):
        with pytest.raises(ValidationError, match="allow_split_mismatch does not lift this"):
            PFModelParams(
                pf_type=pf_type,
                mechanical_degradation=mechanics,
                allow_split_mismatch=True,
                params=_params(dev_degradation_beta=0.7),
            )


YARN_BLOCK = {"normal": [0.0, 1.0, 0.0], "sigma_n": 60.0}
YARN_PF = {"model": "smeared_cohesive", "Gc": 0.2, "ell": 0.065, "kappa": 1e-4}


def _spd_c_voigt() -> list[list[float]]:
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 6))
    return (A @ A.T + 6.0 * np.eye(6)).tolist()


class TestYarnCohesive:
    def test_block_selects_the_xi_two_family(self):
        assert PFParams(**YARN_PF, yarn_cohesive=YARN_BLOCK).xi == 2.0

    def test_block_requires_the_family_and_the_family_requires_the_block(self):
        with pytest.raises(ValueError, match="requires model='smeared_cohesive'"):
            PFParams(Gc=0.2, ell=0.065, xi=1.0, a1=1.0, a2=0.0, yarn_cohesive=YARN_BLOCK)
        with pytest.raises(ValueError, match="yarn_cohesive"):
            PFParams(**YARN_PF)

    @pytest.mark.parametrize(
        "bad", [{"ft": 10.0}, {"xi": 1.0}, {"a1": 3.0}, {"ell_axes": (1, 1, 2)}]
    )
    def test_family_fences(self, bad):
        with pytest.raises(ValueError):
            PFParams(**YARN_PF, **bad, yarn_cohesive=YARN_BLOCK)

    def test_zero_normal_is_rejected(self):
        with pytest.raises(ValueError, match="normal"):
            PFParams(**YARN_PF, yarn_cohesive={**YARN_BLOCK, "normal": [0.0, 0.0, 0.0]})

    @pytest.mark.parametrize(
        "key", ["sigma_n", "sigma_s", "G_IIc", "bk_eta", "beta", "crack_spacing"]
    )
    def test_non_positive_knobs_rejected(self, key):
        with pytest.raises(ValueError):
            PFParams(**YARN_PF, yarn_cohesive={**YARN_BLOCK, key: 0.0})

    def test_crack_density_mode_and_exclusivity(self):
        p = PFParams(**YARN_PF, yarn_cohesive={**YARN_BLOCK, "crack_density": "single_surface"})
        assert p.yarn_cohesive.crack_density == "single_surface"
        with pytest.raises(ValueError, match="mutually exclusive"):
            PFParams(
                **YARN_PF,
                yarn_cohesive={
                    **YARN_BLOCK,
                    "crack_density": "single_surface",
                    "crack_spacing": 0.1,
                },
            )
        with pytest.raises(ValueError):
            PFParams(**YARN_PF, yarn_cohesive={**YARN_BLOCK, "crack_density": "per_voxel"})

    def test_composite_params_reject_the_block(self):
        with pytest.raises(ValueError, match="material PF_model block"):
            CompositeBoxelPFParams(**YARN_PF, sigma_n=60.0, E=1.0e5, yarn_cohesive=YARN_BLOCK)

    def test_requires_spall_slot_and_scalar_mechanics(self):
        params = {**YARN_PF, "yarn_cohesive": YARN_BLOCK}
        PFModelParams(pf_type="spall", params=params)
        with pytest.raises(ValueError, match="pf_type='spall'"):
            PFModelParams(pf_type="asb", params=params)
        with pytest.raises(ValueError, match="mechanical_degradation='isotropic'"):
            PFModelParams(pf_type="spall", mechanical_degradation="spectral", params=params)

    def test_material_carrier_fences(self):
        pf_model = {"pf_type": "spall", "params": {**YARN_PF, "yarn_cohesive": YARN_BLOCK}}
        aniso = {"model": "anisotropic", "C_voigt": _spd_c_voigt(), "rho": 1.0}

        def material(elastic, **extra):
            return MaterialConfig.model_validate(
                {"id": 1, "type": "Elastic", "Elastic": elastic, "PF_model": pf_model, **extra}
            )

        material(aniso)
        material({"E": 1.0e5, "nu": 0.3, "rho": 1.0})
        with pytest.raises(ValueError, match="orientation palette"):
            material(
                aniso,
                orientation={"palette": [{"input_form": "explicit_R", "R": np.eye(3).tolist()}]},
            )

    def test_displacement_jfft_refuses_the_family(self):
        common = {
            "formulation": "displacement_jfft",
            "physics_formulation": "small_strain",
            "loading_control": "strain",
            "grid_periodic": True,
            "grid_dims": (4, 4, 4),
            "fft_backend": "pytorch",
            "nonlinear_mode": "linear",
            "preconditioner": "none",
        }
        with pytest.raises(ValueError, match="yarn transverse cohesive"):
            validate_displacement_jfft_compatibility(**common, yarn_cohesive_material_ids=(1,))
        validate_displacement_jfft_compatibility(**common)


class TestManifestLabels:
    """``modal_amor`` is not the Miehe/Aranda reference model, so every artifact it
    produces says so in machine-readable form.
    """

    @staticmethod
    def _material(material_id: int, pf: PFModelParams) -> MaterialConfig:
        return MaterialConfig(
            id=material_id,
            type="Elastic",
            Elastic=ElasticAnisotropicParams(model="anisotropic", C_voigt=C_VOIGT),
            PF_model=pf,
        )

    def test_every_modal_amor_run_is_labelled_not_reference_equivalent(self):
        labels = _modal_amor_manifest_labels(
            [
                self._material(0, _modal_pair(params=_params())),
                self._material(1, PFModelParams(pf_type="spall", params=_params())),
            ]
        )
        assert labels["reference_equivalent"] is False
        assert labels["mechanical_split"]["model"] == "modal_amor"
        assert labels["mechanical_split"]["experimental"] is True
        assert labels["mechanical_split"]["material_ids"] == [0]
        assert labels["mechanical_split"]["allow_split_mismatch"] == []

    def test_split_mismatch_override_is_recorded(self):
        labels = _modal_amor_manifest_labels(
            [
                self._material(
                    3,
                    PFModelParams(
                        pf_type="spectral",
                        mechanical_degradation="modal_amor",
                        allow_split_mismatch=True,
                        params=_params(),
                    ),
                )
            ]
        )
        assert labels["reference_equivalent"] is False
        assert labels["mechanical_split"]["allow_split_mismatch"] == [3]

    def test_non_modal_runs_keep_their_exact_manifest_shape(self):
        assert _modal_amor_manifest_labels([]) == {}
        assert _modal_amor_manifest_labels(None) == {}
        isotropic = PFModelParams(
            pf_type="spectral", mechanical_degradation="isotropic", params=_params()
        )
        assert _modal_amor_manifest_labels([self._material(0, isotropic)]) == {}
