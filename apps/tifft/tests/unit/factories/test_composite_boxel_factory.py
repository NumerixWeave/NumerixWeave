"""Composite-boxel two-pass ``MaterialFactory`` resolution and its deck-level wiring.

Pass 2 resolves the seven runtime descriptors (ids 4-10) over the physical
phases and refuses, at construction, every constituent the condensation cannot
represent; the finite families admit only stateless PK1 laws with a reference
stress scale.
"""

from __future__ import annotations

import gc
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from composite_boxel_decks import (
    combo_params_payload,
    elastic_material,
    fixture_meta,
    four_elastic,
    min_sim_config,
)
from pydantic import ValidationError

from ticonstit.CompositeBoxel import (
    COMPOSITE_MIXTURE_FAMILY_FINITE,
    COMPOSITE_PAIR_FAMILY_FINITE,
    CompositeBoxelMixtureDescriptor,
    CompositeBoxelPairDescriptor,
    LocalSolverOptions,
)
from ticonstit.Stress_models.PlasticityModels import PureElastic
from tifft.Sim_managers.config.schema import (
    CompositeBoxelMixtureConfig,
    CompositeBoxelPairConfig,
    ElasticAnisotropicParams,
    MaterialConfig,
    PFModelParams,
    PFParams,
)
from tifft.Sim_managers.factories import MaterialFactory
from tifft.Sim_managers.factories.material_factory import generate_composite_boxel_runtime_configs
from tifft.Sim_managers.unified_manager import (
    UnifiedSimManager,
    composite_runtime_materials_for,
    is_composite_boxel_deck,
)
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    MULTIPHASE_RUNTIME,
    PAIR_RUNTIME,
    UNORDERED_PAIRS,
)

pytest.importorskip("h5py")

_RANDOM_SPHERES = {
    "type": "random_spheres",
    "params": {"nphases": 2, "volume_fraction": 0.1, "r_min": 1.0, "r_max": 2.0, "seed": 1},
}
_ANISO_C = np.diag([30.0e9, 20.0e9, 10.0e9, 8.0e9, 7.0e9, 6.0e9]).tolist()


@pytest.fixture(scope="module", autouse=True)
def _ti_init() -> None:
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, kernel_profiler=False)
    ti.set_logging_level("critical")


def _create_linear(materials):
    return MaterialFactory.create(
        materials, composite_materials=generate_composite_boxel_runtime_configs()
    )


def _with_pf_phase(index: int, pf_model, *, anisotropic: bool = False) -> list[MaterialConfig]:
    materials = four_elastic()
    elastic = (
        ElasticAnisotropicParams(model="anisotropic", C_voigt=_ANISO_C)
        if anisotropic
        else {"E": 200e9, "nu": 0.3, "rho": 7800.0}
    )
    materials[index] = MaterialConfig.model_validate(
        {"id": index, "type": "Elastic", "Elastic": elastic, "PF_model": pf_model}
    )
    return materials


def _modal_amor_pf(**over) -> PFModelParams:
    return PFModelParams(
        pf_type="modal_amor",
        mechanical_degradation="modal_amor",
        params=PFParams(model="at2_miehe", Gc=1.0, ell=0.1),
        **over,
    )


class TestRuntimeConfigGeneration:
    def test_ids_four_to_ten_are_always_emitted(self) -> None:
        configs = generate_composite_boxel_runtime_configs(
            [SimpleNamespace(plus_phase=0, minus_phase=1)]
        )
        assert [c.id for c in configs] == [4, 5, 6, 7, 8, 9, 10]
        assert isinstance(configs[0], CompositeBoxelPairConfig)
        assert (configs[0].plus_phase, configs[0].minus_phase) == (0, 1)
        # omitted pairs use sorted (min, max)
        assert (configs[1].plus_phase, configs[1].minus_phase) == (0, 2)
        assert isinstance(configs[-1], CompositeBoxelMixtureConfig)
        assert configs[-1].phase_ids == (0, 1, 2, 3)

    def test_manifest_plus_minus_orientation_is_preserved(self) -> None:
        configs = generate_composite_boxel_runtime_configs(
            [SimpleNamespace(plus_phase=1, minus_phase=0)]
        )
        pair_01 = next(c for c in configs if c.id == 4)
        assert (pair_01.plus_phase, pair_01.minus_phase) == (1, 0)

    def test_finite_flag_emits_the_finite_families_with_the_local_solver(self) -> None:
        cfgs = generate_composite_boxel_runtime_configs(
            finite=True, local_solver={"max_iter": 9, "rel_tol": 1e-8}
        )
        assert len(cfgs) == 7
        assert all(c.family == COMPOSITE_PAIR_FAMILY_FINITE for c in cfgs[:6])
        assert cfgs[6].family == COMPOSITE_MIXTURE_FAMILY_FINITE
        for pair in cfgs[:6]:
            assert (pair.local_solver.max_iter, pair.local_solver.rel_tol) == (9, 1e-8)

    def test_local_solver_without_finite_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="local_solver"):
            generate_composite_boxel_runtime_configs(local_solver={"max_iter": 9})

    def test_user_yaml_cannot_author_pair_blocks(self) -> None:
        with pytest.raises(ValidationError):
            MaterialConfig.model_validate(
                {"id": 4, "type": "Elastic", "plus_phase": 0, "minus_phase": 1}
            )
        with pytest.raises(ValidationError, match="runtime-generated"):
            MaterialConfig.model_validate(
                {
                    "id": 4,
                    "type": "composite_boxel_linear",
                    "Elastic": {"E": 1.0, "nu": 0.3, "rho": 1.0},
                }
            )


class TestLinearTwoPass:
    def test_without_synthetics_create_is_unchanged(self) -> None:
        materials = [elastic_material(0), elastic_material(1)]
        out = MaterialFactory.create(materials)
        assert set(out) == {0, 1}
        assert isinstance(out[0].StressModel.plastic, PureElastic)
        for composite in (None, []):
            same = MaterialFactory.create(materials, composite_materials=composite)
            assert set(same) == {0, 1}
            assert type(same[0]) is type(out[0])

    def test_resolves_seven_descriptors(self) -> None:
        out = _create_linear(four_elastic())
        assert set(out) == set(range(11))
        for phase_id in range(4):
            assert isinstance(out[phase_id].StressModel.plastic, PureElastic)
        assert out[4].constitutive_family == "composite_boxel_linear"
        for pair in UNORDERED_PAIRS:
            desc = out[PAIR_RUNTIME[pair]]
            assert isinstance(desc, CompositeBoxelPairDescriptor)
            assert (desc.phase_plus_id, desc.phase_minus_id) == pair
        mix = out[MULTIPHASE_RUNTIME]
        assert isinstance(mix, CompositeBoxelMixtureDescriptor)
        assert mix.phase_ids == (0, 1, 2, 3)
        assert mix.constitutive_family == "composite_boxel_linear_voigt"

    @pytest.mark.parametrize(
        ("index", "pf_model", "anisotropic", "expected"),
        [
            (
                1,
                {
                    "pf_type": "spall",
                    "params": {"Gc": 1.0, "ell": 0.1, "xi": 1.0, "a1": 1.0, "a2": 0.0},
                },
                False,
                None,
            ),
            (
                1,
                {
                    "pf_type": "spectral",
                    "mechanical_degradation": "spectral",
                    "params": {"Gc": 1.0, "ell": 0.1, "xi": 1.0, "a1": 1.0, "a2": 0.0},
                },
                False,
                "spectral",
            ),
            (1, _modal_amor_pf(combo_scalar_fallback=True), False, "modal_amor"),
            (2, _modal_amor_pf(combo_scalar_fallback=True), True, "modal_amor"),
        ],
        ids=["spall", "spectral", "modal_amor_fallback_iso", "modal_amor_fallback_aniso"],
    )
    def test_phase_field_constituents_are_admitted(
        self, index, pf_model, anisotropic, expected
    ) -> None:
        models = _create_linear(_with_pf_phase(index, pf_model, anisotropic=anisotropic))
        assert set(models) >= {0, 1, 2, 3, MULTIPHASE_RUNTIME}
        if expected is None:
            assert getattr(models[index], "has_spall", False) is True
        else:
            assert models[index].mechanical_degradation == expected

    @pytest.mark.parametrize(
        ("index", "anisotropic"), [(1, False), (2, True)], ids=["isotropic", "anisotropic"]
    )
    def test_modal_amor_constituent_without_the_fallback_is_rejected(
        self, index, anisotropic
    ) -> None:
        with pytest.raises(ValueError, match="modal_amor"):
            _create_linear(_with_pf_phase(index, _modal_amor_pf(), anisotropic=anisotropic))

    def test_missing_physical_id_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="missing physical material id=3"):
            _create_linear([elastic_material(0), elastic_material(1), elastic_material(2)])

    def test_plastic_phase_is_rejected(self) -> None:
        materials = four_elastic()
        materials[0] = MaterialConfig.model_validate(
            {
                "id": 0,
                "type": "PowerLawSimp",
                "Elastic": {"K": 17.3e3, "G": 8.0e3},
                "Plastic": {"sigma0": 100.0, "K": 200.0, "n": 0.2, "p0": 0.001},
            }
        )
        with pytest.raises(ValueError, match=r"plasticity|type='PowerLawSimp'"):
            _create_linear(materials)

    def test_oriented_phase_is_rejected(self) -> None:
        materials = four_elastic()
        materials[2] = MaterialConfig.model_validate(
            {
                "id": 2,
                "type": "Elastic",
                "Elastic": {"E": 200e9, "nu": 0.3, "rho": 7800.0},
                "orientation": {
                    "palette": [{"input_form": "axis_angle", "axis": [0.0, 0.0, 1.0], "angle": 0.1}]
                },
            }
        )
        with pytest.raises(ValueError, match="orientation"):
            _create_linear(materials)

    def test_physical_id_collision_with_a_runtime_id_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="synthetic runtime id 4 collides"):
            _create_linear([*four_elastic(), elastic_material(4)])

    def test_missing_elastic_block_is_rejected(self) -> None:
        materials = four_elastic()
        materials[0] = MaterialConfig.model_validate({"id": 0, "type": "Elastic"})
        with pytest.raises(ValueError, match="missing Elastic block"):
            _create_linear(materials)

    def test_linear_family_under_finite_strain_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="finite composite families"):
            MaterialFactory.create(
                four_elastic(),
                formulation="finite_strain",
                composite_materials=generate_composite_boxel_runtime_configs(),
            )


def _nh_config(mid: int, lam: float, mu: float, **extra) -> MaterialConfig:
    return MaterialConfig.model_validate(
        {
            "id": mid,
            "type": "HyperElasticNeoHookeanLogJ",
            "NeoHookeanLogJ": {"model": "neo_hookean_logj", "lam": lam, "mu": mu},
            **extra,
        }
    )


def _four_neo_hookean() -> list[MaterialConfig]:
    return [
        _nh_config(0, 1.2, 0.8),
        _nh_config(1, 2.4, 1.6),
        _nh_config(2, 0.6, 0.4),
        _nh_config(3, 1.8, 1.1),
    ]


def _create_finite(materials, *, ti_type=ti.f64, **runtime):
    return MaterialFactory.create(
        materials,
        ti_type=ti_type,
        formulation="finite_strain",
        composite_materials=generate_composite_boxel_runtime_configs(finite=True, **runtime),
    )


class TestFiniteTwoPass:
    def test_resolves_finite_descriptors_with_local_solver_options(self) -> None:
        models = _create_finite(_four_neo_hookean(), local_solver={"max_iter": 11})
        assert set(models) == set(range(11))
        for rid in range(4, 10):
            desc = models[rid]
            assert isinstance(desc, CompositeBoxelPairDescriptor)
            assert desc.constitutive_family == COMPOSITE_PAIR_FAMILY_FINITE
            assert isinstance(desc.local_solver, LocalSolverOptions)
            assert desc.local_solver.max_iter == 11
        assert models[10].constitutive_family == COMPOSITE_MIXTURE_FAMILY_FINITE
        # omitted local_solver resolves to None (the ticonstit defaults)
        assert _create_finite(_four_neo_hookean())[4].local_solver is None

    def test_neo_hookean_reference_stress_scale_is_the_p_wave_modulus(self) -> None:
        law = _create_finite(_four_neo_hookean())[0]
        assert law.reference_stress_scale() == pytest.approx(1.2 + 2.0 * 0.8)

    def test_finite_family_under_small_strain_is_rejected(self) -> None:
        elastic = [
            MaterialConfig.model_validate(
                {
                    "id": i,
                    "type": "Elastic",
                    "Elastic": {"E": 100.0 * (i + 1), "nu": 0.25, "rho": 1.0},
                }
            )
            for i in range(4)
        ]
        with pytest.raises(ValueError, match="finite_strain"):
            MaterialFactory.create(
                elastic,
                ti_type=ti.f64,
                composite_materials=generate_composite_boxel_runtime_configs(finite=True),
            )

    def test_f32_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="f64-only"):
            _create_finite(_four_neo_hookean(), ti_type=ti.f32)

    def test_constituent_without_reference_stress_scale_is_rejected(self) -> None:
        materials = _four_neo_hookean()
        materials[1] = MaterialConfig.model_validate(
            {"id": 1, "type": "Elastic", "Elastic": {"K": 1.0, "G": 0.5}}
        )
        with pytest.raises(ValueError, match="reference_stress_scale"):
            _create_finite(materials)

    def test_both_ways_to_write_an_anisotropic_constituent_get_the_same_refusal(self) -> None:
        block = {"model": "anisotropic", "C_voigt": _ANISO_C}
        messages = []
        for card in (
            {"type": "Elastic", "Elastic": block},
            {"type": "ElasticAnisotropic", "Anisotropic": block},
        ):
            materials = _four_neo_hookean()
            materials[1] = MaterialConfig.model_validate({"id": 1, **card})
            with pytest.raises(ValueError, match="reference_stress_scale") as caught:
                _create_finite(materials)
            messages.append(str(caught.value))
        assert messages[0] == messages[1]

    def test_history_law_constituent_is_rejected(self) -> None:
        materials = _four_neo_hookean()
        materials[2] = MaterialConfig.model_validate(
            {
                "id": 2,
                "type": "J2FiniteStrain",
                "Plastic": {"K": 0.833, "mu": 0.386, "H": 0.004, "tauy0": 0.003},
            }
        )
        with pytest.raises(ValueError, match="requires_history"):
            _create_finite(materials)

    def test_oriented_constituent_is_rejected(self) -> None:
        materials = _four_neo_hookean()
        materials[3] = _nh_config(
            3,
            1.8,
            1.1,
            orientation={
                "palette": [{"input_form": "euler_xyz", "ax": 0.5, "ay": 0.0, "az": 0.0}],
                "assignments": [{"orient_id": 0, "mat_ids": [3]}],
            },
        )
        with pytest.raises(ValueError, match="orientation"):
            _create_finite(materials)

    def test_phase_field_constituent_is_rejected(self) -> None:
        materials = _four_neo_hookean()
        materials[1] = _nh_config(
            1,
            2.4,
            1.6,
            PF_model={
                "pf_type": "spall",
                "params": {"Gc": 1.0, "ell": 0.1, "xi": 1.0, "a1": 1.0, "a2": 0.0},
            },
        )
        with pytest.raises(ValueError, match="phase-field"):
            _create_finite(materials)


_PLANAR_X_MATERIALS = [
    {"id": i, "type": "Elastic", "Elastic": {"K": 1.0 + i, "G": 0.5}} for i in range(4)
]


class TestCompositeRuntimeMaterialsFor:
    @pytest.mark.parametrize("damage", [None, {"enabled": True, "model": "phase_field"}])
    def test_non_composite_deck_gets_no_synthetics(self, damage) -> None:
        cfg = min_sim_config(_RANDOM_SPHERES, damage=damage)
        assert is_composite_boxel_deck(cfg) is False
        assert composite_runtime_materials_for(cfg) is None

    def test_composite_deck_emits_seven(self) -> None:
        dims = tuple(fixture_meta("planar_x")["coarse_shape_xyz"])
        cfg = min_sim_config(
            combo_params_payload("planar_x"), materials=_PLANAR_X_MATERIALS, dims=dims
        )
        assert is_composite_boxel_deck(cfg) is True
        synthetics = composite_runtime_materials_for(cfg)
        assert [c.id for c in synthetics] == [4, 5, 6, 7, 8, 9, 10]
        assert (synthetics[0].plus_phase, synthetics[0].minus_phase) == (0, 1)

    def test_finite_strain_deck_needs_gmres_and_gets_the_finite_families(self) -> None:
        cfg = min_sim_config(
            combo_params_payload("planar_x"),
            materials=_PLANAR_X_MATERIALS,
            formulation="finite_strain",
        )
        with pytest.raises(ValueError, match="gmres"):
            composite_runtime_materials_for(cfg)
        gmres_cfg = cfg.model_copy(deep=True)
        gmres_cfg.solver.mechanical.linear_solver = "gmres"
        synthetics = composite_runtime_materials_for(gmres_cfg)
        assert all(c.family == "composite_boxel_finite_laminate" for c in synthetics[:6])
        assert synthetics[6].family == "composite_boxel_finite_taylor"

    def test_damage_without_the_composite_pf_carrier_is_rejected(self) -> None:
        cfg = min_sim_config(
            combo_params_payload("planar_x"),
            materials=_PLANAR_X_MATERIALS,
            damage={"enabled": True, "model": "phase_field"},
        )
        with pytest.raises(
            ValueError,
            match=r"requires the homogenized-boxel phase-field carrier 'composite_boxel\.pf'",
        ):
            composite_runtime_materials_for(cfg)

    def test_damage_with_the_composite_pf_carrier_reaches_the_synthetics(self) -> None:
        # see lesson L232
        cfg = min_sim_config(
            combo_params_payload("planar_x"),
            materials=_PLANAR_X_MATERIALS,
            dims=tuple(fixture_meta("planar_x")["coarse_shape_xyz"]),
            damage={"enabled": True, "model": "phase_field", "coupling": "staggered"},
            composite_boxel={"pf": {"Gc": 1.0e-3, "ell": 1.0, "xi": 1.0, "a1": 1.0, "a2": 0.0}},
        )
        assert [c.id for c in composite_runtime_materials_for(cfg)] == [4, 5, 6, 7, 8, 9, 10]

    def test_unified_sim_manager_wires_the_bundle_into_the_bridge(self) -> None:
        materials = [cfg.model_dump(mode="python") for cfg in four_elastic()]
        cfg = min_sim_config(combo_params_payload("planar_x"), materials=materials, dims=(3, 2, 2))
        manager = UnifiedSimManager(config=cfg)
        assert manager.composite_bundle is not None
        pair = next(d for d in manager._bridge.domain_manager.domains if d.mat_id == 4)
        assert pair.constitutive_kind == "composite_pair"
        assert tuple(int(s) for s in pair.composite_data.C_eff_p2.shape) == (pair.n_voxels, 6, 6)
