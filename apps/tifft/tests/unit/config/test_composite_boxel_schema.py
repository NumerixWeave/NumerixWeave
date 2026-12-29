"""Composite-boxel deck schema: local-solver block, family literals and SimConfig gates.

The local-solver block mirrors ``ticonstit.CompositeBoxel.FINITE_LOCAL_SOLVER_DEFAULTS``
and family literals are the ticonstit constants; inert or out-of-scope blocks fail closed.
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from ticonstit.CompositeBoxel import (
    COMPOSITE_MIXTURE_FAMILY_FINITE,
    COMPOSITE_MIXTURE_FAMILY_LINEAR,
    COMPOSITE_PAIR_FAMILY_FINITE,
    COMPOSITE_PAIR_FAMILY_LINEAR,
    FINITE_LOCAL_SOLVER_DEFAULTS,
)
from tifft.Sim_managers.config.schema import (
    CompositeBoxelConfig,
    CompositeBoxelInterfaceConfig,
    CompositeBoxelLocalSolverConfig,
    CompositeBoxelMixtureConfig,
    CompositeBoxelPairConfig,
    SimConfig,
)


def _get_field_literals(model_cls, field: str) -> set[str]:
    """The Literal choices pydantic accepts for ``field``."""
    from typing import get_args

    return set(get_args(model_cls.model_fields[field].annotation))


class TestLocalSolverBlock:
    def test_local_solver_defaults_equal_the_ticonstit_registry(self) -> None:
        dumped = CompositeBoxelLocalSolverConfig().model_dump()
        assert dumped == FINITE_LOCAL_SOLVER_DEFAULTS
        assert set(CompositeBoxelLocalSolverConfig.model_fields) == set(
            FINITE_LOCAL_SOLVER_DEFAULTS
        )

    def test_local_solver_rejects_unknown_keys(self) -> None:
        with pytest.raises(ValidationError, match="tol_rel"):
            CompositeBoxelLocalSolverConfig(tol_rel=1e-8)

    def test_selective_backprojection_false_warns(self) -> None:
        with pytest.warns(UserWarning, match="selective_backprojection"):
            cfg = CompositeBoxelLocalSolverConfig(selective_backprojection=False)
        assert cfg.selective_backprojection is False

    def test_both_tolerances_zero_rejected(self) -> None:
        with pytest.raises(ValidationError, match="both be zero"):
            CompositeBoxelLocalSolverConfig(rel_tol=0.0, abs_tol=0.0)


class TestFamilyLiterals:
    def test_pair_family_literals_are_the_ticonstit_constants(self) -> None:
        assert _get_field_literals(CompositeBoxelPairConfig, "family") == {
            COMPOSITE_PAIR_FAMILY_LINEAR,
            COMPOSITE_PAIR_FAMILY_FINITE,
        }

    def test_mixture_family_literals_are_the_ticonstit_constants(self) -> None:
        assert _get_field_literals(CompositeBoxelMixtureConfig, "family") == {
            COMPOSITE_MIXTURE_FAMILY_LINEAR,
            COMPOSITE_MIXTURE_FAMILY_FINITE,
        }

    def test_local_solver_only_on_the_finite_pair_family(self) -> None:
        with pytest.raises(ValidationError, match="local_solver"):
            CompositeBoxelPairConfig(
                id=4,
                plus_phase=0,
                minus_phase=1,
                family=COMPOSITE_PAIR_FAMILY_LINEAR,
                local_solver=CompositeBoxelLocalSolverConfig(),
            )
        cfg = CompositeBoxelPairConfig(
            id=4,
            plus_phase=0,
            minus_phase=1,
            family=COMPOSITE_PAIR_FAMILY_FINITE,
            local_solver=CompositeBoxelLocalSolverConfig(max_iter=7),
        )
        assert cfg.local_solver.max_iter == 7


def _nh_material(mid: int, lam: float, mu: float) -> dict:
    return {
        "id": mid,
        "type": "HyperElasticNeoHookeanLogJ",
        "NeoHookeanLogJ": {"model": "neo_hookean_logj", "lam": lam, "mu": mu},
    }


def _combo_bundle_micro(tmp_path) -> dict:
    """Minimal composite_boxel_bundle block (the bundle is never assembled here)."""
    labels = tmp_path / "labels.npz"
    np.savez(labels, phases=np.zeros((2, 2, 2), dtype=np.int32))
    return {
        "type": "composite_boxel_bundle",
        "params": {
            "phase_ids": [0, 1, 2, 3],
            "fine_phase_labels": {
                "path": str(labels),
                "dataset": "phases",
                "axis_order": "xyz",
            },
            "block_shape": [1, 1, 1],
            "pair_results": [],
        },
    }


def _finite_combo_deck(tmp_path, **overrides) -> dict:
    deck = {
        "version": "1.0",
        "name": "finite_combo_schema",
        "grid": {"dims": [2, 2, 2], "spacing": 0.5, "dim": 3, "periodic": True},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "finite_strain",
                "analysis_type": "quasi_static",
            },
            "damage": {"enabled": False, "model": "none", "coupling": "staggered"},
        },
        "materials": [
            _nh_material(0, 1.2, 0.8),
            _nh_material(1, 2.4, 1.6),
            _nh_material(2, 0.6, 0.4),
            _nh_material(3, 1.8, 1.1),
        ],
        "microstructure": _combo_bundle_micro(tmp_path),
        "loading": {
            "control": "deformation_gradient",
            "components": [
                {"field": f, "value": 1.0 if f in ("F_xx", "F_yy", "F_zz") else 0.0}
                for f in (
                    "F_xx",
                    "F_xy",
                    "F_xz",
                    "F_yx",
                    "F_yy",
                    "F_yz",
                    "F_zx",
                    "F_zy",
                    "F_zz",
                )
            ],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
            "fft": {"backend": "pytorch"},
            "mechanical": {"type": "newton_krylov", "linear_solver": "gmres"},
        },
        "optimization": {"ti_type": "f64"},
    }
    deck.update(overrides)
    return deck


def _small_strain_combo_pf_deck(tmp_path, **overrides) -> dict:
    """Small-strain composite-boxel deck with isotropic elastic phases and ``composite_boxel.pf``."""
    deck = {
        "version": "1.0",
        "name": "combo_pf_schema",
        # canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
        "allow_pfczm_nonconvex_onset": True,
        "grid": {"dims": [2, 2, 2], "spacing": 0.5, "dim": 3, "periodic": True},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "coupling": "staggered",
            },
        },
        "materials": [
            {
                "id": i,
                "type": "Elastic",
                "Elastic": {"E": 100.0 * (i + 1), "nu": 0.25, "rho": 1.0},
            }
            for i in range(4)
        ],
        "microstructure": _combo_bundle_micro(tmp_path),
        "loading": {
            "control": "strain",
            "components": [
                {"field": field, "value": 0.01 if field == "eps_xx" else 0.0}
                for field in (
                    "eps_xx",
                    "eps_yy",
                    "eps_zz",
                    "eps_xy",
                    "eps_yz",
                    "eps_zx",
                )
            ],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
            "fft": {"backend": "pytorch"},
            "mechanical": {"type": "implicit_stag", "linear_solver": "cg"},
            "damage": {"phi_solver": {"type": "fista"}},
        },
        "optimization": {"ti_type": "f64"},
        "composite_boxel": {"pf": {"Gc": 1.0e-3, "ell": 1.0, "xi": 1.0, "a1": 1.0, "a2": 0.0}},
    }
    deck.update(overrides)
    return deck


class TestSimConfigCompositeBoxelPFGates:
    def test_small_strain_combo_deck_with_pf_validates(self, tmp_path) -> None:
        cfg = SimConfig(**_small_strain_combo_pf_deck(tmp_path))
        assert cfg.composite_boxel is not None
        assert cfg.composite_boxel.pf is not None
        assert cfg.composite_boxel.pf.Gc == 1.0e-3
        assert cfg.composite_boxel.pf.ell == 1.0

    def test_composite_pf_below_its_onset_floor_is_refused(self, tmp_path) -> None:
        deck = _small_strain_combo_pf_deck(tmp_path, allow_pfczm_nonconvex_onset=False)
        with pytest.raises(ValidationError, match=r"composite_boxel\.pf \(model=canonical, xi=1"):
            SimConfig(**deck)
        deck["composite_boxel"]["pf"].update({"a1": 2.0, "a2": -0.5})
        SimConfig(**deck)

    def test_pf_rejected_on_finite_strain_deck(self, tmp_path) -> None:
        deck = _finite_combo_deck(
            tmp_path,
            composite_boxel={"pf": {"Gc": 1.0e-3, "ell": 1.0, "xi": 1.0, "a1": 1.0, "a2": 0.0}},
        )
        with pytest.raises(ValidationError, match="small-strain only"):
            SimConfig(**deck)

    def test_pf_rejected_when_damage_is_off(self, tmp_path) -> None:
        deck = _small_strain_combo_pf_deck(tmp_path)
        deck["physics"]["damage"] = {
            "enabled": False,
            "model": "none",
            "coupling": "staggered",
        }
        with pytest.raises(ValidationError, match="phase-field damage"):
            SimConfig(**deck)

    def test_pf_block_cannot_request_a_mechanical_split(self) -> None:
        with pytest.raises(ValidationError, match="mechanical_degradation"):
            CompositeBoxelConfig(
                pf={
                    "model": "at2_miehe",
                    "Gc": 1.0,
                    "ell": 0.1,
                    "mechanical_degradation": "spectral",
                }
            )

    @pytest.mark.parametrize(
        "bad_pf",
        [
            {"Gc": 0.0, "ell": 1.0, "xi": 1.0, "a1": 1.0, "a2": 0.0},
            {"Gc": 1.0, "ell": 0.0, "xi": 1.0, "a1": 1.0, "a2": 0.0},
            {"ell": 1.0},
        ],
    )
    def test_pf_block_rejects_bad_parameters(self, tmp_path, bad_pf) -> None:
        deck = _small_strain_combo_pf_deck(tmp_path)
        deck["composite_boxel"] = {"pf": bad_pf}
        with pytest.raises(ValidationError):
            SimConfig(**deck)


class TestSimConfigCompositeFiniteGates:
    def test_finite_combo_deck_with_composite_boxel_block_validates(self, tmp_path) -> None:
        deck = _finite_combo_deck(
            tmp_path,
            composite_boxel={"local_solver": {"max_iter": 12}},
        )
        cfg = SimConfig(**deck)
        assert cfg.composite_boxel is not None
        assert cfg.composite_boxel.local_solver.max_iter == 12

    def test_finite_combo_deck_accepts_fgmres(self, tmp_path) -> None:
        deck = _finite_combo_deck(
            tmp_path,
            composite_boxel={"local_solver": {"max_iter": 12}},
        )
        deck["solver"]["mechanical"]["linear_solver"] = "fgmres"
        cfg = SimConfig(**deck)
        assert cfg.solver.mechanical.linear_solver == "fgmres"

    def test_composite_boxel_block_rejected_on_small_strain_deck(self, tmp_path) -> None:
        """An empty block carries nothing that applies to a small-strain deck."""
        deck = _finite_combo_deck(tmp_path, composite_boxel={})
        deck["physics"]["mechanics"]["formulation"] = "small_strain"
        with pytest.raises(ValidationError, match="composite_boxel"):
            SimConfig(**deck)

    def test_local_solver_rejected_on_small_strain_deck(self, tmp_path) -> None:
        deck = _small_strain_combo_pf_deck(tmp_path)
        deck["composite_boxel"]["local_solver"] = {"max_iter": 12}
        with pytest.raises(ValidationError, match="local_solver"):
            SimConfig(**deck)

    def test_composite_boxel_block_rejected_on_non_combo_deck(self, tmp_path) -> None:
        deck = _finite_combo_deck(tmp_path, composite_boxel={})
        deck["microstructure"] = {
            "type": "random_spheres",
            "params": {
                "nphases": 2,
                "volume_fraction": 0.25,
                "r_min": 1.0,
                "r_max": 1.0,
                "seed": 7,
            },
        }
        with pytest.raises(ValidationError, match="composite_boxel"):
            SimConfig(**deck)

    def test_finite_composite_deck_rejects_f32(self, tmp_path) -> None:
        deck = _finite_combo_deck(tmp_path)
        deck["optimization"] = {"ti_type": "f32"}
        with pytest.raises(ValidationError, match="f64-only"):
            SimConfig(**deck)


class TestSimConfigCompositeInterface:
    def test_interface_without_pf_or_damage_validates(self, tmp_path) -> None:
        deck = _small_strain_combo_pf_deck(tmp_path)
        deck["physics"]["damage"] = {
            "enabled": False,
            "model": "none",
            "coupling": "staggered",
        }
        deck["composite_boxel"] = {
            "interface": {
                "model": "chen2021",
                "t0n": 53.0,
                "t0t": 105.0,
                "GIc": 0.5,
                "GIIc": 0.9,
                "eta_shape": 0.99,
                "mu_interface": 0.0,
            }
        }
        cfg = SimConfig(**deck)
        assert cfg.composite_boxel is not None
        assert cfg.composite_boxel.interface is not None
        assert cfg.composite_boxel.pf is None
        assert cfg.composite_boxel.interface.model == "chen2021"

    def test_interface_rejects_nonzero_friction(self, tmp_path) -> None:
        deck = _small_strain_combo_pf_deck(tmp_path)
        deck["physics"]["damage"] = {
            "enabled": False,
            "model": "none",
            "coupling": "staggered",
        }
        deck["composite_boxel"] = {
            "interface": {
                "model": "chen2021",
                "t0n": 53.0,
                "t0t": 105.0,
                "GIc": 0.5,
                "GIIc": 0.9,
                "mu_interface": 0.1,
            }
        }
        with pytest.raises(ValidationError, match="mu_interface"):
            SimConfig(**deck)

    def test_interface_plus_pf_rejected(self, tmp_path) -> None:
        deck = _small_strain_combo_pf_deck(tmp_path)
        deck["composite_boxel"]["interface"] = {
            "model": "chen2021",
            "t0n": 53.0,
            "t0t": 105.0,
            "GIc": 0.5,
            "GIIc": 0.9,
        }
        with pytest.raises(ValidationError, match="cannot be combined"):
            SimConfig(**deck)

    def test_bulk_coupling_requires_the_nonlinear_interface_residual(self) -> None:
        law = {"t0n": 53.0, "t0t": 105.0, "GIc": 0.5, "GIIc": 0.9}
        coupled = CompositeBoxelInterfaceConfig(
            **law, residual="nonlinear", bulk_coupling="constituent_degradation"
        )
        assert coupled.bulk_coupling == "constituent_degradation"
        with pytest.raises(ValidationError, match="requires residual='nonlinear'"):
            CompositeBoxelInterfaceConfig(
                **law, residual="condensed_linear", bulk_coupling="constituent_degradation"
            )


_LAW = {"t0n": 53.0, "t0t": 105.0, "GIc": 0.5, "GIIc": 0.9}


def _interface_deck(tmp_path, interface, *, allow=True):
    deck = _small_strain_combo_pf_deck(tmp_path)
    deck["physics"]["damage"] = {"enabled": False, "model": "none", "coupling": "staggered"}
    deck["composite_boxel"] = {"interface": interface}
    deck["allow_experimental"] = allow
    return deck


class TestPerPairInterfaceCards:
    """The per-pair list mirrors tifem's ``composite_boxel.interface`` list (experimental here)."""

    def test_list_and_default_validate(self, tmp_path) -> None:
        cards = [dict(_LAW, pair=[2, 0]), dict(_LAW, t0n=60.0, pair="default")]
        cfg = SimConfig(**_interface_deck(tmp_path, cards))
        first, default = cfg.composite_boxel.interface
        assert first.pair_key == (0, 2) and default.pair_key is None
        assert cfg.composite_boxel.interface_setting("bulk_coupling") == "none"

    def test_list_form_needs_allow_experimental(self, tmp_path) -> None:
        deck = _interface_deck(tmp_path, [dict(_LAW, pair=[0, 1])], allow=False)
        with pytest.raises(ValidationError, match=r"composite_boxel\.interface\[0\]\.pair"):
            SimConfig(**deck)

    def test_single_card_needs_no_opt_in(self, tmp_path) -> None:
        cfg = SimConfig(**_interface_deck(tmp_path, dict(_LAW), allow=False))
        assert isinstance(cfg.composite_boxel.interface, CompositeBoxelInterfaceConfig)

    @pytest.mark.parametrize(
        ("cards", "reason"),
        [
            ([dict(_LAW, pair=[0, 1]), dict(_LAW, pair=[1, 0])], r"lists pair \[0, 1\] more"),
            ([dict(_LAW, pair="default")] * 2, "lists pair 'default' more"),
            ([dict(_LAW, pair=[-1, 1])], r"phase ids in 0\.\.32766"),
            ([dict(_LAW, pair=[0, 32767])], r"phase ids in 0\.\.32766"),
            ([dict(_LAW, bodies=[2, 2])], "two different body ids"),
            ([dict(_LAW, bodies=[0, 1]), dict(_LAW, pair="default")], "no body labels yet"),
            ([], "at least one card"),
            ([dict(_LAW)], "exactly one of 'pair'"),
            ([dict(_LAW, pair=[0, 1], bodies=[0, 1])], "exactly one of 'pair'"),
            (
                [dict(_LAW, pair=[0, 1]), dict(_LAW, pair=[1, 2], residual="condensed_linear")],
                "must use the same residual",
            ),
        ],
    )
    def test_refusals_name_the_reason(self, tmp_path, cards, reason) -> None:
        with pytest.raises(ValidationError, match=reason):
            SimConfig(**_interface_deck(tmp_path, cards))

    def test_pair_card_keys_are_tifem_keys(self) -> None:
        from tifft.Sim_managers.config.schema import CompositeBoxelPairInterfaceConfig

        assert set(CompositeBoxelPairInterfaceConfig.model_fields) == {
            *CompositeBoxelInterfaceConfig.model_fields,
            "pair",
            "bodies",
        }

    def test_same_phase_and_high_phase_pairs_validate(self, tmp_path) -> None:
        """Validated as in tifem; the bundle refuses the pairs it lacks when the run is built."""
        cards = [dict(_LAW, pair=[1, 1]), dict(_LAW, pair=[4, 7])]
        same, beyond = SimConfig(**_interface_deck(tmp_path, cards)).composite_boxel.interface
        assert (same.pair_key, beyond.pair_key) == ((1, 1), (4, 7))

    def test_body_card_keys_are_unordered(self) -> None:
        from tifft.Sim_managers.config.schema import CompositeBoxelPairInterfaceConfig

        body = CompositeBoxelPairInterfaceConfig(**_LAW, bodies=[3, 2])
        assert body.body_key == (2, 3) and body.pair_key is None
        assert body.card_key == ("bodies", 2, 3)


class TestSimConfigDumpRoundTrip:
    """A dump re-parses as the same deck: ``local_solver`` is omitted off finite strain."""

    @pytest.mark.parametrize("mode", ["python", "json"])
    def test_small_strain_combo_pf_deck_round_trips(self, tmp_path, mode) -> None:
        cfg = SimConfig(**_small_strain_combo_pf_deck(tmp_path))
        dumped = cfg.model_dump(mode=mode)
        assert "local_solver" not in dumped["composite_boxel"]
        again = SimConfig.model_validate(dumped)
        assert again == cfg
        assert again.model_dump(mode=mode) == dumped

    @pytest.mark.parametrize("mode", ["python", "json"])
    def test_finite_combo_deck_keeps_its_local_solver(self, tmp_path, mode) -> None:
        deck = _finite_combo_deck(tmp_path, composite_boxel={"local_solver": {"max_iter": 12}})
        cfg = SimConfig(**deck)
        dumped = cfg.model_dump(mode=mode)
        assert dumped["composite_boxel"]["local_solver"]["max_iter"] == 12
        again = SimConfig.model_validate(dumped)
        assert again == cfg
        assert again.model_dump(mode=mode) == dumped

    def test_authored_local_solver_stays_rejected_on_small_strain(self, tmp_path) -> None:
        deck = _small_strain_combo_pf_deck(tmp_path)
        deck["composite_boxel"]["local_solver"] = {}
        with pytest.raises(ValidationError, match="local_solver"):
            SimConfig(**deck)
