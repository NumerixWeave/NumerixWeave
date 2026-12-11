"""Composite-boxel phase field: the ``composite_boxel.pf`` families and their registration.

Host-side knob validation and normalised coefficients for the canonical AT1,
Wu PF-CZM and smeared-cohesive families, and the wiring that makes composite
boxels phase-field-active on a live lattice.
"""

# NOTE: no ``from __future__ import annotations`` — this module defines
# ``@ti.kernel``s with real ``ti.f64`` argument annotations, which postponed
# evaluation turns into strings Taichi cannot resolve.

import itertools
import math

import combo_builders
import numpy as np
import pytest
import taichi as ti

from tifft.domains import PHYS_PFF
from tifft.domains.composite_boxel_fields import (
    attach_composite_pf_adapters,
    pad_material_configs_for_composite,
)
from tifft.domains.composite_boxel_pf import (
    COMPOSITE_PF_FAMILIES,
    build_composite_pf_model,
    composite_pf_canonical_params,
    composite_pf_params_dict,
    wu_nucleation_threshold,
)
from tifft.Sim_managers.config.schema import (
    CompositeBoxelConfig,
    CompositeBoxelPFParams,
    PFParams,
)

# Interface PF params for the unit tier. These certify algebraic wiring, not
# fracture physics (that lives in the benchmark harness).
_PF = {"Gc": 1.0e-2, "ell": 2.5, "xi": 1.0, "a1": 1.0, "a2": 0.0}


# ---------------------------------------------------------------------------
# Knob validation
# ---------------------------------------------------------------------------
class TestCompositePFKnobValidation:
    def test_params_dict_accepts_pfparams_and_mapping(self):
        from_model = composite_pf_params_dict(PFParams(Gc=3.0, ell=0.5, xi=1.0, a1=1.0, a2=0.0))
        from_dict = composite_pf_params_dict(
            {"Gc": 3.0, "ell": 0.5, "xi": 1.0, "a1": 1.0, "a2": 0.0}
        )
        assert from_model["Gc"] == from_dict["Gc"] == 3.0
        assert from_model["ell"] == from_dict["ell"] == 0.5
        # Composite PF remains on its independently calibrated xi=1 surface.
        assert from_model["xi"] == 1.0

    @pytest.mark.parametrize(
        "bad",
        [
            {"ell": 1.0},  # missing Gc
            {"Gc": 0.0, "ell": 1.0, "xi": 1.0, "a1": 1.0, "a2": 0.0},  # Gc must be > 0
            {"Gc": float("nan"), "ell": 1.0, "xi": 1.0, "a1": 1.0, "a2": 0.0},  # non-finite
        ],
    )
    def test_params_dict_rejects_bad_blocks(self, bad):
        with pytest.raises(ValueError):
            composite_pf_params_dict(bad)

    def test_params_dict_rejects_non_unit_xi(self):
        with pytest.raises(NotImplementedError, match="xi=1"):
            composite_pf_params_dict({"Gc": 1.0, "ell": 1.0, "a1": 1.0, "a2": 0.0, "xi": 2.0})

    def test_params_dict_accepts_explicit_threshold_free_at2(self):
        block = {"Gc": 1.0, "ell": 1.0, "model": "at2_miehe"}
        assert composite_pf_params_dict(block)["model"] == "at2_miehe"

    def test_deck_block_accepts_pf(self):
        cfg = CompositeBoxelConfig(pf={"Gc": 1.0, "ell": 2.0, "xi": 1.0, "a1": 1.0, "a2": 0.0})
        assert cfg.pf is not None
        assert cfg.pf.Gc == 1.0
        # ``local_solver`` must NOT count as user-set when only ``pf`` is
        # given — the SimConfig validator keys the finite-only rejection off
        # exactly this set.
        assert cfg.model_fields_set == {"pf"}

    @pytest.mark.parametrize(
        "bad_pf",
        [
            {"Gc": 0.0, "ell": 2.0, "xi": 1.0, "a1": 1.0, "a2": 0.0},
            {"Gc": 1.0, "ell": 0.0, "xi": 1.0, "a1": 1.0, "a2": 0.0},
        ],
    )
    def test_deck_block_rejects_bad_pf(self, bad_pf):
        with pytest.raises(ValueError):
            CompositeBoxelConfig(pf=bad_pf)

    @pytest.mark.parametrize(
        "bad_pf",
        [
            {"Gc": 1.0, "ell": 2.0, "a1": 1.0, "a2": 0.0, "xi": 0.0},
            {"Gc": 1.0, "ell": 2.0, "a1": 1.0, "a2": 0.0, "xi": 2.0},
        ],
    )
    def test_deck_block_rejects_canonical_off_at1(self, bad_pf):
        # A BARE canonical block at xi != 1 is still rejected: xi=2 is the Wu
        # family and reaching it requires model='wu_pfczm' (hence ft and E),
        # never a hand-set xi on the canonical surface.
        with pytest.raises(ValueError, match=r"model='canonical' is the xi=1 family"):
            CompositeBoxelConfig(pf=bad_pf)

    def test_deck_block_accepts_at2_without_strength_calibration(self):
        cfg = CompositeBoxelConfig(pf={"Gc": 1.0, "ell": 2.0, "model": "at2_miehe"})
        assert cfg.pf.model == "at2_miehe"
        with pytest.raises(ValueError, match="strength calibration"):
            CompositeBoxelConfig(pf={"Gc": 1.0, "ell": 2.0, "model": "at2_miehe", "E": 100})


# ---------------------------------------------------------------------------
# Shared live-lattice helper (no SimData — domain manager only)
# ---------------------------------------------------------------------------
def combo_manager_with_pf(name: str, pf_params: dict | None):
    """Build a live composite lattice, optionally with the PF carrier attached.

    Mirrors ``combo_builders.build_combo`` but threads ``composite_pf`` into
    the padded MaterialConfigs (the switch that makes composite slots
    ``PHYS_PFF``) and attaches the shared ``UniPF_Frac`` carrier.
    """
    from tifft.domains import MaterialDomainManager
    from tifft.domains.composite_boxel_fields import (
        attach_composite_compact_fields,
        descriptors_from_models,
        physical_c4s_from_models,
    )
    from tifft.Sim_managers.factories import MaterialFactory
    from tifft.Sim_managers.factories.material_factory import (
        generate_composite_boxel_runtime_configs,
    )
    from tiprpo.pre.microstructure.composite_boxel_bundle import (
        assemble_composite_boxel_bundle,
    )

    params = combo_builders.params_for_fixture(name)
    bundle = assemble_composite_boxel_bundle(params)
    physical = combo_builders.four_elastic()
    models = MaterialFactory.create(
        physical,
        composite_materials=generate_composite_boxel_runtime_configs(params.pair_results),
    )
    padded = pad_material_configs_for_composite(
        physical, bundle.runtime_material_id, composite_pf=pf_params
    )
    manager = MaterialDomainManager(
        phases=bundle.runtime_material_id, materials=padded, ti_type=ti.f64
    )
    manager.build_domains()
    pairs, mixture = descriptors_from_models(models)
    attach_composite_compact_fields(
        manager,
        bundle,
        physical_c4s_from_models(models),
        pairs,
        ti.f64,
        mixture_descriptor=mixture,
    )
    pf_model = None
    if pf_params is not None:
        pf_model = build_composite_pf_model(pf_params, ti.f64)
        attach_composite_pf_adapters(manager, pf_model)
    return manager, bundle, models, pf_model


def composite_domains(manager):
    return [
        d
        for d in manager.domains
        if d.constitutive_kind in ("composite_pair", "composite_multiphase")
    ]


# ---------------------------------------------------------------------------
# Registration + backward compatibility of the wiring
# ---------------------------------------------------------------------------
class TestCompositePFRegistration:
    def test_without_knob_composite_slots_stay_damage_free(self):
        """Backward compat: no knob → composite slots are not PFF at all."""
        manager, _bundle, _models, pf = combo_manager_with_pf("multiphase_junction", None)
        assert pf is None
        composites = composite_domains(manager)
        assert composites, "fixture must contain composite boxels"
        for domain in composites:
            assert not (domain.phys_flags & PHYS_PFF)
            assert domain.composite_pf is None
            assert float(manager.Gc_by_mat[domain.mat_id]) == 0.0
            assert float(manager.lc_by_mat[domain.mat_id]) == 0.0
        assert manager.build_pff_dof_map().ndof == 0

    def test_with_knob_composite_slots_are_pff_with_interface_params(self):
        manager, _bundle, _models, pf = combo_manager_with_pf("multiphase_junction", _PF)
        composites = composite_domains(manager)
        assert composites
        # The fixture certifies the Voigt fallback, so BOTH composite kinds
        # are present — the knob is documented as pair AND multiphase.
        assert {d.constitutive_kind for d in composites} == {
            "composite_pair",
            "composite_multiphase",
        }
        for domain in composites:
            assert domain.phys_flags & PHYS_PFF
            assert domain.composite_pf is pf
            assert float(manager.Gc_by_mat[domain.mat_id]) == _PF["Gc"]
            assert float(manager.lc_by_mat[domain.mat_id]) == _PF["ell"]
            assert float(manager.c_alpha_by_mat[domain.mat_id]) > 0.0

    def test_pff_dof_map_covers_every_composite_voxel(self):
        manager, bundle, _models, _pf = combo_manager_with_pf("multiphase_junction", _PF)
        dof_map = manager.build_pff_dof_map()
        voxel_to_dof = dof_map.voxel_to_dof.to_numpy()
        n_composite = sum(d.n_voxels for d in composite_domains(manager))
        # Physical phases carry no PF_model in this fixture, so the PFF dof
        # set is EXACTLY the composite set.
        assert dof_map.ndof == n_composite
        composite_ids = sorted(int(d.mat_id) for d in composite_domains(manager))
        mask = np.isin(np.asarray(bundle.runtime_material_id), composite_ids)
        assert np.all(voxel_to_dof[mask] >= 0)
        assert np.all(voxel_to_dof[~mask] == -1)

    def test_carrier_is_shared_and_exposes_the_ticonstit_surface(self):
        _manager, _bundle, _models, pf = combo_manager_with_pf("multiphase_junction", _PF)
        assert pf.has_spall is True
        assert pf.has_asb is False
        # The degradation / weak-form functions come from ticonstit, not from
        # a tifft re-implementation (INV-IMP-4).
        from ticonstit.PFF.UniPF_Frac import UniPF_Frac

        assert isinstance(pf.PF_Spall, UniPF_Frac)
        assert float(pf.PF_Spall.Params.Gc) == _PF["Gc"]
        assert float(pf.PF_Spall.Params.ell) == _PF["ell"]
        assert float(pf.PF_Spall.Params.xi) == 1.0

    def test_attach_without_composite_domains_fails_closed(self):
        manager, _bundle, _models, _pf = combo_manager_with_pf("multiphase_junction", None)
        manager.domains = [
            type(d)(
                domain_id=d.domain_id,
                mat_id=d.mat_id,
                phys_flags=d.phys_flags,
                n_voxels=d.n_voxels,
                voxel_indices=d.voxel_indices,
            )
            for d in manager.domains
        ]
        with pytest.raises(RuntimeError, match="no domain carries"):
            attach_composite_pf_adapters(manager, build_composite_pf_model(_PF, ti.f64))


# ---------------------------------------------------------------------------
# Degradation function: comes straight from ticonstit
# ---------------------------------------------------------------------------
def degradation_host(pf, d: float) -> float:
    """Evaluate ``UniPF_Frac.degradation`` on the host via a 1-cell kernel."""
    out = ti.field(ti.f64, shape=())
    degr = pf.PF_Spall.degradation

    @ti.kernel
    def _run(val: ti.f64):
        out[None] = degr(val)

    _run(float(d))
    return float(out[None])


class TestCompositeDegradationFunction:
    def test_g_is_one_at_zero_and_monotone_decreasing(self):
        _manager, _bundle, _models, pf = combo_manager_with_pf("multiphase_junction", _PF)
        phis = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99]
        gs = [degradation_host(pf, p) for p in phis]
        # g(0) == kappa + (1-kappa)*omega(0) == 1 exactly.
        assert gs[0] == 1.0
        assert all(b < a for a, b in itertools.pairwise(gs))
        # Residual stiffness floor keeps the operator non-singular (#579).
        assert gs[-1] > 0.0


# ---------------------------------------------------------------------------
# Wu PF-CZM on composite boxels (per-population families)
# ---------------------------------------------------------------------------
# The composite half of the per-population family choice. Everything here is
# host-side; the live-lattice consequences (mixed-family per-domain
# coefficients, the Lipschitz bound, the aniso-ell rejection) are certified in
# ``tests/integration/domains/test_combo_wu_mixed_family.py``.

_WU = {
    "model": "wu_pfczm",
    "Gc": 1.0e-2,
    "ell": 2.5,
    "ft": 5.0,
    "E": 5.0e3,
    "kappa": 1.0e-8,
}


def phase_coeffs_host(pf, d: float, H: float):
    """Evaluate ``UniPF_Frac.phase_coeffs`` on the host via a 1-cell kernel."""
    out = ti.field(ti.f64, shape=(3,))
    coeffs = pf.PF_Spall.phase_coeffs

    @ti.kernel
    def _run(dd: ti.f64, hh: ti.f64):
        a0, k0, s0 = coeffs(dd, hh)
        out[0] = a0
        out[1] = k0
        out[2] = s0

    _run(float(d), float(H))
    return float(out[0]), float(out[1]), float(out[2])


class TestCompositeWuParameterValidation:
    @pytest.mark.parametrize("missing", ["ft", "E"])
    def test_wu_requires_ft_and_the_calibration_modulus(self, missing):
        block = {key: value for key, value in _WU.items() if key != missing}
        with pytest.raises(ValueError, match=rf"requires '{missing}'"):
            composite_pf_params_dict(block)

    @pytest.mark.parametrize("bad", [0.0, float("nan")])
    @pytest.mark.parametrize("key", ["ft", "E"])
    def test_wu_rejects_non_positive_or_non_finite(self, key, bad):
        block = dict(_WU)
        block[key] = bad
        with pytest.raises(ValueError):
            composite_pf_params_dict(block)

    def test_wu_rejects_wrong_xi(self):
        with pytest.raises(NotImplementedError, match="xi=2 family"):
            composite_pf_params_dict({**_WU, "xi": 1.0})

    @pytest.mark.parametrize("key", ["ft", "E"])
    def test_canonical_rejects_the_wu_only_scalars(self, key):
        # Accept-and-ignore would hide a mistyped family behind a run that
        # looks configured, which is exactly the class of silent-wrongness the
        # composite fences exist for.
        with pytest.raises(ValueError, match="only meaningful for model='wu_pfczm'"):
            composite_pf_params_dict(
                {"Gc": 1.0, "ell": 2.0, "xi": 1.0, "a1": 1.0, "a2": 0.0, key: 3.0}
            )

    def test_deck_block_accepts_wu_and_requires_E(self):
        cfg = CompositeBoxelConfig(
            pf={"model": "wu_pfczm", "Gc": 1.0, "ell": 2.0, "ft": 3.0, "E": 4.0}
        )
        assert cfg.pf.model == "wu_pfczm"
        assert cfg.pf.xi == 2.0
        assert cfg.pf.E == 4.0
        with pytest.raises(ValueError, match=r"model='wu_pfczm' requires E"):
            CompositeBoxelConfig(pf={"model": "wu_pfczm", "Gc": 1.0, "ell": 2.0, "ft": 3.0})

    def test_deck_block_rejects_E_on_the_canonical_family(self):
        with pytest.raises(ValueError, match=r"requires model='wu_pfczm'"):
            CompositeBoxelConfig(
                pf={"Gc": 1.0, "ell": 2.0, "xi": 1.0, "a1": 1.0, "a2": 0.0, "E": 4.0}
            )


class TestCompositeWuCoefficients:
    def test_coefficients_are_the_ticonstit_wu_normalizer_verbatim(self):
        """No composite re-derivation: same function, same numbers (INV-IMP-4)."""
        from ticonstit.PFF.normalize_pf_params import normalize_pf_params

        raw = composite_pf_params_dict(_WU)
        got = composite_pf_canonical_params(raw)
        want = normalize_pf_params({k: v for k, v in raw.items() if k != "E"}, elastic_E=_WU["E"])
        assert got == want
        # ... and the calibration the module docstring claims, spelled out.
        assert got["xi"] == 2.0
        assert got["c_alpha"] == math.pi
        assert got["a1"] == pytest.approx(
            4.0 * _WU["E"] * _WU["Gc"] / (math.pi * _WU["ell"] * _WU["ft"] ** 2), rel=1e-15
        )

    @pytest.mark.parametrize(
        ("softening", "m", "a2", "a3"),
        [
            ("linear", 2.0, -0.5, 0.0),
            ("exponential", 2.5, 2.0 ** (5.0 / 3.0) - 3.0, 0.0),
            ("cornelissen", 2.0, 1.3868, 0.6567),
        ],
    )
    def test_softening_law_selects_the_pure_path_coefficients(self, softening, m, a2, a3):
        got = composite_pf_canonical_params(
            composite_pf_params_dict({**_WU, "softening": softening})
        )
        assert (got["m"], got["a2"], got["a3"]) == (m, a2, a3)

    def test_a1_scales_with_the_calibration_modulus_not_with_Gc_over_ell_alone(self):
        # Mutation guard: swapping ``elastic_E`` for a bulk modulus, or
        # dropping it, would leave a1 independent of E.
        base = composite_pf_canonical_params(composite_pf_params_dict(_WU))
        doubled = composite_pf_canonical_params(
            composite_pf_params_dict({**_WU, "E": 2.0 * _WU["E"]})
        )
        assert doubled["a1"] == pytest.approx(2.0 * base["a1"], rel=1e-15)


class TestCompositeWuStrengthGate:
    """The rim thesis, in test form.

    Wu's whole reason for being here is that it has a NUCLEATION THRESHOLD and
    the canonical AT1 composite family does not have one at the same place.
    The residual of the phase equation at ``d = 0`` is ``a0 + s0``; growth
    starts where it turns negative.
    """

    def test_threshold_helper_is_the_actual_root_of_the_phase_residual(self):
        pf = build_composite_pf_model(_WU, ti.f64)
        H_th = wu_nucleation_threshold(_WU["ft"], _WU["E"])
        assert H_th == pytest.approx(_WU["ft"] ** 2 / (2.0 * _WU["E"]), rel=1e-15)
        # Bracket the root with the REAL ticonstit kernel. If a1 were derived
        # with the wrong modulus or a wrong factor, the sign flip would not sit
        # at ft^2/(2E) and both of these would fail.
        #
        # Wu calibrates ``a1`` against ``omega`` alone, so ``H_th`` is the root
        # of ``a0 + omega'(0) H``. The residual the solver assembles carries
        # ``s0 = g'(0) H = (1 - kappa) omega'(0) H`` -- the derivative of the
        # degradation ``g = kappa + (1-kappa) omega`` the MECHANICS applies --
        # so the actual sign flip sits at ``H_th / (1 - kappa)``, higher by the
        # relative amount ``kappa`` (1e-8 on this fixture). The helper is
        # unchanged; what moved is the residual it is compared against.
        # see lesson L311
        H_root = H_th / (1.0 - _WU["kappa"])
        a0_lo, _k0, s0_lo = phase_coeffs_host(pf, 0.0, H_root * 0.99)
        a0_hi, _k0, s0_hi = phase_coeffs_host(pf, 0.0, H_root * 1.01)
        assert a0_lo + s0_lo > 0.0
        assert a0_hi + s0_hi < 0.0
        at_root = sum(phase_coeffs_host(pf, 0.0, H_root)[i] for i in (0, 2))
        assert at_root == pytest.approx(0.0, abs=1e-12 * abs(a0_lo))

    def test_below_ft_wu_holds_while_canonical_at1_grows(self):
        """The discriminating pair: same deck, same drive, opposite verdict.

        The canonical composite family is calibrated by ``(Gc, ell)`` alone, so
        its threshold ``Gc/(c_alpha*ell*a1)`` is wherever those land it. Pick a
        drive under Wu's ``ft``-derived threshold and above AT1's, and the two
        families disagree about whether the seed front may advance -- which is
        precisely the barrier the composite-only Wu switch buys.
        """
        wu = build_composite_pf_model(_WU, ti.f64)
        at1 = build_composite_pf_model(
            {
                "Gc": _WU["Gc"],
                "ell": _WU["ell"],
                "xi": 1.0,
                "a1": 1.0,
                "a2": 0.0,
                "kappa": _WU["kappa"],
            },
            ti.f64,
        )

        H_wu_th = wu_nucleation_threshold(_WU["ft"], _WU["E"])
        # AT1 (xi=1, a1=1): residual at d=0 is Gc/(c_alpha*ell) - H.
        H_at1_th = _WU["Gc"] / (float(at1.PF_Spall.Params.c_alpha) * _WU["ell"])
        assert H_at1_th < H_wu_th, (
            "fixture must place the AT1 threshold BELOW Wu's, otherwise the "
            "pair is not discriminating"
        )

        H = 0.5 * (H_at1_th + H_wu_th)
        a0_wu, _k, s0_wu = phase_coeffs_host(wu, 0.0, H)
        a0_at1, _k, s0_at1 = phase_coeffs_host(at1, 0.0, H)
        assert a0_wu + s0_wu > 0.0, "Wu must refuse to nucleate below ft"
        assert a0_at1 + s0_at1 < 0.0, "canonical AT1 must nucleate on the same drive"

    def test_raising_ft_raises_the_barrier_monotonically(self):
        thresholds = [wu_nucleation_threshold(ft, _WU["E"]) for ft in (1.0, 2.0, 4.0, 8.0)]
        assert all(b > a for a, b in itertools.pairwise(thresholds))


class TestCompositeWuTwoChannelAgreement:
    """``c_alpha`` is read from BOTH registration channels inside one equation.

    Channel A: ``MaterialDomainManager.c_alpha_by_mat`` -> the heterogeneous
    LHS gradient scale ``2/c_alpha`` (``SimData.Make_LHS_pf_Het``).
    Channel B: ``UniPF_Frac.Params.c_alpha`` -> ``K_mass``.

    On the Wu family the two DEFAULTS disagree (exact ``math.pi`` vs the
    32-point Gauss-Legendre ``compute_c_alpha(2.0)``), so this is a live
    mutation target, not a tautology.
    """

    def test_registered_c_alpha_matches_the_carrier_exactly(self):
        from ticonstit.PFF.UniPF_Frac import compute_c_alpha

        # The two channels' defaults differ on Wu, so equality below is not a tautology.
        assert compute_c_alpha(2.0) != math.pi
        manager, _bundle, _models, pf = combo_manager_with_pf("multiphase_junction", _WU)
        composites = composite_domains(manager)
        assert composites
        assert float(pf.PF_Spall.Params.c_alpha) == math.pi
        assert float(pf.PF_Spall.Params.xi) == 2.0
        for domain in composites:
            assert domain.phys_flags & PHYS_PFF
            # Exact equality: both sides are the same float from
            # composite_pf_canonical_params.
            assert float(manager.c_alpha_by_mat[domain.mat_id]) == float(pf.PF_Spall.Params.c_alpha)
            assert float(manager.xi_by_mat[domain.mat_id]) == float(pf.PF_Spall.Params.xi)
            assert float(manager.a1_by_mat[domain.mat_id]) == float(pf.PF_Spall.Params.a1)
            assert float(manager.Gc_by_mat[domain.mat_id]) == _WU["Gc"]
            assert float(manager.lc_by_mat[domain.mat_id]) == _WU["ell"]


class TestCanonicalCompositePath:
    """The default composite family carries only the canonical AT1 keys."""

    def test_canonical_params_dict_is_minimal(self):
        raw = composite_pf_params_dict({"Gc": 3.0, "ell": 0.5, "xi": 1.0, "a1": 1.0, "a2": 0.0})
        assert raw == {"model": "canonical", "Gc": 3.0, "ell": 0.5, "a1": 1.0, "a2": 0.0, "xi": 1.0}
        assert composite_pf_canonical_params(raw).get("smeared_cohesive") is None

    def test_pfparams_input_drops_the_inert_wu_only_keys(self):
        # ``PFParams`` always carries a ``softening`` (default 'linear') and,
        # on the composite subclass, an ``E`` slot. Neither may leak into the
        # canonical dict, or the canonical deck stops producing the dict it
        # always produced (and ``PFParams(**raw)`` in
        # ``pad_material_configs_for_composite`` stops round-tripping).
        got = composite_pf_params_dict(PFParams(Gc=3.0, ell=0.5, xi=1.0, a1=1.0, a2=0.0))
        assert "softening" not in got
        assert "ft" not in got
        assert "E" not in got
        assert set(got) == {
            "model",
            "Gc",
            "ell",
            "kappa",
            "xi",
            "m",
            "a1",
            "a2",
            "eta_d",
            "c_alpha",
        }
        assert (got["model"], got["Gc"], got["ell"], got["xi"]) == ("canonical", 3.0, 0.5, 1.0)

    def test_canonical_coefficients_are_the_plain_normalizer(self):
        from ticonstit.PFF.normalize_pf_params import normalize_pf_params

        raw = composite_pf_params_dict(_PF)
        assert composite_pf_canonical_params(raw) == normalize_pf_params(raw)

    def test_padded_material_config_is_unchanged_for_canonical(self):
        manager, _bundle, _models, pf = combo_manager_with_pf("multiphase_junction", _PF)
        from ticonstit.PFF.UniPF_Frac import compute_c_alpha

        for domain in composite_domains(manager):
            # The canonical route leaves c_alpha to the domain manager's fallback.
            assert float(manager.c_alpha_by_mat[domain.mat_id]) == compute_c_alpha(1.0)
            assert float(manager.xi_by_mat[domain.mat_id]) == 1.0
            assert float(manager.a1_by_mat[domain.mat_id]) == 1.0
            assert float(manager.m_by_mat[domain.mat_id]) == 2.0
        assert float(pf.PF_Spall.Params.c_alpha) == compute_c_alpha(1.0)


# ---------------------------------------------------------------------------
# Smeared-cohesive family
# ---------------------------------------------------------------------------
_SMEARED = {
    "model": "smeared_cohesive",
    "Gc": 0.019,
    "ell": 0.065,
    "kappa": 1e-4,
    "sigma_n": 299.81,
    "E": 410000.0,
}


class TestSmearedCohesiveParamsDict:
    def test_family_is_registered_and_neutral_defaults_are_derived_downstream(self):
        assert "smeared_cohesive" in COMPOSITE_PF_FAMILIES
        raw = composite_pf_params_dict(dict(_SMEARED))
        assert raw["model"] == "smeared_cohesive" and raw["xi"] == 2.0
        assert "softening" not in raw and "ft" not in raw
        coeffs = composite_pf_canonical_params(raw)
        block = coeffs["smeared_cohesive"]
        assert block["sigma_s"] == block["sigma_n"] == 299.81
        assert block["G_IIc"] == block["G_Ic"] == 0.019
        assert block["beta"] == 100.0 and block["bk_eta"] == 1.0
        assert block["kappa_Gamma"] == 1e-4 / 100.0

    def test_canonical_stamp_is_the_wu_argpack_at_ft_equals_sigma_n(self):
        smeared = composite_pf_canonical_params(composite_pf_params_dict(dict(_SMEARED)))
        wu = composite_pf_canonical_params(
            composite_pf_params_dict(
                {
                    "model": "wu_pfczm",
                    "Gc": 0.019,
                    "ell": 0.065,
                    "kappa": 1e-4,
                    "ft": 299.81,
                    "E": 410000.0,
                }
            )
        )
        for key in ("Gc", "ell", "kappa", "xi", "m", "a1", "a2", "a3", "eta_d", "c_alpha"):
            assert smeared[key] == wu[key]
        assert smeared["c_alpha"] == math.pi

    @pytest.mark.parametrize("missing", ["sigma_n", "E"])
    def test_required_keys(self, missing):
        raw = {k: v for k, v in _SMEARED.items() if k != missing}
        with pytest.raises(ValueError, match=missing):
            composite_pf_params_dict(raw)

    def test_knobs_are_threaded(self):
        raw = composite_pf_params_dict(
            {**_SMEARED, "sigma_s": 450.0, "G_IIc": 0.076, "bk_eta": 1.45, "beta": 200.0}
        )
        block = composite_pf_canonical_params(raw)["smeared_cohesive"]
        assert (block["sigma_s"], block["G_IIc"], block["bk_eta"], block["beta"]) == (
            450.0,
            0.076,
            1.45,
            200.0,
        )

    @pytest.mark.parametrize("key", ["sigma_n", "sigma_s", "G_IIc", "bk_eta", "beta", "E"])
    @pytest.mark.parametrize("bad", [0.0, float("nan")])
    def test_non_positive_rejected(self, key, bad):
        with pytest.raises(ValueError, match=key):
            composite_pf_params_dict({**_SMEARED, key: bad})

    def test_family_fences(self):
        with pytest.raises(NotImplementedError, match="xi=2"):
            composite_pf_params_dict({**_SMEARED, "xi": 1.0})
        with pytest.raises(ValueError, match="sigma_n"):
            composite_pf_params_dict({**_SMEARED, "ft": 300.0})
        with pytest.raises(ValueError, match="softening='linear'"):
            composite_pf_params_dict({**_SMEARED, "softening": "cornelissen"})

    @pytest.mark.parametrize("model", ["canonical", "wu_pfczm"])
    def test_smeared_knobs_require_the_smeared_family(self, model):
        base = {"model": model, "Gc": 0.019, "ell": 0.065}
        if model == "wu_pfczm":
            base.update(ft=300.0, E=410000.0)
        with pytest.raises(ValueError, match="require model='smeared_cohesive'"):
            composite_pf_params_dict({**base, "beta": 50.0})


class TestSmearedCohesiveDeckSchema:
    def test_deck_block_accepts_the_family_and_defaults_xi(self):
        cfg = CompositeBoxelConfig(pf=dict(_SMEARED))
        assert cfg.pf.model == "smeared_cohesive" and cfg.pf.xi == 2.0
        params = CompositeBoxelPFParams(**_SMEARED, sigma_s=400.0, beta=50.0)
        assert params.sigma_s == 400.0 and params.beta == 50.0

    def test_deck_block_requires_sigma_n_and_E(self):
        with pytest.raises(ValueError, match="sigma_n"):
            CompositeBoxelConfig(pf={k: v for k, v in _SMEARED.items() if k != "sigma_n"})
        with pytest.raises(ValueError, match="requires E"):
            CompositeBoxelConfig(pf={k: v for k, v in _SMEARED.items() if k != "E"})

    def test_deck_block_fences(self):
        with pytest.raises(ValueError, match=r"xi=2\.0"):
            CompositeBoxelConfig(pf={**_SMEARED, "xi": 1.0})
        with pytest.raises(ValueError, match="sigma_n, not ft"):
            CompositeBoxelConfig(pf={**_SMEARED, "ft": 300.0})
        with pytest.raises(ValueError, match="softening"):
            CompositeBoxelConfig(pf={**_SMEARED, "softening": "exponential"})
        with pytest.raises(ValueError, match="require model='smeared_cohesive'"):
            CompositeBoxelConfig(
                pf={
                    "model": "wu_pfczm",
                    "Gc": 0.019,
                    "ell": 0.065,
                    "ft": 300.0,
                    "E": 410000.0,
                    "beta": 100.0,
                }
            )
        with pytest.raises(ValueError, match="require model='smeared_cohesive'"):
            CompositeBoxelConfig(
                pf={
                    "Gc": 0.019,
                    "ell": 0.065,
                    "xi": 1.0,
                    "a1": 1.0,
                    "a2": 0.0,
                    "sigma_n": 300.0,
                }
            )


class TestSmearedCohesiveJfftFence:
    def test_jfft_refuses_the_smeared_family_and_keeps_the_others(self):
        from tifft.Sim_managers.config.schema import validate_displacement_jfft_compatibility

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
        with pytest.raises(ValueError, match="smeared_cohesive"):
            validate_displacement_jfft_compatibility(
                **common, composite_pf_model="smeared_cohesive"
            )
        for model in (None, "canonical", "wu_pfczm"):
            validate_displacement_jfft_compatibility(**common, composite_pf_model=model)
        # the Green-operator formulation accepts every family
        validate_displacement_jfft_compatibility(
            **{**common, "formulation": "green"}, composite_pf_model="smeared_cohesive"
        )


class TestSmearedCohesiveChannelAStamp:
    def test_padded_runtime_slots_carry_the_normalized_wu_shaped_stamp(self):
        physical = combo_builders.four_elastic()
        phases = np.array([[[0, 1, 4, 10]]], dtype=np.int32)
        padded = pad_material_configs_for_composite(physical, phases, composite_pf=dict(_SMEARED))
        coeffs = composite_pf_canonical_params(composite_pf_params_dict(dict(_SMEARED)))
        for slot in (4, 10):
            pf = padded[slot].PF_model.params
            assert pf.model == "canonical"
            assert pf.xi == 2.0 and pf.c_alpha == math.pi
            assert pf.a1 == coeffs["a1"]
            assert pf.Gc == 0.019 and pf.ell == 0.065
