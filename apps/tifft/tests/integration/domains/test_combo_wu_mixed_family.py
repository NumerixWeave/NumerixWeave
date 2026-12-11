"""Wu PF-CZM composite boxels next to AT1 pure voxels in one phase solve.

Per-domain coefficients, the strength gate and the Lipschitz bound each carry
both families on the same live ComBo lattice.
"""

# NOTE: no ``from __future__ import annotations`` -- this module defines
# ``@ti.kernel``s with real ``ti.f64`` argument annotations.

import math

import numpy as np
import pytest
from smeared_cohesive_deck import build_bridge, set_uniform_strain

from tifft.domains import PHYS_PFF

# Composite Wu block. ``ft^2/(2E) = 2.5e-3`` sits ABOVE the AT1 composite
# threshold ``Gc/(c_alpha*ell) = 1.5e-3``, so the two families disagree on a
# drive between them -- the seed-rim barrier, in test form.
COMBO_WU = {
    "model": "wu_pfczm",
    "Gc": 1.0e-2,
    "ell": 2.5,
    "ft": 5.0,
    "E": 5.0e3,
    "kappa": 1.0e-8,
}
COMBO_AT1 = {
    "Gc": COMBO_WU["Gc"],
    "ell": COMBO_WU["ell"],
    "xi": 1.0,
    "a1": 1.0,
    "a2": 0.0,
    "kappa": COMBO_WU["kappa"],
}


def split_domains(bridge):
    dm = bridge._dm
    pure, composite = [], []
    for domain in dm.domains:
        if not (domain.phys_flags & PHYS_PFF):
            continue
        if domain.constitutive_kind in ("composite_pair", "composite_multiphase"):
            composite.append(domain)
        else:
            pure.append(domain)
    return pure, composite


def isotropic_tensile(tr: float) -> np.ndarray:
    """Hydrostatic strain with ``tr(eps) = tr`` (pure volumetric drive)."""
    return np.eye(3) * (tr / 3.0)


# ---------------------------------------------------------------------------
# Per-domain family carriage
# ---------------------------------------------------------------------------
class TestMixedFamilyPerDomainCoefficients:
    def test_both_registration_channels_agree_per_material_id(self):
        """Channel A (``*_by_mat``) vs Channel B (``UniPF_Frac.Params``).

        Different values for different domains IN THE SAME RUN is the whole
        claim: ``c_alpha`` is read from Channel A for the LHS gradient scale
        and from Channel B for ``K_mass``, so a per-population family is only
        meaningful if both channels are per-material.
        """
        from ticonstit.PFF.UniPF_Frac import compute_c_alpha

        bridge, _bundle = build_bridge(COMBO_WU)
        dm = bridge._dm
        sd = bridge._sim_data
        pure, composite = split_domains(bridge)

        seen = set()
        for domain in pure + composite:
            carrier = sd._pf_carrier_for(domain)
            want = carrier.PF_Spall.Params
            assert float(dm.c_alpha_by_mat[domain.mat_id]) == float(want.c_alpha)
            assert float(dm.xi_by_mat[domain.mat_id]) == float(want.xi)
            assert float(dm.a1_by_mat[domain.mat_id]) == float(want.a1)
            assert float(dm.Gc_by_mat[domain.mat_id]) == float(want.Gc)
            assert float(dm.lc_by_mat[domain.mat_id]) == float(want.ell)
            seen.add(round(float(want.c_alpha), 12))
        # Two distinct c_alpha values coexisted; if the machinery were global
        # this set would be a singleton.
        assert seen == {round(compute_c_alpha(1.0), 12), round(math.pi, 12)}

    def test_channel_divergence_is_caught_not_tolerated(self):
        from ticonstit.PFF.UniPF_Frac import compute_c_alpha

        bridge, _bundle = build_bridge(COMBO_WU)
        dm = bridge._dm
        _pure, composite = split_domains(bridge)
        # Simulate the stale-stamp bug the assert exists for: MDM's fallback
        # c_alpha for xi=2 (32-point Gauss-Legendre) instead of the exact pi.
        dm.c_alpha_by_mat[composite[0].mat_id] = compute_c_alpha(2.0)
        with pytest.raises(RuntimeError, match="composite PF c_alpha mismatch"):
            bridge._assert_composite_pf_registered(dm)


# ---------------------------------------------------------------------------
# The strength gate, on the live lattice
# ---------------------------------------------------------------------------
class TestMixedFamilyStrengthGate:
    """Same deck, same drive, opposite verdict on the composite population."""

    @staticmethod
    def _rhs_split(composite_pf: dict, tr: float):
        bridge, bundle = build_bridge(composite_pf)
        sd = bridge._sim_data
        set_uniform_strain(sd, sd.dims, isotropic_tensile(tr))
        bridge.update_history_for_domain()
        # ``bridge._damage_full`` is the full-lattice phi the RHS kernel
        # indexes; it starts at zero, which is the state the nucleation
        # question is asked at.
        phi = bridge._damage_full
        b_np = bridge.pff_rhs_builder(None, None, phi).to_numpy()
        mask = np.asarray(bundle.runtime_material_id) >= 4
        return b_np[mask], b_np[~mask]

    def test_below_ft_wu_composite_refuses_while_at1_composite_grows(self):
        """Pick the drive from the LIVE lattice, not from a guessed strain.

        The composite drive is ``psi = 1/2 K_eff <tr eps>_+^2`` with a
        per-boxel ``K_eff``, so a hardcoded strain would silently stop being
        discriminating if the fixture's stiffnesses ever moved. Solve for the
        hydrostatic ``tr`` that puts the HOTTEST composite boxel exactly
        midway between the two families' thresholds: every boxel is then below
        Wu's gate, and at least one is above AT1's.

        ``b_pf = K_mass*d - (a0+s0)``; at ``d = 0`` that is ``-(a0+s0)``, so a
        positive entry means the phase field is being pushed up.
        """
        from ticonstit.PFF.UniPF_Frac import compute_c_alpha
        from tifft.domains.composite_boxel_pf import wu_nucleation_threshold

        H_wu = wu_nucleation_threshold(COMBO_WU["ft"], COMBO_WU["E"])
        H_at1 = COMBO_AT1["Gc"] / (compute_c_alpha(1.0) * COMBO_AT1["ell"])
        assert H_at1 < H_wu, "fixture must place Wu's gate ABOVE the AT1 gate"

        probe, _bundle = build_bridge(COMBO_WU)
        K_eff_max = max(
            float(np.max(d.composite_data.K_eff.to_numpy())) for d in split_domains(probe)[1]
        )
        psi_target = 0.5 * (H_at1 + H_wu)
        tr = float(np.sqrt(2.0 * psi_target / K_eff_max))

        wu_composite, wu_pure = self._rhs_split(COMBO_WU, tr)
        at1_composite, at1_pure = self._rhs_split(COMBO_AT1, tr)

        assert np.all(wu_composite <= 0.0), (
            "Wu composite boxels must not be driven below their ft-derived "
            f"threshold; max b_pf = {wu_composite.max()!r}"
        )
        assert np.any(at1_composite > 0.0), (
            "the canonical AT1 composite family must be driven on the SAME "
            "deck, otherwise the pair is not discriminating"
        )
        # Composite-only scoping: the pure population is bit-identical under
        # both composite families.
        np.testing.assert_array_equal(wu_pure, at1_pure)

    def test_above_ft_the_wu_composite_does_grow(self):
        # Same machinery, far above the threshold: the gate is a gate, not an
        # off switch.
        wu_composite, _pure = self._rhs_split(COMBO_WU, 1.0)
        assert np.any(wu_composite > 0.0)


# ---------------------------------------------------------------------------
# FISTA Lipschitz bound
# ---------------------------------------------------------------------------
class TestMixedFamilyLipschitzBound:
    def test_bound_moves_by_exactly_the_composite_family_difference(self):
        """Mutation guard: skip the composite domain and this difference is 0.

        The two decks differ ONLY in the composite population's family, and
        that family changes ``k0 = 2*Gc*ell/c_alpha`` through ``c_alpha``
        (``pi`` vs ``compute_c_alpha(1)``). Since the composite family owns
        ``k0_max`` here, the whole bound must move by exactly that delta times
        ``rho_D`` times the safety factor -- an equality, not an inequality.

        (``ft`` itself cannot be used as the probe: at ``d = 0`` the Wu
        ``K_mass = alpha''*Gc/(c_alpha*ell) + omega''*H`` is negative for every
        admissible ``ft`` here and is clamped to ``1e-10`` by
        ``phase_tangent_coeffs``, so the mass term is ``ft``-blind by design.)
        """
        from ticonstit.PFF.UniPF_Frac import compute_c_alpha

        results = {}
        for label, block in (("wu", COMBO_WU), ("at1", COMBO_AT1)):
            bridge, _bundle = build_bridge(block)
            sd = bridge._sim_data
            set_uniform_strain(sd, sd.dims, isotropic_tensile(2.0e-2))
            bridge.update_history_for_domain()
            results[label] = (
                bridge.pff_lipschitz_provider(None, None, None),
                dict(sd._last_pf_lipschitz_components),
            )

        bound_wu, parts_wu = results["wu"]
        bound_at1, parts_at1 = results["at1"]
        assert bound_wu != bound_at1

        k0_wu = 2.0 * COMBO_WU["Gc"] * COMBO_WU["ell"] / math.pi
        k0_at1 = 2.0 * COMBO_AT1["Gc"] * COMBO_AT1["ell"] / compute_c_alpha(1.0)
        assert parts_wu["k0_max"] == pytest.approx(k0_wu, rel=1e-14)
        assert parts_at1["k0_max"] == pytest.approx(k0_at1, rel=1e-14)
        assert parts_wu["rho_D"] == parts_at1["rho_D"]
        expected_delta = parts_wu["safety"] * (k0_wu - k0_at1) * parts_wu["rho_D"]
        assert (bound_wu - bound_at1) == pytest.approx(expected_delta, rel=1e-12)


# ---------------------------------------------------------------------------
# Anisotropic ell
# ---------------------------------------------------------------------------
class TestAnisotropicEll:
    @pytest.mark.parametrize("composite_pf", [COMBO_WU, COMBO_AT1], ids=["wu", "at1"])
    def test_small_strain_composite_families_accept_anisotropic_ell(self, composite_pf):
        bridge, _bundle = build_bridge(composite_pf)
        ell = composite_pf["ell"]
        bridge._sim_data.enable_anisotropic_pf_ell(ell_axes=(ell, ell, 2.0 * ell), ell_ref=ell)
        assert bridge._sim_data.pf_ell_ratio is not None
