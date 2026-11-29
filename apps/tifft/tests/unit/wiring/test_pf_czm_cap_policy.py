"""Simultaneous-failure cap on the bulk damage bounds: scope and anchor bookkeeping.

* the cap is conditional on BOTH ``d`` and ``z``, and on a COMPOSITE voxel;
* ``z`` is never capped and pure voxels are never capped, whatever their ``d``;
* an accepted anchor above ``k`` produces ``l = u = k`` -- an explicit,
  bounded, recorded reset, not a silent overwrite of the anchor;
* the natural map is evaluated against the bounds it is given, and the capped
  and uncapped admissible sets give different answers at an active cap.
"""

import numpy as np
import pytest

from tifft.Sim_managers.wiring.pf_czm_coupling import (
    K_CAP_DEFAULT,
    CapPolicy,
    build_cap_bounds,
    bulk_natural_map,
    cap_energy_change,
    upper_bound_reaction,
)

K = K_CAP_DEFAULT


def _lattice():
    """4 voxels: composite/composite/composite/pure with the four classes."""
    composite = np.array([True, True, True, False])
    #            A: d_n<k, z>k   B: z<k       C: d_n>k, z>k   pure: d_n>k
    z = np.array([0.9995, 0.9000, 0.9998, 0.9999])
    d_n = np.array([0.5000, 0.5000, 0.9995, 0.9995])
    return composite, z, d_n


def test_cap_is_active_only_on_composite_voxels_whose_interface_crossed_k():
    composite, z, d_n = _lattice()
    bounds = build_cap_bounds(d_n, z, composite, CapPolicy())
    assert list(bounds.active) == [True, False, True, False]
    assert bounds.upper[0] == pytest.approx(K)
    assert bounds.upper[1] == pytest.approx(1.0)
    assert bounds.upper[2] == pytest.approx(K)
    # The pure voxel has BOTH d_n > k and z > k and is still uncapped: the
    # paper's rule is composite-voxel only.
    assert bounds.upper[3] == pytest.approx(1.0)


def test_anchor_conflict_is_explicit_bounded_and_leaves_the_anchor_immutable():
    composite, z, d_n = _lattice()
    anchor_in = d_n.copy()
    bounds = build_cap_bounds(d_n, z, composite, CapPolicy())
    assert list(bounds.anchor_conflict) == [False, False, True, False]
    assert bounds.lower[2] == pytest.approx(K)
    assert bounds.upper[2] == pytest.approx(K)
    signed = bounds.signed_anchor_correction()
    assert signed[2] < 0.0
    assert abs(signed[2]) <= 1.0 - K + 1.0e-15
    # the caller's array is untouched, and the record keeps its own copy
    assert np.array_equal(d_n, anchor_in)
    assert np.array_equal(bounds.anchor, anchor_in)
    record = bounds.to_record()
    assert record["n_cap_anchor_conflict"] == 1
    assert record["max_abs_signed_anchor_correction"] <= record["one_minus_k_cap"] + 1e-15


def test_the_cap_does_not_touch_z():
    composite, z, d_n = _lattice()
    z_in = z.copy()
    build_cap_bounds(d_n, z, composite, CapPolicy())
    assert np.array_equal(z, z_in)


def test_disabled_policy_is_the_uncapped_problem():
    composite, z, d_n = _lattice()
    bounds = build_cap_bounds(d_n, z, composite, CapPolicy(enabled=False))
    assert np.all(bounds.upper == 1.0)
    assert not bounds.active.any()
    assert np.array_equal(bounds.lower, np.minimum(d_n, 1.0))


def test_k_cap_must_be_a_threshold_not_a_stiffness_or_a_tolerance():
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="k_cap"):
            CapPolicy(k_cap=bad)
    with pytest.raises(ValueError, match="composite"):
        CapPolicy(scope="all")


def test_natural_map_answers_depend_on_the_admissible_set_it_is_given():
    composite, z, d_n = _lattice()
    bounds = build_cap_bounds(d_n, z, composite, CapPolicy())
    d = np.array([K, 0.9998, K, 0.9998])
    # A residual pushing UP everywhere: at the capped voxels the bound holds it.
    residual = np.array([-1.0, -1.0, -1.0, -1.0])
    s_b = 1.0
    capped = bulk_natural_map(d, residual, s_b, bounds.lower, bounds.upper)
    uncapped = bulk_natural_map(d, residual, s_b, np.minimum(d_n, 1.0), np.ones(4))
    # Capped: voxels 0 and 2 sit exactly AT their cap, so the projection holds
    # them and their natural-map entry is 0; only the two uncapped voxels at
    # d = 0.9998 still move, by 1 - 0.9998.
    assert capped["max"] == pytest.approx(2.0e-4, abs=1e-12)
    # Uncapped admissible set: voxels 0 and 2 are now free to reach 1, so the
    # SAME candidate reads 1 - k there. The capped map is the acceptance test;
    # this one is diagnostic.
    assert uncapped["max"] == pytest.approx(1.0 - K, abs=1e-12)
    assert uncapped["max"] > capped["max"]


def test_upper_bound_reaction_is_reported_not_erased():
    composite, z, d_n = _lattice()
    bounds = build_cap_bounds(d_n, z, composite, CapPolicy())
    d = np.array([K, 0.5, K, 0.9995])
    residual = np.array([-3.0, 0.0, -5.0, 0.0])
    out = upper_bound_reaction(d, residual, bounds.upper)
    assert out["n_at_upper_bound"] == 2
    assert out["max_reaction"] == pytest.approx(5.0)
    assert out["max_negative_raw_residual_at_bound"] == pytest.approx(-5.0)


def test_cap_energy_change_is_signed_and_measured_on_the_projection():
    composite, z, d_n = _lattice()
    bounds = build_cap_bounds(d_n, z, composite, CapPolicy())

    def energy(d):
        return float(np.sum(d * d))

    out = cap_energy_change(energy, d_n, bounds)
    assert out["n_dofs_moved"] == 1  # only the conflicted composite voxel
    assert out["max_abs_state_change"] == pytest.approx(d_n[2] - K)
    assert out["signed_energy_change"] < 0.0  # projecting DOWN lowers sum d^2
    assert out["energy_before_cap"] != out["energy_after_cap_projection"]


def test_lattice_shapes_must_agree():
    with pytest.raises(ValueError, match="lattice"):
        build_cap_bounds(np.zeros(4), np.zeros(3), np.ones(4, dtype=bool), CapPolicy())
