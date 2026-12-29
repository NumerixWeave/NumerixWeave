"""Ghost diagnostics and stability inputs for replicated nodal updates."""

import numpy as np

from tifem.parallel.runtime import _ordered_bits


def test_signed_neighbors_are_one_ulp_apart():
    values = np.array([-1.0, np.nextafter(-1.0, 0.0), 1.0, np.nextafter(1.0, np.inf)])
    ranks = _ordered_bits(values)
    np.testing.assert_array_equal(ranks[1::2] - ranks[::2], [1, 1])


def test_distance_across_zero_counts_subnormal_steps():
    tiny = np.nextafter(0.0, 1.0)
    np.testing.assert_array_equal(
        np.diff(_ordered_bits(np.array([-tiny, -0.0, 0.0, tiny]))), [1, 0, 1]
    )


def test_damage_sweep_count_uses_the_largest_current_tangent():
    from _helpers.parallel_explicit import damage_substeps

    from tidist.testing import run_ranks

    assert run_ranks(2, damage_substeps, init_taichi=False, timeout=60) == [(4, 4.0), (4, 4.0)]


def test_both_damage_drivers_size_the_next_step_from_the_largest_tangents():
    """One status check carries both maxima and the length; every rank gets the same step.

    With a unit diffusion limit and ``cfl_factor`` 0.5 a driver's bound is ``1 / (1 + K2)``, so
    the largest spall tangent (9, on rank 0) sets the step.
    """
    from _helpers.parallel_explicit import coupled_step_sizes

    from tidist.testing import run_ranks

    expected = ([9.0, 7.0], 2.0, 1, 1.0 / (1.0 + 9.0))
    assert run_ranks(2, coupled_step_sizes, init_taichi=False, timeout=60) == [expected] * 2


def test_the_coupled_route_declares_both_residual_assemblies_in_sweep_order():
    from tifem.parallel.admission import COUPLED_ROUTE, ELASTIC_ROUTE, POWERLAW_SPALL_ROUTE
    from tifem.parallel.runtime import SCALAR_FIELDS, SHEAR_FIELDS, route_requirements

    _, damage = route_requirements(COUPLED_ROUTE, None, None)
    assert damage.exchanges == (
        ("Force_phi", "assemble"),
        ("Force_phi", "publish"),
        ("Force_phi_shear", "assemble"),
        ("Force_phi_shear", "publish"),
    )
    assert set(SCALAR_FIELDS) | set(SHEAR_FIELDS) < set(damage.footprints)
    _, spall = route_requirements(POWERLAW_SPALL_ROUTE, None, None)
    assert spall.exchanges == damage.exchanges[:2]
    assert not set(SHEAR_FIELDS) & set(spall.footprints)
    _, elastic = route_requirements(ELASTIC_ROUTE, None, None)
    assert elastic.exchanges == ()
