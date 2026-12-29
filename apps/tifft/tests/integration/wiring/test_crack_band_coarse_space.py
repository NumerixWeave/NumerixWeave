"""The crack-band coarse space against a two-material cell with a soft slab.

``test_reference_green.py`` establishes what the reference-medium Green
operator is worth, ``test_strain_scaling.py`` what a floored local weight adds,
and both stop at the same place: past ``d_max ~ 0.99`` the percolated band
carries a near-null space of ``A`` that nothing applied once per iteration
reaches. This file covers the object that answers it -- the coarse columns, and
the three properties the deflation above them depends on:

* the band is the SOFT phase and nothing else, read off the same six-probe
  ``s = tr(C_mandel)/6`` the reference medium and the local weight use;
* every column lies in ``range(G)``, because ``A = G C G`` is exactly zero off
  it and an unprojected column would make ``Z^T A Z`` singular for a reason
  that has nothing to do with the crack;
* ``Z^T A Z`` is symmetric and positive, which is what makes ``Q = Z E^-1 Z^T``
  the ``A``-orthogonal projector the deflation assumes.

The soft slab stands in for the crack band: a contrast of ``1e-4`` on half the
cell is the algebraic shape of ``g(d) C`` at ``d -> 1``, and it percolates.
"""

import numpy as np
import pytest

from tifft.Sim_managers.wiring.crack_band_coarse_space import CrackBandCoarseSpace
from tisolvers.linear.deflation import CoarseSpace

LOAD = np.diag([1.0e-3, -3.0e-4, -3.0e-4])
DIMS = (4, 4, 4)
CONTRAST = 1.0e-4


def _bridge(make_two_material_bridge, dims=DIMS):
    """Two elastic phases on a half-and-half slab; phase 1 is the soft one."""
    b = make_two_material_bridge(
        K_a=10.0,
        G_a=4.0,
        K_b=10.0 * CONTRAST,
        G_b=4.0 * CONTRAST,
        dims=dims,
        maxiter=4000,
    )
    b.mech_step(0, LOAD, 1.0)
    return b


def _coarse(bridge, max_dim):
    sens = bridge.mechanical_sensitivity()
    return sens, CoarseSpace(
        apply_A=sens.apply_A,
        make_field=lambda: _mech_field(bridge),
        max_dim=max_dim,
    )


def _mech_field(bridge):
    import taichi as ti

    sd = bridge.sim_data
    builder = ti.FieldsBuilder()
    field = ti.Matrix.field(sd.ndim, sd.ndim, dtype=sd.default_fp)
    builder.dense(ti.axes(*range(sd.ndim)), sd.b_mech.shape).place(field)
    builder.finalize()
    return field


def test_the_band_is_the_soft_phase_and_one_percolating_component(
    make_two_material_bridge,
):
    bridge = _bridge(make_two_material_bridge)
    _, coarse = _coarse(bridge, 64)
    builder = CrackBandCoarseSpace(bridge.sim_data, threshold=0.05, aggregate=2)
    count = builder.refresh(coarse)
    report = builder.last_report
    assert report["band_voxels"] == 32  # exactly the soft half of 4x4x4
    assert report["band_fraction"] == pytest.approx(0.5)
    assert report["components"] == 1  # a slab, and the cell is periodic
    assert report["label_converged"]
    # 2-voxel tiles on a 2-thick slab: one along the slab normal, 2x2 across
    assert report["tiles"] == 4
    assert report["tiles_dropped"] == 0
    assert report["largest_tile_voxels"] == 8
    assert count == 6 * 4 == report["columns"]
    band = builder.band.to_numpy()
    soft = builder.scalar.to_numpy() < builder.scalar.to_numpy().max() * 0.5
    assert np.array_equal(band > 0.5, soft)


def test_a_coarser_tiling_is_one_tile_per_component(make_two_material_bridge):
    """The degenerate end of the knob, and the one the model says is useless."""
    bridge = _bridge(make_two_material_bridge)
    _, coarse = _coarse(bridge, 64)
    builder = CrackBandCoarseSpace(bridge.sim_data, threshold=0.05, aggregate=16)
    assert builder.refresh(coarse) == 6
    assert builder.last_report["tiles"] == 1


def test_the_budget_keeps_the_largest_tiles_and_says_how_many_it_dropped(
    make_two_material_bridge,
):
    """A coarse space too small for the tiling must not silently truncate."""
    bridge = _bridge(make_two_material_bridge)
    _, coarse = _coarse(bridge, 12)
    builder = CrackBandCoarseSpace(bridge.sim_data, threshold=0.05, aggregate=2)
    assert builder.refresh(coarse) == 12
    report = builder.last_report
    assert report["tiles"] == 2
    assert report["tiles_found"] == 4
    assert report["tiles_dropped"] == 2


def test_an_empty_band_builds_no_columns(make_two_material_bridge):
    """A threshold below the softest voxel leaves nothing to deflate."""
    bridge = _bridge(make_two_material_bridge)
    _, coarse = _coarse(bridge, 12)
    builder = CrackBandCoarseSpace(bridge.sim_data, threshold=1.0e-8, aggregate=2)
    assert builder.refresh(coarse) == 0
    assert builder.last_report["band_voxels"] == 0
    assert builder.last_report["components"] == 0
    assert coarse.disable()["dimension"] == 0


def test_every_column_lies_in_the_range_of_the_projector(make_two_material_bridge):
    """``G z = z``: the property that keeps ``Z^T A Z`` non-singular."""
    bridge = _bridge(make_two_material_bridge)
    _, coarse = _coarse(bridge, 24)
    builder = CrackBandCoarseSpace(bridge.sim_data, threshold=0.05, aggregate=2)
    count = builder.refresh(coarse)
    again = _mech_field(bridge)
    for index in range(count):
        column = coarse.column(index).to_numpy()
        assert np.isfinite(column).all(), index
        assert np.abs(column).max() > 0.0, index
        builder.assembly.project(again, coarse.column(index))
        assert np.allclose(again.to_numpy(), column, rtol=1.0e-10, atol=1.0e-14), index


def test_the_coarse_energy_is_symmetric_and_positive(make_two_material_bridge):
    """``E = Z^T A Z`` on the real operator, and the projector it defines."""
    bridge = _bridge(make_two_material_bridge)
    sens, coarse = _coarse(bridge, 24)
    builder = CrackBandCoarseSpace(bridge.sim_data, threshold=0.05, aggregate=2)
    count = builder.refresh(coarse)
    report = coarse.assemble(count)
    assert report["dimension"] == count
    assert report["symmetry_error"] < 1.0e-8
    assert report["energy_min"] > 0.0
    assert report["kept"] >= 1
    # Q A z = z on the kept subspace: the A-orthogonal projector's own identity
    work, out = _mech_field(bridge), _mech_field(bridge)
    for index in range(report["numerical_rank"]):
        sens.apply_A(work, coarse.column(index))
        coarse.apply(out, work)
        got, want = out.to_numpy(), coarse.column(index).to_numpy()
        assert np.allclose(got, want, rtol=1.0e-5, atol=1.0e-7 * np.abs(want).max()), index


def test_each_refresh_is_six_probes_charged_to_the_cost_measure(
    make_two_material_bridge,
):
    """Setup that does not appear in ``operator_applications`` looks free."""
    bridge = _bridge(make_two_material_bridge)
    sens = bridge.mechanical_sensitivity()
    builder = sens.crack_band_coarse_space(threshold=0.05, aggregate=2)
    coarse = CoarseSpace(apply_A=sens.apply_A, make_field=lambda: _mech_field(bridge), max_dim=24)
    before = sens.operator_applications
    builder.refresh(coarse)
    assert sens.operator_applications - before == 6
    assert builder.refreshes == 1
    builder.refresh(coarse)
    assert sens.operator_applications - before == 12
    # the bridge hands back the SAME object and refuses a second geometry
    assert sens.crack_band_coarse_space(threshold=0.05, aggregate=2) is builder
    with pytest.raises(ValueError, match="fixed for the run"):
        sens.crack_band_coarse_space(threshold=0.1, aggregate=2)
    with pytest.raises(ValueError, match="fixed for the run"):
        sens.crack_band_coarse_space(threshold=0.05, aggregate=4)


def test_the_deflation_composes_with_the_real_gamma0(make_two_material_bridge):
    """The whole chain on the real operator: columns, ``E``, and ``z = y + P(r - A y)``.

    For a right-hand side ``r = A z`` with ``z`` in the coarse space the hybrid
    form must return ``z`` exactly -- ``y = Q A z = z`` and the correction term
    is then ``P(r - A z) = 0`` -- whatever ``P`` is. That is the one identity
    the deflation rests on, and it is checked here against the live
    ``Gamma0`` and the live ``A``, not a dense stand-in.
    """
    from tisolvers.linear.deflation import DeflatedPreconditioner

    bridge = _bridge(make_two_material_bridge)
    sens = bridge.mechanical_sensitivity()
    sens.enable_projected_diagonal(form="reference")
    gamma0 = sens.frozen_preconditioner()
    coarse = CoarseSpace(apply_A=sens.apply_A, make_field=lambda: _mech_field(bridge), max_dim=24)
    builder = CrackBandCoarseSpace(bridge.sim_data, threshold=0.05, aggregate=2)
    count = builder.refresh(coarse)
    coarse.assemble(count)
    deflated = DeflatedPreconditioner(
        gamma0.apply,
        apply_A=sens.apply_A,
        coarse=coarse,
        make_field=lambda: _mech_field(bridge),
    )
    rhs, out = _mech_field(bridge), _mech_field(bridge)
    sens.apply_A(rhs, coarse.column(0))
    deflated.apply(out, rhs)
    want = coarse.column(0).to_numpy()
    assert np.allclose(out.to_numpy(), want, rtol=1.0e-5, atol=1.0e-8 * np.abs(want).max())
    # and it is a fixed linear operator: same input, same output. The coarse projections are
    # atomic reductions, whose order is not fixed on CUDA, so a second apply may differ in the
    # last bits: f64 tolerance, with an absolute floor at the field's scale for the entries that
    # are rounding noise around zero.
    first = out.to_numpy().copy()
    deflated.apply(out, rhs)
    np.testing.assert_allclose(out.to_numpy(), first, rtol=1e-10, atol=1e-10 * np.abs(first).max())
