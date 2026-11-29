"""The reference-medium Green operator ``Gamma0``: the Schur A-block inner
preconditioner, the production mechanical preconditioner, and its conjugation
by the floored local stiffness weight.

Local scaling of ``A`` alone was measured WORSE than nothing at realistic
contrast (``test_mechanical_sensitivity.py::test_local_scaling_HURTS_this_operator_at_high_contrast``)
because ``G`` and ``C`` do not commute; ``Gamma0`` is the non-local
replacement, and the claims that justify it are checked here rather than cited.
On the Newton path only a PINNED reference is the same operator at every
linearisation, and ``NewtonKrylov`` has to actually receive it.
"""

import numpy as np
import pytest
import taichi as ti
import torch

from tifft.Sim_managers.wiring.reference_green import ReferenceGreenPreconditioner
from tifft.Sim_managers.wiring.strain_scaling import LocalStiffnessScaling
from tisolvers.linear.scaled_preconditioner import SymmetricallyScaledPreconditioner

LOAD = np.diag([1.0e-3, -3.0e-4, -3.0e-4])
DIMS = (8, 8, 8)
SMALL = (4, 4, 4)
STIFF_CELL = {"K_a": 10.0, "G_a": 4.0, "K_b": 1.0e3, "G_b": 4.0e2, "dims": DIMS}


def _direction(bridge, seed, dims):
    sd = bridge.sim_data
    builder = ti.FieldsBuilder()
    f = ti.Matrix.field(sd.ndim, sd.ndim, dtype=sd.default_fp)
    builder.dense(ti.axes(*range(sd.ndim)), sd.b_mech.shape).place(f)
    builder.finalize()
    rng = np.random.default_rng(seed)
    a = rng.normal(scale=1.0e-3, size=(*dims, 3, 3))
    f.from_numpy(np.ascontiguousarray(0.5 * (a + np.transpose(a, (0, 1, 2, 4, 3)))))
    return f


def _out(bridge, n, dims):
    sd = bridge.sim_data
    builder = ti.FieldsBuilder()
    fs = [ti.Matrix.field(sd.ndim, sd.ndim, dtype=sd.default_fp) for _ in range(n)]
    for f in fs:
        builder.dense(ti.axes(*range(sd.ndim)), sd.b_mech.shape).place(f)
    builder.finalize()
    return fs


def _random(field, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(scale=1.0e-3, size=field.to_numpy().shape)
    field.from_numpy(np.ascontiguousarray(0.5 * (a + np.swapaxes(a, -1, -2))))


def _solve_iterations(bridge, dims, precond=None):
    sens = bridge.mechanical_sensitivity()
    v = _direction(bridge, 71, dims)
    rhs, w = _out(bridge, 2, dims)
    sens.apply_A(rhs, v)
    tol = 1.0e-10 * float(np.linalg.norm(rhs.to_numpy()))
    if precond is not None:
        sens._precond = precond
        sens._precond_generation = None
    report = sens.solve_A(rhs, w, tol)
    assert report["certified"], report
    return report["iterations"]


def _contrast_bridge(make_two_material_bridge, contrast, dims):
    b = make_two_material_bridge(
        K_a=10.0,
        G_a=4.0,
        K_b=10.0 * contrast,
        G_b=4.0 * contrast,
        dims=dims,
        maxiter=8000,
    )
    b.mech_step(0, LOAD, 1.0)
    return b


# ---------------------------------------------------------------------------
# Gamma0 as the Schur A-block inner preconditioner
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("freq", ["Standard", "Rotated", "FD"])
def test_gamma0_is_exactly_the_inverse_on_a_homogeneous_cell(make_single_material_bridge, freq):
    """On ``range(G)`` with ``C_tan == C_ref`` the reference Green operator IS ``A^-1``,
    so ``A Gamma0 A v == A v`` to round-off, under every frequency scheme (production
    runs ``Rotated``). All carry a complex ``xi`` here; only ``FD`` gives its components
    different phases, which is what exercises the shear term of the acoustic tensor.
    """
    dims = (8, 8, 8)
    b = make_single_material_bridge(dims=dims, freq=freq)
    b.mech_step(0, LOAD, 1.0)
    sens = b.mechanical_sensitivity()
    sens.enable_projected_diagonal(form="reference")

    v = _direction(b, 5, dims)
    av, gv, agv = _out(b, 3, dims)
    sens.apply_A(av, v)
    sens._frozen_preconditioner().apply(gv, av)
    sens.apply_A(agv, gv)

    scale = float(np.max(np.abs(av.to_numpy())))
    error = float(np.max(np.abs(agv.to_numpy() - av.to_numpy()))) / scale
    assert error < 1.0e-12, f"Gamma0 is not the inverse on range(G): {error:.3e}"


@pytest.mark.parametrize("contrast", [1.0e2, 1.0e4])
def test_gamma0_beats_no_preconditioner_at_every_contrast(make_two_material_bridge, contrast):
    """Including the contrast where local scaling was worse than nothing."""
    dims = (8, 8, 8)
    plain = _solve_iterations(_contrast_bridge(make_two_material_bridge, contrast, dims), dims)
    b = _contrast_bridge(make_two_material_bridge, contrast, dims)
    green = _solve_iterations(b, dims, precond=ReferenceGreenPreconditioner(b.sim_data))
    assert green < plain, f"Gamma0 took {green} iterations against {plain} unpreconditioned"


def test_gamma0_beats_the_local_block_where_the_local_form_fails(
    make_two_material_bridge,
):
    """At 1e4 contrast the 6x6 block is worse than nothing and Gamma0 is not."""
    dims = (8, 8, 8)
    b_block = _contrast_bridge(make_two_material_bridge, 1.0e4, dims)
    sens = b_block.mechanical_sensitivity()
    sens.enable_projected_diagonal(form="block")
    block = _solve_iterations(b_block, dims, precond=sens._precond)

    b_green = _contrast_bridge(make_two_material_bridge, 1.0e4, dims)
    green = _solve_iterations(b_green, dims, precond=ReferenceGreenPreconditioner(b_green.sim_data))
    assert green < block, f"Gamma0 {green} vs local block {block}"


def test_the_reference_MAGNITUDE_barely_matters(make_two_material_bridge):
    """Scaling ``C_ref`` scales ``Gamma0`` by its reciprocal: same spectrum shape.

    The iteration count still moves a few percent because ``solve_A`` stops on
    an ABSOLUTE tolerance of the left-preconditioned residual -- a stopping-rule
    artefact, not a spectral one. The Moulinec-Suquet "optimal mu0" advice does
    NOT transfer here (the magnitude very nearly cancels), so it is pinned.
    """
    dims = (8, 8, 8)
    counts = []
    for factor in (1.0, 100.0):
        b = _contrast_bridge(make_two_material_bridge, 1.0e4, dims)
        precond = ReferenceGreenPreconditioner(b.sim_data, reference=(factor * 6.0, factor * 4.0))
        counts.append(_solve_iterations(b, dims, precond=precond))
    spread = abs(counts[0] - counts[1]) / min(counts)
    assert spread < 0.15, (
        f"a 100x rescaling of C_ref moved the solve by {spread:.1%} ({counts}); "
        "that is more than a stopping-rule artefact and the magnitude would "
        "then be a real knob"
    )


def test_the_reference_SHAPE_is_not_irrelevant(make_two_material_bridge):
    """The Poisson ratio is the knob that exists, and it bites near 0.5."""
    dims = (8, 8, 8)
    b_default = _contrast_bridge(make_two_material_bridge, 1.0e4, dims)
    default = _solve_iterations(
        b_default, dims, precond=ReferenceGreenPreconditioner(b_default.sim_data)
    )
    b_bad = _contrast_bridge(make_two_material_bridge, 1.0e4, dims)
    nearly_incompressible = _solve_iterations(
        b_bad, dims, precond=ReferenceGreenPreconditioner(b_bad.sim_data, poisson=0.49)
    )
    assert nearly_incompressible > 2 * default, (
        f"nu=0.49 took {nearly_incompressible} against {default} for the derived "
        "reference; if the shape no longer matters the poisson knob is dead code"
    )


def test_it_fails_closed_on_a_degenerate_reference(make_single_material_bridge):
    b = make_single_material_bridge(dims=SMALL)
    with pytest.raises(ValueError, match="positive finite shear modulus"):
        ReferenceGreenPreconditioner(b.sim_data, reference=(1.0, 0.0)).assemble()
    with pytest.raises(ValueError, match=r"poisson ratio must lie in \(-1, 0.5\)"):
        ReferenceGreenPreconditioner(b.sim_data, poisson=0.5).assemble()


def test_applying_before_assembling_fails_closed(make_single_material_bridge):
    b = make_single_material_bridge(dims=SMALL)
    precond = ReferenceGreenPreconditioner(b.sim_data)
    z, r = _out(b, 2, SMALL)
    with pytest.raises(RuntimeError, match="assemble"):
        precond.apply(z, r)


def test_the_reference_assembly_is_allocated_once_across_assembles(make_two_material_bridge):
    """Re-deriving the reference must not allocate a new 6x6 grid field: a Taichi
    field is never freed and the monolithic route re-assembles on every pass.
    """
    from tifft.Sim_managers.wiring import strain_block

    dims = (6, 6, 6)
    b = _contrast_bridge(make_two_material_bridge, 10.0, dims)
    precond = ReferenceGreenPreconditioner(b.sim_data)
    created = []
    real = strain_block.StrainBlockAssembly

    class _Counting(real):
        def __init__(self, *args, **kwargs):
            created.append(self)
            super().__init__(*args, **kwargs)

    strain_block.StrainBlockAssembly = _Counting
    try:
        precond.assemble()
        first = precond.lame
        precond.ready = False
        precond.assemble()
        precond.ready = False
        precond.assemble()
    finally:
        strain_block.StrainBlockAssembly = real
    assert len(created) == 1, f"{len(created)} assemblies for three assembles"
    assert precond.lame == first


# ---------------------------------------------------------------------------
# Gamma0 as the PRODUCTION mechanical preconditioner (Newton path, no Schur)
# ---------------------------------------------------------------------------
def test_the_bridge_attaches_gamma0_when_configured(make_two_material_bridge):
    bridge = make_two_material_bridge(**STIFF_CELL, preconditioner="reference_green")
    precond = getattr(bridge.sim_manager, "mechanical_preconditioner", None)
    assert isinstance(precond, ReferenceGreenPreconditioner), type(precond)
    assert precond.pin_reference is True, (
        "an unpinned reference is rederived from the tangent at every assemble, "
        "so the preconditioner would change between Newton iterations"
    )


def test_nothing_is_attached_by_default(make_two_material_bridge):
    bridge = make_two_material_bridge(**STIFF_CELL)
    assert getattr(bridge.sim_manager, "mechanical_preconditioner", None) is None


def test_the_newton_solver_actually_receives_it(make_two_material_bridge):
    """``_ensure_nk`` builds the NewtonKrylov used by every Newton mech_step; the
    attachment either reaches it or every Newton solve runs unpreconditioned.
    """
    bridge = make_two_material_bridge(**STIFF_CELL, preconditioner="reference_green")
    manager = bridge.sim_manager
    attached = manager.mechanical_preconditioner
    manager._ensure_nk()
    assert manager._nk.preconditioner is attached, (
        "NewtonKrylov was built without the attached preconditioner, so every "
        "Newton mechanical solve runs unpreconditioned no matter what is configured"
    )


def test_a_pinned_reference_survives_a_changed_tangent(make_two_material_bridge):
    """Two assembles with the tangent moved in between leave ``N`` bit-identical."""
    bridge = make_two_material_bridge(**STIFF_CELL, preconditioner="reference_green")
    precond = bridge.sim_manager.mechanical_preconditioner
    precond.assemble()
    first = precond.N_real.to_numpy().copy()
    lame_first = precond.lame

    sd = bridge.sim_data
    rng = np.random.default_rng(5)
    raw = rng.normal(scale=2.0e-3, size=(*DIMS, 3, 3))
    sd.strain.from_numpy(np.ascontiguousarray(0.5 * (raw + np.transpose(raw, (0, 1, 2, 4, 3)))))

    precond.assemble()
    np.testing.assert_array_equal(precond.N_real.to_numpy(), first)
    assert precond.lame == lame_first


def test_an_unpinned_reference_is_the_discriminating_case(make_two_material_bridge):
    """Without the pin a rebuild is observable, so the pin test above proves something."""
    bridge = make_two_material_bridge(**STIFF_CELL)
    precond = ReferenceGreenPreconditioner(bridge.sim_data, pin_reference=False)
    precond.assemble()
    assert precond.lame is not None
    calls_before = precond.apply_calls
    precond.assemble()  # must genuinely rebuild rather than short-circuit
    assert precond.ready is True
    assert precond.apply_calls == calls_before
    pinned = ReferenceGreenPreconditioner(bridge.sim_data, pin_reference=True)
    pinned.assemble()
    pinned.ready = "sentinel"
    pinned.assemble()
    assert pinned.ready == "sentinel", "the pinned assemble rebuilt instead of returning"


def test_the_mechanical_operator_ignores_whatever_is_left_in_its_scratch(
    make_two_material_bridge,
):
    """Why Gamma0 may share ``sd.res1``/``sd.res2`` with the mechanical operator: the
    operator treats them as pure OUTPUTS. Poisoning them directly is a harsher
    precondition than anything Gamma0 could leave, and the result must be
    bit-identical to a run from clean scratch.
    """
    bridge = make_two_material_bridge(**STIFF_CELL, preconditioner="reference_green")
    sd = bridge.sim_data

    rng = np.random.default_rng(31)
    raw = rng.normal(scale=1.0e-3, size=(*DIMS, 3, 3))
    sym = np.ascontiguousarray(0.5 * (raw + np.transpose(raw, (0, 1, 2, 4, 3))))

    def _apply_operator():
        sd._lhs_x_torch.copy_(
            torch.from_numpy(sym).to(device=sd._lhs_x_torch.device, dtype=sd._lhs_x_torch.dtype)
        )
        sd.Apply_mechanical_operator(sd._lhs_x_torch, sd.res1, sd.res2)
        return np.asarray(sd.res1.detach().cpu().numpy(), dtype=np.float64).copy()

    sd.res1.zero_()
    sd.res2.zero_()
    clean = _apply_operator()
    assert np.any(clean != 0.0), "the operator returned all zeros; the fixture is inert"

    sd.res1.fill_(1.0e9)
    sd.res2.fill_(-1.0e9)
    poisoned = _apply_operator()

    np.testing.assert_array_equal(
        poisoned,
        clean,
        err_msg=(
            "the mechanical operator read stale scratch, so it is no longer safe "
            "for Gamma0 to share sd.res1/sd.res2 with it"
        ),
    )


# ---------------------------------------------------------------------------
# Gamma0 conjugated by the floored local stiffness weight
# ---------------------------------------------------------------------------
def test_the_weight_is_the_floored_inverse_square_root_of_the_measured_stiffness(
    make_two_material_bridge,
):
    """Two phases at contrast 100, no damage: the weight is the phase map, stiff
    phase small and compliant phase large, in the ratio ``sqrt(contrast)``.
    """
    contrast = 100.0
    bridge = _contrast_bridge(make_two_material_bridge, contrast, SMALL)
    scaling = LocalStiffnessScaling(bridge.sim_data, floor=1.0e-6)
    report = scaling.refresh()
    w = scaling.weight.to_numpy()
    lo, hi = float(w.min()), float(w.max())
    assert hi / lo == pytest.approx(np.sqrt(contrast), rel=1.0e-9)
    # exactly two values, one per phase, on a half-and-half slab split
    assert np.unique(np.round(w, 10)).size == 2
    assert report["floored_fraction"] == 0.0
    assert report["max_stiffness"] / report["min_stiffness"] == pytest.approx(contrast, rel=1.0e-9)
    # sqrt(<s>/s) at both ends, with <s> the volume mean of the two phases
    s_ref = report["mean_stiffness"]
    assert hi == pytest.approx(np.sqrt(s_ref / report["min_stiffness"]), rel=1.0e-12)
    assert lo == pytest.approx(np.sqrt(s_ref / report["max_stiffness"]), rel=1.0e-12)


def test_the_floor_bounds_the_weight_and_says_how_much_it_clipped(make_two_material_bridge):
    """``w <= 1/sqrt(floor)``; a floor of one clips every voxel below the mean and
    the report has to make that visible.
    """
    bridge = _contrast_bridge(make_two_material_bridge, 100.0, SMALL)
    scaling = LocalStiffnessScaling(bridge.sim_data, floor=0.5)
    report = scaling.refresh()
    w = scaling.weight.to_numpy()
    assert float(w.max()) <= 1.0 / np.sqrt(0.5) * (1.0 + 1.0e-12)
    assert report["weight_max"] == pytest.approx(float(w.max()), rel=1.0e-12)
    assert report["weight_min"] == pytest.approx(float(w.min()), rel=1.0e-12)
    # the compliant half of the cell is below 0.5 <s> at this contrast
    assert report["floored_fraction"] == pytest.approx(0.5, abs=1.0e-12)


def test_the_conjugated_gamma0_is_symmetric_and_is_w_gamma0_w(make_two_material_bridge):
    """``<u, M v> == <v, M u>`` (what the Chebyshev window assumes), checked as a
    bilinear form, and ``M`` is ``W Gamma0 W`` rather than ``Gamma0`` scaled once.
    """
    bridge = _contrast_bridge(make_two_material_bridge, 100.0, SMALL)
    sens = bridge.mechanical_sensitivity()
    sens.enable_projected_diagonal(form="reference")
    gamma0 = sens.frozen_preconditioner()
    scaling = LocalStiffnessScaling(bridge.sim_data, floor=1.0e-2)
    scaling.refresh()
    u, v, zu, zv, tmp = _out(bridge, 5, SMALL)
    scaled = SymmetricallyScaledPreconditioner(gamma0, scaling.weight, make_field=lambda: tmp)
    _random(u, 11)
    _random(v, 12)
    scaled.apply(zu, u)
    a = float((v.to_numpy() * zu.to_numpy()).sum())
    scaled.apply(zv, v)
    b = float((u.to_numpy() * zv.to_numpy()).sum())
    assert a == pytest.approx(b, rel=1.0e-10)
    w = scaling.weight.to_numpy()[..., None, None]
    gamma0.apply(zv, u)  # plain Gamma0 on u -- not the same map
    assert not np.allclose(zu.to_numpy(), zv.to_numpy())
    tmp.from_numpy(np.ascontiguousarray(w * u.to_numpy()))
    gamma0.apply(zv, tmp)
    assert np.allclose(zu.to_numpy(), w * zv.to_numpy(), rtol=1.0e-12, atol=1.0e-18)


def test_each_weight_refresh_is_six_probes_charged_to_the_cost_measure(
    make_two_material_bridge,
):
    """Setup that does not appear in ``operator_applications`` looks free."""
    bridge = _contrast_bridge(make_two_material_bridge, 10.0, SMALL)
    sens = bridge.mechanical_sensitivity()
    scaling = sens.local_stiffness_scaling(1.0e-2)
    before = sens.operator_applications
    scaling.refresh()
    assert sens.operator_applications - before == 6
    assert scaling.refreshes == 1
    scaling.refresh()
    assert sens.operator_applications - before == 12
    assert scaling.refreshes == 2
    # the bridge hands back the SAME object, and refuses a second floor
    assert sens.local_stiffness_scaling(1.0e-2) is scaling
    with pytest.raises(ValueError, match="floor"):
        sens.local_stiffness_scaling(0.5)


def test_it_refuses_a_floor_outside_its_range(make_two_material_bridge):
    bridge = _contrast_bridge(make_two_material_bridge, 10.0, SMALL)
    for bad in (0.0, -1.0, 1.5):
        with pytest.raises(ValueError, match="floor"):
            LocalStiffnessScaling(bridge.sim_data, floor=bad)
