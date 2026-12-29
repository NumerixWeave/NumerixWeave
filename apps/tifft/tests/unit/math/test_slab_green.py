"""The slab projection and the slab phase operators in one process: against the serial projections, and what it refuses.

The comparison between ranks is in ``tests/integration/domains/test_slab_state_ranks.py``.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
import tifft_slab_state_programs as prog

import tidist
from tifft.domains.slab_state import SlabState
from tifft.Math import cufft_fields
from tifft.Math.cufft_fields import MechanicalFieldProjector
from tifft.Math.cufft_slabs import CufftSlabTransforms
from tifft.Math.distributed_fft import DistributedFFT
from tifft.Math.host_slabs import HostFieldSlabTransforms
from tifft.Math.slab_green import SlabGreenProjector
from tifft.Math.slab_phase import SlabPhaseOperator
from tifft.Operators.DisplacementElastic import isotropic_pattern2
from tifft.PreCond import SlabElasticGreenPreconditioner, SlabGreenJacobiPreconditioner
from tifft.Sim_managers.wiring.energy_mechanical_projector import SymmetricCompatibleProjector
from tifft.Sim_managers.wiring.reference_green import (
    ReferenceGreenPreconditioner,
    SlabReferenceGreenPreconditioner,
)


@pytest.fixture
def cuda(require_cufft):
    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False, fast_math=False)
    if cufft_fields._engine_device_buffer() is None:
        pytest.skip("this Taichi build does not report field addresses")


@pytest.mark.gpu
@pytest.mark.parametrize("formulation", ["small_strain", "finite_strain"])
@pytest.mark.parametrize(
    ("dims", "freq", "nyquist"),
    [((7, 5, 9), "Standard", "component"), ((8, 6, 4), "Rotated", "native")],
)
def test_one_rank_equals_the_nine_channel_cufft_projection(
    cuda, tmp_path, dims, freq, nyquist, formulation
):
    options = {"formulation": formulation, "freq": freq, "nyquist": nyquist}
    materials = [prog.material(slot) for slot in range(4)]
    ctx = tidist.serial_context()
    local = prog.simulation(ctx, dims, materials, tmp_path, slab=SlabState(ctx, dims), **options)
    serial = prog.simulation(ctx, dims, materials, tmp_path, **options)
    fft = DistributedFFT(ctx, dims, channels=3, transforms=CufftSlabTransforms, check=True)
    local.enable_mechanical_field_fft(fft)
    nine = MechanicalFieldProjector(serial)
    tensor = np.random.default_rng(2).standard_normal((*dims, 3, 3))
    vector, out = (ti.Matrix.field(3, 3, ti.f64, shape=dims) for _ in range(2))
    try:
        vector.from_numpy(tensor)
        nine.apply_green_field(out, vector)
        want = out.to_numpy()
        for _ in range(2):  # the second pass reads storages that the first left undefined
            out.fill(np.nan)
            local.project_mechanical_fields(out, vector)
            assert prog.relative(out.to_numpy(), want) < 1e-10
    finally:
        nine.close()
        local.close_mechanical_field_fft()
        fft.close()


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("dims", "freq", "nyquist"),
    [((7, 5, 9), "FD", "native"), ((8, 6, 4), "Rotated", "native"), ((6, 5, 4), "FD", "plane")],
)
def test_one_rank_equals_the_nine_channel_cufft_projections_that_mix_rows(
    cuda, tmp_path, dims, freq, nyquist
):
    options = {"freq": freq, "nyquist": nyquist}
    materials = [prog.material(slot) for slot in range(4)]
    ctx = tidist.serial_context()
    local = prog.simulation(ctx, dims, materials, tmp_path, slab=SlabState(ctx, dims), **options)
    serial = prog.simulation(ctx, dims, materials, tmp_path, **options)
    fft = DistributedFFT(ctx, dims, channels=3, transforms=CufftSlabTransforms, check=True)
    local.enable_mechanical_field_fft(fft)
    nine = MechanicalFieldProjector(serial)
    medium = {"reference": (7.0, 3.0)}
    whole = ReferenceGreenPreconditioner(serial, **medium)
    cut = SlabReferenceGreenPreconditioner(local, **medium)
    whole.assemble()
    cut.assemble()
    symmetric = SymmetricCompatibleProjector(serial)
    actions = [
        (lambda y, x: nine.apply_reference(y, x, whole), cut.apply),
        (
            lambda y, x: nine.apply_compatible(y, x, symmetric),
            SymmetricCompatibleProjector(local).project,
        ),
    ]
    vector, out = (ti.Matrix.field(3, 3, ti.f64, shape=dims) for _ in range(2))
    random = np.random.default_rng(2).standard_normal((*dims, 3, 3))
    try:
        for tensor in (random, prog.oblique_shear(dims)):
            for serially, on_slabs in actions:
                vector.from_numpy(tensor)
                serially(out, vector)
                want = out.to_numpy()
                out.fill(np.nan)
                on_slabs(out, vector)
                assert prog.relative(out.to_numpy(), want) < 1e-10
                on_slabs(vector, vector)
                assert prog.relative(vector.to_numpy(), want) < 1e-10
    finally:
        nine.close()
        local.close_mechanical_field_fft()
        fft.close()


@pytest.mark.gpu
@pytest.mark.parametrize("dims", [(8, 6, 4), (7, 5, 9)])
def test_the_displacement_preconditioners_behind_cufft_equal_the_serial_ones(cuda, dims):
    errors, *_ = prog.displacement(tidist.serial_context(), dims, "cufft")
    assert max(errors.values()) < 1e-10, errors


@pytest.mark.gpu
@pytest.mark.parametrize("assembly", ["het", "hom"])
@pytest.mark.parametrize("dims", [(8, 6, 4), (7, 5, 9)])
def test_the_phase_operators_behind_cufft_equal_the_serial_ones(cuda, tmp_path, dims, assembly):
    ctx = tidist.serial_context()
    errors, *_ = prog.phase(ctx, dims, str(tmp_path), {}, assembly, "cufft")
    assert max(errors.values()) < 1e-10, errors


@pytest.mark.parametrize("assembly", ["het", "hom"])
def test_one_rank_on_the_host_equals_the_serial_phase_operators(tmp_path, assembly):
    ctx = tidist.serial_context()
    errors, wrong, _ = prog.phase(ctx, (4, 5, 4), str(tmp_path), {}, assembly)
    assert max(errors.values()) < 1e-10, errors
    assert wrong["dropped flux"] > 1e-2


def test_the_phase_operators_refuse_other_fields(tmp_path):
    dims = (4, 5, 6)
    ctx = tidist.serial_context()
    sd = prog.simulation(
        ctx, dims, [prog.material(s, damage=True) for s in range(4)], tmp_path,
        slab=SlabState(ctx, dims), freq="Standard",
    )  # fmt: skip
    fft = DistributedFFT(ctx, dims, channels=3, transforms=HostFieldSlabTransforms)
    operator = SlabPhaseOperator(sd, fft)
    good = ti.field(ti.f64, shape=dims)
    for bad in (
        ti.field(ti.f64, shape=(5, 5, 6)),
        ti.field(ti.f32, shape=dims),
        ti.Vector.field(3, ti.f64, shape=dims),
    ):
        for call in (
            operator.phase_laplacian,
            operator.phase_gradient,
            lambda f: operator.phase_gradient_form(f, good),
            lambda f: operator.phase_gradient_diagonal(f, good),
        ):
            with pytest.raises(ValueError, match="scalar fields of the slab's extents"):
                call(bad)
    assert operator.calls == 0
    operator.phase_laplacian(good)  # the refusals left the transform usable
    operator.close()
    other = DistributedFFT(ctx, dims, channels=1, transforms=HostFieldSlabTransforms)
    with pytest.raises(ValueError, match="the transform has 1"):
        SlabPhaseOperator(sd, other)


def test_one_rank_on_the_host_equals_the_serial_actions_that_mix_rows(tmp_path):
    options = {"freq": "FD", "nyquist": "component"}
    ctx = tidist.serial_context()
    errors, coupling, *_ = prog.mixed_rows(ctx, (4, 5, 6), str(tmp_path), options)
    assert max(errors.values()) < 1e-10, errors
    assert min(coupling.values()) > 0.05


def test_one_rank_on_the_host_equals_the_serial_displacement_preconditioners():
    errors, *_ = prog.displacement(tidist.serial_context(), (4, 6, 4))
    assert max(errors.values()) < 1e-10, errors


def test_the_reference_of_the_whole_grid_needs_slab_state(tmp_path):
    dims = (4, 5, 6)
    sd = prog.simulation(
        tidist.serial_context(), dims, [prog.material(s) for s in range(4)], tmp_path,
        freq="Standard",
    )  # fmt: skip
    with pytest.raises(ValueError, match="needs a state on x slabs"):
        SlabReferenceGreenPreconditioner(sd)


def test_one_rank_on_the_host_equals_the_serial_actions(tmp_path):
    options = {"formulation": "small_strain", "freq": "Rotated", "nyquist": "plane"}
    ctx = tidist.serial_context()
    errors, transposed, *_ = prog.projection(ctx, (4, 5, 6), str(tmp_path), options)
    assert max(errors.values()) < 1e-10, errors
    assert transposed > 1e-3


def test_fields_of_the_whole_grid_are_refused(tmp_path):
    dims = (4, 5, 6)
    ctx = tidist.serial_context()
    sd = prog.simulation(
        ctx, dims, [prog.material(s) for s in range(4)], tmp_path, slab=SlabState(ctx, dims),
        freq="Standard",
    )  # fmt: skip
    fft = DistributedFFT(ctx, dims, channels=3, transforms=HostFieldSlabTransforms)
    projector = SlabGreenProjector(sd, fft)
    good = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    for bad in (
        ti.Matrix.field(3, 3, ti.f64, shape=(5, 5, 6)),
        ti.Matrix.field(3, 3, ti.f32, shape=dims),
    ):
        with pytest.raises(ValueError, match="fields of the slab's extents"):
            projector.apply_green_field(good, bad)
    other = DistributedFFT(ctx, (5, 5, 6), channels=3, transforms=HostFieldSlabTransforms)
    with pytest.raises(ValueError, match="the transform has 3"):
        SlabGreenProjector(sd, other)
    with pytest.raises(ValueError, match="needed on x slabs"):
        sd.enable_mechanical_field_fft()


def test_the_displacement_preconditioners_refuse_fields_of_another_extent():
    dims = (4, 6, 4)
    ctx = tidist.serial_context()
    fft = DistributedFFT(ctx, dims, channels=3, transforms=HostFieldSlabTransforms)
    green = SlabElasticGreenPreconditioner(
        SlabState(ctx, dims), fft, prog.SPACING, isotropic_pattern2(7.0, 3.0)
    )
    jacobi = SlabGreenJacobiPreconditioner(green)
    jacobi.set_diagonal(np.ones((*dims, 3)))
    good = ti.Vector.field(3, ti.f64, shape=dims)
    good.fill(1.0)
    for bad in (
        ti.Vector.field(3, ti.f64, shape=(8, 6, 4)),
        ti.Vector.field(3, ti.f32, shape=dims),
    ):
        for preconditioner in (green, jacobi):
            for z, r in ((good, bad), (bad, good)):
                with pytest.raises(ValueError, match="fields of the slab's extents"):
                    preconditioner.apply(z, r)
    assert (good.to_numpy() == 1.0).all()
    assert green.apply_calls == jacobi.apply_calls == 0
    jacobi.apply(good, good)  # the refusals left the transform usable
    assert green.apply_calls == jacobi.apply_calls == 1


def test_the_serial_cufft_projection_refuses_slab_state():
    with pytest.raises(NotImplementedError, match="not available on x slabs"):
        MechanicalFieldProjector(SimpleNamespace(slab=object(), dims=(4, 4, 4)))
