"""Rank programs of the slab state and projection tests; run by ``tidist.testing.run_ranks``.

Every rank builds the serial objects of the whole grid as well and compares its own part.
"""

# No `from __future__ import annotations`: Taichi reads kernel annotations at runtime.

from pathlib import Path

import numpy as np
import taichi as ti
import torch

from tifft.domains.slab_state import SlabState, SlabStateError
from tifft.Math.distributed_fft import DistributedFFT, NumpySlabTransforms
from tifft.Math.host_slabs import HostFieldSlabTransforms
from tifft.Math.slab_green import SlabGreenProjector
from tifft.Operators.GOps import GOps
from tifft.Operators.spectral_modes import SpectralModes
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    MaterialConfig,
    PFModelParams,
    PFParams,
)
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.SimManager.SimData import SimData

SPACING = (0.5, 0.4, 0.3)
"""Different on every axis, so that exchanged axes change the symbol."""


def material(slot, *, damage=False):
    """An elastic material; with ``damage`` it has its own fracture energy and length."""
    pf = None
    if damage:
        params = PFParams(Gc=1.0 + slot, ell=0.5 + 0.1 * slot, xi=0.0, a1=1.0, a2=0.0)
        pf = PFModelParams(pf_type="spall", params=params)
    elastic = BulkShearElasticParams(K=10.0 + 7.0 * slot, G=4.0 + 5.0 * slot)
    return MaterialConfig(id=slot, type="Elastic", Elastic=elastic, PF_model=pf)


def phases(dims):
    """Materials 0 and 1 mixed everywhere, 2 in the last x plane only, 3 nowhere."""
    ids = np.random.default_rng(1).integers(0, 2, size=dims).astype(np.int32)
    ids[-1, 0] = 2
    return ids


def relative(got, want, scale=None):
    """Largest difference relative to ``scale``; infinite where a value is not finite."""
    scale = np.abs(want).max() if scale is None else scale
    error = float(np.abs(got - want).max() / (scale or 1.0))
    return error if np.isfinite(error) else float("inf")


def simulation(ctx, dims, materials, folder, *, slab=None, **gops):
    """The state of the whole grid, or of this rank's slab."""
    dtype = gops.setdefault("default_fp", ti.f64)
    operators = GOps(dims, len(materials), SPACING, **gops)
    formulation = operators.formulation
    laws = MaterialFactory.create(materials, ti_type=dtype, formulation=formulation)

    def build(manager, **options):
        return SimData(
            steps=1,
            dx=SPACING[0],
            ndim=3,
            dims=dims,
            Solver="Basic",
            domain_manager=manager,
            materials=laws,
            GOps=operators,
            output_folder=f"{folder}/rank{ctx.rank}",
            default_fp=dtype,
            torch_device="cpu",
            **options,
        )

    if slab is not None:
        manager = slab.domain_manager(phases(dims), materials, dtype)
        return slab.build("the state", lambda: build(manager, slab=slab))
    from tifft.domains import MaterialDomainManager

    manager = MaterialDomainManager(phases(dims), materials, dtype)
    manager.build_domains()
    manager.build_pff_dof_map()
    manager.build_plastic_dof_map()
    return build(manager)


# -- symbols ----------------------------------------------------------------------------------


@ti.data_oriented
class _PhaseSymbol:
    def __init__(self, gops, modes):
        self.gops = gops
        self.modes = modes

    @ti.kernel
    def fill(self, real: ti.template(), imag: ti.template()):
        for I in ti.grouped(real):
            x, y, z = self.modes.mode(I[0], I[1], I[2])
            re, im = self.gops.phase_frequency(x, y, z)
            real[I] = re
            imag[I] = im


def symbols(ctx, dims, schemes):
    """Mechanical and phase symbols of the slab against slices of the serial ones.

    Per scheme: the largest error, the number of modes that are null on one side only, the
    number of zero modes at the storage index 0, and the error when the storage index is taken
    for the mode.
    """
    slab = SlabState(ctx, dims)
    begin, end = slab.geometry.y_range
    nh = slab.geometry.nh

    def own(field):
        return field.to_numpy()[:, begin:end, :nh].transpose(1, 2, 0, 3)

    whole = [ti.Vector.field(4, ti.f64, shape=dims) for _ in range(2)]
    local = [ti.Vector.field(4, ti.f64, shape=slab.spectral_dims) for _ in range(2)]
    whole_phase = [ti.Vector.field(3, ti.f64, shape=dims) for _ in range(2)]
    local_phase = [ti.Vector.field(3, ti.f64, shape=slab.spectral_dims) for _ in range(2)]
    results = {}
    for freq, phase, nyquist in schemes:
        gops = GOps(dims, 1, SPACING, freq=freq, Lap_freq=phase, nyquist=nyquist)
        gops.fill_Xi(*whole)
        gops.fill_Xi_modes(*local, slab.modes)
        want = [own(f) for f in whole]
        got = [f.to_numpy() for f in local]
        # The four entries have different units, so each is compared at its own scale.
        scales = [[np.abs(f.to_numpy()[..., c]).max() for c in range(4)] for f in whole]
        error = max(
            relative(got[p][..., c], want[p][..., c], scales[p][c])
            for p in range(2)
            for c in range(4)
        )
        null = int(((got[0][..., 3] == 0) != (want[0][..., 3] == 0)).sum())
        origin = [f[0, 0, 0] for f in got]
        dc = bool(all((v == 0).all() for v in origin))
        _PhaseSymbol(gops, SpectralModes()).fill(*whole_phase)
        _PhaseSymbol(gops, slab.modes).fill(*local_phase)
        for w, l in zip(whole_phase, local_phase, strict=True):
            error = max(error, relative(l.to_numpy(), own(w), np.abs(w.to_numpy()).max()))
        gops.fill_Xi(*local)
        wrong = relative(local[0].to_numpy()[..., 3], want[0][..., 3], scales[0][3])
        results[freq, phase, nyquist] = (error, null, dc, wrong)
    return results


# -- state ------------------------------------------------------------------------------------


def _field_bytes(sd):
    """Bytes of the voxel and symbol fields, by name."""
    names = ("Xis", "Xis_imag", "stress", "strain", "b_mech", "Ap_pf", "b_pf", "damage", "History")
    sizes = {name: getattr(sd, name).to_numpy().nbytes for name in names}
    for name in ("mat_id_ti", "phys_id_ti", "orient_id"):
        sizes[name] = getattr(sd.domain_manager, name).to_numpy().nbytes
    return sizes


def _set_damage(serial, local):
    """Different history and damage in every voxel, the same in both states. The history grows along
    x, so that no slab has the mean of the grid."""
    dims = serial.dims
    history = np.random.default_rng(3).random(dims)
    history *= np.linspace(0.2, 1.8, dims[0])[:, None, None]
    damage = 0.5 * np.random.default_rng(4).random(dims)
    width = np.float32 if serial.default_fp == ti.f32 else np.float64
    for sd, part in ((serial, slice(None)), (local, slice(*local.slab.geometry.x_range))):
        dofs = sd.domain_manager.pff_dof_map.voxel_to_dof.to_numpy()
        for field, values in ((sd.History, history), (sd.damage, damage)):
            compact = np.zeros(field.shape[0], dtype=width)
            compact[dofs[dofs >= 0]] = values[part][dofs >= 0]
            field.from_numpy(compact)


def state(ctx, dims, folder):
    """Damage state: sizes, global facts and the reduced coefficients against the serial run."""
    materials = [material(0, damage=True), material(1), material(2, damage=True), material(3)]
    slab = SlabState(ctx, dims)
    options = {"freq": "Standard", "Lap_freq": "Standard"}
    local = simulation(ctx, dims, materials, folder, slab=slab, **options)
    serial = simulation(ctx, dims, materials, folder, **options)
    _set_damage(serial, local)
    errors = {}
    values = []
    for sd in (serial, local):
        sd.get_A_avg()
        sd.get_Coeff_avg()
        values.append(
            {
                "history mean": sd.A_avg[None],
                "mass mean": sd.G_over_L[None],
                "gradient mean": sd.G_times_L[None],
                "bound": sd.compute_pf_lipschitz_bound(),
                "spectral radius": sd._pf_rho_D,
                "residual scale": sd.compute_pf_residual_scale(),
            }
        )
    for name, want in values[0].items():
        errors[name] = abs(values[1][name] - want) / abs(want)
    facts = (local.domain_manager.facts, serial.domain_manager.facts)
    present = [d.mat_id for d in local.domain_manager.domains]
    refused = {}
    for name, call in {
        "the serial FFT": lambda: local.fft.fft3d(None, None),
        "the Torch FFT scratch": lambda: local.Apply_PF_precond(local.b_pf, local.Ap_pf),
        "the SimData output (homogenize)": lambda: local.Output.homogenize(
            0, local.stress, local.strain, local.b_pf
        ),
        "the anisotropic phase-field length": lambda: local.enable_anisotropic_pf_ell(
            ell_axes=(0.5, 0.6, 0.7), ell_ref=0.5
        ),
        "the bulk phase gradient coefficient": lambda: local.set_pf_bulk_gradient_coefficient(
            np.ones(local.dims)
        ),
    }.items():
        try:
            call()
            refused[name] = "no error"
        except NotImplementedError as exc:
            refused[name] = str(exc)
    try:
        local.enable_phase_field_fft()
        refused["no transform"] = "no error"
    except ValueError as exc:
        refused["no transform"] = str(exc)
    return errors, facts, present, (_field_bytes(local), _field_bytes(serial)), refused


# -- projection -------------------------------------------------------------------------------


def _transforms(backend):
    if backend == "numpy":
        return HostFieldSlabTransforms
    from fake_cufft import FakeCufft

    from tifft.Math.cufft_slabs import CufftSlabTransforms

    if backend == "stand-in":
        FakeCufft().install()
    return CufftSlabTransforms


def _serial_projection(sd, tensor):
    sd.res1.copy_(torch.from_numpy(tensor))
    sd.res2.zero_()
    sd.project_stress_perturbation()
    return sd.res1.numpy().copy()


def projection(ctx, dims, folder, options, backend="numpy", dtype="float64"):
    """The mechanical actions of the slab state against the serial ones, slice by slice.

    ``green`` and ``in place``: the projection of a tensor without any symmetry, whose rows and
    columns are all different. ``residual``, ``norm`` and ``tangent``: with the stress of two
    mixed materials and a third one on the last rank only. ``matched``: the same projection
    against the separately written matched operator (small strain, f64). ``transposed``: the
    distance to the result for the transposed input, which must be large.
    """
    ti_type = getattr(ti, {"float64": "f64", "float32": "f32"}[dtype])
    options = {**options, "default_fp": ti_type}
    materials = [material(slot) for slot in range(4)]
    slab = SlabState(ctx, dims)
    local = simulation(ctx, dims, materials, folder, slab=slab, **options)
    serial = simulation(ctx, dims, materials, folder, **options)
    fft = DistributedFFT(
        ctx, dims, channels=3, dtype=dtype, transforms=_transforms(backend), check=True
    )
    local.enable_mechanical_field_fft(fft)
    x = slice(*slab.geometry.x_range)
    rng = np.random.default_rng(7)
    weights = 1.0 + np.arange(9.0).reshape(3, 3)
    tensor = (rng.standard_normal((*dims, 3, 3)) * weights).astype(dtype)
    strain = 0.01 * rng.standard_normal((*dims, 3, 3))
    if local.finite_strain:
        strain += np.eye(3)
    strain = strain.astype(dtype)
    serial.strain.from_numpy(strain)
    local.strain.from_numpy(np.ascontiguousarray(strain[x]))
    vector = ti.Matrix.field(3, 3, ti_type, shape=local.dims)
    out = ti.Matrix.field(3, 3, ti_type, shape=local.dims)
    errors = {}

    want = _serial_projection(serial, tensor)
    scale = np.abs(want).max()
    vector.from_numpy(np.ascontiguousarray(tensor[x]))
    local.project_mechanical_fields(out, vector)
    green = out.to_numpy()
    errors["green"] = relative(green, want[x], scale)
    local.project_mechanical_fields(vector, vector)
    errors["in place"] = relative(vector.to_numpy(), want[x], scale)
    other = _serial_projection(serial, tensor.swapaxes(-1, -2).copy())
    transposed = relative(green, other[x], scale)
    if not local.finite_strain and dtype == "float64":
        from tifft.Operators.matched_green import MatchedGreenOperator
        from tifft.Operators.mechanical_discretization import MechanicalDiscretization

        symbol = MechanicalDiscretization(dims, SPACING, options["freq"], options["nyquist"])
        matched = np.empty_like(tensor)
        MatchedGreenOperator(symbol).apply_G_H_numpy(matched, tensor)
        errors["matched"] = relative(green, matched[x], scale)

    serial.Mech_RHS(capture_stress_norm=True)
    local.Mech_RHS(capture_stress_norm=True)
    want = serial.b_mech.to_numpy()
    errors["residual"] = relative(local.b_mech.to_numpy(), want[x], np.abs(want).max())
    norm = serial._last_mechanical_stress_l2
    errors["norm"] = abs(local._last_mechanical_stress_l2 - norm) / norm

    # Without a field FFT the serial operator takes its operand as an array, not as a field.
    serial.Mech_LHS(torch.from_numpy(tensor.copy()))
    want = serial.res1.numpy()
    vector.from_numpy(np.ascontiguousarray(tensor[x]))
    local.mech_lhs_fields(out, vector)
    errors["tangent"] = relative(out.to_numpy(), want[x], np.abs(want).max())

    counters = fft.counters()
    refused = []
    projector = local._field_projector
    try:
        projector.local_probe_workspace()
    except NotImplementedError as exc:
        refused.append(str(exc))
    local.close_mechanical_field_fft()
    fft.close()
    return errors, transposed, (counters["forward"], counters["inverse"]), refused


def oblique_shear(dims, dtype="float64"):
    """One oblique wave in the 01 entry alone, without its mirror entry.

    Its response fills other rows, so a projection that forgets the coupling of the rows shows.
    """
    x, y, z = np.meshgrid(*(np.arange(n) / n for n in dims), indexing="ij")
    tensor = np.zeros((*dims, 3, 3), dtype=dtype)
    tensor[..., 0, 1] = np.cos(2 * np.pi * (x + y + z) + 0.3)
    return tensor


def mixed_rows(ctx, dims, folder, options, backend="numpy", dtype="float64"):
    """The projections that mix the tensor rows against the serial ones, slice by slice.

    Returns the errors; the size of the rows that the wave of :func:`oblique_shear` does not
    enter, relative to the result; how far the reference medium of this slab alone is from that of
    the grid; and the bits of the reference medium.
    """
    from tifft.Sim_managers.wiring.energy_mechanical_projector import SymmetricCompatibleProjector
    from tifft.Sim_managers.wiring.reference_green import (
        ReferenceGreenPreconditioner,
        SlabReferenceGreenPreconditioner,
    )

    ti_type = getattr(ti, {"float64": "f64", "float32": "f32"}[dtype])
    options = {**options, "formulation": "small_strain", "default_fp": ti_type}
    materials = [material(slot) for slot in range(4)]
    slab = SlabState(ctx, dims)
    local = simulation(ctx, dims, materials, folder, slab=slab, **options)
    serial = simulation(ctx, dims, materials, folder, **options)
    fft = DistributedFFT(
        ctx, dims, channels=3, dtype=dtype, transforms=_transforms(backend), check=True
    )
    local.enable_mechanical_field_fft(fft)
    # The serial probes need the operand buffer that the bridge adds to its state.
    serial._lhs_x_torch = torch.zeros_like(serial.res1)
    references = [
        ReferenceGreenPreconditioner(serial),
        SlabReferenceGreenPreconditioner(local, pin_reference=True),
    ]
    for reference in references:
        reference.assemble()
    compatible = [SymmetricCompatibleProjector(sd) for sd in (serial, local)]
    lame = [np.array(reference.lame) for reference in references]
    errors = {"reference medium": relative(lame[1], lame[0])}

    x = slice(*slab.geometry.x_range)
    ids = phases(dims)
    shear = np.array([4.0, 9.0, 14.0])  # G of materials 0 to 2
    own_shear = abs(shear[ids[x]].mean() - lame[0][1]) / lame[0][1]

    whole = [ti.Matrix.field(3, 3, ti_type, shape=dims) for _ in range(2)]
    part = [ti.Matrix.field(3, 3, ti_type, shape=local.dims) for _ in range(2)]
    rng = np.random.default_rng(11)
    weights = 1.0 + np.arange(9.0).reshape(3, 3)
    inputs = {
        "random": (rng.standard_normal((*dims, 3, 3)) * weights).astype(dtype),
        "wave": oblique_shear(dims, dtype),
    }
    coupling = {}
    actions = {
        "reference": [reference.apply for reference in references],
        "compatible": [projector.project for projector in compatible],
    }
    for action, (serially, on_slabs) in actions.items():
        for name, tensor in inputs.items():
            whole[1].from_numpy(tensor)
            serially(whole[0], whole[1])
            want = whole[0].to_numpy()
            scale = np.abs(want).max()
            part[1].from_numpy(np.ascontiguousarray(tensor[x]))
            on_slabs(part[0], part[1])
            got = part[0].to_numpy()
            errors[action, name] = relative(got, want[x], scale)
            if name == "wave":
                coupling[action] = float(np.abs(want[..., 1:, :]).max() / scale)
            on_slabs(part[1], part[1])
            errors[action, name, "in place"] = relative(part[1].to_numpy(), want[x], scale)
            if action == "compatible":
                on_slabs(part[1], part[0])
                errors["idempotent", name] = relative(part[1].to_numpy(), got, scale)
                errors["symmetric", name] = float(np.abs(got - got.swapaxes(-1, -2)).max() / scale)
                mean = local.Output.homogenize_tensor(part[0])
                errors["zero mean", name] = float(np.abs(mean).max() / scale)
    calls = (references[1].field_apply_calls, fft.counters()["forward"])
    local.close_mechanical_field_fft()
    fft.close()
    return errors, coupling, own_shear, tuple(v.hex() for v in map(float, lame[1])), calls


# -- phase field ------------------------------------------------------------------------------


def _at2(slot, Gc, ell):
    params = PFParams(model="at2_miehe", Gc=Gc, ell=ell)
    elastic = BulkShearElasticParams(K=10.0 + 7.0 * slot, G=4.0 + 5.0 * slot)
    pf = PFModelParams(pf_type="spall", params=params)
    return MaterialConfig(id=slot, type="Elastic", Elastic=elastic, PF_model=pf)


@ti.kernel
def _drop_flux(real: ti.template(), channel: ti.i32):
    for c, x, y, z in real:
        if c == channel:
            real[c, x, y, z] = 0.0


def _phase_operator(sd, assembly):
    """The phase operator as the bridge gives it to the solver."""
    apply = sd.PF_LHS_Hom if assembly == "hom" else sd.PF_LHS_Het

    def apply_A(y, x):
        apply(x)
        y.copy_from(sd.Ap_pf)

    return apply_A


def phase(ctx, dims, folder, options, assembly="het", backend="numpy", dtype="float64"):
    """The spectral phase-field operators of the slab state against the serial ones.

    ``assembly``: ``het`` has two fracture energies and an undamaged material, ``hom`` one energy
    everywhere. The serial side takes the full complex transform. Returns the errors, and the
    distances of results that must be wrong: without one flux component, with the mean mass of this
    slab alone, and (``swapped``) between the derivatives along two axes.
    """
    from tifft.Sim_managers.wiring.history_preconditioner import HistorySpectralPreconditioner
    from tifft.Sim_managers.wiring.phase_diagonal import PhaseFieldJacobi
    from tisolvers.utils.layout import Layout

    ti_type = getattr(ti, {"float64": "f64", "float32": "f32"}[dtype])
    options = {"freq": "Standard", **options, "default_fp": ti_type}
    if assembly == "hom":
        materials = [_at2(slot, 1.3, 0.6) for slot in range(4)]
    else:
        materials = [_at2(0, 1.0, 0.5), material(1), _at2(2, 3.0, 0.7), material(3)]
    slab = SlabState(ctx, dims)
    local = simulation(ctx, dims, materials, folder, slab=slab, **options)
    serial = simulation(ctx, dims, materials, folder, **options)
    _set_damage(serial, local)
    fft = DistributedFFT(
        ctx, dims, channels=3, dtype=dtype, transforms=_transforms(backend), check=True
    )
    local.enable_phase_field_fft(fft, heterogeneous=assembly == "het")
    x = slice(*slab.geometry.x_range)
    whole, whole_out = (ti.field(ti_type, shape=dims) for _ in range(2))
    part, part_out = (ti.field(ti_type, shape=local.dims) for _ in range(2))
    random = np.random.default_rng(23).standard_normal(dims).astype(dtype)
    errors, wrong = {}, {}

    def put(values):
        whole.from_numpy(values)
        part.from_numpy(np.ascontiguousarray(values[x]))

    def compare(name, got, want):
        errors[name] = relative(got, want[x], np.abs(want).max())

    def gradients():
        serial.PF_Grad_Het(whole)
        want = serial.res1.numpy()[..., 0, :].copy()
        rest = float(np.abs(serial.res2.numpy()[..., 0, :]).max() / np.abs(want).max())
        return want, local.phase_gradient_field(part).to_numpy(), rest

    # The derivative of a random field, and of one wave per axis. The wave along y has its mode on
    # another rank than the mean.
    put(random)
    want, gradient, errors["imaginary part of the serial gradient"] = gradients()
    compare("gradient", gradient, want)
    wrong["swapped"] = relative(gradient[..., 0], want[x][..., 1], np.abs(want).max())
    grid = np.meshgrid(*(np.arange(n) for n in dims), indexing="ij")
    for axis, number in enumerate((1, dims[1] // 2 - (dims[1] % 2 == 0), 1)):
        angle = 2 * np.pi * number * grid[axis] / dims[axis] + 0.3
        put(np.cos(angle).astype(dtype))
        want, got, _ = gradients()
        compare(("gradient", axis), got, want)
        if dtype == "float64":
            exact = np.zeros((*dims, 3))
            wave = 2 * np.pi * number / (dims[axis] * SPACING[axis])
            exact[..., axis] = -wave * np.sin(angle)
            for plane in (False, True):
                got = local.standard_phase_gradient_field(part, SPACING, nyquist_plane=plane)
                compare(("standard gradient", axis, plane), got.to_numpy(), exact)

    put(random)
    if dtype == "float64":
        # On a random field the two Nyquist rules differ on an even grid.
        waves = [2 * np.pi * np.fft.fftfreq(n, h) for n, h in zip(dims, SPACING, strict=True)]
        nyquist = [(grid[a] == n // 2) & (n % 2 == 0) for a, n in enumerate(dims)]
        for plane in (False, True):
            want = np.empty((*dims, 3))
            for a in range(3):
                q = np.where(nyquist[a], 0.0, waves[a][grid[a]])
                q = np.where(plane & np.any(nyquist, axis=0), 0.0, q)
                want[..., a] = np.fft.ifftn(1j * q * np.fft.fftn(random)).real
            got = local.standard_phase_gradient_field(part, SPACING, nyquist_plane=plane)
            compare(("standard gradient", "random", plane), got.to_numpy(), want)

    serial.Copy_PF(whole, serial.res1, serial.res2)
    serial.fft.fft3d(serial.res1, serial.res2, component=(0, 0))
    serial.Apply_lap(serial.res1, serial.res2)
    serial.fft.fft3d(serial.res1, serial.res2, inverse=1, component=(0, 0))
    compare(
        "laplacian", local.phase_laplacian_field(part).to_numpy(), serial.res1.numpy()[..., 0, 0]
    )

    # D* k D: the serial action, the energy identity, and both without the flux along z.
    serial.PF_Grad_Form_Het(whole)
    want = serial.res1.numpy()[..., 0, 0].copy()
    operator = local._phase_field_workspace()
    coefficient = local._phase_gradient_coefficient()
    form = local.phase_gradient_form_field(part).to_numpy()
    compare("form", form, want)
    energy, pairing = slab.sum(
        float((coefficient.to_numpy()[..., None] * gradient.astype(float) ** 2).sum()),
        float((random[x].astype(float) * form).sum()),
    )
    errors["energy identity"] = abs(pairing - energy) / energy
    weigh = operator._weigh_flux

    def without_z(real, *args):
        weigh(real, *args)
        _drop_flux(real, 2)

    operator._weigh_flux = without_z
    dropped = local.phase_gradient_form_field(part).to_numpy()
    del operator._weigh_flux
    wrong["dropped flux"] = relative(dropped, want[x], np.abs(want).max())
    (pairing,) = slab.sum(float((random[x].astype(float) * dropped).sum()))
    wrong["energy without the flux"] = abs(pairing - energy) / energy

    apply_whole, apply_part = (_phase_operator(sd, assembly) for sd in (serial, local))
    apply_whole(whole_out, whole)
    apply_part(part_out, part)
    compare("operator", part_out.to_numpy(), whole_out.to_numpy())

    # The spectral inverses, with the mean mass and the mean coefficient of the grid.
    inverses = [
        HistorySpectralPreconditioner(sd, prototype)
        for sd, prototype in ((serial, whole), (local, part))
    ]
    inverses[0].prepare(apply_whole)
    inverses[1].prepare(apply_part)
    mass = [float(inverse.reference_mass[None]) for inverse in inverses]
    errors["mean mass"] = abs(mass[1] - mass[0]) / mass[0]
    wrong["own mean mass"] = abs(float(inverses[1].mass.to_numpy().mean()) - mass[0]) / mass[0]
    inverses[0].apply(whole_out, whole)
    inverses[1].apply(part_out, part)
    compare("history inverse", part_out.to_numpy(), whole_out.to_numpy())
    serial.Apply_PF_precond(whole, whole_out)
    local.Apply_PF_precond(part, part_out)
    compare("floored inverse", part_out.to_numpy(), whole_out.to_numpy())

    # The diagonal against the serial assembly and against the serial operator on unit vectors.
    layouts = [Layout(ndim=3, dims=sd.dims, kind="scalar") for sd in (serial, local)]
    serially = PhaseFieldJacobi(serial, whole, assembly, layouts[0])
    on_slabs = PhaseFieldJacobi(local, part, assembly, layouts[1])
    serially.prepare(apply_whole)
    on_slabs.prepare(apply_part)
    diagonal = on_slabs.diag_field.to_numpy()
    compare("diagonal", diagonal, serially.diag_field.to_numpy())
    if np.prod(dims) <= 100:
        probed = np.zeros(dims)
        for index in np.ndindex(*dims):
            whole.fill(0.0)
            whole[index] = 1.0
            apply_whole(whole_out, whole)
            probed[index] = whole_out[index]
        # The operator is zero at voxels without damage, where the diagonal is never used.
        damaged = probed != 0.0
        assert damaged.any()
        diagonal = np.where(damaged[x], diagonal, 0.0)
        compare("probed diagonal", diagonal, probed)
    held = float(on_slabs.delta.to_numpy().sum())
    local.close_phase_field_fft()
    fft.close()
    return errors, wrong, (mass[1].hex(), held)


# -- displacement ------------------------------------------------------------------------------


def displacement(ctx, dims, backend="numpy", dtype="float64"):
    """The displacement Green preconditioners against the serial ones, slice by slice.

    The stiffness is anisotropic, softer at one end of the grid, and damaged more at the other.
    The Green-Jacobi part needs even extents, because the serial class finds its diagonal by a
    parity colouring. Returns the errors, the distance to the result for a reference from this
    slab alone, and the distance that removing the mean of this slab alone would make.
    """
    from tifft.Math.fft_pytorch import FFT3D_PyTorch
    from tifft.Operators.DisplacementElastic import DisplacementElasticJFFT
    from tifft.PreCond import (
        DamageAwareJFFTPreconditioner,
        HomogeneousElasticGreenPreconditioner,
        SlabElasticGreenPreconditioner,
        SlabGreenJacobiPreconditioner,
    )
    from tisolvers.utils.layout import Layout

    ti_type = getattr(ti, {"float64": "f64", "float32": "f32"}[dtype])
    torch_type = getattr(torch, dtype)
    slab = SlabState(ctx, dims)
    x = slice(*slab.geometry.x_range)
    fft = DistributedFFT(
        ctx, dims, channels=3, dtype=dtype, transforms=_transforms(backend), check=True
    )
    rng = np.random.default_rng(13)
    root = np.eye(6) + 0.3 * rng.standard_normal((6, 6))
    pattern1 = root @ root.T
    # Exactly symmetric, so that it stays so in single precision.
    pattern1 = 2.5 * (pattern1 + pattern1.T)
    pattern2 = pattern1 * np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    graded = np.linspace(1.0, 4.0, dims[0])[:, None, None] * (1.0 + 0.2 * rng.random(dims))
    # A second, diagonal tensor makes the mean another tensor on every slab, not only a multiple.
    second = np.diag([3.0, 7.0, 2.0, 4.0, 9.0, 5.0])
    stiffness = graded[..., None, None] * pattern2 + (5.0 - graded)[..., None, None] * second
    damage = np.linspace(1.0, 0.2, dims[0])[:, None, None] * (0.6 + 0.4 * rng.random(dims))
    operator = DisplacementElasticJFFT(
        dims,
        SPACING,
        stiffness,
        FFT3D_PyTorch(dims, device="cpu", dtype=torch_type),
        dtype=ti_type,
        damage_scale=damage,
    )
    layout = Layout(ndim=3, dims=dims, kind="vector", vec_dim=3)
    source = (rng.standard_normal((*dims, 3)) * np.array([1.0, 2.0, 5.0])).astype(dtype)
    source += np.linspace(-1.0, 1.0, dims[0], dtype=dtype)[:, None, None, None]
    fields = [ti.Vector.field(3, ti_type, shape=slab.local_dims) for _ in range(2)]

    def serially(preconditioner):
        out = torch.empty(source.shape, dtype=torch_type)
        preconditioner.apply_tensor(out, torch.from_numpy(source))
        return out.numpy()

    def on_slabs(preconditioner, *, in_place=False):
        fields[1].from_numpy(np.ascontiguousarray(source[x]))
        out = fields[1] if in_place else fields[0]
        preconditioner.apply(out, fields[1])
        return out.to_numpy()

    errors = {}
    greens = {}
    for mode, scale in (("damaged_mean", damage[x]), ("intact_mean", None)):
        given = None
        if dtype == "float32":  # a mean in single precision fails the serial symmetry check
            weight = damage if mode == "damaged_mean" else np.ones(dims)
            given = np.einsum("xyz,xyzij->ij", weight, stiffness) / np.prod(dims)
        green = HomogeneousElasticGreenPreconditioner.from_operator(
            layout, operator, reference_mode=mode, C_ref_p2=given
        )
        mine = SlabElasticGreenPreconditioner.from_stiffness(
            slab, fft, SPACING, stiffness[x], damage_scale=scale
        )
        greens[mode] = (green, mine)
        want = serially(green)
        errors[mode, "reference"] = relative(mine.reference_p2, green.reference_p2)
        errors[mode] = relative(on_slabs(mine), want[x], np.abs(want).max())
        errors[mode, "in place"] = relative(
            on_slabs(mine, in_place=True), want[x], np.abs(want).max()
        )
    green, mine = greens["intact_mean"]
    own = HomogeneousElasticGreenPreconditioner(
        layout, operator, C_ref_p2=stiffness[x].mean(axis=(0, 1, 2))
    )
    want = serially(green)
    own_reference = relative(serially(own)[x], want[x], np.abs(want).max())

    own_mean = None
    if all(n % 2 == 0 for n in dims):
        jacobi = DamageAwareJFFTPreconditioner(layout, operator, green)
        jacobi.assemble()
        slabs = SlabGreenJacobiPreconditioner(mine)
        diagonal = jacobi.diagonal.numpy()
        slabs.set_diagonal(diagonal[x])
        want = serially(jacobi)
        scale = np.abs(want).max()
        errors["jacobi"] = relative(on_slabs(slabs), want[x], scale)
        errors["jacobi", "in place"] = relative(on_slabs(slabs, in_place=True), want[x], scale)
        errors["floor"] = abs(slabs.floor_value - jacobi.floor_value) / jacobi.floor_value
        own_mean = float(np.abs(want[x].mean(axis=(0, 1, 2))).max() / scale)
        # A floor above part of the entries is counted over all slabs.
        limits = {"diag_floor_relative": 0.5}
        jacobi = DamageAwareJFFTPreconditioner(layout, operator, green, **limits)
        jacobi.assemble()
        floored = SlabGreenJacobiPreconditioner(mine, **limits)
        floored.set_diagonal(diagonal[x])
        want = serially(jacobi)
        errors["floored"] = relative(on_slabs(floored), want[x], np.abs(want).max())
        errors["floored entries"] = abs(floored.floored_entries - jacobi.floored_entries)
        for preconditioner in (slabs, floored):
            preconditioner.close()
    for _, mine in greens.values():
        mine.close()
    fft.close()
    return errors, own_reference, own_mean


def displacement_refusals(ctx, dims):
    """What the displacement preconditioners refuse on this rank, whether each refused rebuild
    left the operator and its reference as they were, and whether an accepted one changed them."""
    from tifft.Operators.DisplacementElastic import isotropic_pattern2
    from tifft.PreCond import SlabElasticGreenPreconditioner, SlabGreenJacobiPreconditioner

    slab = SlabState(ctx, dims)
    fft = DistributedFFT(ctx, dims, channels=3, transforms=HostFieldSlabTransforms)
    narrow = DistributedFFT(ctx, dims, channels=1, transforms=HostFieldSlabTransforms)
    good = isotropic_pattern2(7.0, 3.0)
    green = SlabElasticGreenPreconditioner(slab, fft, SPACING, good)
    jacobi = SlabGreenJacobiPreconditioner(green)
    diagonal = np.ones((*slab.local_dims, 3))
    broken = diagonal.copy()
    if ctx.rank == 1:
        broken[0, 0, 0, 0] = np.nan
    negative = diagonal.copy()
    if ctx.rank == 1:
        negative[0, 0, 0, 1] = -1.0
    field = ti.Vector.field(3, ti.f64, shape=slab.local_dims)
    source = np.random.default_rng(17).standard_normal((*slab.local_dims, 3))
    result = ti.Vector.field(3, ti.f64, shape=slab.local_dims)

    def operator():
        field.from_numpy(source)
        green.apply(result, field)
        return result.to_numpy().tobytes(), green.reference_p2.tobytes()

    calls = {
        "rebuild with own reference": lambda: green.rebuild((2.0 + ctx.rank) * good),
        "rebuild fails on one rank": lambda: green.rebuild(-good if ctx.rank == 1 else 2.0 * good),
        "own reference": lambda: SlabElasticGreenPreconditioner(
            slab, fft, SPACING, (1.0 + ctx.rank) * good
        ),
        "not positive definite": lambda: green.rebuild(-good),
        "channels": lambda: SlabElasticGreenPreconditioner(slab, narrow, SPACING, good),
        "no diagonal": lambda: jacobi.apply(field, field),
        "nan": lambda: jacobi.set_diagonal(broken),
        "negative": lambda: jacobi.set_diagonal(negative),
        "shape": lambda: jacobi.set_diagonal(diagonal[: 1 + ctx.rank]),
    }
    before = operator()
    outcomes, kept = {}, {}
    for name, call in calls.items():
        try:
            call()
            outcomes[name] = "no error"
        except (RuntimeError, ValueError) as exc:
            outcomes[name] = f"{type(exc).__name__}: {exc}"
        if name.startswith("rebuild"):
            kept[name] = operator() == before
    green.rebuild(2.0 * good)
    changed = [new != old for new, old in zip(operator(), before, strict=True)]
    return outcomes, kept, changed


def whole_grid_on_one_rank(ctx, dims, folder):
    """Rank 1 gives the Green-Jacobi preconditioner a residual of the whole grid."""
    from tifft.Operators.DisplacementElastic import isotropic_pattern2
    from tifft.PreCond import SlabElasticGreenPreconditioner, SlabGreenJacobiPreconditioner

    slab = SlabState(ctx, dims)
    fft = DistributedFFT(ctx, dims, channels=3, transforms=HostFieldSlabTransforms)
    green = SlabElasticGreenPreconditioner(slab, fft, SPACING, isotropic_pattern2(7.0, 3.0))
    jacobi = SlabGreenJacobiPreconditioner(green)
    jacobi.set_diagonal(np.ones((*slab.local_dims, 3)))
    good, whole = (ti.Vector.field(3, ti.f64, shape=n) for n in (slab.local_dims, dims))
    jacobi.apply(good, good)
    Path(folder, f"rank{ctx.rank}-good").touch()
    jacobi.apply(good, whole if ctx.rank == 1 else good)
    Path(folder, f"rank{ctx.rank}-whole").touch()


# -- agreement --------------------------------------------------------------------------------


def one_rank_differs(ctx, dims, folder):
    """Problems of rank 1 alone; the messages every rank gets, and a working build after them."""
    slab = SlabState(ctx, dims)
    messages = []

    def attempt(call):
        try:
            call()
            messages.append("no error")
        except SlabStateError as exc:
            messages.append(str(exc))

    ids = phases(dims)
    if ctx.rank == 1:
        ids[0, 0, 0] = 1 - ids[0, 0, 0]
    attempt(lambda: slab.domain_manager(ids, [material(s) for s in range(4)], ti.f64))

    def failing():
        if ctx.rank == 1:
            raise MemoryError("no room for the state")
        return object()

    attempt(lambda: slab.build("the state", failing))
    options = {"freq": "Standard", "nyquist": "component"}
    materials = [material(s) for s in range(4)]
    sd = simulation(ctx, dims, materials, folder, slab=slab, **options)
    for channels, transforms in ((1, HostFieldSlabTransforms), (3, NumpySlabTransforms)):
        fft = DistributedFFT(ctx, dims, channels=channels, transforms=transforms)
        attempt(lambda fft=fft: sd.enable_mechanical_field_fft(fft))
        fft.close()
    fft = DistributedFFT(ctx, dims, channels=3, transforms=HostFieldSlabTransforms)
    sd.enable_mechanical_field_fft(fft)
    usable = isinstance(sd._field_projector, SlabGreenProjector)
    try:
        SlabState(ctx, (ctx.size - 1, 8, 8))
        messages.append("no error")
    except SlabStateError as exc:
        messages.append(str(exc))
    return messages, usable
