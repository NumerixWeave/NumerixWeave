"""The phase-field operator on SimData: homogeneous/heterogeneous assembly parity,
the gradient/divergence pair, the history-preconditioner inverse, and the
periodicity and identity of the primary (spectral) damage operator.

``tifft`` ships two phase-gradient implementations: the global spectral
``D* diag(k0) D`` assembled by ``SimData.PF_LHS_Het`` / ``PF_LHS_Hom`` (the
primary damage channel) and the restricted compact seven-point
``tifft.Operators.compact_fd_neumann`` (the fiber-rupture channels). The
identity tests pin which is which, the second one numerically. The periodicity
tests establish position independence only, not that periodic boundaries are
the physically right model.
"""

import numpy as np
import pf_operator_simdata as pfs
import pytest
import taichi as ti
import torch

from tifft.domains import MaterialDomainManager
from tifft.domains.material_domain_manager import PHYS_PFF
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    MaterialConfig,
    PFModelParams,
    PFParams,
)
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.Sim_managers.wiring.history_preconditioner import HistorySpectralPreconditioner
from tifft.SimManager.SimData import SimData

ANISO = (0.25, 0.25, 0.89)


def _rotated_simdata(configs, phases=None, spacing=ANISO):
    if phases is None:
        phases = np.zeros(pfs.DIMS, dtype=np.int32)
    manager = pfs.build_manager(phases, configs)
    sim = pfs.make_simdata(
        manager, MaterialFactory.create(configs), mechanical_frequency="Rotated", spacing=spacing
    )
    return manager, sim


def test_homogeneous_and_heterogeneous_paths_match_for_uniform_q() -> None:
    _, sim = _rotated_simdata([pfs.make_pff_material(0, pf_type="spall", Gc=1.7, ell=0.6)])
    sim.damage.fill(0.2)
    sim.History.fill(0.7)
    field = np.random.default_rng(731).standard_normal(pfs.DIMS)

    sim.b_pf.from_numpy(field)
    sim.PF_LHS_Hom(sim.b_pf)
    ti.sync()
    hom = sim.Ap_pf.to_numpy().copy()
    sim.b_pf.from_numpy(field)
    sim.PF_LHS_Het(sim.b_pf)
    ti.sync()
    np.testing.assert_allclose(sim.Ap_pf.to_numpy(), hom, rtol=1e-10, atol=2e-6)


def test_nonconstant_heterogeneous_gradient_operator_has_positive_energy() -> None:
    """``<x, D* Q D x> = <Dx, Q Dx> > 0`` on a two-material grid with rotated mechanics."""
    dims = pfs.DIMS
    configs = [
        pfs.make_pff_material(0, pf_type="spall", Gc=1.0, ell=0.4),
        pfs.make_pff_material(1, pf_type="asb", Gc=2.5, ell=0.7),
    ]
    phases = np.zeros(dims, dtype=np.int32)
    phases[dims[0] // 2 :, :, :] = 1
    manager, sim = _rotated_simdata(configs, phases)
    assert all(domain.pf_assembly == "het" for domain in manager.domains)

    indices = np.indices(dims, dtype=np.float64)
    field = (
        np.cos(2.0 * np.pi * indices[0] / dims[0])
        + 0.35 * np.sin(2.0 * np.pi * indices[1] / dims[1])
        + 0.2 * np.cos(2.0 * np.pi * indices[2] / dims[2])
    )
    sim.b_pf.from_numpy(np.ascontiguousarray(field))

    sim.Copy_PF(sim.b_pf, sim.res1, sim.res2)
    sim.fft.fft3d(sim.res1, sim.res2, component=(0, 0))
    sim.Apply_grad(sim.res1, sim.res2)
    for component in range(3):
        sim.fft.fft3d(sim.res1, sim.res2, inverse=1, component=(0, component))
    ti.sync()

    grad_real = sim.res1.detach().cpu().numpy()[..., 0, :3].copy()
    grad_imag = sim.res2.detach().cpu().numpy()[..., 0, :3].copy()
    c_alpha = manager.c_alpha_by_mat.to_numpy()
    q_field = np.where(phases == 0, 2.0 * 1.0 * 0.4 / c_alpha[0], 2.0 * 2.5 * 0.7 / c_alpha[1])
    gradient_energy = float(np.sum(q_field[..., None] * (grad_real**2 + grad_imag**2)))

    sim.Mult_Q(sim.res1, sim.res2)
    for component in range(3):
        sim.fft.fft3d(sim.res1, sim.res2, component=(0, component))
    sim.Apply_div(sim.res1, sim.res2)
    sim.fft.fft3d(sim.res1, sim.res2, inverse=1, component=(0, 0))
    ti.sync()

    operator_energy = float(np.sum(field * sim.res1.detach().cpu().numpy()[..., 0, 0]))
    assert np.isfinite(operator_energy)
    assert operator_energy > 0.0
    assert operator_energy == pytest.approx(gradient_energy, rel=1e-10, abs=1e-8)


def test_apply_pf_gradient_and_divergence_are_negative_adjoint_pair() -> None:
    """``<D u, v> = <u, D* v>`` on complex Fourier coefficients, rotated mechanics."""
    dims = pfs.DIMS
    _, sim = _rotated_simdata([pfs.make_pff_material(0, pf_type="spall", Gc=1.0, ell=0.5)])
    rng = np.random.default_rng(412)
    u = rng.standard_normal(dims) + 1j * rng.standard_normal(dims)
    flux = rng.standard_normal((*dims, 3)) + 1j * rng.standard_normal((*dims, 3))

    def load(slot, values):
        sim.res1.zero_()
        sim.res2.zero_()
        sim.res1[slot] = torch.as_tensor(
            values.real.copy(), dtype=sim.res1.dtype, device=sim.res1.device
        )
        sim.res2[slot] = torch.as_tensor(
            values.imag.copy(), dtype=sim.res2.dtype, device=sim.res2.device
        )

    def read(slot):
        return sim.res1.detach().cpu().numpy()[slot] + 1j * sim.res2.detach().cpu().numpy()[slot]

    load((..., 0, 0), u)
    sim.Apply_grad(sim.res1, sim.res2)
    ti.sync()
    grad = read((..., 0, slice(0, 3)))

    load((..., 0, slice(0, 3)), flux)
    sim.Apply_div(sim.res1, sim.res2)
    ti.sync()
    adjoint_flux = read((..., 0, 0))

    assert np.vdot(grad, flux) == pytest.approx(np.vdot(u, adjoint_flux), rel=1e-12, abs=1e-10)


@pytest.mark.parametrize("spacing", [0.25, ANISO])
def test_history_preconditioner_inverts_the_homogeneous_phase_operator(spacing):
    config = pfs.make_pff_material(0, "spall")
    config.PF_model.params = PFParams(model="at2_miehe", Gc=1.0, ell=0.5)
    _, sd = _rotated_simdata([config], spacing=spacing)
    sd.damage.fill(0.2)
    sd.History.fill(0.4)
    x = ti.field(ti.f64, shape=pfs.DIMS)
    ax = ti.field(ti.f64, shape=pfs.DIMS)
    recovered = ti.field(ti.f64, shape=pfs.DIMS)

    @ti.kernel
    def copy(out: ti.template(), inp: ti.template()):
        for I in ti.grouped(out):
            out[I] = inp[I]

    def actual_operator(out, inp):
        sd.PF_LHS_Het(inp)
        copy(out, sd.Ap_pf)

    precond = HistorySpectralPreconditioner(sd, x)
    precond.prepare(actual_operator)
    assert float(precond.reference_mass[None]) == pytest.approx(2.8)
    assert precond.gradient == pytest.approx(0.5)
    for values in (np.ones(pfs.DIMS), np.random.default_rng(739).normal(size=pfs.DIMS)):
        x.from_numpy(values)
        actual_operator(ax, x)
        precond(ax, recovered)
        np.testing.assert_allclose(recovered.to_numpy(), values, atol=2e-12, rtol=2e-12)
        precond(x, recovered)
        actual_operator(ax, recovered)
        np.testing.assert_allclose(ax.to_numpy(), values, atol=2e-12, rtol=2e-12)


# --------------------------------------------------------------------------
# primary operator: identity and periodicity on a skinned three-material crop
# --------------------------------------------------------------------------
DIMS = (6, 6, 8)
SPACING = (0.025390625, 0.025390625, 0.025390625)
ELL = 0.065
# (mat_id, Gc): a matrix, a Gc=0.2 yarn and a weak filler -- the shape of the
# coarse25 material table, so the k0 contrast and the ell/h ratio are realistic.
MATERIALS = ((0, 0.038), (1, 0.200), (2, 0.019))


def _configs(n: int = len(MATERIALS)) -> list[MaterialConfig]:
    return [
        MaterialConfig(
            id=mat_id,
            type="Elastic",
            Elastic=BulkShearElasticParams(K=10.0, G=4.0),
            PF_model=PFModelParams(
                pf_type="spall", params=PFParams(Gc=gc, ell=ELL, xi=1.0, a1=1.0, a2=0.0)
            ),
        )
        for mat_id, gc in MATERIALS[:n]
    ]


def _build(phases, damage_full, history_full, configs, tag):
    """Build the production domain manager / GOps / SimData on ``phases``.

    The phase label field drives the domain decomposition, the per-domain voxel
    lists and the compact PFF dof map, so rebuilding from a shifted label field
    is the honest way to remap the DOFs: a dof-map bug cannot hide inside a
    permutation the test wrote itself.
    """
    dims = tuple(int(v) for v in phases.shape)
    manager = MaterialDomainManager(phases=phases, materials=configs)
    manager.build_domains()
    manager.build_pff_dof_map()
    manager.build_plastic_dof_map()
    gops = GOps(dims, len(configs), SPACING, freq="Standard", ndim=3, default_fp=ti.f64)
    sim = SimData(
        steps=1,
        dx=SPACING[0],
        ndim=3,
        dims=dims,
        Solver="Basic",
        domain_manager=manager,
        materials=MaterialFactory.create(configs),
        GOps=gops,
        output_folder=f"/tmp/tifft_test_primary_operator_{tag}",
        sim_name="primary_operator",
        delete_files=True,
        default_fp=ti.f64,
    )
    mapping = manager.pff_dof_map.voxel_to_dof.to_numpy()
    active = mapping >= 0
    compact_d = np.zeros(int(manager.pff_dof_map.ndof), dtype=np.float64)
    compact_h = np.zeros_like(compact_d)
    compact_d[mapping[active]] = damage_full[active]
    compact_h[mapping[active]] = history_full[active]
    sim.damage.from_numpy(compact_d)
    sim.History.from_numpy(compact_h)
    return manager, sim


def _action(sim, field, *, mass: bool):
    """``PF_LHS_Het`` action. ``mass=False`` isolates ``D* diag(k0) D``.

    ``set_pf_mass_scale(0.0)`` is production's own exact-gradient switch, the
    one ``SimDataBridge.pff_apply_gradient_operator`` uses; not a test hook.
    """
    sim.b_pf.from_numpy(np.ascontiguousarray(field))
    sim.set_pf_mass_scale(1.0 if mass else 0.0)
    try:
        sim.PF_LHS_Het(sim.b_pf)
        ti.sync()
        return sim.Ap_pf.to_numpy().copy()
    finally:
        sim.set_pf_mass_scale(1.0)


def _skin_phases(dims=DIMS, seed=20260912):
    """Both outer z planes pure matrix, mixed interior -- the coarse25 shape."""
    rng = np.random.default_rng(seed)
    phases = rng.integers(1, 3, size=dims).astype(np.int32)
    phases[:, :, 0] = 0
    phases[:, :, -1] = 0
    return phases


def _k0_field(manager, sim):
    """Per-voxel ``k0 = 2 Gc ell / c_alpha``, exactly as ``Mult_Q`` assembles it."""
    k0 = np.zeros(DIMS, dtype=np.float64)
    for domain in manager.domains:
        if not (domain.phys_flags & PHYS_PFF):
            continue
        ids = domain.voxel_indices.to_numpy().astype(np.int64).ravel()
        k0.ravel()[ids] = (
            2.0
            * float(manager.Gc_by_mat[domain.mat_id])
            * float(manager.lc_by_mat[domain.mat_id])
            / sim._c_alpha_for(domain.mat_id)
        )
    return k0


def _wavenumbers(dims=DIMS, spacing=SPACING):
    """Angular wavenumbers with tifft's default "component" Nyquist convention.

    ``Frequencies._axis_wavenumber`` pins the self-paired Nyquist index of an
    even axis to zero. This mirrors it; it never changes it.
    """
    axes = []
    for axis, (n, h) in enumerate(zip(dims, spacing, strict=True)):
        q = 2.0 * np.pi * np.fft.fftfreq(int(n), d=float(h))
        if n % 2 == 0:
            q[n // 2] = 0.0
        shape = [1, 1, 1]
        shape[axis] = int(n)
        axes.append(q.reshape(shape))
    return axes


def _spectral_action(k0, field):
    """Host twin of ``D* diag(k0) D`` with the standard physical symbol."""
    transformed = np.fft.fftn(field)
    out = np.zeros_like(field)
    for q in _wavenumbers():
        derivative = np.fft.ifftn(1j * q * transformed)
        out += np.fft.ifftn(-1j * q * np.fft.fftn(k0 * derivative)).real
    return out


def _compact_fd_action(k0, field):
    """Host twin of the seven-point periodic FD operator (the fiber channels').

    ``y[I] = sum_{a,+-} (k0[I]+k0[J])/2 (x[I]-x[J]) / h_a^2`` -- same divergence
    form, same periodic wrap, second-order stencil instead of the exact symbol.
    Present only as a discriminator: the two differ by the stencil's truncation.
    """
    out = np.zeros_like(field)
    for axis, h in enumerate(SPACING):
        for step in (+1, -1):
            k_n = np.roll(k0, -step, axis=axis)
            x_n = np.roll(field, -step, axis=axis)
            out += 0.5 * (k0 + k_n) * (field - x_n) / h**2
    return out


def test_channel_gradient_operators_are_declared() -> None:
    """Pin which gradient implementation each damage channel owns."""
    from tifft.Sim_managers.wiring.damage_channels import (
        FiberDamageChannel,
        PrimaryDamageChannel,
    )

    assert PrimaryDamageChannel.gradient_operator == "spectral"
    assert FiberDamageChannel.gradient_operator == "compact_fd_neumann"


def test_dispatched_action_is_spectral_not_a_compact_stencil() -> None:
    """Identify the active operator from the numbers, not the wiring."""
    phases = _skin_phases()
    rng = np.random.default_rng(17)
    manager, sim = _build(
        phases, rng.uniform(0.0, 0.45, DIMS), rng.uniform(0.0, 1.0, DIMS), _configs(), "identity"
    )
    assert sim.GOps.Freq.get_phase_frequency.__name__ == "xi_F"
    assert sim.GOps.Freq.nyquist_plane is False
    assert {str(d.pf_assembly) for d in manager.domains} == {"het"}

    field = rng.standard_normal(DIMS)
    action = _action(sim, field, mass=False)
    k0 = _k0_field(manager, sim)
    scale = float(np.max(np.abs(action)))
    assert scale > 0.0

    spectral_gap = float(np.max(np.abs(_spectral_action(k0, field) - action))) / scale
    compact_gap = float(np.max(np.abs(_compact_fd_action(k0, field) - action))) / scale
    assert spectral_gap < 1e-12, f"dispatched action is not the spectral symbol: {spectral_gap:e}"
    assert compact_gap > 1e-2, (
        "the spectral and compact stencils are not separated on this grid, so this "
        f"test cannot tell them apart: {compact_gap:e}"
    )


@pytest.mark.parametrize("shift", [(0, 0, 1), (0, 0, 3), (2, 1, 5)])
def test_phase_operator_commutes_with_a_cyclic_shift_of_the_complete_state(shift) -> None:
    """Rule out any dependence on absolute array position."""
    configs = _configs()
    phases = _skin_phases()
    rng = np.random.default_rng(4242)
    damage = rng.uniform(0.0, 0.45, DIMS)
    history = rng.uniform(0.0, 1.0, DIMS)
    field = rng.standard_normal(DIMS)

    _, base = _build(phases, damage, history, configs, "shift_base")
    reference = {key: _action(base, field, mass=(key == "full")) for key in ("full", "grad")}

    rolled = {
        "phases": phases,
        "damage": damage,
        "history": history,
        "field": field,
        "full": reference["full"],
        "grad": reference["grad"],
    }
    for axis, amount in enumerate(shift):
        if amount:
            rolled = {k: np.roll(v, amount, axis=axis) for k, v in rolled.items()}

    _, shifted = _build(
        rolled["phases"], rolled["damage"], rolled["history"], configs, "shift_moved"
    )
    for key in ("full", "grad"):
        got = _action(shifted, rolled["field"], mass=(key == "full"))
        expected = rolled[key]
        scale = float(np.max(np.abs(expected)))
        assert scale > 0.0
        gap = np.abs(got - expected)
        skin = max(float(gap[:, :, 0].max()), float(gap[:, :, -1].max()))
        assert gap.max() / scale < 1e-12, f"{key}: shift {shift} moved the action"
        assert skin / scale < 1e-12, f"{key}: shift {shift} left a residue on the z skins"


@pytest.mark.parametrize("mode", [(1, 0, 0), (0, 0, 1), (2, 1, 3), (3, 3, 2)])
def test_manufactured_plane_wave_matches_the_analytic_symbol_on_every_plane(mode) -> None:
    """Drive the active operator with a field whose residual is known."""
    manager, sim = _build(
        np.zeros(DIMS, dtype=np.int32), np.zeros(DIMS), np.zeros(DIMS), _configs(1), "wave"
    )
    Q = (2.0 / sim._c_alpha_for(0)) * float(manager.Gc_by_mat[0]) * float(manager.lc_by_mat[0])
    axes = _wavenumbers()
    index = np.indices(DIMS)
    field = np.cos(2.0 * np.pi * sum(mode[a] * index[a] / DIMS[a] for a in range(3)))
    q2 = sum(float(axes[a].ravel()[mode[a]]) ** 2 for a in range(3))
    expected = Q * q2 * field
    scale = float(np.max(np.abs(expected)))
    assert scale > 0.0

    gap = np.abs(_action(sim, field, mass=False) - expected)
    interior = float(gap[:, :, 1:-1].max()) / scale
    skin = max(float(gap[:, :, 0].max()), float(gap[:, :, -1].max())) / scale
    assert gap.max() / scale < 1e-12, f"mode {mode}: analytic symbol not reproduced"
    assert skin <= max(interior, 1e-14), (
        f"mode {mode}: the outer z planes carry excess error ({skin:e}) over the "
        f"interior ({interior:e})"
    )


def test_constant_field_is_annihilated_exactly_including_the_z_skins() -> None:
    """The sharpest analytic residual available on heterogeneous ``k0``."""
    rng = np.random.default_rng(5)
    manager, sim = _build(
        _skin_phases(),
        rng.uniform(0.0, 0.45, DIMS),
        rng.uniform(0.0, 1.0, DIMS),
        _configs(),
        "constant",
    )
    assert {str(d.pf_assembly) for d in manager.domains} == {"het"}
    action = _action(sim, np.ones(DIMS), mass=False)
    assert float(np.max(np.abs(action[:, :, 0]))) == 0.0
    assert float(np.max(np.abs(action[:, :, -1]))) == 0.0
    assert float(np.max(np.abs(action))) == 0.0


def test_heterogeneous_gradient_operator_is_self_adjoint() -> None:
    """A one-sided boundary stencil would break self-adjointness."""
    rng = np.random.default_rng(1234)
    _, sim = _build(
        _skin_phases(),
        rng.uniform(0.0, 0.45, DIMS),
        rng.uniform(0.0, 1.0, DIMS),
        _configs(),
        "symmetry",
    )
    u = rng.standard_normal(DIMS)
    v = rng.standard_normal(DIMS)
    left = float(np.sum(v * _action(sim, u, mass=False)))
    right = float(np.sum(u * _action(sim, v, mass=False)))
    assert abs(left) > 0.0
    assert abs(left - right) / abs(left) < 1e-12
