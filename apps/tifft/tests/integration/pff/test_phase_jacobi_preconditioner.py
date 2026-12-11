"""``PhaseFieldJacobi``: the assembled diagonal is the phase operator's diagonal.

The reference is independent of the assembly code: each diagonal entry is probed by applying the
operator to a unit vector on a 4^3 grid. History, damage and viscosity are set to heterogeneous
values so the mass term varies per voxel (8x to 12x across the grid). The phase-field family
is quadratic AT2, the only family the unbounded cg phase solve is exact for. PCG with the
diagonal then reaches plain CG's solution in fewer iterations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager
from tifft.Sim_managers.wiring.phase_diagonal import PhaseFieldJacobi
from tisolvers.linear.cg_pcg import CGPCGSolver
from tisolvers.utils.layout import Layout

_VOIGT = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")
DIMS = (4, 4, 4)


def _manager(tmp_path: Path, *, heterogeneous: bool, precision: str = "f64") -> UnifiedSimManager:
    # Quadratic AT2: the only family the unbounded cg phase solve is exact for.
    second = {"Gc": 3.0, "ell": 0.3} if heterogeneous else {"Gc": 1.0, "ell": 0.5}
    pf = [{"model": "at2_miehe", "Gc": 1.0, "ell": 0.5}, {"model": "at2_miehe", **second}]
    deck = {
        "name": "phase_jacobi",
        "optimization": {"ti_type": precision},
        "grid": {"dims": DIMS, "spacing": [0.25, 0.3, 0.2]},
        "physics": {"damage": {"enabled": True, "model": "phase_field"}},
        "materials": [
            {
                "id": i,
                "type": "Elastic",
                "Elastic": {"K": 17.3e3 + 3e3 * i, "G": 8.0e3 + 2e3 * i},
                "PF_model": {"pf_type": "spall", "params": pf[i]},
            }
            for i in (0, 1)
        ],
        "microstructure": {
            "type": "random_spheres",
            "params": {
                "nphases": 2,
                "volume_fraction": 0.3,
                "r_min": 1.0,
                "r_max": 1.5,
                "seed": 11,
            },
        },
        "loading": {
            "control": "strain",
            "components": [{"field": f, "value": 0.0} for f in _VOIGT],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
            "damage": {"phi_solver": {"type": "cg", "preconditioner": "diagonal"}},
        },
        "output": {"directory": str(tmp_path / "out"), "format": "npz", "fields": ["stress"]},
    }
    return UnifiedSimManager(config=SimConfig.model_validate(deck))


def _heterogeneous_state(manager: UnifiedSimManager, *, viscosity: float) -> None:
    sd = manager._bridge.sim_data
    rng = np.random.default_rng(3)
    n = sd.History.shape[0]
    # Wide enough that the AT2 diagonal spans about 5x across the grid.
    sd.History.from_numpy(rng.uniform(0.0, 200.0, n))
    sd.damage.from_numpy(rng.uniform(0.0, 0.6, n))
    if viscosity:
        sd.set_pf_viscosity(True, viscosity)


def _operator(manager: UnifiedSimManager):
    bridge = manager._bridge
    state = bridge.pff_state_provider(0)
    return bridge.pff_operator_builder(state["stress"], state["strain"], state["phi"])


def _probed_diagonal(apply_A, dtype) -> np.ndarray:
    x = ti.field(dtype, shape=DIMS)
    y = ti.field(dtype, shape=DIMS)
    diag = np.zeros(DIMS)
    for idx in np.ndindex(*DIMS):
        x.fill(0.0)
        x[idx] = 1.0
        apply_A(y, x)
        diag[idx] = y[idx]
    return diag


@pytest.mark.parametrize(
    ("heterogeneous", "viscosity"),
    [(True, 0.0), (True, 7.5), (False, 0.0)],
    ids=["het", "het_viscous", "hom"],
)
def test_assembled_diagonal_equals_the_probed_operator_diagonal(
    tmp_path: Path, heterogeneous: bool, viscosity: float
) -> None:
    manager = _manager(tmp_path, heterogeneous=heterogeneous)
    assert manager._bridge.pf_assembly_tag() == ("het" if heterogeneous else "hom")
    assert isinstance(manager.phase_preconditioner, PhaseFieldJacobi)
    _heterogeneous_state(manager, viscosity=viscosity)
    apply_A = _operator(manager)
    jacobi = manager.phase_preconditioner
    jacobi.prepare(apply_A)
    assembled = jacobi.diag_field.to_numpy()
    probed = _probed_diagonal(apply_A, jacobi.diag_field.dtype)
    scale = float(np.max(np.abs(probed)))
    np.testing.assert_allclose(assembled, probed, rtol=0, atol=1e-11 * scale)
    assert np.ptp(probed) > 0.1 * scale  # the diagonal really varies


def test_jacobi_pcg_matches_cg_in_fewer_iterations(tmp_path: Path) -> None:
    manager = _manager(tmp_path, heterogeneous=True)
    _heterogeneous_state(manager, viscosity=0.0)
    apply_A = _operator(manager)
    jacobi = manager.phase_preconditioner
    jacobi.prepare(apply_A)
    diag = jacobi.diag_field.to_numpy()
    assert diag.max() / diag.min() > 4.0, diag.max() / diag.min()
    dtype = jacobi.diag_field.dtype
    layout = Layout(ndim=3, dims=DIMS, kind="scalar")
    rng = np.random.default_rng(5)
    b = ti.field(dtype, shape=DIMS)
    b.from_numpy(rng.uniform(-1.0, 1.0, DIMS))
    solutions, iterations = [], []
    for precond in (None, jacobi):
        solver = CGPCGSolver(layout=layout, dtype=dtype, use_precond=precond is not None)
        solver.set_operator(apply_A)
        x = ti.field(dtype, shape=DIMS)
        info, its, _ = solver.solve(b, x, rtol=1e-12, atol=0.0, maxiter=2000, precond=precond)
        assert info == 0
        solutions.append(x.to_numpy())
        iterations.append(int(its))
    np.testing.assert_allclose(
        solutions[1], solutions[0], rtol=0, atol=1e-9 * np.abs(solutions[0]).max()
    )
    assert iterations[1] < iterations[0], iterations


@pytest.mark.gpu
@pytest.mark.parametrize("dims", [(4, 4, 4), (5, 3, 7)])
def test_homogeneous_phase_and_jacobi_cufft_run_on_fields(
    require_cufft, tmp_path, monkeypatch, dims
):
    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False, fast_math=False)
    monkeypatch.setitem(globals(), "DIMS", dims)
    manager = _manager(tmp_path, heterogeneous=False)
    assert manager._bridge.pf_assembly_tag() == "hom"
    sd = manager._bridge.sim_data
    _heterogeneous_state(manager, viscosity=7.5)
    apply_a = _operator(manager)
    jacobi = manager.phase_preconditioner
    jacobi.prepare(apply_a)
    expected = jacobi.diag_field.to_numpy()
    probed = _probed_diagonal(apply_a, jacobi.diag_field.dtype)

    def refuse(*args, **kwargs):
        pytest.fail("field-native homogeneous phase used a legacy FFT or scalar staging pass")

    monkeypatch.setattr(sd.fft, "fft3d", refuse)
    monkeypatch.setattr(sd, "Copy_PF", refuse)
    monkeypatch.setattr(sd, "Apply_lap", refuse)
    sd.enable_phase_field_fft()
    try:
        jacobi.prepare(apply_a)
        np.testing.assert_allclose(jacobi.diag_field.to_numpy(), expected, rtol=1e-12, atol=1e-12)
        direct_probe = _probed_diagonal(apply_a, jacobi.diag_field.dtype)
        np.testing.assert_allclose(direct_probe, probed, rtol=1e-12, atol=1e-12)
        assert sd.phase_cufft_calls > 2 * np.prod(dims)
    finally:
        sd.close_phase_field_fft()


@pytest.mark.gpu
@pytest.mark.parametrize("dims", [(4, 4, 4), (5, 3, 7)])
def test_heterogeneous_phase_cufft_run_on_fields(require_cufft, tmp_path, monkeypatch, dims):
    """Check coefficient jumps, adjoint phase legs and the native Jacobi correlation."""

    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False, fast_math=False)
    monkeypatch.setitem(globals(), "DIMS", dims)
    manager = _manager(tmp_path, heterogeneous=True)
    assert manager._bridge.pf_assembly_tag() == "het"
    sd = manager._bridge.sim_data
    _heterogeneous_state(manager, viscosity=7.5)
    apply_a = _operator(manager)
    probed = _probed_diagonal(apply_a, sd.default_fp)
    x = ti.field(sd.default_fp, shape=dims)
    y = ti.field(sd.default_fp, shape=dims)
    x.from_numpy(np.random.default_rng(21).normal(size=dims))
    apply_a(y, x)
    expected = y.to_numpy()

    def refuse(*args, **kwargs):
        pytest.fail("field-native heterogeneous phase used a legacy FFT or staging pass")

    monkeypatch.setattr(sd.fft, "fft3d", refuse)
    monkeypatch.setattr(sd, "Copy_PF", refuse)
    monkeypatch.setattr(sd, "PF_Grad_Form_Het", refuse)
    sd.enable_phase_field_fft(heterogeneous=True)
    try:
        apply_a(y, x)
        np.testing.assert_allclose(y.to_numpy(), expected, rtol=1e-12, atol=2e-12)
        direct_probe = _probed_diagonal(apply_a, sd.default_fp)
        np.testing.assert_allclose(direct_probe, probed, rtol=1e-12, atol=2e-12)
        assert sd.phase_cufft_calls == 4 * (1 + np.prod(dims))
        manager.phase_preconditioner.prepare(apply_a)
        diag = manager.phase_preconditioner.diag_field.to_numpy()
        np.testing.assert_allclose(diag, probed, rtol=1e-12, atol=2e-12)
        assert sd.phase_cufft_calls == 4 * (2 + np.prod(dims)) + 5
    finally:
        sd.close_phase_field_fft()


@pytest.mark.gpu
def test_bulk_phase_gradient_and_device_action_are_field_native(
    require_cufft, tmp_path, monkeypatch
):
    from tifft.domains.composite_bulk_pf_device import DeviceBulkPFLinearOperator

    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False, fast_math=False)
    dims = (5, 3, 7)
    monkeypatch.setitem(globals(), "DIMS", dims)
    manager = _manager(tmp_path, heterogeneous=True)
    sd = manager._bridge.sim_data
    rng = np.random.default_rng(871)
    sd.set_pf_bulk_gradient_coefficient(rng.uniform(0.1, 0.5, size=dims))
    operator = DeviceBulkPFLinearOperator(sd, rng.uniform(0.3, 0.8, size=dims))
    x, y = (ti.field(ti.f64, shape=dims) for _ in range(2))
    x.from_numpy(rng.normal(size=dims))

    operator.apply_A(y, x)
    expected_action = y.to_numpy()
    operator.apply_gradient(y, x)
    expected_form = y.to_numpy()
    sd.PF_Grad_Het(x)
    expected_gradient = sd.res1.detach().cpu().numpy()[..., 0, :].copy()

    def refuse(*args, **kwargs):
        pytest.fail("bulk phase used a legacy FFT or staging pass")

    monkeypatch.setattr(sd.fft, "fft3d", refuse)
    monkeypatch.setattr(sd, "Copy_PF", refuse)
    monkeypatch.setattr(sd, "PF_Grad_Form_Het", refuse)
    monkeypatch.setattr(sd, "PF_Grad_Het", refuse)
    sd.enable_phase_field_fft(heterogeneous=True)
    try:
        operator.apply_A(y, x)
        np.testing.assert_allclose(y.to_numpy(), expected_action, rtol=1e-11, atol=2e-12)
        operator.apply_gradient(y, x)
        np.testing.assert_allclose(y.to_numpy(), expected_form, rtol=1e-11, atol=2e-12)
        direct_gradient = sd.phase_gradient_field(x).to_numpy()
        np.testing.assert_allclose(direct_gradient, expected_gradient, rtol=1e-11, atol=2e-12)
        assert sd.phase_cufft_calls == 10
    finally:
        sd.close_phase_field_fft()


@pytest.mark.gpu
@pytest.mark.parametrize("heterogeneous", [False, True])
def test_fp32_phase_and_jacobi_cufft_run_on_fields(
    require_cufft, tmp_path, monkeypatch, heterogeneous
):
    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f32, enable_fallback=False, fast_math=False)
    dims = (5, 3, 7)
    monkeypatch.setitem(globals(), "DIMS", dims)
    manager = _manager(tmp_path, heterogeneous=heterogeneous, precision="f32")
    sd = manager._bridge.sim_data
    _heterogeneous_state(manager, viscosity=7.5)
    x, y = (ti.field(ti.f32, shape=dims) for _ in range(2))
    x.from_numpy(np.random.default_rng(961).normal(size=dims).astype(np.float32))
    apply_a = _operator(manager)
    apply_a(y, x)
    expected_y = y.to_numpy()
    jacobi = manager.phase_preconditioner
    jacobi.prepare(apply_a)
    expected_diagonal = jacobi.diag_field.to_numpy()

    def refuse(*args, **kwargs):
        pytest.fail("FP32 phase used a legacy FFT or staging pass")

    monkeypatch.setattr(sd.fft, "fft3d", refuse)
    monkeypatch.setattr(sd, "Copy_PF", refuse)
    monkeypatch.setattr(sd, "PF_Grad_Form_Het", refuse)
    sd.enable_phase_field_fft(heterogeneous=heterogeneous)
    try:
        apply_a(y, x)
        np.testing.assert_allclose(
            y.to_numpy(), expected_y, rtol=2e-5, atol=2e-6 * np.max(np.abs(expected_y))
        )
        jacobi.prepare(apply_a)
        np.testing.assert_allclose(jacobi.diag_field.to_numpy(), expected_diagonal, rtol=2e-5)
        assert sd.phase_cufft_calls > 2
    finally:
        sd.close_phase_field_fft()
