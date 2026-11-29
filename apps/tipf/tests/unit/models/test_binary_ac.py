"""BinaryAllenCahn in 2-D and 3-D: allocation, stencil dispatch, dt clamp, energy and guards.

The explicit-Euler dt clamp bounds both the dimension-aware diffusive limit and
the tilted reaction Jacobian ``W*g'' + Df*p''`` (chemical or mechanical ``Df``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import taichi as ti

from tipf.bcs.runtime import BoundaryPlan
from tipf.bcs.schema import BCConfig, FieldBCConfig
from tipf.grid import grid_2D, grid_3D
from tipf.Models.binary_ac import BinaryAllenCahn
from tipf.Models.registry import BoundaryFieldSpec
from tipf.stencils.laplacian import laplacian_numpy


def _base_dict(**overrides: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "dimensions": 2,
        "space_step": 1.0,
        "length_factor": 1.0,
        "physical_domain": (31.0, 3.0),
        "stencil": 3,
        "number_of_cells_in_the_interface": 8,
        "interface_energy_01": 1.0,
        "mobility_01": 1.0,
    }
    d.update(overrides)
    return d


def _make_grid(cfg: dict[str, Any]):
    return grid_2D(cfg) if cfg["dimensions"] == 2 else grid_3D(cfg)


def _plan(grid, kind: str) -> BoundaryPlan:
    ndim = len(grid.d_size)
    return BoundaryPlan.compile(
        BCConfig(fields={"phis": FieldBCConfig.uniform(kind, ndim)}),
        (BoundaryFieldSpec("phis", 1),),
        grid,
        ti.f64,
    )


def _build(
    tmp_path: Path,
    name: str,
    cfg: dict[str, Any],
    *,
    kind: str = "neumann",
    grid: Any = None,
    **kwargs: Any,
) -> BinaryAllenCahn:
    """Construct through the production seam: injected plan, no BC strings."""
    grid = _make_grid(cfg) if grid is None else grid
    return BinaryAllenCahn(
        cfg,
        grid,
        str(tmp_path / name),
        dtype=ti.f64,
        boundary_plan=_plan(grid, kind),
        **kwargs,
    )


def _g_prime(phi: np.ndarray) -> np.ndarray:
    return 2.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi)


def _lap19_periodic_numpy(phi: np.ndarray, dx: float) -> np.ndarray:
    """19-point isotropic Laplacian from its coefficient table (axial 1/3, face diagonal 1/6)."""
    axial = sum(np.roll(phi, s, axis) for axis in (0, 1, 2) for s in (1, -1))
    face = sum(
        np.roll(np.roll(phi, sa, a), sb, b)
        for a, b in ((0, 1), (0, 2), (1, 2))
        for sa in (1, -1)
        for sb in (1, -1)
    )
    return (2.0 * axial + face - 24.0 * phi) / (6.0 * dx**2)


def _grad_clamped_numpy(phi: np.ndarray, dx: float, axis: int) -> np.ndarray:
    """Centered gradient through a clamped (Neumann) neighbor map: one-sided O(dx) on faces."""
    n = phi.shape[axis]
    plus = np.take(phi, np.minimum(np.arange(n) + 1, n - 1), axis=axis)
    minus = np.take(phi, np.maximum(np.arange(n) - 1, 0), axis=axis)
    return (plus - minus) / (2.0 * dx)


def _face_mask(shape: tuple[int, ...], axis: int) -> np.ndarray:
    """True on the two boundary slabs normal to ``axis``."""
    idx = np.arange(shape[axis])
    mask_1d = (idx == 0) | (idx == shape[axis] - 1)
    expand: list[Any] = [np.newaxis] * len(shape)
    expand[axis] = slice(None)
    return np.broadcast_to(mask_1d[tuple(expand)], shape)


def _lap5_periodic_numpy(phi: np.ndarray, dx: float) -> np.ndarray:
    """2-D 5-point Laplacian (wrong-stencil discriminator)."""
    return (
        np.roll(phi, 1, 0)
        + np.roll(phi, -1, 0)
        + np.roll(phi, 1, 1)
        + np.roll(phi, -1, 1)
        - 4.0 * phi
    ) / (dx**2)


@ti.data_oriented
class _UniformProvider:
    """Uniform mechanical driving-force provider."""

    def __init__(self, value: float, shape: tuple[int, int]):
        self._field = ti.field(dtype=ti.f64, shape=shape)
        self._field.fill(value)

    def delta_f(self, phase_a: int, phase_b: int):
        return self._field


@pytest.fixture
def _taichi(taichi_initialized: Any) -> None:
    if taichi_initialized is None:
        pytest.skip("taichi not installed")


@pytest.mark.usefixtures("_taichi")
class TestBinaryAllenCahn:
    """Storage, stencils, dt clamp, energy and construction guards in 2-D and 3-D."""

    def test_2d_3d_allocation_and_initialization(self, tmp_path: Path) -> None:
        """Rank-aware fields carry the analytic tanh seed and advance finitely without BC strings."""
        cases = {
            2: _base_dict(),
            3: _base_dict(dimensions=3, physical_domain=(15.0, 3.0, 3.0)),
        }
        for dims, cfg in cases.items():
            assert "Boundary_conditions" not in cfg
            model = _build(tmp_path, f"alloc_{dims}d", cfg)
            shape = tuple(model.grid.d_size)
            assert len(shape) == dims
            assert tuple(model.phis.shape) == shape
            assert tuple(model.energy_density.shape) == shape

            phi = model.phis.to_numpy()[..., 0]
            nx = shape[0]
            x = np.arange(nx) * model.dx
            x_center = 0.5 * (nx - 1) * model.dx
            expected_1d = 0.5 * (1.0 + np.tanh((x - x_center) / (2.0 * model.delta)))
            expand = (slice(None),) + (np.newaxis,) * (dims - 1)
            np.testing.assert_allclose(
                phi, np.broadcast_to(expected_1d[expand], shape), rtol=1e-10, atol=0.0
            )
            np.testing.assert_array_equal(model.phis_rates.to_numpy(), 0.0)

            for _ in range(3):
                model.compute_phi_rate()
                model.advance_phi()
            phi_after = model.phis.to_numpy()[..., 0]
            assert np.isfinite(phi_after).all()
            assert phi_after.min() >= -1e-6 and phi_after.max() <= 1.0 + 1e-6

    def test_2d_karma_stencil_dispatch(self, tmp_path: Path) -> None:
        """2-D rates use the Karma-compact Laplacian, not the 5-point one."""
        model = _build(
            tmp_path, "karma2d", _base_dict(physical_domain=(15.0, 7.0)), kind="periodic"
        )
        shape = tuple(model.grid.d_size)

        rng = np.random.default_rng(42)
        phi = rng.uniform(0.05, 0.95, size=shape)
        model.phis.from_numpy(phi[..., np.newaxis])
        model.compute_phi_rate()
        rates = model.phis_rates.to_numpy()[..., 0]

        lap_karma = laplacian_numpy(phi, scheme="compact", dx=model.dx, periodic=True)
        rate_karma = -model.L * (model.W * _g_prime(phi) - model.kappa * lap_karma)
        np.testing.assert_allclose(rates, rate_karma, rtol=1e-10, atol=1e-12)

        lap_5pt = _lap5_periodic_numpy(phi, model.dx)
        rate_5pt = -model.L * (model.W * _g_prime(phi) - model.kappa * lap_5pt)
        assert not np.allclose(rates, rate_5pt, rtol=1e-10, atol=1e-12)

    def test_3d_19point_laplacian_dispatch(self, tmp_path: Path) -> None:
        """3-D rates and energy use the 19-point Laplacian and reduce to 2-D on z-invariant fields."""
        cfg3 = _base_dict(dimensions=3, physical_domain=(7.0, 5.0, 3.0))
        model = _build(tmp_path, "lap19", cfg3, kind="periodic")
        shape = tuple(model.grid.d_size)

        rng = np.random.default_rng(7)
        u = rng.uniform(0.05, 0.95, size=shape)
        model.phis.from_numpy(u[..., np.newaxis])
        model.compute_phi_rate()
        rates_u = model.phis_rates.to_numpy()[..., 0]

        lap_ref = _lap19_periodic_numpy(u, model.dx)
        rate_ref = -model.L * (model.W * _g_prime(u) - model.kappa * lap_ref)
        np.testing.assert_allclose(rates_u, rate_ref, rtol=1e-10, atol=1e-12)

        # The energy gradient sums all three dims (pins the z component).
        energy_u = model.energy_density.to_numpy()
        grad_sq = sum(
            ((np.roll(u, -1, axis) - np.roll(u, 1, axis)) / (2.0 * model.dx)) ** 2
            for axis in (0, 1, 2)
        )
        g_val = u**2 * (1.0 - u) ** 2
        energy_ref = model.W * g_val + 0.5 * model.kappa * grad_sq
        np.testing.assert_allclose(energy_u, energy_ref, rtol=1e-10, atol=1e-12)

        # Symmetry <u, L v> == <v, L u> of the Laplacian implied by the rates.
        v = rng.uniform(0.05, 0.95, size=shape)
        model.phis.from_numpy(v[..., np.newaxis])
        model.compute_phi_rate()
        rates_v = model.phis_rates.to_numpy()[..., 0]
        lap_u = (rates_u / model.L + model.W * _g_prime(u)) / model.kappa
        lap_v = (rates_v / model.L + model.W * _g_prime(v)) / model.kappa
        assert float(np.vdot(u, lap_v)) == pytest.approx(float(np.vdot(v, lap_u)), rel=1e-9)

        # A z-invariant 3-D run matches the 2-D model plane by plane.
        model2 = _build(
            tmp_path, "karma_ref", _base_dict(physical_domain=(7.0, 5.0)), kind="periodic"
        )
        phi2 = rng.uniform(0.05, 0.95, size=tuple(model2.grid.d_size))
        model2.phis.from_numpy(phi2[..., np.newaxis])
        model2.compute_phi_rate()
        rates_2d = model2.phis_rates.to_numpy()[..., 0]
        energy_2d = model2.energy_density.to_numpy()

        phi3 = np.repeat(phi2[..., np.newaxis], shape[2], axis=2)
        model.phis.from_numpy(phi3[..., np.newaxis])
        model.compute_phi_rate()
        rates_3d = model.phis_rates.to_numpy()[..., 0]
        energy_3d = model.energy_density.to_numpy()
        for k in range(shape[2]):
            np.testing.assert_allclose(rates_3d[:, :, k], rates_2d, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(energy_3d[:, :, k], energy_2d, rtol=1e-10, atol=1e-12)

    def test_dimension_aware_dt_clamp(self, tmp_path: Path) -> None:
        """The diffusive bound is ``dx**2 / (4*dims*L*kappa)``, so 3-D is 2/3 of 2-D."""
        model_2d = _build(tmp_path, "clamp2d", _base_dict())
        model_3d = _build(
            tmp_path, "clamp3d", _base_dict(dimensions=3, physical_domain=(15.0, 3.0, 3.0))
        )

        for dims, model in ((2, model_2d), (3, model_3d)):
            diffusive = model.dx**2 / (4.0 * dims * model.L * model.kappa)
            reaction = 0.5 / (model.L * model.W)
            assert diffusive < reaction
            assert float(model.dt[None]) == pytest.approx(diffusive, rel=1e-12)

        assert float(model_3d.dt[None]) == pytest.approx(
            (2.0 / 3.0) * float(model_2d.dt[None]), rel=1e-12
        )

    def test_chemical_driving_force_tightens_dt_clamp(self, tmp_path: Path) -> None:
        untilted = _build(tmp_path, "reference", _base_dict())
        delta_f = 100.0 * untilted.W  # tilted reaction bound undercuts the diffusive one
        tilted = _build(tmp_path, "tilted", _base_dict(bulk_driving_force=delta_f))

        expected = 1.0 / (tilted.L * (2.0 * tilted.W + 6.0 * delta_f))
        assert float(tilted.dt[None]) == pytest.approx(expected)
        assert float(tilted.dt[None]) < float(untilted.dt[None])

    def test_mechanical_provider_tightens_dt_clamp(self, tmp_path: Path) -> None:
        """A mechanical provider's ``max|delta_f(1, 0)|`` folds into the clamp."""
        cfg = _base_dict()
        grid = grid_2D(cfg)
        untilted = _build(tmp_path, "no_provider", cfg)
        delta_f = 100.0 * untilted.W
        coupled = _build(
            tmp_path,
            "provider",
            cfg,
            grid=grid,
            mechanical_driving_force=_UniformProvider(delta_f, grid.d_size),
        )

        expected = 1.0 / (coupled.L * (2.0 * coupled.W + 6.0 * delta_f))
        assert float(coupled.dt[None]) == pytest.approx(expected)
        assert float(coupled.dt[None]) < float(untilted.dt[None])

    def test_user_dt_still_wins_when_smaller(self, tmp_path: Path) -> None:
        tiny_dt = 1.0e-9
        model = _build(tmp_path, "user_dt", _base_dict(time_step=tiny_dt, bulk_driving_force=5.0))
        assert float(model.dt[None]) == pytest.approx(tiny_dt)

    def test_3d_imex_split_is_rank_aware(self, tmp_path: Path) -> None:
        """The IMEX split state is 3-D, seeded from ``phis``, and its explicit rate is ``-L*W*g'``."""
        cfg = _base_dict(dimensions=3, physical_domain=(7.0, 5.0, 3.0))
        model = _build(tmp_path, "imex3d", cfg, kind="periodic")
        shape = tuple(model.grid.d_size)

        split = model.imex_split()
        assert tuple(split["state"].shape) == shape
        assert tuple(split["dims"]) == shape
        assert split["dx"] == model.dx
        assert split["stiff_coeff"] == pytest.approx(model.L * model.kappa, rel=1e-12)
        np.testing.assert_array_equal(split["state"].to_numpy(), model.phis.to_numpy()[..., 0])

        rate = split["rate_callback"](split["state"])
        phi = split["state"].to_numpy()
        expected = model.L * (-model.W * _g_prime(phi))
        np.testing.assert_allclose(rate.to_numpy(), expected, rtol=1e-10, atol=1e-14)

    def test_neumann_boundary_energy_uses_clamped_gradient(self, tmp_path: Path) -> None:
        """Neumann face cells evaluate the energy gradient through the clamped map, not as zero."""
        cases = {
            2: _base_dict(physical_domain=(15.0, 7.0)),
            3: _base_dict(dimensions=3, physical_domain=(7.0, 5.0, 3.0)),
        }
        rng = np.random.default_rng(11)
        for dims, cfg in cases.items():
            model = _build(tmp_path, f"neumann_energy_{dims}d", cfg, kind="neumann")
            shape = tuple(model.grid.d_size)
            phi = rng.uniform(0.05, 0.95, size=shape)
            model.phis.from_numpy(phi[..., np.newaxis])
            model.compute_phi_rate()
            energy = model.energy_density.to_numpy()

            grad_sq = sum(_grad_clamped_numpy(phi, model.dx, axis) ** 2 for axis in range(dims))
            g_val = phi**2 * (1.0 - phi) ** 2
            energy_ref = model.W * g_val + 0.5 * model.kappa * grad_sq
            np.testing.assert_allclose(energy, energy_ref, rtol=1e-10, atol=1e-12)

            # A face-masked (normal gradient = 0) convention matches only the interior.
            masked_grad_sq = sum(
                np.where(_face_mask(shape, axis), 0.0, _grad_clamped_numpy(phi, model.dx, axis))
                ** 2
                for axis in range(dims)
            )
            energy_masked = model.W * g_val + 0.5 * model.kappa * masked_grad_sq
            interior = tuple(slice(1, -1) for _ in range(dims))
            np.testing.assert_allclose(
                energy[interior], energy_masked[interior], rtol=1e-10, atol=1e-12
            )
            assert not np.allclose(energy, energy_masked, rtol=1e-10, atol=1e-12)

    def test_dims_grid_rank_mismatch_rejected(self, tmp_path: Path) -> None:
        grid2 = grid_2D(_base_dict())
        with pytest.raises(ValueError, match="does not match"):
            _build(tmp_path, "mismatch", _base_dict(dimensions=3), grid=grid2)
        with pytest.raises(ValueError, match="dims=2 or dims=3"):
            _build(tmp_path, "rank4", _base_dict(dimensions=4), grid=grid2)
