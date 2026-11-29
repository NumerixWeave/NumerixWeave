"""``GridFactory`` metadata and ``OperatorFactory`` GOps construction from it."""

from __future__ import annotations

import gc

import pytest
import taichi as ti

from tifft.Sim_managers.config.schema import FFTSolverConfig, GridConfig
from tifft.Sim_managers.factories import GridFactory, GridMetadata, OperatorFactory


@pytest.fixture(scope="module", autouse=True)
def _ti_init() -> None:
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, kernel_profiler=False)


def _build(scheme: str = "standard", spacing=0.125):
    cfg = FFTSolverConfig(mechanical_scheme=scheme, phase_field_scheme="standard")  # type: ignore[arg-type]
    grid = GridFactory.build(GridConfig(dims=(8, 8, 8), spacing=spacing))
    return OperatorFactory.build(cfg, grid=grid, nphases=2)


class TestGridFactory:
    def test_scalar_spacing_broadcasts_to_three_axes(self) -> None:
        meta = GridFactory.build(GridConfig(dims=(32, 32, 16), spacing=0.0625))
        assert isinstance(meta, GridMetadata)
        assert meta.dims == (32, 32, 16)
        assert meta.spacing == (0.0625, 0.0625, 0.0625)

    def test_explicit_spacing_tuple_is_preserved_as_floats(self) -> None:
        meta = GridFactory.build(GridConfig(dims=(64, 64, 64), spacing=(0.1, 0.2, 0.3)))
        assert meta.spacing == (0.1, 0.2, 0.3)
        assert all(isinstance(s, float) for s in meta.spacing)

    def test_periodic_flag_passes_through(self) -> None:
        assert (
            GridFactory.build(GridConfig(dims=(8, 8, 8), spacing=1.0, periodic=False)).periodic
            is False
        )


class TestOperatorFactory:
    @pytest.mark.parametrize(
        ("scheme", "expected"),
        [("standard", "Standard"), ("rotated", "Rotated"), ("fd", "FD"), ("central", "Central")],
    )
    def test_mechanical_scheme_dispatch(self, scheme: str, expected: str) -> None:
        gops = _build(scheme)
        assert gops.freq_type == expected
        assert gops.dims == (8, 8, 8)
        assert gops.nphases == 2

    def test_phase_field_symbol_stays_standard_under_rotated_mechanics(self) -> None:
        gops = _build("rotated")
        assert gops.laplacian_scheme == "Standard"
        assert gops.Freq.phase_frequency.__name__ == "xi_F"
        assert gops.Freq.xi2.__name__ == "xi_F"

    def test_isotropic_grid_passes_a_scalar_dx(self) -> None:
        gops = _build("rotated")
        assert isinstance(gops.dx, float)
        assert gops.dx == pytest.approx(0.125)

    @pytest.mark.parametrize("scheme", ["standard", "rotated"])
    def test_anisotropic_spacing_is_retained(self, scheme: str) -> None:
        gops = _build(scheme, spacing=(0.25, 0.25, 0.89))
        assert gops.dx == (0.25, 0.25, 0.89)
        assert (gops.Freq.dx, gops.Freq.dy, gops.Freq.dz) == pytest.approx((0.25, 0.25, 0.89))
        assert gops.Freq.anisotropic is True
        assert gops.Freq.phase_frequency.__name__ == "xi_F"
