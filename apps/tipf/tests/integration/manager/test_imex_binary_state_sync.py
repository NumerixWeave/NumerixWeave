"""Binary IMEX solve state is seeded from and synced back to ``model.phis`` on device.

No host copy happens in the seed/step path, the IMEX fields enter the precision
inventory, and a real Neumann demo agrees with the explicit reference.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import taichi as ti

from tipf.bcs.runtime import BoundaryPlan
from tipf.bcs.schema import BCConfig, FieldBCConfig
from tipf.grid import grid_2D, grid_3D
from tipf.Models.binary_ac import BinaryAllenCahn
from tipf.Models.registry import BoundaryFieldSpec
from tipf.Sim_managers.precision import (
    ALLOWED_DIVERGENT_FIELDS,
    PrecisionInvariantError,
    assert_precision_invariant,
)
from tipf.Sim_managers.strategies import ImexFDStrategy

pytestmark = [pytest.mark.integration, pytest.mark.taichi]

_REAL_01A = (
    Path(__file__).resolve().parents[5]
    / "examples"
    / "pf"
    / "demos"
    / "01a_three_phase_liquid_layer_gb_2d"
    / "config_binary_ac.yaml"
)
_QN_PHI = "tipf.Models.binary_ac.BinaryAllenCahn._imex_phi"
_QN_RATE = "tipf.Models.binary_ac.BinaryAllenCahn._imex_rate"


def _base_dict(**overrides: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "dimensions": 2,
        "space_step": 1.0,
        "length_factor": 1.0,
        "physical_domain": (15.0, 7.0),
        "stencil": 3,
        "number_of_cells_in_the_interface": 8,
        "interface_energy_01": 1.0,
        "mobility_01": 1.0,
    }
    d.update(overrides)
    return d


def _plan(grid: Any, kind: str, dtype: Any = ti.f64) -> BoundaryPlan:
    ndim = len(grid.d_size)
    if kind == "dirichlet":
        faces: dict[str, Any] = {
            "x_min": {"kind": "dirichlet", "value": [0.0]},
            "x_max": {"kind": "dirichlet", "value": [1.0]},
            "y_min": {"kind": "neumann"},
            "y_max": {"kind": "neumann"},
        }
        if ndim == 3:
            faces["z_min"] = {"kind": "neumann"}
            faces["z_max"] = {"kind": "neumann"}
        policy = FieldBCConfig.model_validate(faces)
    else:
        policy = FieldBCConfig.uniform(kind, ndim)
    return BoundaryPlan.compile(
        BCConfig(fields={"phis": policy}),
        (BoundaryFieldSpec("phis", 1),),
        grid,
        dtype,
    )


def _build(
    tmp_path: Path,
    name: str,
    cfg: dict[str, Any],
    *,
    kind: str = "neumann",
    dtype: Any = ti.f64,
) -> BinaryAllenCahn:
    grid = grid_2D(cfg) if cfg["dimensions"] == 2 else grid_3D(cfg)
    return BinaryAllenCahn(
        cfg,
        grid,
        str(tmp_path / name),
        dtype=dtype,
        boundary_plan=_plan(grid, kind, dtype),
    )


class _HostCopyForbiddenError(AssertionError):
    pass


def _raise_host_copy(*_args: Any, **_kwargs: Any) -> None:
    raise _HostCopyForbiddenError(
        "to_numpy/from_numpy invoked on a guarded field inside a device-only "
        "IMEX seed/sync/step path."
    )


@contextmanager
def _forbid_host_copies(*fields: Any):
    """Make any host round-trip through the given field instances raise."""
    try:
        for field in fields:
            field.to_numpy = _raise_host_copy
            field.from_numpy = _raise_host_copy
        yield
    finally:
        for field in fields:
            del field.to_numpy
            del field.from_numpy


def _make_strategy(model: BinaryAllenCahn, split: dict) -> ImexFDStrategy:
    return ImexFDStrategy(
        state=split["state"],
        dims=split["dims"],
        dx=split["dx"],
        dt=float(model.dt[None]),
        stiff_coeff=split["stiff_coeff"],
        boundary_plan=model.boundary,
        field_name="phis",
        rate_callback=split["rate_callback"],
        state_sync=split["state_sync"],
        linear="minres",
        tol=1e-10,
    )


class TestImexBinaryStateSync:
    """Device-side seed/sync of the Binary IMEX state."""

    @pytest.mark.parametrize(
        ("overrides", "kind"),
        [({}, "neumann"), ({"dimensions": 3, "physical_domain": (7.0, 5.0, 3.0)}, "periodic")],
        ids=["2d", "3d"],
    )
    def test_device_seed_imex_phi_from_model_phis(
        self, taichi_initialized: Any, tmp_path: Any, overrides: dict, kind: str
    ) -> None:
        model = _build(tmp_path, "seed", _base_dict(**overrides), kind=kind)
        shape = tuple(model.grid.d_size)

        with _forbid_host_copies(model.phis):
            split = model.imex_split()
        assert split["state"] is model._imex_phi
        assert tuple(model._imex_phi.shape) == shape
        assert model._imex_phi.dtype == model.dtype
        np.testing.assert_array_equal(model._imex_phi.to_numpy(), model.phis.to_numpy()[..., 0])

        # Re-seed after perturbing phis: still a device kernel, no host copy.
        perturbed = np.random.default_rng(3).uniform(0.05, 0.95, size=shape)
        model.phis.from_numpy(perturbed[..., np.newaxis])
        with _forbid_host_copies(model.phis, model._imex_phi, model._imex_rate):
            split = model.imex_split()
        assert split["state"] is model._imex_phi
        np.testing.assert_array_equal(model._imex_phi.to_numpy(), perturbed)

    @pytest.mark.parametrize("bc_kind", ["periodic", "neumann", "dirichlet"])
    def test_imex_sync_to_model_phis_after_step_all_bc(
        self, taichi_initialized: Any, tmp_path: Any, bc_kind: str
    ) -> None:
        """After every step ``_imex_phi`` equals ``model.phis[..., 0]`` bitwise."""
        model = _build(tmp_path, f"sync_{bc_kind}", _base_dict(), kind=bc_kind)
        with _forbid_host_copies(model.phis):
            split = model.imex_split()
        strategy = _make_strategy(model, split)

        for step_index in range(3):
            phis_before = model.phis.to_numpy()[..., 0].copy()
            with _forbid_host_copies(model.phis, model._imex_phi, model._imex_rate):
                result = strategy.step(step_index)
            assert result.linear_converged

            phi_state = model._imex_phi.to_numpy()
            phi_model = model.phis.to_numpy()[..., 0]
            np.testing.assert_array_equal(phi_state, phi_model)
            assert phi_state.dtype == phi_model.dtype
            assert np.isfinite(phi_model).all()
            assert not np.array_equal(phi_model, phis_before)

        if bc_kind == "dirichlet":
            mask = model.boundary.free_mask("phis").to_numpy()
            prescribed = model.boundary.prescribed_field("phis").to_numpy()
            phi_model = model.phis.to_numpy()[..., 0]
            np.testing.assert_array_equal(phi_model[mask == 0], prescribed[mask == 0])
            np.testing.assert_array_equal(
                model._imex_phi.to_numpy()[mask == 0], prescribed[mask == 0]
            )

    def test_imex_fields_registered_in_precision_invariant(
        self, taichi_initialized: Any, tmp_path: Any
    ) -> None:
        """The IMEX pair is validated (never allowlisted) at the model's working dtype."""
        model = _build(tmp_path, "precision64", _base_dict(), kind="neumann")
        # Before allocation there is nothing to register (explicit/implicit runs
        # never allocate IMEX state) ...
        assert model.floating_fields() == {}
        # ... and the sync hook refuses to run against unallocated state.
        with pytest.raises(RuntimeError, match="imex_split"):
            model.imex_sync_to_phis()

        # imex_split() runs at strategy-factory time, i.e. BEFORE the manager's
        # assert_precision_invariant — allocation cannot bypass validation.
        model.imex_split()
        fields = model.floating_fields()
        assert set(fields) == {_QN_PHI, _QN_RATE}
        assert fields[_QN_PHI] is model._imex_phi
        assert fields[_QN_RATE] is model._imex_rate
        assert all(field.dtype == ti.f64 for field in fields.values())
        # No allowlist exemption: the invariant must actually validate them.
        assert not set(fields) & ALLOWED_DIVERGENT_FIELDS

        cfg64 = SimpleNamespace(optimization=SimpleNamespace(ti_type="f64"))
        assert_precision_invariant(cfg64, fields)  # must not raise

        # Discriminator: an off-dtype field under the same qualified name FAILS.
        wrong = dict(fields)
        wrong[_QN_PHI] = ti.field(ti.f32, shape=(2, 2))
        with pytest.raises(PrecisionInvariantError, match="_imex_phi"):
            assert_precision_invariant(cfg64, wrong)

        # Exactness both ways: an f32 model registers f32 IMEX fields that pass
        # under ti_type="f32" and fail under ti_type="f64".
        model32 = _build(tmp_path, "precision32", _base_dict(), kind="neumann", dtype=ti.f32)
        model32.imex_split()
        fields32 = model32.floating_fields()
        assert set(fields32) == {_QN_PHI, _QN_RATE}
        assert all(field.dtype == ti.f32 for field in fields32.values())
        cfg32 = SimpleNamespace(optimization=SimpleNamespace(ti_type="f32"))
        assert_precision_invariant(cfg32, fields32)  # must not raise
        with pytest.raises(PrecisionInvariantError):
            assert_precision_invariant(cfg64, fields32)

    def test_strategy_rejects_non_callable_state_sync(
        self, taichi_initialized: Any, tmp_path: Any
    ) -> None:
        model = _build(tmp_path, "badsync", _base_dict(), kind="neumann")
        split = model.imex_split()
        with pytest.raises(TypeError, match="state_sync"):
            ImexFDStrategy(
                state=split["state"],
                dims=split["dims"],
                dx=split["dx"],
                dt=float(model.dt[None]),
                stiff_coeff=split["stiff_coeff"],
                boundary_plan=model.boundary,
                state_sync="not-a-callable",  # type: ignore[arg-type]
            )


@pytest.mark.slow
def test_real_neumann_01a_imex_tracks_explicit_reference(taichi_initialized: Any, tmp_path: Path):
    from tipf.compare import compare, energy_is_monotone
    from tipf.Sim_managers.config.loader import load_sim_config

    base = load_sim_config(_REAL_01A)
    data = base.model_dump(mode="python")
    data["time"] = {**data["time"], "dt": 5.0e7, "n_steps": 10}
    data["output"] = {**data["output"], "directory": str(tmp_path), "frequency": 100000}
    rows, runs = compare(
        type(base).model_validate(data),
        ["explicit_fd", "imex_fd"],
        reference="explicit_fd",
        out_dir=tmp_path,
    )
    for run in runs:
        assert np.all(np.isfinite(run.phi_final))
        assert energy_is_monotone(run.energy_trace)
    imex = next(run for run in runs if run.kind == "imex_fd")
    imex_row = next(row for row in rows if row.strategy == "imex_fd")
    assert imex.lin_iters and min(imex.lin_iters) > 0
    assert imex_row.lin_iters_per_step > 0.0
    assert 0.0 < imex_row.dphi_inf_vs_ref <= 1.0e-4
