"""Stability limit and state checks of the explicit KKS concentration update (issue #977).

``KKSModel.dt_c = dx**2 / (2 dims D_max)`` is the five-point forward-Euler bound. The 2-D
``compute_c`` stencil is the compact Karma one (2/3 axial + 1/3 diagonal), whose symbol at
``(kx, ky)`` is ``D/dx**2 * ((4/3)(cx + cy) + (2/3) cx cy - 10/3)``; its spectral radius is
``16 D / (3 dx**2)`` (the checkerboard), so forward Euler on a pure phase is stable up to
``1.5 dt_c``. On the 12x6 Neumann fixture the largest mode is ``cx = cos(11 pi/12)``,
``cy = cos(5 pi/6)``, which moves the limit to ``1.533 dt_c``.

Past the limit the c field oscillates and grows without becoming non-finite: the bounded
partition Newton keeps every ``log`` finite, so the run would go on with c far outside [0, 1].
The state check after every step refuses such a c.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti
from kks_fixture import build_kks, kks_dict

import tipf.Sim_managers.strategies.explicit_fd as explicit_fd
from tipf.bcs.runtime import BoundaryPlan
from tipf.bcs.schema import BCConfig, FieldBCConfig
from tipf.grid import grid_3D
from tipf.Models.kks import KKSModel
from tipf.Models.registry import BoundaryFieldSpec
from tipf.Sim_managers.strategies import ExplicitFDStrategy, ImplicitFDStrategy
from tipf.Sim_managers.strategies.guards import check_finite_state

_LIQUID = 2  # the phase with D_max in the fixture


def _checkerboard_amplification(tmp_path, r: float, n_steps: int = 400, eps: float = 1e-6):
    """``max |c - mean c| / eps`` after ``n_steps`` explicit c updates at ``r dt_c`` on pure liquid.

    Also returns the relative change of the owned inventory over the run.
    """
    model = build_kks(kks_dict(newton_tol=1e-12), tmp_path / f"r{r:g}")
    phis = model.phis.to_numpy()
    phis[...] = 0.0
    phis[..., _LIQUID] = 1.0
    model.phis.from_numpy(phis)
    c = model.c.to_numpy()
    nx, ny = c.shape[:2]
    sign = (np.indices((nx, ny)).sum(axis=0) % 2) * 2 - 1
    c[..., 0] = float(c.mean()) + eps * sign
    model.c.from_numpy(c)
    model.antitrapping_current.fill(0.0)
    model.boundary.final_writeback()
    model.dt[None] = r * model.dt_c
    inventory0 = model.owned_diagnostics()["inventory"][0]
    for _ in range(n_steps):
        model.repartition()
        model.compute_c()
        model.boundary.final_writeback()
    c = model.c.to_numpy()[..., 0]
    assert np.isfinite(c).all()
    drift = (model.owned_diagnostics()["inventory"][0] - inventory0) / abs(inventory0)
    return float(np.abs(c - c.mean()).max()) / eps, drift


def test_dt_c_is_a_sufficient_bound_and_the_compact_stencil_limit_is_one_and_a_half_dt_c(
    tmp_path, skip_if_no_taichi
):
    """Measured on pure liquid: decay at 1.0 and 1.5 dt_c, growth at 1.55 and 2.0 dt_c."""
    stable = {r: _checkerboard_amplification(tmp_path, r) for r in (1.0, 1.5)}
    unstable = {r: _checkerboard_amplification(tmp_path, r) for r in (1.55, 2.0)}
    for r, (amplification, drift) in stable.items():
        assert amplification < 1e-3, (r, amplification)  # measured 1.5e-10 and 2.7e-6
        assert abs(drift) <= 1e-14, (r, drift)
    for r, (amplification, drift) in unstable.items():
        assert amplification > 1e3, (r, amplification)  # measured 8.8e4 and 1.6e5
        assert abs(drift) <= 1e-14, (r, drift)


def test_explicit_c_above_its_limit_is_refused_by_the_state_check(
    tmp_path, skip_if_no_taichi, monkeypatch
):
    """With the ``dt_c`` refusal bypassed, 7 dt_c is caught once c leaves [0, 1].

    Without the range check this run stays finite for 80 steps and ends with max c = 6.6.
    """
    monkeypatch.setattr(explicit_fd, "check_concentration_dt", lambda *args, **kwargs: None)
    model = build_kks(kks_dict(), tmp_path / "bypass")
    model.dt[None] = 7.0 * model.dt_c
    strategy = ExplicitFDStrategy(model=model)
    with pytest.raises(FloatingPointError, match=r"step \d+: c outside \[0, 1\]") as exc:
        for i in range(80):
            strategy.step(i)
    assert "partition Newton unconverged calls so far" in str(exc.value)


def test_out_of_range_c_is_named_after_the_non_finite_fields(tmp_path, skip_if_no_taichi):
    model = build_kks(kks_dict(), tmp_path / "scan")
    assert model.nonfinite_state_fields() == ()
    c = model.c.to_numpy()
    c[3, 2, 0] = 1.0  # the closed interval is admissible
    c[4, 2, 0] = 0.0
    model.c.from_numpy(c)
    assert model.nonfinite_state_fields() == ()
    c[5, 3, 0] = -1e-3
    model.c.from_numpy(c)
    assert model.nonfinite_state_fields() == ("c_range",)
    c[6, 3, 0] = np.nan  # a NaN is reported as non-finite c, not as out of range
    model.c.from_numpy(c)
    assert model.nonfinite_state_fields() == ("c", "c_range")
    with pytest.raises(FloatingPointError) as exc:
        check_finite_state(model, 3, "ExplicitFDStrategy")
    assert str(exc.value).startswith("ExplicitFDStrategy step 3: non-finite c after")
    assert "in step order: non-finite c, c outside [0, 1];" in str(exc.value)


def _build_kks_3d(folder) -> KKSModel:
    """The fixture physics on a 6x6x6 Neumann grid (CASE_2, the 3-D 19-point stencil)."""
    d = kks_dict()
    d["dimensions"] = 3
    d["physical_domain"] = (6.0e-9, 6.0e-9, 6.0e-9)
    grid = grid_3D(d)
    specs = (BoundaryFieldSpec("phis", 3), BoundaryFieldSpec("c", 1))
    plan = BoundaryPlan.compile(
        BCConfig(fields={s.name: FieldBCConfig.uniform("neumann", 3) for s in specs}),
        specs,
        grid,
        ti.f64,
    )
    return KKSModel(d, grid, str(folder) + "/", dtype=ti.f64, boundary_plan=plan)


def _assert_range_scan(model) -> None:
    """Values at and inside [0, 1] pass; one cell below 0 is ``c_range``, a NaN is ``c``."""
    assert model.nonfinite_state_fields() == ()
    c = model.c.to_numpy()
    flat = c.reshape(-1, c.shape[-1])
    flat[0, 0], flat[1, 0] = 0.0, 1.0
    model.c.from_numpy(c)
    assert model.nonfinite_state_fields() == ()
    flat[2, 0] = -1e-3
    model.c.from_numpy(c)
    assert model.nonfinite_state_fields() == ("c_range",)
    flat[2, 0] = 1.0 + 1e-3
    model.c.from_numpy(c)
    assert model.nonfinite_state_fields() == ("c_range",)
    flat[3, 0] = np.nan
    model.c.from_numpy(c)
    assert model.nonfinite_state_fields() == ("c", "c_range")


def _bypassed_explicit_run_is_refused(model, r: float, monkeypatch) -> None:
    monkeypatch.setattr(explicit_fd, "check_concentration_dt", lambda *args, **kwargs: None)
    model.dt[None] = r * model.dt_c
    strategy = ExplicitFDStrategy(model=model)
    with pytest.raises(FloatingPointError, match=r"c outside \[0, 1\]"):
        for i in range(80):
            strategy.step(i)


def test_range_check_in_3d(tmp_path, skip_if_no_taichi, monkeypatch):
    _assert_range_scan(_build_kks_3d(tmp_path / "scan3d"))
    # The 3-D CASE_2 domain is 7 % liquid, so the run stays in [0, 1] for 200 steps at 7 dt_c;
    # at 20 dt_c it leaves it at step 5 (measured).
    _bypassed_explicit_run_is_refused(_build_kks_3d(tmp_path / "run3d"), 20.0, monkeypatch)


def test_range_check_in_f32(tmp_path, skip_if_no_taichi, monkeypatch):
    model = build_kks(kks_dict(newton_tol=1e-5), tmp_path / "scan32", dtype=ti.f32)
    assert model.c.dtype == ti.f32
    _assert_range_scan(model)
    run = build_kks(kks_dict(newton_tol=1e-5), tmp_path / "run32", dtype=ti.f32)
    _bypassed_explicit_run_is_refused(run, 7.0, monkeypatch)


@pytest.mark.parametrize("update", ["subcycled", "linearly_implicit"])
def test_large_dt_concentration_update_conserves_the_owned_inventory(
    tmp_path, skip_if_no_taichi, update
):
    """20 dt_c for 10 steps: inventory drift at round-off, c in [0, 1], every phi step converged.

    Measured: subcycled 2.4e-16, linearly implicit 1.2e-16 of the inventory.
    """
    model = build_kks(kks_dict(newton_tol=1e-10), tmp_path / update, clamp_dt=())
    model.dt[None] = 20.0 * model.dt_c
    strategy = ImplicitFDStrategy(
        model,
        newton_max_iter=40,
        newton_tol=1e-6,
        finite_diff_epsilon=1e-6,
        concentration_update=update,
    )
    inventory0 = model.owned_diagnostics()["inventory"][0]
    n_cells = model.c.to_numpy().size
    for i in range(10):
        result = strategy.step(i)
        assert result.linear_converged is True
        if update == "subcycled":
            assert result.c_substeps == 20
        drift = abs(model.owned_diagnostics()["inventory"][0] - inventory0)
        # The flux form cancels exactly in exact arithmetic; allow a few ulps per cell.
        assert drift <= 4.0 * n_cells * np.finfo(np.float64).eps * abs(inventory0), (i, drift)
    c = model.c.to_numpy()
    assert c.min() > 0.0 and c.max() < 1.0
