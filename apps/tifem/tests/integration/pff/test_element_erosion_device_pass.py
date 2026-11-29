"""The erosion pass runs on the device: a step without an erosion event reads only scalars back.

On the per-integrator explicit route (the one fem/26 takes), ``ErosionDriver.pass_`` keeps the
ledger's previous-step copies on the device and reduces the ledger increments, the log-row
energies and the collapse trigger there. Checked here:

* N steps with ``min_cfl_ratio`` set and log rows written, but no erosion, transfer no array
  between device and host;
* the device collapse latch picks the elements, step and reason code of the numpy form
  (``explicit_dynamic._characteristic_lengths``) on HEX8, HEX20, TET4 and TET10 meshes, and on
  the HEX8 / HEX20 closing columns step by step;
* the device ledger sums equal the numpy sums to 1e-12 of the summed operand magnitudes, with
  the multiply-adds rounded separately or contracted into FMAs (as on CUDA);
* the masked kernels of an erosion event (freeze, phase pin, reaction restatement) equal the
  numpy assignments bit for bit; the grouped damage-lump support check and the lump's nonfinite
  count equal their numpy forms; the device orphan masks, the compacted new elements and their
  new orphan nodes equal ``orphan_nodes`` and the host masks on HEX8, HEX20, TET4 and TET10
  grids with random latches, under both erosion modes.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from _helpers.erosion_bar import (
    H,
    bar_manager,
    damage_element_nodes,
    run_steps,
    set_velocity,
)

from tifem.Sim_managers.strategies.explicit_dynamic import _characteristic_lengths

_NZ = 7


def _closing_column(tmp_path, mode, erosion, speed=20.0, damaged=()):
    _mgr, strategy, sim = bar_manager(mode, _NZ, tmp_path, erosion)
    if damaged:
        damage_element_nodes(sim, damaged)
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    v = np.zeros_like(X)
    v[:, 2] = -speed * np.sign(X[:, 2] - 0.5 * _NZ * H)
    set_velocity(strategy, sim, v, erosion=True)
    return strategy, sim


def test_steps_without_erosion_read_no_array_back(tmp_path, monkeypatch):
    # fem/26 at 2.95 M HEX8 spent 8.8 s per step in a host recomputation of every element's
    # CFL length, and read the nodal state back for the ledger every step.
    from taichi.lang.field import Field, ScalarField
    from taichi.lang.matrix import MatrixField

    erosion = {"enabled": True, "phi_threshold": 0.99, "min_cfl_ratio": 0.1, "log_interval": 3}
    strategy, _sim = _closing_column(tmp_path, "standard", erosion, speed=2.0)
    driver = strategy._erosion
    run_steps(strategy, 0, 2)  # compile every kernel of the step
    rows = len(driver.rows)

    def no_transfer(self, *args, **kwargs):
        raise AssertionError(
            f"array transfer of a {tuple(self.shape)} field in a step without erosion"
        )

    def scalar_items_only(getitem):
        # A one-entry field (a device maximum, a counter) is a scalar read.
        def checked(self, key):
            if int(np.prod(self.shape)) > 1:
                raise AssertionError(f"element read of a {tuple(self.shape)} array field")
            return getitem(self, key)

        return checked

    # The two concrete field classes override every method patched here.
    with monkeypatch.context() as ctx:
        for cls in (Field, ScalarField, MatrixField):
            ctx.setattr(cls, "to_numpy", no_transfer)
            ctx.setattr(cls, "from_numpy", no_transfer)
            ctx.setattr(cls, "__getitem__", scalar_items_only(cls.__getitem__))
        run_steps(strategy, 2, 9)
    assert driver.events == []
    assert len(driver.rows) == rows + 3  # log rows need no transfer either
    assert not np.any(strategy._mech_op.integrator.erosion_state())
    assert abs(driver.energies()["balance"]) < 1e-10 * driver.KE0


def _distorted_grid(n: int, nverts: int, seed: int = 0):
    """Nodes, connectivity (``nverts`` per element) and a random displacement of an n^3 grid.

    HEX20 / TET10 rows repeat corner ids in their midside slots: the length reads corners only.
    """
    rng = np.random.default_rng(seed)
    X = np.stack(np.meshgrid(*[np.arange(n + 1.0)] * 3, indexing="ij"), -1).reshape(-1, 3) * 1e-5
    i, j, k = (a.ravel() for a in np.meshgrid(*[np.arange(n)] * 3, indexing="ij"))

    def nid(a, b, c):
        return (a * (n + 1) + b) * (n + 1) + c

    hexes = np.stack(
        [
            nid(i, j, k),
            nid(i + 1, j, k),
            nid(i + 1, j + 1, k),
            nid(i, j + 1, k),
            nid(i, j, k + 1),
            nid(i + 1, j, k + 1),
            nid(i + 1, j + 1, k + 1),
            nid(i, j + 1, k + 1),
        ],
        axis=1,
    )
    tets = np.concatenate(
        [
            hexes[:, c]
            for c in ([0, 1, 3, 4], [1, 2, 3, 6], [1, 4, 5, 6], [3, 4, 6, 7], [1, 3, 4, 6])
        ]
    )
    conn = {
        8: hexes,
        20: np.concatenate([hexes, hexes, hexes[:, :4]], axis=1),
        4: tets,
        10: np.concatenate([tets, tets, tets[:, :2]], axis=1),
    }[nverts]
    u = rng.normal(scale=1.5e-6, size=X.shape)
    return X, conn, u


def _length_fields(X, conn, u):
    import taichi as ti

    position = ti.Vector.field(3, ti.f64, shape=X.shape[0])
    position.from_numpy(X)
    disp = ti.Vector.field(3, ti.f64, shape=X.shape[0])
    disp.from_numpy(u)
    icon = ti.field(ti.i32, shape=conn.shape)
    icon.from_numpy(conn.astype(np.int32))
    return position, disp, icon


@pytest.mark.parametrize("nverts", [8, 20, 4, 10])
def test_device_collapse_latch_matches_the_numpy_form(nverts):
    import taichi as ti

    from tifem.Sim_managers.strategies._erosion_kernels import (
        collapse_latch_kernel,
        element_lengths_kernel,
    )

    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, log_level=ti.WARN)
    X, conn, u = _distorted_grid(5, nverts)
    position, disp, icon = _length_fields(X, conn, u)
    nelm = conn.shape[0]
    ref = ti.field(ti.f64, shape=nelm)
    cur = ti.field(ti.f64, shape=nelm)
    element_lengths_kernel(position, disp, icon, False, ref)
    element_lengths_kernel(position, disp, icon, True, cur)
    ref_np = _characteristic_lengths(X, conn)
    cur_np = _characteristic_lengths(X + u, conn)
    # det by cofactors (device) vs LU (numpy): equal to rounding, the CFL refresh's tolerance.
    np.testing.assert_allclose(ref.to_numpy(), ref_np, rtol=1e-12)
    np.testing.assert_allclose(cur.to_numpy(), cur_np, rtol=1e-12)

    ratio_np = cur_np / ref_np
    # Half of the elements collapse; the threshold lies between two neighbouring ratios.
    ordered = np.sort(ratio_np)
    ratio = float(0.5 * (ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2]))
    # No element sits within the rounding tolerance of the threshold: the comparison cannot flip.
    assert np.min(np.abs(ratio_np / ratio - 1.0)) > 1e-10
    for pressure_only in (False, True):
        state0 = np.random.default_rng(2).integers(0, 3, nelm).astype(np.int8)
        if not pressure_only:
            state0[state0 == 2] = 1
        eroded = ti.field(ti.i8, shape=nelm)
        eroded.from_numpy(state0)
        reason = ti.field(ti.i8, shape=nelm)
        n = collapse_latch_kernel(
            position, disp, icon, eroded, reason, ref, ratio, 2 if pressure_only else 1, 4
        )
        expected = (state0 == 0) & (cur_np < ratio * ref_np)
        assert n == np.count_nonzero(expected) > 0
        state = state0.copy()
        state[expected] = 2 if pressure_only else 1
        np.testing.assert_array_equal(eroded.to_numpy(), state)
        np.testing.assert_array_equal(reason.to_numpy(), np.where(expected, 4, 0))


def _numpy_collapse(driver):
    """The collapse set of the numpy form at the current state (before the device latch)."""
    sim = driver.sim
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    u = np.asarray(sim.Displacement.to_numpy(), dtype=np.float64)
    lengths = _characteristic_lengths(X + u, driver.conn)
    ref = _characteristic_lengths(X, driver.conn)
    np.testing.assert_allclose(driver._length_ref.to_numpy(), ref, rtol=1e-12)
    live = driver.mech.erosion_state() == 0
    margin = np.abs(lengths / (driver.min_cfl_ratio * ref) - 1.0)
    return live & (lengths < driver.min_cfl_ratio * ref), float(np.min(margin[live]))


@pytest.mark.parametrize("mode", ["standard", "hex20"])
def test_column_collapse_matches_the_numpy_form_step_by_step(mode, tmp_path):
    erosion = {"enabled": True, "phi_threshold": None, "min_cfl_ratio": 0.995, "log_interval": 5}
    strategy, _sim = _closing_column(tmp_path, mode, erosion)
    driver = strategy._erosion
    latch = driver._latch_collapsed
    seen = []

    def checked_latch():
        expected, margin = _numpy_collapse(driver)
        before = driver.mech.erosion_state().copy()
        n = latch()
        after = driver.mech.erosion_state()
        reasons = driver.mech.erosion_new_reasons()
        new = (before == 0) & (after != 0)
        np.testing.assert_array_equal(new, expected)
        np.testing.assert_array_equal(reasons[new], 4)
        assert n == np.count_nonzero(expected)
        assert margin > 1e-10, margin  # no live element at the threshold
        seen.append(n)
        return n

    driver._latch_collapsed = checked_latch
    run_steps(strategy, 0, 30)
    # Elements of the closing column collapse within the window, each latched once.
    assert sum(seen) >= 1
    assert np.count_nonzero(driver.mech.erosion_state()) == sum(seen)
    assert abs(driver.energies()["balance"]) < 1e-10 * driver.KE0


_fma_scalar = np.frompyfunc(lambda x, y, z: float(Fraction(x) * Fraction(y) + Fraction(z)), 3, 1)


def _fma(x, y, z):
    """Correctly rounded ``x * y + z`` elementwise: a contracted multiply-add, as CUDA emits."""
    return np.asarray(_fma_scalar(*np.broadcast_arrays(x, y, z)), dtype=np.float64)


def _numpy_ledger(driver, dt, *, contract=False):
    """Numpy form of ``ledger_step_kernel``: the increments and the rounding scale of each.

    ``R = M a + F`` (with ``a = -F / m`` from the corrector) and the kinematic defect (``v`` and
    ``u`` are the corrector's and predictor's own formulas) cancel to rounding on free dofs, so
    the sum of their terms' magnitudes is itself rounding: on CUDA, where multiply-adds are
    contracted into FMAs whatever ``fast_math`` says (lesson L504), it moves by O(1) of itself.
    The scale is therefore the magnitude of the operands each term is formed from. ``contract``
    evaluates the multiply-adds as FMAs, so the CPU run checks that the comparison holds under
    the CUDA rounding too.
    """
    u, F, a, v = driver._disp(), driver._force(), driver._acc(), driver._vel()
    m = driver._corrector_mass()
    u0, F0, R0, a0, v0 = (driver._u_prev, driver._F_prev, driver._R_prev, driver._a_prev,
                          driver._v_prev)  # fmt: skip
    du = u - u0
    if contract:
        R = _fma(m, a, F)
        c = m * _fma(a, a, -(a0 * a0))
        du_tilde = u - _fma(0.5 * dt * dt, a0, _fma(dt, v0, u0))
        v_star = _fma(0.5 * dt, a0 + a, v0)
        kinetic = _fma(v, v, -(v_star * v_star))
    else:
        R = m * a + F
        c = m * (a * a - a0 * a0)
        du_tilde = u - (u0 + dt * v0 + 0.5 * dt * dt * a0)
        v_star = v0 + 0.5 * dt * (a0 + a)
        kinetic = v * v - v_star * v_star
    terms = [(F0 + F) * du, (R0 + R) * du, c]
    defect = m * (0.5 * kinetic - 0.5 * (a0 + a) * du_tilde)
    abs_u = np.abs(u) + np.abs(u0)
    abs_v_star = np.abs(v0) + 0.5 * dt * (np.abs(a0) + np.abs(a))
    abs_u_pred = abs_u + dt * np.abs(v0) + 0.5 * dt * dt * np.abs(a0)
    defect_scale = m * (
        0.5 * (v * v + abs_v_star * abs_v_star) + 0.5 * (np.abs(a0) + np.abs(a)) * abs_u_pred
    )
    scales = [
        (np.abs(F0) + np.abs(F)) * abs_u,
        (np.abs(R0) + np.abs(m * a) + np.abs(F)) * abs_u,
        m * (a * a + a0 * a0),
    ]
    wall = np.zeros_like(defect, dtype=bool)
    for contact in driver.strategy._get_contacts():
        if contact.active:
            wall[contact.nodes[contact.touching], contact.comp] = True
    bc = np.zeros_like(wall)
    for field in ("velocity", "displacement"):
        mask = getattr(driver.strategy._get_constraints(field), "mask", None)
        if mask is not None:
            bc |= np.broadcast_to(np.asarray(mask.to_numpy() != 0).reshape(len(u), -1), bc.shape)
    bc &= ~wall
    for sel in (wall, bc, ~(wall | bc)):
        terms.append(np.where(sel, defect, 0.0))
        scales.append(np.where(sel, defect_scale, 0.0))
    return np.array([t.sum() for t in terms]), np.array([s.sum() for s in scales])


def test_device_ledger_sums_match_the_numpy_sums(tmp_path):
    # The damaged end element erodes on the first step (an event: mass, freezing, restatement);
    # the closing halves keep the sums away from zero.
    erosion = {"enabled": True, "field": "spall", "phi_threshold": 0.99, "log_interval": 2}
    strategy, _sim = _closing_column(tmp_path, "standard", erosion, damaged=[0])
    driver = strategy._erosion
    step = driver._ledger_step
    worst = []

    def checked_step(dt):
        expected, magnitude = _numpy_ledger(driver, dt)
        contracted, _ = _numpy_ledger(driver, dt, contract=True)
        sums = np.array(step(dt))
        scale = np.maximum(magnitude, np.finfo(float).tiny)
        worst.append(np.max(np.abs(sums - expected) / scale))
        worst.append(np.max(np.abs(contracted - expected) / scale))
        return tuple(sums)

    driver._ledger_step = checked_step
    run_steps(strategy, 0, 20)
    assert driver.events and driver.events[0]["n_new"] == 1
    assert max(worst) <= 1e-12, max(worst)

    ke, e_live, e_ero, n_eroded = driver._row_sums()
    v = driver._vel()
    work = driver.mech.erosion_element_work()
    eroded = driver.mech.erosion_mask()
    assert ke == pytest.approx(0.5 * np.sum(driver.m_kin[:, None] * v * v), rel=1e-12)
    assert e_live == pytest.approx(work[~eroded].sum(), rel=1e-12)
    assert e_ero == pytest.approx(work[eroded].sum(), rel=1e-12)
    assert n_eroded == np.count_nonzero(eroded) == 1
    assert abs(driver.energies()["balance"]) < 1e-10 * driver.KE0


def _cpu():
    import taichi as ti

    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, log_level=ti.WARN)
    return ti


def test_mask_kernels_match_the_numpy_assignments():
    # The device freeze, phase pin and reaction restatement are the numpy ``data[mask] = x``
    # (NaN entries included: assigned, not scaled) bit for bit.
    ti = _cpu()
    from tifem.Sim_managers.strategies._erosion_kernels import (
        fill_on_mask_kernel,
        restate_frozen_reaction_kernel,
        zero_on_mask_kernel,
    )

    rng = np.random.default_rng(3)
    n = 257
    mask = rng.random(n) < 0.3
    mask_dev = ti.field(ti.i8, shape=n)
    mask_dev.from_numpy(mask.astype(np.int8))
    vectors = [rng.normal(size=(n, 3)) for _ in range(2)]
    vectors[0][5] = np.nan
    vec_dev = []
    for data in vectors:
        field = ti.Vector.field(3, ti.f64, shape=n)
        field.from_numpy(data)
        vec_dev.append(field)
    zero_on_mask_kernel(tuple(vec_dev), mask_dev)
    for data, field in zip(vectors, vec_dev, strict=True):
        expected = data.copy()
        expected[mask] = 0.0
        np.testing.assert_array_equal(field.to_numpy(), expected)

    scalars = [rng.normal(size=n), rng.normal(size=n).astype(np.float32)]
    sca_dev = []
    for data in scalars:
        field = ti.field(ti.f64 if data.dtype == np.float64 else ti.f32, shape=n)
        field.from_numpy(data)
        sca_dev.append(field)
    fill_on_mask_kernel(tuple(sca_dev), mask_dev, 1.0)
    for data, field in zip(scalars, sca_dev, strict=True):
        expected = data.copy()
        expected[mask] = 1.0
        np.testing.assert_array_equal(field.to_numpy(), expected)

    r_prev, f_prev = vec_dev
    r_np, f_np = r_prev.to_numpy(), f_prev.to_numpy()
    restate_frozen_reaction_kernel(r_prev, f_prev, mask_dev)
    r_np[mask] = f_np[mask]
    np.testing.assert_array_equal(r_prev.to_numpy(), r_np)


def test_phase_mass_check_and_nonfinite_count_match_numpy():
    # The grouped damage-lump check (finite, positive on live nodes, zero on orphans) and the
    # lump's nonfinite count, on the device, against their numpy forms.
    ti = _cpu()
    from tifem.FE_integrators._pf_base import _nonfinite_count_kernel
    from tifem.Sim_managers.strategies._erosion_kernels import phase_mass_violations_kernel

    rng = np.random.default_rng(4)
    n = 301
    orphans = rng.random(n) < 0.2
    mask_dev = ti.field(ti.i8, shape=n)
    mask_dev.from_numpy(orphans.astype(np.int8))
    for dtype, ti_dtype in ((np.float64, ti.f64), (np.float32, ti.f32)):
        data = np.where(orphans, 0.0, rng.uniform(0.5, 2.0, n)).astype(dtype)
        field = ti.field(ti_dtype, shape=n)
        field.from_numpy(data)
        assert phase_mass_violations_kernel(field, mask_dev) == 0
        assert _nonfinite_count_kernel(field) == 0
        live = np.flatnonzero(~orphans)
        dead = np.flatnonzero(orphans)
        bad = data.copy()
        bad[live[:3]] = (np.nan, np.inf, -1.0)
        bad[live[3]] = 0.0
        bad[dead[:2]] = (1.0, -np.inf)
        field.from_numpy(bad)
        expected = ~np.isfinite(bad) | (~orphans & ~(bad > 0.0)) | (orphans & (bad != 0.0))
        assert phase_mass_violations_kernel(field, mask_dev) == np.count_nonzero(expected) == 6
        assert _nonfinite_count_kernel(field) == np.count_nonzero(~np.isfinite(bad)) == 3


@pytest.mark.parametrize("pressure_only", [False, True])
@pytest.mark.parametrize("nverts", [8, 20, 4, 10])
def test_device_orphans_and_new_elements_match_the_host_form(nverts, pressure_only):
    # Random latches over two events on an n^3 grid: the device orphan masks equal
    # ``orphan_nodes``, the compacted new elements and their reasons equal the host masks, and
    # the new orphan nodes are exactly the nodes that became orphans.
    ti = _cpu()
    from tifem.FE_integrators._erosion import orphan_nodes
    from tifem.Sim_managers.strategies._erosion_kernels import (
        compact_new_elements_kernel,
        new_orphan_nodes_kernel,
        orphan_masks_kernel,
        referenced_nodes_kernel,
    )

    X, conn, _u = _distorted_grid(4, nverts)
    # One node no element references: never an orphan.
    nnodes = X.shape[0] + 1
    nelm = conn.shape[0]
    icon = ti.field(ti.i32, shape=conn.shape)
    icon.from_numpy(conn.astype(np.int32))
    referenced = ti.field(ti.i8, shape=nnodes)
    referenced_nodes_kernel(icon, referenced)
    np.testing.assert_array_equal(
        referenced.to_numpy() != 0, np.isin(np.arange(nnodes), conn.reshape(-1))
    )
    count, count_pf = (ti.field(ti.i32, shape=nnodes) for _ in range(2))
    orphan, orphan_pf = (ti.field(ti.i8, shape=nnodes) for _ in range(2))
    eroded = ti.field(ti.i8, shape=nelm)
    reason = ti.field(ti.i8, shape=nelm)
    slot = ti.field(ti.i32, shape=())
    capacity = nelm
    new_buf = ti.Vector.field(3, ti.i32, shape=capacity)
    node_buf = ti.field(ti.i32, shape=nverts * capacity)
    rng = np.random.default_rng(nverts + 10 * pressure_only)
    state = np.zeros(nelm, dtype=np.int8)
    gone_state = 2 if pressure_only else 1
    orphans_before = np.zeros(nnodes, dtype=bool)
    for fraction in (0.35, 0.5):
        live = state == 0
        hit = live & (rng.random(nelm) < fraction)
        new_state = rng.integers(1, 3, nelm) if pressure_only else np.ones(nelm)
        # compression_only: pressure-only elements (1) may also be deleted now (1 -> 2).
        promote = (state == 1) & (rng.random(nelm) < 0.3) if pressure_only else np.zeros(nelm, bool)
        codes = np.zeros(nelm, dtype=np.int8)
        codes[hit] = rng.integers(1, 5, np.count_nonzero(hit))
        codes[promote] = 3
        state = state.copy()
        state[hit] = new_state[hit]
        state[promote] = 2
        eroded.from_numpy(state)
        reason.from_numpy(codes)

        counts = compact_new_elements_kernel(reason, eroded, slot, new_buf)
        n_new, n_eroded = int(counts[0]), int(counts[1])
        assert n_new == np.count_nonzero(codes) > 0
        assert n_eroded == np.count_nonzero(state)
        entries = new_buf.to_numpy()[:n_new]
        order = np.argsort(entries[:, 0])
        np.testing.assert_array_equal(entries[order, 0], np.flatnonzero(codes))
        np.testing.assert_array_equal(entries[order, 1], codes[codes != 0])
        np.testing.assert_array_equal(entries[order, 2], state[codes != 0])

        counts = orphan_masks_kernel(
            icon, eroded, referenced, count, count_pf, orphan, orphan_pf, pressure_only
        )
        n_mech, n_pf = int(counts[0]), int(counts[1])
        gone = state == 2 if pressure_only else state != 0
        expected = np.append(orphan_nodes(conn, gone, nnodes - 1), False)
        expected_pf = np.append(orphan_nodes(conn, state != 0, nnodes - 1), False)
        np.testing.assert_array_equal(orphan.to_numpy() != 0, expected)
        assert n_mech == np.count_nonzero(expected)
        assert n_pf == np.count_nonzero(expected_pf)
        if pressure_only:
            np.testing.assert_array_equal(orphan_pf.to_numpy() != 0, expected_pf)

        found = new_orphan_nodes_kernel(new_buf, n_new, gone_state, icon, orphan, slot, node_buf)
        new_nodes = np.unique(node_buf.to_numpy()[:found])
        np.testing.assert_array_equal(new_nodes, np.flatnonzero(expected & ~orphans_before))
        orphans_before = expected
    assert np.any(orphans_before)


def test_mass_restatement_kernels_match_the_numpy_form():
    # The device mass restatement against the numpy form of the erosion event: the kept and
    # rebuilt mass and its support check, the restated acceleration and masses (bitwise), the
    # booked kinetic work and C's change (device sums, 1e-12 relative) and the compacted list
    # of touched nodes.
    ti = _cpu()
    from tifem.Sim_managers.strategies._erosion_kernels import (
        compact_touched_kernel,
        erosion_energy_kernel,
        erosion_restate_kernel,
        keep_untouched_mass_kernel,
    )

    rng = np.random.default_rng(5)
    n = 403
    orphans = rng.random(n) < 0.15
    touched = orphans | (rng.random(n) < 0.2)
    m_old = rng.uniform(0.5, 2.0, n)
    m_old[orphans & (rng.random(n) < 0.5)] = 0.0  # earlier orphans: no kinetic mass
    rebuilt = np.where(orphans, 0.0, rng.uniform(0.5, 2.0, n))
    previous = np.where(m_old > 0.0, m_old, 1.0)  # sim.Mass before: placeholder 1 on orphans
    v = rng.normal(size=(n, 3))
    a = rng.normal(size=(n, 3))
    h = 0.125e-14

    def field(values, dtype=ti.f64):
        out = ti.field(dtype, shape=n)
        out.from_numpy(values)
        return out

    def vector(values, dtype=ti.f64):
        out = ti.Vector.field(3, dtype, shape=n)
        out.from_numpy(values)
        return out

    mass = field(rebuilt)
    mass_old = field(previous)
    # More than noise on an untouched live node: an element left unlisted.
    lost = previous.copy()
    moved = np.flatnonzero(~(touched | orphans))[:3]
    lost[moved] *= 0.75
    mass.from_numpy(np.where(touched | orphans, rebuilt, lost))
    counts = keep_untouched_mass_kernel(
        mass,
        field(previous),
        field(touched.astype(np.int8), ti.i8),
        field(orphans.astype(np.int8), ti.i8),
        1e-10,
        False,
    )
    assert int(counts[1]) == 3
    touched_dev = field(touched.astype(np.int8), ti.i8)
    orphan_dev = field(orphans.astype(np.int8), ti.i8)
    # The untouched live nodes' rebuilt mass is their old one up to reordering noise.
    noisy = np.where(touched | orphans, rebuilt, previous * (1.0 + 1e-14))
    mass.from_numpy(noisy)
    for write in (False, True):
        counts = keep_untouched_mass_kernel(mass, mass_old, touched_dev, orphan_dev, 1e-10, write)
        assert (int(counts[0]), int(counts[1])) == (0, 0)
        if not write:
            np.testing.assert_array_equal(mass.to_numpy(), noisy)  # checked, not written
    m_new = np.where(touched | orphans, rebuilt, previous)
    np.testing.assert_array_equal(mass.to_numpy(), m_new)

    # numpy form (as the host path computes it)
    m_new = np.where(orphans, 0.0, m_new)
    live = m_new > 0.0
    a_new = np.zeros_like(a)
    a_new[live] = a[live] * (m_old[live] / m_new[live])[:, None]
    e_before = np.sum(m_old[:, None] * (0.5 * v * v - h * a * a))
    e_after = np.sum(m_new[:, None] * (0.5 * v * v - h * a_new * a_new))
    d_ama = np.sum(m_new[:, None] * a_new * a_new) - np.sum(m_old[:, None] * a * a)

    m_kin = field(m_old)
    vel, acc = vector(v), vector(a)
    sums = erosion_energy_kernel(mass, m_kin, vel, acc, orphan_dev, touched_dev, h)
    scale = np.sum(np.abs(m_old[:, None] * (0.5 * v * v - h * a * a)))
    assert abs(float(sums[0]) - (e_before - e_after)) <= 1e-12 * scale
    assert abs(float(sums[1]) - d_ama) <= 1e-12 * np.sum(m_old[:, None] * a * a)
    assert float(sums[2]) == 0.0

    # Untouched live nodes are not written at all: give them values the restatement would
    # change (an inconsistent kinetic mass, sentinels) and check they survive.
    changed = touched | orphans
    sentinel = np.where(changed, 0.0, -7.0)
    m_corr = field(sentinel)
    mass_dev = field(sentinel)
    frozen = ti.Vector.field(3, ti.i8, shape=n)
    frozen.from_numpy(np.repeat(np.where(changed, 0, 5).astype(np.int8)[:, None], 3, 1))
    m_kin_odd = np.where(changed, m_old, 1.5 * m_old + 0.25)
    m_kin.from_numpy(m_kin_odd)
    erosion_restate_kernel(
        mass, m_kin, acc, orphan_dev, touched_dev, m_corr, frozen, mass_dev, True
    )
    m_solve = np.where(orphans, 1.0, m_new)
    np.testing.assert_array_equal(acc.to_numpy(), a_new)  # untouched: a (m / m) = a, unwritten
    np.testing.assert_array_equal(m_kin.to_numpy(), np.where(changed, m_new, m_kin_odd))
    np.testing.assert_array_equal(mass.to_numpy(), m_solve)  # untouched: the kept mass
    for out in (m_corr, mass_dev):
        np.testing.assert_array_equal(out.to_numpy(), np.where(changed, m_solve, -7.0))
    np.testing.assert_array_equal(
        frozen.to_numpy(), np.repeat(np.where(changed, orphans, 5)[:, None], 3, 1)
    )

    slot = ti.field(ti.i32, shape=())
    ids = ti.field(ti.i32, shape=n)
    values = ti.field(ti.f64, shape=n)
    count = compact_touched_kernel(touched_dev, m_corr, slot, ids, values)
    assert count == np.count_nonzero(touched)
    order = np.argsort(ids.to_numpy()[:count])
    np.testing.assert_array_equal(ids.to_numpy()[:count][order], np.flatnonzero(touched))
    np.testing.assert_array_equal(values.to_numpy()[:count][order], m_solve[touched])

    # A rebuilt mass that breaks the support is counted: zero on a live node, mass on an orphan.
    bad = rebuilt.copy()
    bad[np.flatnonzero(touched & ~orphans)[0]] = 0.0
    bad[np.flatnonzero(orphans)[0]] = 2.0
    mass.from_numpy(bad)
    counts = keep_untouched_mass_kernel(mass, mass_old, touched_dev, orphan_dev, 1e-10, True)
    assert int(counts[0]) == 2


def test_collapse_latch_uses_the_shared_reason_field_without_ero_new():
    # The grouped assembly (GroupedErosion) has no ``_ero_new``: the collapse latch writes its
    # reason codes into the shared state's field.
    import types

    import taichi as ti

    from tifem.Sim_managers.strategies._erosion import ErosionDriver
    from tifem.Sim_managers.strategies._erosion_kernels import element_lengths_kernel

    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, log_level=ti.WARN)
    X, conn, u = _distorted_grid(3, 8)
    position, disp, icon = _length_fields(X, conn, u)
    nelm = conn.shape[0]
    ref = ti.field(ti.f64, shape=nelm)
    element_lengths_kernel(position, disp, icon, False, ref)
    eroded = ti.field(ti.i8, shape=nelm)
    reason = ti.field(ti.i8, shape=nelm)
    fake = types.SimpleNamespace(
        sim=types.SimpleNamespace(position=position, Displacement=disp, ICON=icon),
        mech=types.SimpleNamespace(eroded=eroded, state=types.SimpleNamespace(reason=reason)),
        _length_ref=ref,
        min_cfl_ratio=10.0,  # every element is "collapsed"
        pressure_only=False,
    )
    fake._reason_field = types.MethodType(ErosionDriver._reason_field, fake)
    assert ErosionDriver._latch_collapsed(fake) == nelm
    np.testing.assert_array_equal(reason.to_numpy(), 4)
    np.testing.assert_array_equal(eroded.to_numpy(), 1)


def test_device_sums_of_an_f32_run_are_f64_sums():
    # default_fp = f32 and f32 nodal fields: the log-row sums and the erosion kinetic work still
    # accumulate in f64 and equal numpy's f64 sums of the same values to 1e-12.
    import taichi as ti

    from tifem.Sim_managers.strategies._erosion_kernels import (
        erosion_energy_kernel,
        ledger_row_kernel,
    )

    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32, offline_cache=False, log_level=ti.WARN)
    rng = np.random.default_rng(6)
    n, nelm = 20000, 15000
    v = rng.normal(size=(n, 3)).astype(np.float32)
    a = rng.normal(size=(n, 3)).astype(np.float32)
    m = rng.uniform(0.5, 2.0, n).astype(np.float32)
    m_old = (m * rng.uniform(0.9, 1.1, n)).astype(np.float32)
    w = rng.normal(size=nelm).astype(np.float32)
    gone = rng.random(nelm) < 0.3
    orphans = rng.random(n) < 0.05

    def scalar(values, dtype):
        out = ti.field(dtype, shape=values.shape)
        out.from_numpy(values)
        return out

    def vector(values):
        out = ti.Vector.field(3, ti.f32, shape=values.shape[0])
        out.from_numpy(values)
        return out

    vel, acc = vector(v), vector(a)
    mass, mass_old = scalar(m, ti.f32), scalar(m_old, ti.f32)
    work, eroded = scalar(w, ti.f32), scalar(gone.astype(np.int8), ti.i8)
    orphan = scalar(orphans.astype(np.int8), ti.i8)

    def close(device, expected, magnitude):
        assert abs(float(device) - expected) <= 1e-12 * magnitude, (float(device), expected)

    v64, a64, m64, mo64, w64 = (x.astype(np.float64) for x in (v, a, m, m_old, w))
    sums = ledger_row_kernel(vel, mass, work, eroded)
    kinetic = m64[:, None] * v64 * v64
    close(sums[0], kinetic.sum(), kinetic.sum())
    close(sums[1], w64[~gone].sum(), np.abs(w64).sum())
    close(sums[2], w64[gone].sum(), np.abs(w64).sum())
    assert float(sums[3]) == np.count_nonzero(gone)

    h = 0.125
    m_new = np.where(orphans, 0.0, m64)
    a_new = np.zeros_like(a64)
    live = m_new > 0.0
    a_new[live] = a64[live] * (mo64[live] / m_new[live])[:, None]
    before = mo64[:, None] * (0.5 * v64 * v64 - h * a64 * a64)
    after = m_new[:, None] * (0.5 * v64 * v64 - h * a_new * a_new)
    everywhere = scalar(np.ones(n, dtype=np.int8), ti.i8)
    sums = erosion_energy_kernel(mass, mass_old, vel, acc, orphan, everywhere, h)
    close(sums[0], (before - after).sum(), np.abs(before).sum() + np.abs(after).sum())
    d_ama = m_new[:, None] * a_new * a_new - mo64[:, None] * a64 * a64
    close(sums[1], d_ama.sum(), np.abs(d_ama).sum())
    assert float(sums[2]) == 0.0
