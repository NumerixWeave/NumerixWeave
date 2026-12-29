"""An erosion event on the device gives bitwise the state of the host reference, with fewer transfers.

``ErosionDriver._apply_new_erosion`` finds the orphans and the new elements, restates the mass
and the acceleration, freezes the orphans, restates the previous-step copies, rebuilds the
damage lumps and pins the phase fields with device kernels, and patches the host mirrors from
the compacted list of the touched nodes. ``_helpers.erosion_host_oracle`` is the same event done with
full-field numpy transfers. Checked here, on one CPU thread:

* the breathing column of the erosion tests, eroded at two steps (damage, then host latches that
  orphan nodes at both ends and nodes between two eroded elements), reaches bitwise the state of
  the host reference after every event and at the end, for every volumetric mode and both
  ``mode: delete`` and ``mode: compression_only``; the host mirrors (``orphans``, ``_deleted``,
  ``m_kin``, the corrector mass and frozen dofs, the previous-step copies) and the events agree,
  the mirrors equal their device fields, and the ledger counts agree exactly and its energies to
  rounding (1e-12 for the booked kinetic work and ``C``, the f64 tolerance for the rest);
* the same with event buffers too small for the events (the full-array fall-backs);
* the transfers of one eroding step, counted by size class, for both paths: the device event
  reads back short lists only (no nodal or element array), and the steps after it nothing.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import erosion_host_oracle
from _helpers.erosion_bar import (
    MODES,
    H,
    bar_manager,
    damage_element_nodes,
    run_steps,
    set_velocity,
)
from _helpers.transfer_count import count_transfers, summary

_NZ = 6
_DAMAGED = (0, 3)
# Host latches after the step's erosion check: (step, elements, reason code).
_LATCHES = ((41, (5,), 4), (60, (4,), 2))
_EVENT_STEPS = (41, 60)
_END = 80
_FIELDS = (
    "Displacement",
    "Velocity",
    "Acceleration",
    "Stress",
    "Mass",
    "Phi",
    "Phi0",
    "Phi_shear",
    "Phi0_shear",
    "Mass_phi",
    "Mass_phi_shear",
)


def _column(mode, erosion_mode, tmp_path, *, oracle, capacity=None, latches=_LATCHES, silent=()):
    tmp_path.mkdir(parents=True, exist_ok=True)
    erosion = {
        "enabled": True,
        "field": "spall",
        "phi_threshold": 0.99,
        "log_interval": 20,
        "mode": erosion_mode,
    }
    _mgr, strategy, sim = bar_manager(mode, _NZ, tmp_path, erosion, threads=1)
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    L = _NZ * H
    v = np.zeros_like(X)
    v[:, 2] = 20.0 * np.cos(np.pi * X[:, 2] / L)
    v[:, 0] = 4.0 * (X[:, 2] / L - 0.5)
    if capacity is not None:
        import tifem.Sim_managers.strategies._erosion as erosion_module

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(erosion_module, "_NEW_ELEMENT_CAPACITY", capacity[0])
            mp.setattr(erosion_module, "_NEW_NODE_CAPACITY", capacity[1])
            set_velocity(strategy, sim, v, erosion=True)
    else:
        set_velocity(strategy, sim, v, erosion=True)
    driver = strategy._erosion
    if oracle:
        erosion_host_oracle.install(driver)
    mech = driver.mech
    check = mech.erosion_check

    def check_and_latch():
        n = check()
        for step, elements in silent:
            if strategy._step_count == step:
                # A latch written behind the reason codes (not counted as new).
                state = mech.eroded.to_numpy()
                state[list(elements)] = 2 if erosion_mode == "compression_only" else 1
                mech.eroded.from_numpy(state)
        for step, elements, reason in latches:
            if strategy._step_count == step:
                mask = np.zeros(driver.conn.shape[0], dtype=bool)
                mask[list(elements)] = True
                n += mech.erosion_latch(mask, reason)
        return n

    mech.erosion_check = check_and_latch
    return strategy, sim, driver


def _assert_mirrors_match_the_device(strategy, sim, driver):
    """The host mirrors equal the device fields they mirror."""
    np.testing.assert_array_equal(driver._m_kin_dev.to_numpy(), driver.m_kin)
    np.testing.assert_array_equal(driver._m_corr_dev.to_numpy(), driver._corrector_mass()[:, 0])
    lumped = np.asarray(strategy._lumped_mass).reshape(driver.nnodes, -1)
    np.testing.assert_array_equal(sim.Mass.to_numpy(), lumped[:, 0])
    if strategy._mass_dev is not None and not strategy._mass_dev_stale:
        np.testing.assert_array_equal(strategy._mass_dev.to_numpy(), lumped[:, 0])
    frozen = np.asarray(strategy._frozen_dofs).reshape(driver.nnodes, -1)
    np.testing.assert_array_equal(frozen[:, 0], driver.orphans)
    if not strategy._frozen_dev_stale:
        np.testing.assert_array_equal(strategy._frozen_dev.to_numpy() != 0, frozen)


def _snapshot(strategy, sim, driver):
    out = {}
    for name in _FIELDS:
        field = getattr(sim, name, None)
        if field is not None:
            out[name] = field.to_numpy().copy()
    for name in ("orphans", "_deleted", "m_kin"):
        out[name] = np.array(getattr(driver, name))
    out["lumped_mass"] = np.array(strategy._lumped_mass)
    out["frozen_dofs"] = np.array(strategy._frozen_dofs)
    for name in ("_u_prev", "_v_prev", "_a_prev", "_F_prev", "_R_prev"):
        out[name] = getattr(driver, name)
    out["state"] = driver.mech.erosion_state().copy()
    return out


def _run(mode, erosion_mode, tmp_path, *, oracle, capacity=None, silent=()):
    strategy, sim, driver = _column(
        mode, erosion_mode, tmp_path, oracle=oracle, capacity=capacity, silent=silent
    )
    run_steps(strategy, 0, 40)
    damage_element_nodes(sim, _DAMAGED)
    snaps = []
    step = 40
    for stop in (*_EVENT_STEPS, _END):
        run_steps(strategy, step, stop - step)
        step = stop
        snaps.append(_snapshot(strategy, sim, driver))
        if not oracle:
            _assert_mirrors_match_the_device(strategy, sim, driver)
    ledger = [
        {k: v for k, v in row.items() if k not in ("time",)} for row in driver.rows
    ]  # every value, including the energies
    return snaps, list(driver.events), ledger, driver


_SUMMED = ("E_kin_eroded", "C", "balance", "balance_rel")
_COUNTS = ("step", "n_eroded", "n_new", "n_frozen_nodes")


def _assert_same(a, b):
    snaps_a, events_a, rows_a, _ = a
    snaps_b, events_b, rows_b, _ = b
    for snap_a, snap_b in zip(snaps_a, snaps_b, strict=True):
        assert snap_a.keys() == snap_b.keys()
        for name in snap_a:
            np.testing.assert_array_equal(snap_a[name], snap_b[name], err_msg=name)
    assert events_a == events_b
    # The kinetic work of a mass rebuild and C's restatement are device sums (their last bits
    # differ from numpy's). The counts are exact. The other energies (KE, the internal energies,
    # the accumulated works) are device reductions of a bitwise-equal state: one CPU thread sums
    # them in a fixed order, but under TI_ARCH=cuda (which overrides the CPU pin) their atomic
    # order is not fixed and the last bits vary from run to run, so they get the f64 tolerance.
    # Like the device sums, they are judged on the ledger's scale KE0: W_loads and W_R are
    # differences of energies of that size and carry its rounding.
    _, _, _, driver = b
    assert len(rows_a) == len(rows_b)
    for row_a, row_b in zip(rows_a, rows_b, strict=True):
        assert row_a.keys() == row_b.keys()
        for key in row_a:
            if key in _COUNTS:
                assert row_a[key] == row_b[key], key
                continue
            if key in _SUMMED:
                bound = 1e-12 * max(abs(row_a[key]), abs(row_b[key]), driver.KE0)
                if key == "balance_rel":
                    bound = 1e-12
            else:
                bound = 1e-10 * max(abs(row_a[key]), abs(row_b[key]), driver.KE0)
            assert abs(row_a[key] - row_b[key]) <= bound, (key, row_a[key], row_b[key])


@pytest.mark.parametrize("erosion_mode", ["delete", "compression_only"])
@pytest.mark.parametrize("mode", MODES)
def test_device_event_is_bitwise_the_host_reference(mode, erosion_mode, tmp_path):
    host = _run(mode, erosion_mode, tmp_path / "host", oracle=True)
    device = _run(mode, erosion_mode, tmp_path / "device", oracle=False)
    _assert_same(host, device)
    snaps, events, _rows, driver = device
    assert [event["n_new"] for event in events] == [3, 1]
    assert np.any(snaps[0]["orphans"]) and np.count_nonzero(snaps[1]["orphans"]) > np.count_nonzero(
        snaps[0]["orphans"]
    )
    if erosion_mode == "compression_only":
        np.testing.assert_array_equal(snaps[-1]["_deleted"], snaps[-1]["state"] == 2)
        assert np.count_nonzero(snaps[-1]["state"] == 1) == 2  # pressure-only: kept mass
    assert abs(driver.energies()["balance"]) < 1e-10 * driver.KE0


@pytest.mark.parametrize("erosion_mode", ["delete", "compression_only"])
def test_overflowing_event_buffers_fall_back_to_the_full_arrays(erosion_mode, tmp_path):
    # Element list of 2: the first event (3 new elements) takes the full-array path; node list
    # of 3: the second event's new orphans (4 or 8) are read back as the full orphan mask.
    host = _run("standard", erosion_mode, tmp_path / "host", oracle=True)
    device = _run("standard", erosion_mode, tmp_path / "device", oracle=False, capacity=(2, 3))
    _assert_same(host, device)
    driver = device[3]
    assert (driver._new_capacity, driver._node_capacity) == (2, 3)


# Transfers of the first eroding step (step 41 of the column: three new elements, orphans at
# both ends), by direction and size class. ``host`` is the reference path, the event as it ran
# before its masks and fills moved to the device, except that the damage lump's finiteness check
# is a device count in both paths now (the reference read two more nodal scalars before). The
# host latch of the test itself reads and writes two element-sized fields (``D->H E`` 2,
# ``H->D E`` 2) in both paths.
_HOST = {
    "delete": {
        "D->H 3N": 10,
        "D->H E": 4,
        "D->H N": 5,
        "H->D 3N": 5,
        "H->D E": 2,
        "H->D N": 7,
    },
    "compression_only": {
        "D->H 3N": 10,
        "D->H E": 5,
        "D->H N": 5,
        "H->D 3N": 5,
        "H->D E": 2,
        "H->D N": 7,
    },
}
_DEVICE = {
    # The new-element list, the new orphan nodes, the touched nodes and their new mass.
    "D->H small": 4,
    "D->H E": 2,
    "H->D E": 2,
}
_TRANSFERS = {
    "delete": {"host": _HOST["delete"], "device": _DEVICE},
    "compression_only": {"host": _HOST["compression_only"], "device": _DEVICE},
}


def _eroding_step_transfers(mode, erosion_mode, tmp_path, *, oracle, latches=_LATCHES):
    strategy, sim, driver = _column(mode, erosion_mode, tmp_path, oracle=oracle, latches=latches)
    run_steps(strategy, 0, 40)
    damage_element_nodes(sim, _DAMAGED)
    with count_transfers(driver.nnodes, driver.conn.shape[0]) as log:
        run_steps(strategy, 40, 1)
    assert len(driver.events) == 1
    with count_transfers(driver.nnodes, driver.conn.shape[0]) as after:
        run_steps(strategy, 41, 5)
    return summary(log), summary(after)


@pytest.mark.parametrize("erosion_mode", ["delete", "compression_only"])
def test_eroding_step_transfer_count(erosion_mode, tmp_path):
    host, _ = _eroding_step_transfers("standard", erosion_mode, tmp_path / "host", oracle=True)
    device, after = _eroding_step_transfers(
        "standard", erosion_mode, tmp_path / "device", oracle=False
    )
    assert host == _TRANSFERS[erosion_mode]["host"]
    assert device == _TRANSFERS[erosion_mode]["device"]
    assert after == {}  # the corrector and the ledger find their device masses current


@pytest.mark.parametrize("erosion_mode", ["delete", "compression_only"])
def test_eroding_step_moves_no_nodal_or_element_array(erosion_mode, tmp_path):
    # The route fem/26 takes (per-integrator forward Euler, coupled phase field, no wall): a
    # damage erosion that orphans nodes reads back short lists only, and the next steps nothing.
    device, after = _eroding_step_transfers(
        "standard", erosion_mode, tmp_path, oracle=False, latches=()
    )
    assert set(device) == {"D->H small"} and device["D->H small"] <= 4, device
    assert after == {}


def test_restore_after_a_failed_restatement_reuploads_the_ledger_masses(tmp_path):
    # An exception between the device restatement and the mirror install leaves the ledger's
    # device masses restated while the restored host arrays are not: the next sync uploads them.
    strategy, sim, driver = _column("standard", "delete", tmp_path, oracle=False)
    run_steps(strategy, 0, 40)
    damage_element_nodes(sim, _DAMAGED)
    snapshot = driver.capture_host_state()

    def fail(*args, **kwargs):
        raise RuntimeError("injected after the restatement")

    driver._install_mass_mirrors = fail
    with pytest.raises(RuntimeError, match="injected"):
        run_steps(strategy, 40, 1)
    driver.restore_host_state(snapshot)
    del driver._install_mass_mirrors
    assert not np.array_equal(driver._m_kin_dev.to_numpy(), driver.m_kin)  # restated on device
    driver._sync_masses()
    np.testing.assert_array_equal(driver._m_kin_dev.to_numpy(), driver.m_kin)
    np.testing.assert_array_equal(driver._m_corr_dev.to_numpy(), driver._corrector_mass()[:, 0])


@pytest.mark.parametrize("erosion_mode", ["delete", "compression_only"])
@pytest.mark.parametrize(
    "silent",
    [
        # End element: its nodes become orphans the new-element list does not name.
        ((1, (5,)),),
        # Interior element: its lower nodes keep a live element and silently lose its mass.
        ((1, (2,)),),
    ],
    ids=["orphaning", "mass_only"],
)
def test_latch_without_a_reason_code_heals_as_the_host_reference(erosion_mode, silent, tmp_path):
    # A latch written behind the reason codes before an event: the event's scalar checks send
    # it to the full-array path, which rebuilds mass, orphans and mirrors from the latch.
    host = _run("standard", erosion_mode, tmp_path / "host", oracle=True, silent=silent)
    device = _run("standard", erosion_mode, tmp_path / "device", oracle=False, silent=silent)
    _assert_same(host, device)
