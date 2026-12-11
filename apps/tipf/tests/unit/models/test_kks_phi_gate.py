"""``KKSModel`` phi-rate stage with a frozen activity gate and a lagged prefactor (issue #977 item 6).

Both flags off reproduce ``compute_phi_rate`` bit for bit; at the frozen state the gated stage
equals the live one; a perturbation of an exactly-pure bulk cell opens the live gate (nonzero
rate) but not the frozen one (rate stays exactly zero).
"""

from __future__ import annotations

import numpy as np
import pytest
from kks_fixture import build_kks, kks_dict

from tipf.Models.contracts import ImplicitPhiRateModel


def _rates(model):
    return (
        model.phis_rates.to_numpy().copy(),
        model.antitrapping_current.to_numpy().copy(),
        model.M_field.to_numpy().copy(),
        model.energy_density.to_numpy().copy(),
    )


def _assert_same(a, b):
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)


@pytest.fixture
def model(tmp_path, skip_if_no_taichi):
    m = build_kks(kks_dict(), tmp_path / "gate")
    m.compute_primary_terms()
    return m


def test_model_implements_the_implicit_phi_rate_protocol(model):
    assert isinstance(model, ImplicitPhiRateModel)
    stage = model.phi_rate_stage(frozen_gate=True, lagged_prefactor=True)
    model.freeze_phi_gate()
    stage()  # zero-argument, runs
    assert np.isfinite(model.phis_rates.to_numpy()).all()


@pytest.mark.usefixtures("bit_identity_cpu")
def test_both_flags_off_reproduce_compute_phi_rate_bitwise(model):
    model.compute_phi_rate()
    live = _rates(model)
    model.compute_phi_rate_implicit(False, False)
    _assert_same(live, _rates(model))


@pytest.mark.usefixtures("bit_identity_cpu")
def test_frozen_gate_and_lagged_prefactor_match_live_at_the_frozen_state(model):
    """With ``phis`` unchanged since ``freeze_phi_gate``, gate and prefactor are the live ones.

    The frozen gate alone is bitwise; the lagged prefactor reads the same numbers from another
    field, which the compiler may contract differently (1 ulp seen on arm64, cf. lesson L504).
    """
    model.compute_phi_rate()
    live = _rates(model)
    model.freeze_phi_gate()
    model.compute_phi_rate_implicit(True, False)
    _assert_same(live, _rates(model))
    model.compute_phi_rate_implicit(True, True)
    for x, y in zip(live, _rates(model), strict=True):
        np.testing.assert_allclose(y, x, rtol=1e-14, atol=1e-15)


def test_frozen_gate_keeps_pure_bulk_cells_inactive_under_perturbation(model):
    """A pure bulk block: live gate opens on a 1e-9 perturbation, frozen gate does not."""
    phis = model.phis.to_numpy()
    nx = phis.shape[0]
    # Left half exactly solid-1, right half exactly liquid: interior cells have a zero
    # Laplacian and exactly 0/1 phases, so their gate is closed.
    phis[: nx // 2] = (1.0, 0.0, 0.0)
    phis[nx // 2 :] = (0.0, 0.0, 1.0)
    model.phis.from_numpy(phis)
    model.compute_primary_terms()
    model.freeze_phi_gate()
    gate = model._phi_gate.to_numpy()
    cell = (1, phis.shape[1] // 2)  # interior of the solid block
    assert gate[cell] == 0, "the test needs a closed-gate cell"
    assert gate.sum() > 0, "the two-block interface must be active"

    # Perturb only the closed cell: liquid appears at 1e-9, solid-1 drops by the same amount.
    phis[cell] = (1.0 - 1e-9, 0.0, 1e-9)
    model.phis.from_numpy(phis)

    model.compute_phi_rate()
    live = model.phis_rates.to_numpy()
    assert np.abs(live[cell]).max() > 0.0, "the live gate opens under the perturbation"

    model.compute_phi_rate_implicit(True, False)
    frozen = model.phis_rates.to_numpy()
    assert np.all(frozen[cell] == 0.0), "the frozen gate keeps the bulk cell at zero rate"
    # The perturbation also gives the 3x3 Karma neighbourhood a nonzero Laplacian, which opens
    # the live gate there too; the frozen gate keeps those bulk cells at zero as well.
    i0, j0 = cell
    hood = np.zeros(live.shape[:2], dtype=bool)
    hood[i0 - 1 : i0 + 2, j0 - 1 : j0 + 2] = True
    assert np.all(frozen[hood] == 0.0)
    assert np.abs(live[hood]).max() > 0.0
    # Outside the neighbourhood the two stages agree bitwise (same phis, same gate state).
    np.testing.assert_array_equal(live[~hood], frozen[~hood])


def test_lagged_prefactor_reads_the_frozen_phis(model):
    """Changing ``phis`` after ``freeze_phi_gate`` changes the live stage but leaves the lagged
    prefactor on the snapshot: the two stages differ exactly where the pair weight differs."""
    model.freeze_phi_gate()
    phis = model.phis.to_numpy()
    interior = ((phis > 1e-3) & (phis < 1 - 1e-3)).any(-1)
    assert interior.any()
    phis[interior] = np.clip(phis[interior] * 0.9 + 0.1 / 3, 0, 1)
    phis /= phis.sum(-1, keepdims=True)
    model.phis.from_numpy(phis)
    model.compute_primary_terms()
    model.compute_phi_rate_implicit(False, False)
    live = model.phis_rates.to_numpy().copy()
    model.compute_phi_rate_implicit(False, True)
    lagged = model.phis_rates.to_numpy()
    assert np.abs(live - lagged)[interior].max() > 0.0
    np.testing.assert_array_equal(live[~interior], lagged[~interior])
