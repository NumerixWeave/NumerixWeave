"""``local_czm_fields``: the device local-CZM record, its strain gather and its wiring.

``SimData.strain`` carries a compatible gradient under the Rotated/FD symbols,
so the gather must hand the local solve only its symmetric part; the device
solve must equal the ticonstit host oracle on that part; restored constituent
degradation is all a re-solve needs; and woven pairs are built and degraded by
their own constituent phase ids.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi fields below.

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

ti = pytest.importorskip("taichi")

from ticonstit.CohesiveChen2021 import resolve_chen2021_params
from ticonstit.CompositeLocalCZM import solve_local_czm_batch
from ticonstit.utils.elastic_tensor import isotropic_C4_from_Ev
from tifft.domains import local_czm_fields as local_fields
from tifft.domains.local_czm_fields import (
    build_local_czm_record,
    gather_local_czm_strain,
    read_local_czm_stats,
    reset_local_czm_stats,
    set_local_czm_constituent_degradation,
    solve_local_czm_record,
)
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge

SHAPE = (2, 2, 2)
VOXELS = np.array([0, 7], dtype=np.int32)
N = int(VOXELS.size)


def _law():
    return resolve_chen2021_params(
        {
            "t0n": 53.0,
            "t0t": 105.0,
            "GIc": 0.5,
            "GIIc": 0.9,
            "eta": 0.99,
            "mu_interface": 0.0,
            "viscosity": 0.0,
        }
    )


def _geometry():
    return {
        "normals": np.tile(np.array([0.0, 1.0, 0.0]), (N, 1)),
        "a_gamma": np.full(N, 40.0),
        "f_yarn": np.full(N, 0.45),
        "f_matrix": np.full(N, 0.55),
    }


def _fields():
    """A symmetric strain and the skew part a Rotated gradient field carries."""
    rng = np.random.default_rng(20260915)
    sym = rng.normal(scale=1.0e-4, size=(*SHAPE, 3, 3))
    sym = 0.5 * (sym + np.swapaxes(sym, -1, -2))
    skew = rng.normal(scale=1.0e-4, size=(*SHAPE, 3, 3))
    skew = 0.5 * (skew - np.swapaxes(skew, -1, -2))
    return sym, skew


@pytest.fixture
def device():
    """One record and one strain field per test (the conftest resets Taichi around each)."""
    params = _law()
    c_y = isotropic_C4_from_Ev(200000.0, 0.2)
    c_m = isotropic_C4_from_Ev(410000.0, 0.17)
    geo = _geometry()
    record = build_local_czm_record(
        geo["normals"],
        geo["a_gamma"],
        geo["f_yarn"],
        geo["f_matrix"],
        np.zeros(N, dtype=np.int32),
        c_y,
        c_m,
        params,
        ti_type=ti.f64,
    )
    strain = ti.Matrix.field(3, 3, ti.f64, shape=SHAPE)
    idx = ti.field(ti.i32, shape=N)
    idx.from_numpy(VOXELS)
    return {"record": record, "strain": strain, "idx": idx, "c": (c_y, c_m, params), "geo": geo}


def _refresh(dev, strain_field):
    """The production sequence on a fresh interface state (zero history, cold cache)."""
    rec = dev["record"]
    rec.q_cache.from_numpy(np.zeros((N, 6)))
    rec.z_accepted.from_numpy(np.zeros(N))
    reset_local_czm_stats(rec)
    dev["strain"].from_numpy(np.ascontiguousarray(strain_field, dtype=np.float64))
    gather_local_czm_strain(rec, dev["idx"], dev["strain"], SHAPE)
    solve_local_czm_record(rec, with_tangent=True)
    stats = read_local_czm_stats(rec)
    assert stats["local_solves"] == 1 and stats["nonconverged_voxels"] == 0
    return {
        "s": rec.s.to_numpy(),
        "stress_bar": rec.stress_cache.to_numpy(),
        "t": rec.traction.to_numpy(),
        "z": rec.z.to_numpy(),
        "q_l": rec.q_cache.to_numpy(),
        "C_alg_p2": rec.C_alg_p2.to_numpy(),
    }


def _compact(strain_field):
    i, j, k = (VOXELS // 4, (VOXELS % 4) // 2, VOXELS % 2)
    return np.ascontiguousarray(strain_field[i, j, k])


def test_skew_part_of_the_strain_field_does_not_reach_the_local_solve(device):
    sym, skew = _fields()
    clean = _refresh(device, sym)
    gradient = _refresh(device, sym + skew)
    assert clean["s"] == pytest.approx(gradient["s"], rel=1e-12, abs=1e-18)
    assert clean["stress_bar"] == pytest.approx(gradient["stress_bar"], rel=1e-12, abs=1e-14)
    assert clean["t"] == pytest.approx(gradient["t"], rel=1e-12, abs=1e-12)
    assert clean["C_alg_p2"] == pytest.approx(gradient["C_alg_p2"], rel=1e-12, abs=1e-9)


def test_wired_device_path_matches_the_host_oracle_on_the_symmetrised_strain(device):
    sym, skew = _fields()
    got = _refresh(device, sym + skew)
    c_y, c_m, params = device["c"]
    geo = device["geo"]
    ref = solve_local_czm_batch(
        _compact(sym),
        c_y,
        c_m,
        geo["f_yarn"],
        geo["f_matrix"],
        geo["a_gamma"],
        geo["normals"],
        np.zeros(N),
        params,
    )
    assert bool(np.all(ref.converged))
    assert got["z"] == pytest.approx(ref.z, abs=1e-14)
    assert got["s"] == pytest.approx(ref.s, rel=1e-12, abs=1e-18)
    assert got["q_l"] == pytest.approx(ref.q_l, rel=1e-12, abs=1e-18)
    assert got["stress_bar"] == pytest.approx(ref.stress_bar, rel=1e-12, abs=1e-11)
    assert got["t"] == pytest.approx(ref.t, rel=1e-12, abs=1e-12)
    assert got["C_alg_p2"] == pytest.approx(ref.C_alg_p2, rel=1e-12, abs=1e-9)


def test_the_guard_bites_a_raw_unsymmetrised_call():
    """Without the symmetrisation the same skew part moves the answer materially."""
    sym, skew = _fields()
    params = _law()
    geo = _geometry()
    kwargs = {
        "C_yarn": isotropic_C4_from_Ev(200000.0, 0.2),
        "C_matrix": isotropic_C4_from_Ev(410000.0, 0.17),
        "f_yarn": geo["f_yarn"],
        "f_matrix": geo["f_matrix"],
        "a_gamma": geo["a_gamma"],
        "normals": geo["normals"],
        "z_n": np.zeros(N),
        "params": params,
    }
    clean = solve_local_czm_batch(_compact(sym), **kwargs)
    raw = solve_local_czm_batch(_compact(sym + skew), **kwargs)
    scale = float(np.max(np.abs(clean.s)))
    assert float(np.max(np.abs(raw.s - clean.s))) > 1.0e-3 * scale


def test_restored_degradation_is_what_the_next_solve_uses_with_no_refresh():
    """A rolled-back candidate leaves no tangent behind: restoring ``g_a`` is enough.

    The device solve rebuilds every condensation block from the ``g_a`` on
    device, so the tangent after a restore is bitwise the accepted one.
    """
    params = _law()
    c_y = isotropic_C4_from_Ev(200000.0, 0.2)
    c_m = isotropic_C4_from_Ev(410000.0, 0.17)
    geo = _geometry()
    record = build_local_czm_record(
        geo["normals"],
        geo["a_gamma"],
        geo["f_yarn"],
        geo["f_matrix"],
        np.zeros(N, dtype=np.int32),
        c_y,
        c_m,
        params,
        ti_type=ti.f64,
        bulk_coupling="constituent_degradation",
    )
    sym, _skew = _fields()
    strain = ti.Matrix.field(3, 3, ti.f64, shape=SHAPE)
    strain.from_numpy(np.ascontiguousarray(sym, dtype=np.float64))
    idx = ti.field(ti.i32, shape=N)
    idx.from_numpy(VOXELS)
    gather_local_czm_strain(record, idx, strain, SHAPE)
    accepted_y = np.array([0.4, 0.7])
    accepted_m = np.array([0.6, 0.9])
    set_local_czm_constituent_degradation(record, accepted_y, accepted_m)
    solve_local_czm_record(record, with_tangent=True, use_q_cache=False)
    accepted_tangent = record.C_alg_p2.to_numpy().copy()
    accepted_stress = record.stress_cache.to_numpy().copy()

    set_local_czm_constituent_degradation(record, np.full(N, 0.2), np.full(N, 0.3))
    solve_local_czm_record(record, with_tangent=True, use_q_cache=False)
    assert not np.array_equal(record.C_alg_p2.to_numpy(), accepted_tangent)

    # The bridge rollback sequence is the transaction restore and nothing else.
    record.g_yarn.from_numpy(accepted_y)
    record.g_matrix.from_numpy(accepted_m)
    solve_local_czm_record(record, with_tangent=True, use_q_cache=False)
    np.testing.assert_array_equal(record.C_alg_p2.to_numpy(), accepted_tangent)
    np.testing.assert_array_equal(record.stress_cache.to_numpy(), accepted_stress)


@dataclass(frozen=True)
class _Domain:
    mat_id: int
    constitutive_kind: str
    voxel_indices: object
    local_czm: object | None = None


class _Indices:
    def __init__(self, values):
        self._values = np.asarray(values, dtype=np.int32)

    def to_numpy(self):
        return self._values.copy()


def test_woven_pairs_use_their_actual_constituent_phase_tensors(monkeypatch):
    domains = [
        _Domain(10, "composite_pair", _Indices([0])),
        _Domain(11, "composite_pair", _Indices([1])),
    ]
    manager = SimpleNamespace(_shape=(1, 1, 2), domains=domains)
    bundle = SimpleNamespace(
        c_plus=np.array([[[0.25, 0.40]]], dtype=np.float64),
        normal_xyz=np.broadcast_to(np.array([0.0, 1.0, 0.0]), (1, 1, 2, 3)).copy(),
    )
    descriptors = {
        10: SimpleNamespace(phase_plus_id=0, phase_minus_id=2),
        11: SimpleNamespace(phase_plus_id=1, phase_minus_id=2),
    }
    tensors = {phase: np.full((3, 3, 3, 3), phase + 1.0) for phase in range(3)}
    geometry = {
        "area": np.ones((1, 1, 2), dtype=np.float64),
        "sheet_id": np.zeros((1, 1, 2), dtype=np.int32),
    }
    built = []

    def _record(normals, area, f_y, f_m, sheets, c_y, c_m, params, **kwargs):
        record = SimpleNamespace(
            C_yarn=np.asarray(c_y),
            C_matrix=np.asarray(c_m),
            f_yarn=np.asarray(f_y),
            f_matrix=np.asarray(f_m),
            yarn_phase_id=kwargs["yarn_phase_id"],
            matrix_phase_id=kwargs["matrix_phase_id"],
        )
        built.append(record)
        return record

    monkeypatch.setattr(local_fields, "build_local_czm_record", _record)
    monkeypatch.setattr(local_fields, "raise_if_local_czm_failed", lambda *_: None)
    local_fields.attach_local_czm_fields(
        manager,
        bundle,
        tensors,
        descriptors,
        {
            "t0n": 53.0,
            "t0t": 105.0,
            "GIc": 0.5,
            "GIIc": 0.9,
            "eta_shape": 0.99,
            "bulk_coupling": "constituent_degradation",
        },
        (0.025, 0.025, 0.025),
        object(),
        geometry=geometry,
    )

    weft_matrix, warp_weft = built
    assert (weft_matrix.yarn_phase_id, weft_matrix.matrix_phase_id) == (2, 0)
    np.testing.assert_array_equal(weft_matrix.C_yarn, tensors[2])
    np.testing.assert_array_equal(weft_matrix.C_matrix, tensors[0])
    np.testing.assert_allclose(weft_matrix.f_yarn, [0.75])

    assert (warp_weft.yarn_phase_id, warp_weft.matrix_phase_id) == (1, 2)
    np.testing.assert_array_equal(warp_weft.C_yarn, tensors[1])
    np.testing.assert_array_equal(warp_weft.C_matrix, tensors[2])
    np.testing.assert_allclose(warp_weft.f_yarn, [0.40])
    assert [d.local_czm for d in manager.domains] == built


def test_bulk_degradation_gathers_by_each_pair_records_phase_ids(monkeypatch):
    pair20 = SimpleNamespace(yarn_phase_id=2, matrix_phase_id=0)
    pair12 = SimpleNamespace(yarn_phase_id=1, matrix_phase_id=2)
    manager = SimpleNamespace(
        _shape=(1, 1, 2),
        domains=[
            _Domain(10, "composite_pair", _Indices([0]), pair20),
            _Domain(11, "composite_pair", _Indices([1]), pair12),
        ],
    )
    bridge = object.__new__(SimDataBridge)
    bridge._dm = manager
    lattices = {
        0: np.array([[[0.10, 0.11]]]),
        1: np.array([[[0.20, 0.21]]]),
        2: np.array([[[0.30, 0.31]]]),
    }
    installed = []
    monkeypatch.setattr(
        local_fields,
        "set_local_czm_constituent_degradation",
        lambda record, g_y, g_m: installed.append(
            (record, np.asarray(g_y).copy(), np.asarray(g_m).copy())
        ),
    )

    written = bridge.apply_bulk_degradation_by_phase_to_local_czm(lattices)

    assert written == 2
    assert installed[0][0] is pair20
    np.testing.assert_array_equal(installed[0][1], [0.30])
    np.testing.assert_array_equal(installed[0][2], [0.10])
    assert installed[1][0] is pair12
    np.testing.assert_array_equal(installed[1][1], [0.21])
    np.testing.assert_array_equal(installed[1][2], [0.31])


def _attach_two_pairs(monkeypatch, interface):
    """Attach two pair domains, (0, 2) and (1, 2), recording each record's Chen parameters."""
    manager = SimpleNamespace(
        _shape=(1, 1, 2),
        domains=[
            _Domain(10, "composite_pair", _Indices([0])),
            _Domain(11, "composite_pair", _Indices([1])),
        ],
    )
    bundle = SimpleNamespace(
        c_plus=np.array([[[0.25, 0.40]]], dtype=np.float64),
        normal_xyz=np.broadcast_to(np.array([0.0, 1.0, 0.0]), (1, 1, 2, 3)).copy(),
    )
    descriptors = {
        10: SimpleNamespace(phase_plus_id=2, phase_minus_id=0),
        11: SimpleNamespace(phase_plus_id=1, phase_minus_id=2),
    }
    built = []

    def _record(normals, area, f_y, f_m, sheets, c_y, c_m, params, **kwargs):
        built.append(params)
        return SimpleNamespace(params=params)

    monkeypatch.setattr(local_fields, "build_local_czm_record", _record)
    monkeypatch.setattr(local_fields, "raise_if_local_czm_failed", lambda *_: None)
    local_fields.attach_local_czm_fields(
        manager,
        bundle,
        {phase: np.full((3, 3, 3, 3), phase + 1.0) for phase in range(3)},
        descriptors,
        interface,
        (0.025, 0.025, 0.025),
        object(),
        geometry={
            "area": np.ones((1, 1, 2), dtype=np.float64),
            "sheet_id": np.zeros((1, 1, 2), dtype=np.int32),
        },
    )
    return built


_CARD = {"t0n": 53.0, "t0t": 105.0, "GIc": 0.5, "GIIc": 0.9, "eta_shape": 0.99}


def test_each_pair_record_gets_its_own_card(monkeypatch):
    built = _attach_two_pairs(
        monkeypatch,
        [dict(_CARD, pair=[0, 2]), dict(_CARD, t0n=70.0, GIc=0.8, pair=[2, 1])],
    )
    assert [(p.t0n, p.GIc) for p in built] == [(53.0, 0.5), (70.0, 0.8)]


def test_the_default_card_covers_unlisted_pairs(monkeypatch):
    built = _attach_two_pairs(
        monkeypatch, [dict(_CARD, t0n=70.0, pair="default"), dict(_CARD, pair=[2, 0])]
    )
    assert [p.t0n for p in built] == [53.0, 70.0]


def test_a_single_card_governs_every_pair(monkeypatch):
    built = _attach_two_pairs(monkeypatch, dict(_CARD))
    assert built[0] == built[1] == local_fields.resolve_interface_law(dict(_CARD))


def test_a_present_pair_without_card_is_named(monkeypatch):
    with pytest.raises(ValueError, match=r"no card for phase pair \[1, 2\] and no 'default'"):
        _attach_two_pairs(monkeypatch, [dict(_CARD, pair=[0, 2])])


def test_a_listed_pair_no_boxel_joins_is_named(monkeypatch):
    cards = [dict(_CARD, pair=[0, 2]), dict(_CARD, pair=[1, 2]), dict(_CARD, pair=[0, 3])]
    with pytest.raises(ValueError, match=r"lists phase pair\(s\) \[\[0, 3\]\] that no pair"):
        _attach_two_pairs(monkeypatch, cards)


def test_a_body_card_is_refused_until_the_bundle_has_body_labels(monkeypatch):
    cards = [dict(_CARD, bodies=[3, 2]), dict(_CARD, pair="default")]
    with pytest.raises(ValueError, match=r"lists body pair\(s\) \[\[2, 3\]\], but tifft's"):
        _attach_two_pairs(monkeypatch, cards)


@pytest.mark.parametrize("pair", [[2, 2], [1, 5]])
def test_pairs_the_bundle_cannot_hold_are_named(monkeypatch, pair):
    cards = [dict(_CARD, pair=pair), dict(_CARD, pair="default")]
    with pytest.raises(ValueError, match=r"cannot occur in tifft yet: the pairwise bundle"):
        _attach_two_pairs(monkeypatch, cards)


def test_a_list_has_no_single_law():
    with pytest.raises(ValueError, match="one law per phase pair"):
        local_fields.resolve_interface_law([dict(_CARD, pair="default")])
