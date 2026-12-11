"""Stored jump-solve inverses of the smeared-cohesive tangents (``cache_cohesive_jump_inverses``).

The stored path must give the recomputing kernels' result to rounding, rebuild its values
exactly at an invalidation or a change of the operator surrogate, and leave nothing
allocated while the switch is off. The kernel-level cases use a SiC isotropic modulus, the
production fixed-normal plane providers and prescribed damage weights and contact flags
on an indexed ``n x 1 x 1`` lattice; the deck-level cases go through the bridge.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi objects below.

from types import SimpleNamespace

import fiber_channel_deck
import numpy as np
import pytest
import smeared_cohesive_deck
import taichi as ti
import yarn_cohesive_deck

from ticonstit.CompositeCohesive import cohesive_penalty_stiffness
from ticonstit.CompositeCohesiveTwoPlane import two_plane_operators
from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
from ticonstit.utils.elastic_tensor import isotropic_C4, lame_from_Ev, tensor4_to_voigt_pattern2
from tifft.domains.material_domain_manager import YarnCohesiveDomainData, YarnFiberPlaneData
from tifft.SimManager.SimData import SimData

# mm-MPa, tow-like numbers: transverse plane normal y, fiber axis x
E_SIC, NU_SIC = 410000.0, 0.17
ETA_T, ETA_F = 11.0, 6.0
BETA = 100.0
N_T = np.array([0.0, 1.0, 0.0])
N_F = np.array([1.0, 0.0, 0.0])
N_POINTS = 48


def _close(actual, expected):
    """f64 agreement to rounding; the two paths group their products differently."""
    scale = float(np.abs(expected).max())
    assert scale > 0.0
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12 * scale)


class _Lattice:
    """Reference and stored tangent of one cohesive kernel on ``N_POINTS`` voxels.

    ``two_plane`` selects the yarn kernel with a transverse and a fiber plane; otherwise the
    composite kernel with one plane. Damage weights and contact flags are plain fields the
    tests overwrite.
    """

    def __init__(self, two_plane: bool, cache: bool):
        n = N_POINTS
        self.two_plane = two_plane
        C = isotropic_C4(*lame_from_Ev(E_SIC, NU_SIC))
        ops = two_plane_operators(C, N_T, N_F)
        elastic = ElasticIsotropic({"E": E_SIC, "nu": NU_SIC, "rho": 1.0})
        pen_T = cohesive_penalty_stiffness(ops.A_TT, ops.normal_T, ETA_T, BETA)
        pen_F = cohesive_penalty_stiffness(ops.A_FF, ops.normal_F, ETA_F, BETA)

        def field(value):
            value = np.asarray(value, np.float64)
            if value.ndim == 0:
                f = ti.field(ti.f64, n)
            elif value.ndim == 1:
                f = ti.Vector.field(value.size, ti.f64, n)
            else:
                f = ti.Matrix.field(*value.shape, ti.f64, n)
            f.from_numpy(np.broadcast_to(value, (n, *value.shape)).copy())
            return f

        @ti.data_oriented
        class Plane:
            is_axial_pf = False
            has_fiber = two_plane

            def __init__(self, normal, acoustic, eta, penalties, parity):
                self.normal_unit, self.acoustic_eff = field(normal), field(acoustic)
                self.eta_Gamma_field = field(eta)
                self.K_n, self.K_s = map(field, penalties)
                self.contact_state = ti.field(ti.i32, n)
                self.contact_state.from_numpy(((np.arange(n) + parity) % 2).astype(np.int32))
                self.weight = ti.field(ti.f64, n)
                self.weight.from_numpy(np.where((np.arange(n) + parity) % 3 == 0, 0.3, 1.0))
                self.params = {"kappa_Gamma": 0.0}

            normal_at = YarnCohesiveDomainData.normal_at
            eta_at = YarnCohesiveDomainData.eta_at
            plane_at = YarnCohesiveDomainData.plane_at

            @ti.func
            def degradation_at(self, k):
                return self.weight[k]

        class Fiber(Plane):
            axis_at = YarnFiberPlaneData.axis_at
            eta_at = YarnFiberPlaneData.eta_at
            plane_at = YarnFiberPlaneData.plane_at

        first = Plane(N_T, ops.A_TT, ETA_T, pen_T, 0)
        second = Fiber(N_F, ops.A_FF, ETA_F, pen_F, 1)
        first._normal_const = ti.Vector(N_T, ti.f64)
        second._axis_const = ti.Vector(N_F, ti.f64)
        first._A_const = ti.Matrix(ops.A_TT, ti.f64)
        second._A_FF_const = ti.Matrix(ops.A_FF, ti.f64)
        second._A_TF_const = ti.Matrix(ops.A_TF, ti.f64)
        first.eta_Gamma, second.eta_F = ETA_T, ETA_F
        for plane, pen in ((first, pen_T), (second, pen_F)):
            plane.normal_varies = False
            plane._K_n_const, plane._K_s_const = float(pen[0]), float(pen[1])
        first.fiber = second
        first.a1 = field(1.0)
        indices = ti.field(ti.i32, n)
        indices.from_numpy(np.arange(n, dtype=np.int32))

        @ti.func
        def frozen_weight(d, a1, kappa, ratio):
            return d

        @ti.data_oriented
        class Domain(SimData):
            def __init__(self):
                self.default_fp = ti.f64
                self.mat3 = ti.types.matrix(3, 3, ti.f64)
                self.vec6 = ti.types.vector(6, ti.f64)
                self.dims = (n, 1, 1)
                self.cache_cohesive_jump_inverses = cache

            @ti.func
            def _read_damage_at(self, index):
                return first.weight[index[0]]

            @ti.func
            def _pf_ratio_at(self, index):
                return 1.0

        self.sd = Domain()
        self.first, self.second = first, second
        self.domain = SimpleNamespace(mat_id=7, voxel_indices=indices)
        self.elastic = elastic
        self.weight = frozen_weight
        self.stiff = ti.field(ti.f64, (n, 6, 6))
        self.stiff.from_numpy(np.broadcast_to(tensor4_to_voigt_pattern2(C), (n, 6, 6)).copy())
        # the composite record carries eta as a field; the yarn providers read the constant
        self.pair = SimpleNamespace(
            acoustic_eff=first.acoustic_eff,
            normal_unit=first.normal_unit,
            eta_Gamma=first.eta_Gamma_field,
            K_n=first.K_n,
            K_s=first.K_s,
            contact_state=first.contact_state,
            a1=first.a1,
            params=first.params,
        )
        shape = (n, 1, 1)
        rng = np.random.default_rng(20260905)
        self.x, self.y, self.zeros = (ti.Matrix.ndarray(3, 3, ti.f64, shape=shape) for _ in "abc")
        raw = rng.normal(scale=0.001, size=(*shape, 3, 3))
        self.x.from_numpy((raw + raw.swapaxes(-1, -2)) * 0.5)

    def recomputed(self, undamaged=0, floor=0.0):
        sd, idx = self.sd, self.domain.voxel_indices
        if self.two_plane:
            sd._apply_C_deps_domain_yarn_cohesive(
                idx, self.elastic, self.first, self.weight, 0.0, undamaged, floor,
                self.x, self.y, self.zeros,
            )  # fmt: skip
        else:
            p = self.pair
            sd._apply_C_deps_domain_composite_cohesive(
                idx, self.stiff, p.acoustic_eff, p.normal_unit, p.eta_Gamma, p.K_n, p.K_s,
                p.contact_state, p.a1, self.weight, 0.0, undamaged, floor,
                self.x, self.y, self.zeros,
            )  # fmt: skip
        return self.y.to_numpy()

    def stored(self, undamaged=0, floor=0.0):
        """Result of the stored path, or ``None`` when the switch declines it."""
        sd = self.sd
        if self.two_plane:
            used = sd._apply_stored_yarn_cohesive_tangent(
                self.domain, self.elastic, self.first, self.weight, undamaged, floor,
                self.x, self.y, self.zeros,
            )  # fmt: skip
        else:
            used = sd._apply_stored_composite_cohesive_tangent(
                self.domain, self.stiff, self.pair, self.weight, undamaged, floor,
                self.x, self.y, self.zeros,
            )  # fmt: skip
        return self.y.to_numpy() if used else None

    def record(self):
        return self.sd._cohesive_jump_inverses[self.domain.mat_id]

    def change_state(self):
        """Other damage weights on both planes and flipped contact flags."""
        n = N_POINTS
        for plane, shift in ((self.first, 1), (self.second, 0)):
            plane.weight.from_numpy(np.where((np.arange(n) + shift) % 2 == 0, 0.55, 0.8))
            plane.contact_state.from_numpy(1 - plane.contact_state.to_numpy())


@pytest.mark.parametrize("two_plane", [False, True], ids=["one-plane", "two-plane"])
@pytest.mark.parametrize(
    ("undamaged", "floor"), [(0, 0.0), (0, 0.5), (1, 0.0)], ids=["exact", "floor", "undamaged"]
)
def test_stored_tangent_matches_the_recomputing_kernel(two_plane, undamaged, floor):
    lattice = _Lattice(two_plane, cache=True)
    expected = lattice.recomputed(undamaged, floor)
    actual = lattice.stored(undamaged, floor)
    assert actual is not None
    _close(actual, expected)
    record = lattice.record()
    assert record.n_values == (12 if two_plane else 6)
    assert record.values.shape == (N_POINTS,)
    assert record.values.dtype == ti.f64


@pytest.mark.parametrize("two_plane", [False, True], ids=["one-plane", "two-plane"])
def test_values_are_rebuilt_at_an_invalidation_and_not_between(two_plane):
    lattice = _Lattice(two_plane, cache=True)
    before = lattice.recomputed()
    for _ in range(3):
        _close(lattice.stored(), before)
    assert lattice.record().build_count == 1

    lattice.change_state()
    after = lattice.recomputed()
    assert not np.allclose(after, before, rtol=1e-3, atol=0.0)
    # no invalidation yet: the stored values are still those of the earlier state
    _close(lattice.stored(), before)
    assert lattice.record().build_count == 1

    lattice.sd.invalidate_cohesive_jump_inverses()
    for _ in range(3):
        _close(lattice.stored(), after)
    assert lattice.record().build_count == 2


def test_values_are_rebuilt_when_the_surrogate_or_floor_changes():
    lattice = _Lattice(False, cache=True)
    _close(lattice.stored(0, 0.0), lattice.recomputed(0, 0.0))
    _close(lattice.stored(0, 0.5), lattice.recomputed(0, 0.5))
    _close(lattice.stored(0, 0.5), lattice.recomputed(0, 0.5))
    _close(lattice.stored(1, 0.0), lattice.recomputed(1, 0.0))
    assert lattice.record().build_count == 3


@pytest.mark.parametrize("two_plane", [False, True], ids=["one-plane", "two-plane"])
def test_switch_off_declines_and_allocates_nothing(two_plane):
    lattice = _Lattice(two_plane, cache=False)
    assert lattice.stored() is None
    assert not getattr(lattice.sd, "_cohesive_jump_inverses", {})
    assert np.abs(lattice.recomputed()).max() > 0.0


# ---------------------------------------------------------------------------
# Through the bridge: real records, residual evaluation and history update
# ---------------------------------------------------------------------------
def _yarn_bridge():
    return yarn_cohesive_deck.build_bridge()


def _fiber_bridge():
    return fiber_channel_deck.build_fiber_bridge()


def _pair_bridge():
    return smeared_cohesive_deck.build_bridge(smeared_cohesive_deck.COMBO_SMEARED)[0]


def _cohesive_domains(bridge):
    return [
        d
        for d in bridge._dm.domains
        if getattr(d, "yarn_cohesive", None) is not None
        or getattr(d, "composite_cohesive", None) is not None
    ]


def _record_of(domain):
    yarn = getattr(domain, "yarn_cohesive", None)
    return yarn if yarn is not None else domain.composite_cohesive


def _tangent(sd, field, cache):
    sd.cache_cohesive_jump_inverses = cache
    sd.Apply_C_deps(yarn_cohesive_deck.fill_like(sd, field), sd.res1, sd.res2)
    return yarn_cohesive_deck.as_numpy(sd.res1)


def _load(bridge, sign):
    """Uniform normal strain of the given sign, then the history update that sets contact."""
    sd = bridge._sim_data
    yarn_cohesive_deck.set_uniform_strain(sd, sign * 2.0e-3 * np.eye(3))
    sd.History.fill(0.0)
    bridge.update_history_for_domain()


@pytest.mark.parametrize(
    ("build", "n_values"),
    [(_yarn_bridge, 6), (_fiber_bridge, 12), (_pair_bridge, 6)],
    ids=["yarn", "yarn-fiber", "pair"],
)
def test_deck_tangent_follows_damage_and_contact_changes(build, n_values):
    bridge = build()
    sd = bridge._sim_data
    domains = _cohesive_domains(bridge)
    assert domains
    assert sd.cache_cohesive_jump_inverses is False
    rng = np.random.default_rng(11)
    raw = rng.normal(size=(*tuple(sd.dims), 3, 3)) * 1e-3
    field = 0.5 * (raw + np.swapaxes(raw, -1, -2))

    sd.damage.fill(0.4)
    _load(bridge, +1.0)
    contact_open = [_record_of(d).contact_state.to_numpy().copy() for d in domains]
    open_ref = _tangent(sd, field, cache=False)
    assert sd._cohesive_jump_inverses == {}
    _close(_tangent(sd, field, cache=True), open_ref)
    _close(_tangent(sd, field, cache=True), open_ref)
    records = [sd._cohesive_jump_inverses[d.mat_id] for d in domains]
    assert [r.n_values for r in records] == [n_values] * len(domains)
    assert [r.build_count for r in records] == [1] * len(domains)

    # the history update flips the planes into contact and invalidates
    _load(bridge, -1.0)
    flipped = [
        bool(np.any(_record_of(d).contact_state.to_numpy() != c))
        for d, c in zip(domains, contact_open, strict=True)
    ]
    assert any(flipped)
    closed = _tangent(sd, field, cache=True)
    assert [r.build_count for r in records] == [2] * len(domains)
    closed_ref = _tangent(sd, field, cache=False)
    _close(closed, closed_ref)
    assert not np.allclose(closed_ref, open_ref, rtol=1e-6, atol=0.0)

    # a residual evaluation invalidates: the next application sees the new damage
    sd.damage.fill(0.7)
    sd.Calc_Stress(sd.res1, sd.res2)
    damaged = _tangent(sd, field, cache=True)
    assert [r.build_count for r in records] == [3] * len(domains)
    damaged_ref = _tangent(sd, field, cache=False)
    _close(damaged, damaged_ref)
    assert not np.allclose(damaged_ref, closed_ref, rtol=1e-6, atol=0.0)
