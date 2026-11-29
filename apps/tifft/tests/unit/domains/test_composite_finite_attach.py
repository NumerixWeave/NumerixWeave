"""Finite composite-boxel attach: compact cache allocation and attach-time validation.

``attach_composite_finite_caches`` allocates one compact, zero-initialised,
``voxel_indices``-ordered cache per composite domain (one SNode tree each, f64
only, idempotent); the finite compact attach validates ``c+``, normals and
Taylor weights before any kernel runs.
"""


# NOTE: no ``from __future__ import annotations`` here on purpose. It would
# turn the ``@ti.kernel`` ``ti.template()`` annotations below into strings,
# which Taichi cannot resolve ("Invalid type annotation").

import gc
from dataclasses import fields as dataclass_fields
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from combo_builders import build_combo
from combo_builders import domain as _domain
from finite_combo_simdata import DIMS, attached_manager, finite_models, four_phases

from tifft.domains.composite_boxel_fields import (
    FINITE_MULTIPHASE_CACHE_ELEMENTS,
    FINITE_PAIR_CACHE_ELEMENTS,
    attach_composite_finite_caches,
    composite_finite_cache_bytes,
)
from tifft.domains.material_domain_manager import (
    CompositeMultiphaseFiniteCache,
    CompositePairFiniteCache,
)

#: All six pair domains, no multiphase boxel; the junction carries the Taylor fallback.
FIXTURE = "four_phase_slabs"
FALLBACK_FIXTURE = "multiphase_junction"


def _named_field_shapes(root):
    """Every ``(name, shape)`` of a Taichi field reachable from ``root``, dataclasses included."""
    stack = [("manager", root)]
    seen: set[int] = set()
    while stack:
        name, obj = stack.pop()
        ident = id(obj)
        if ident in seen:
            continue
        seen.add(ident)
        shape = getattr(obj, "shape", None)
        if shape is not None and hasattr(obj, "to_numpy"):
            yield name, tuple(int(s) for s in shape)
            continue
        mapping = getattr(obj, "__dict__", None)
        if mapping is not None:
            for key, val in mapping.items():
                stack.append((f"{name}.{key}", val))
        if hasattr(type(obj), "__dataclass_fields__"):
            for member in dataclass_fields(type(obj)):
                stack.append((f"{name}.{member.name}", getattr(obj, member.name)))
        if isinstance(obj, list | tuple):
            for i, val in enumerate(obj):
                stack.append((f"{name}[{i}]", val))


def _combo_with_finite_caches(name: str = FIXTURE):
    manager, bundle, models = build_combo(name)
    attach_composite_finite_caches(manager, ti.f64)
    return manager, bundle, models


def _pair_domains(manager):
    return [d for d in manager.domains if d.constitutive_kind == "composite_pair"]


def _multiphase_domains(manager):
    return [d for d in manager.domains if d.constitutive_kind == "composite_multiphase"]


# ---------------------------------------------------------------------------
# Pair-domain cache records
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fixture", (FIXTURE, FALLBACK_FIXTURE))
def test_finite_caches_are_allocated_only_for_composite_domains(fixture: str) -> None:
    """Keyed on ``constitutive_kind``, never on a reserved runtime id."""
    manager, _bundle, _models = _combo_with_finite_caches(fixture)

    pairs = _pair_domains(manager)
    fallbacks = _multiphase_domains(manager)
    assert pairs or fallbacks, f"{fixture} produced no composite domain at all"
    if fixture == FIXTURE:
        assert len(pairs) == 6, "four_phase_slabs populates all six pair domains"
    if fixture == FALLBACK_FIXTURE:
        assert len(fallbacks) >= 1, "multiphase_junction must exercise the fallback"

    for domain in pairs:
        assert isinstance(domain.composite_finite_cache, CompositePairFiniteCache)
    for domain in fallbacks:
        assert isinstance(domain.composite_finite_cache, CompositeMultiphaseFiniteCache)
    for domain in manager.domains:
        if domain.constitutive_kind == "standard":
            assert domain.composite_finite_cache is None, domain.mat_id


def test_finite_cache_shapes_are_compact_and_slot_per_voxel() -> None:
    """Every member is ``(n_voxels, …)`` with the contract element counts.

    ``K4_cache`` is stored ``(n, 9, 9)`` rather than ``(n, 3, 3, 3, 3)``: it
    is the flat-81 R4 with rows ``3i+J`` and columns ``3k+L``, the frozen
    order the local solver already returns, and it keeps the existing
    ``[k, a, b]`` kernel-indexing style the linear ``C_eff_p2`` uses.
    """
    manager, _bundle, _models = _combo_with_finite_caches()

    for domain in _pair_domains(manager):
        cache = domain.composite_finite_cache
        n = domain.n_voxels
        assert n > 0
        assert cache.a_cache.shape == (n, 3)
        assert cache.P_cache.shape == (n, 3, 3)
        assert cache.K4_cache.shape == (n, 9, 9)
        for name in (
            "local_iterations",
            "local_converged",
            "backprojection_count",
            "failure_reason",
        ):
            assert getattr(cache, name).shape == (n,), name
        assert int(domain.voxel_indices.shape[0]) == n

    junction, _jb, _jm = _combo_with_finite_caches(FALLBACK_FIXTURE)
    fallbacks = _multiphase_domains(junction)
    assert fallbacks
    for domain in fallbacks:
        cache = domain.composite_finite_cache
        n = domain.n_voxels
        assert cache.P_cache.shape == (n, 3, 3)
        assert cache.K4_cache.shape == (n, 9, 9)
        assert int(domain.voxel_indices.shape[0]) == n


def test_no_lattice_shaped_finite_cache_field() -> None:
    """Compactness: nothing anywhere is sized by the coarse lattice.

    The forbidden shapes are the two a naive implementation would reach for
    — a lattice-wide effective tangent and a lattice-wide effective stress.
    Either would defeat the entire cache architecture: the tangent alone is
    648 B per voxel whether or not that voxel is a composite boxel.
    """
    manager, bundle, _models = _combo_with_finite_caches()
    lattice = tuple(int(s) for s in bundle.coarse_shape_xyz)
    forbidden = {(*lattice, 9, 9), (*lattice, 3, 3), (*lattice, 3, 3, 3, 3)}

    hits = [(name, shape) for name, shape in _named_field_shapes(manager) if shape in forbidden]
    assert hits == [], hits


def test_finite_cache_is_zero_initialized() -> None:
    """Caches start at zero, and the reason codes start at "no failure".

    ``a_cache`` must begin at zero because the zero jump is admissible for
    every ``0 < c⁺ < 1``, which is what makes it the fallback the
    seed rule can always retreat to. ``failure_reason = 0`` is ``none`` and
    ``local_converged = 0`` is "not yet solved", so an *unwritten* slot reads
    as un-converged rather than as a silent success.
    """
    manager, _bundle, _models = _combo_with_finite_caches()
    for domain in _pair_domains(manager):
        cache = domain.composite_finite_cache
        for name in (f.name for f in dataclass_fields(CompositePairFiniteCache)):
            values = getattr(cache, name).to_numpy()
            assert np.count_nonzero(values) == 0, f"{name} was not zero-initialized"
    junction, _jb, _jm = _combo_with_finite_caches(FALLBACK_FIXTURE)
    for domain in _multiphase_domains(junction):
        cache = domain.composite_finite_cache
        assert np.count_nonzero(cache.P_cache.to_numpy()) == 0
        assert np.count_nonzero(cache.K4_cache.to_numpy()) == 0


def test_cache_slot_k_addresses_voxel_indices_k() -> None:
    """Slot ordering, certified the way the finite stress kernels use it.

    The cache is empty at allocation, so there is nothing to compare against
    a gather oracle the way the linear tests do for ``c_plus``. Instead a
    kernel writes a marker derived from ``voxel_indices[k]`` into slot ``k`` —
    the exact addressing the finite ``Calc_Stress`` performs — and the readback is
    compared against the host-side ``voxel_indices``. A rolled permutation is
    checked to disagree at *every* slot, so an implementation that happened
    to be ordered by something else could not pass.
    """
    manager, _bundle, _models = _combo_with_finite_caches()
    domain = _pair_domains(manager)[0]
    cache = domain.composite_finite_cache

    @ti.kernel
    def _stamp(idx_list: ti.template(), a_cache: ti.template()):
        for k in range(idx_list.shape[0]):
            for c in ti.static(range(3)):
                a_cache[k, c] = ti.f64(idx_list[k]) * (c + 1)

    _stamp(domain.voxel_indices, cache.a_cache)

    idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int64)
    written = cache.a_cache.to_numpy()
    expected = np.stack([idx * 1.0, idx * 2.0, idx * 3.0], axis=1)
    np.testing.assert_array_equal(written, expected)

    if domain.n_voxels > 1:
        rolled = np.roll(expected, 1, axis=0)
        mismatches = int(np.sum(np.any(written != rolled, axis=1)))
        assert mismatches == domain.n_voxels

    # The linear geometry fields are gather-ordered; the finite cache
    # has the same slot count, so one `k` addresses both.
    assert cache.a_cache.shape[0] == domain.composite_data.c_plus.shape[0]


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def test_caches_survive_repeated_reset_and_init_cycles() -> None:
    """A full ``ti.reset()``/``ti.init()`` cycle leaves no wreckage.

    The tifft suite already resets Taichi around *every* test, so the
    lifetime contract this module must honour is "allocate through the
    FieldsBuilder lifecycle and own nothing across a reset". Three full
    cycles, each rebuilding the combo from scratch and exercising the cache
    with a kernel, is what proves the allocator holds no stale SNode handle
    from the previous arena. Nothing here places a root SNode mid-test —
    that pattern is what segfaults on arm64 in a reset-between-tests suite.
    """
    for cycle in range(3):
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64)

        manager, _bundle, _models = _combo_with_finite_caches()
        domain = _pair_domains(manager)[0]
        cache = domain.composite_finite_cache

        assert np.count_nonzero(cache.K4_cache.to_numpy()) == 0, cycle

        @ti.kernel
        def _touch(k4: ti.template(), reason: ti.template()):
            for k in range(k4.shape[0]):
                k4[k, 0, 0] = 1.0
                reason[k] = 4

        _touch(cache.K4_cache, cache.failure_reason)
        assert np.all(cache.K4_cache.to_numpy()[:, 0, 0] == 1.0), cycle
        assert np.all(cache.failure_reason.to_numpy() == 4), cycle


def _count_finalizations(manager):
    calls = {"n": 0}
    original = ti.FieldsBuilder.finalize

    def _counting(self, *args, **kwargs):
        calls["n"] += 1
        return original(self, *args, **kwargs)

    ti.FieldsBuilder.finalize = _counting
    try:
        attach_composite_finite_caches(manager, ti.f64)
    finally:
        ti.FieldsBuilder.finalize = original
    return calls["n"]


def test_attach_costs_one_tree_per_domain_is_idempotent_and_requires_the_linear_attach() -> None:
    """One SNode tree per composite domain (Taichi caps a session at 512 and segfaults past it).

    Counted by wrapping ``FieldsBuilder.finalize``, not by diffing
    ``get_snode_tree_size`` (invalid once a tree is destroyed); see
    lesson L078.
    """
    manager, _bundle, _models = build_combo(FIXTURE)
    n_composite = len(_pair_domains(manager)) + len(_multiphase_domains(manager))
    assert _count_finalizations(manager) == n_composite

    before = {d.mat_id: d.composite_finite_cache for d in manager.domains}
    assert _count_finalizations(manager) == 0
    for domain in manager.domains:
        assert domain.composite_finite_cache is before[domain.mat_id]

    # A domain stamped composite_* but never given compact geometry is an
    # ordering error, and it is caught here rather than at a kernel launch.
    pair = _pair_domains(manager)[0]
    broken = replace(pair, composite_data=None, composite_finite_cache=None)
    manager.domains = [broken]
    with pytest.raises(ValueError, match="attach_composite_compact_fields must run"):
        attach_composite_finite_caches(manager, ti.f64)


def test_finite_caches_are_f64_only() -> None:
    """An f32 ``K4_cache`` loses the determinant margin, so f32 is refused.

    The admissible jump interval is measured in exactly the quantity an f32
    tangent would blur, so the allocator refuses f32 outright. This is the
    allocation-time half of the check; the deck-level rejection lives in the
    config schema.
    """
    manager, _bundle, _models = build_combo(FIXTURE)
    with pytest.raises(ValueError, match="f64-only"):
        attach_composite_finite_caches(manager, ti.f32)
    assert all(d.composite_finite_cache is None for d in manager.domains)


# ---------------------------------------------------------------------------
# Memory report
# ---------------------------------------------------------------------------

#: Bytes per composite boxel, f64 storage with i32 diagnostics. Stated as
#: literals so the report and the test cannot drift: the pair cache is
#: dominated by ``K4_cache`` (81 × 8 B = 648 B), which is precisely the cost
#: paid *once* per boxel so that no Krylov action ever re-solves the laminate.
EXPECTED_PAIR_BYTES_PER_BOXEL = 3 * 8 + 9 * 8 + 81 * 8 + 4 * 4  # 760
EXPECTED_FALLBACK_BYTES_PER_BOXEL = 9 * 8 + 81 * 8  # 720


def test_memory_report_is_measured_from_the_allocated_fields() -> None:
    """Bytes per pair boxel and per fallback boxel.

    ``composite_finite_cache_bytes`` reads the *allocated* shapes and dtypes
    rather than a table, so the reported number is the number the program
    actually reserved. The element table is cross-checked against it
    here, which is the only thing that keeps the two honest.
    """
    manager, _bundle, _models = _combo_with_finite_caches()

    pair = _pair_domains(manager)[0]
    report = composite_finite_cache_bytes(pair.composite_finite_cache)
    assert report["per_boxel"] == EXPECTED_PAIR_BYTES_PER_BOXEL
    assert report["total"] == EXPECTED_PAIR_BYTES_PER_BOXEL * pair.n_voxels
    assert report["K4_cache"] == 81 * 8 * pair.n_voxels
    for name, elements in FINITE_PAIR_CACHE_ELEMENTS.items():
        itemsize = 8 if name in ("a_cache", "P_cache", "K4_cache") else 4
        assert report[name] == elements * itemsize * pair.n_voxels, name

    junction, _jb, _jm = _combo_with_finite_caches(FALLBACK_FIXTURE)
    fallback = _multiphase_domains(junction)[0]
    fb_report = composite_finite_cache_bytes(fallback.composite_finite_cache)
    assert fb_report["per_boxel"] == EXPECTED_FALLBACK_BYTES_PER_BOXEL
    for name, elements in FINITE_MULTIPHASE_CACHE_ELEMENTS.items():
        assert fb_report[name] == elements * 8 * fallback.n_voxels, name

    # The whole point of "compact": every finite cache on the lattice
    # together costs less than one lattice-wide 9×9 tangent would.
    for mgr in (manager, junction):
        lattice_voxels = int(np.prod([int(s) for s in mgr._shape]))
        allocated = sum(
            composite_finite_cache_bytes(d.composite_finite_cache)["total"]
            for d in mgr.domains
            if d.composite_finite_cache is not None
        )
        assert allocated < 81 * 8 * lattice_voxels


def test_finite_cache_does_not_disturb_the_linear_compact_fields() -> None:
    """Allocation is additive: the linear compact fields are untouched, value for value."""
    manager, _bundle, _models = build_combo(FIXTURE)
    before = {
        d.mat_id: (
            d.composite_data.c_plus.to_numpy().copy(),
            d.composite_data.normal_xyz.to_numpy().copy(),
            d.composite_data.C_eff_p2.to_numpy().copy(),
        )
        for d in _pair_domains(manager)
    }
    attach_composite_finite_caches(manager, ti.f64)
    for domain in _pair_domains(manager):
        c_plus, normals, c_eff = before[domain.mat_id]
        np.testing.assert_array_equal(domain.composite_data.c_plus.to_numpy(), c_plus)
        np.testing.assert_array_equal(domain.composite_data.normal_xyz.to_numpy(), normals)
        np.testing.assert_array_equal(domain.composite_data.C_eff_p2.to_numpy(), c_eff)
        assert domain.constitutive_kind == "composite_pair"
    assert _domain(manager, 4).composite_finite_cache is not None


# ---------------------------------------------------------------------------
# Finite-family compact attach validation (2x2x2 direct lattices)
# ---------------------------------------------------------------------------


def _finite_attach(phases, bundle):
    phys = four_phases()
    return attached_manager(phys, finite_models(phys), phases, bundle, finite_caches=False)


def test_finite_multiphase_attach_carries_weights_and_no_linear_c_eff() -> None:
    """No physical C4s are passed: the finite family must not want any."""
    phases = np.zeros(DIMS, dtype=np.int32)
    phases.reshape(-1)[7] = 10
    bundle = SimpleNamespace(
        c_plus=np.full(DIMS, 0.5),
        normal_xyz=np.zeros((*DIMS, 3)),
        physical_phase_fractions=np.full((*DIMS, 4), 0.25),
    )
    dm = _finite_attach(phases, bundle)
    attach_composite_finite_caches(dm, ti.f64)
    domain = next(d for d in dm.domains if d.constitutive_kind == "composite_multiphase")
    assert domain.composite_data.C_eff_p2 is None
    assert isinstance(domain.composite_finite_cache, CompositeMultiphaseFiniteCache)
    np.testing.assert_allclose(
        domain.composite_data.phase_fractions.to_numpy(), np.full((domain.n_voxels, 4), 0.25)
    )


def _pair_bundle(c_value_at_6, normal_at_6):
    c_plus = np.full(DIMS, 0.5)
    c_plus.reshape(-1)[6] = c_value_at_6
    normals = np.zeros((*DIMS, 3))
    normals.reshape(-1, 3)[:] = (1.0, 0.0, 0.0)
    normals.reshape(-1, 3)[6] = normal_at_6
    return SimpleNamespace(c_plus=c_plus, normal_xyz=normals)


def test_finite_pair_attach_rejects_c_plus_at_the_limits_and_degenerate_normals() -> None:
    phases = np.zeros(DIMS, dtype=np.int32)
    phases.reshape(-1)[6] = 4
    with pytest.raises(ValueError, match="strictly inside"):
        _finite_attach(phases, _pair_bundle(1.0, (1.0, 0.0, 0.0)))
    with pytest.raises(ValueError, match="normal"):
        _finite_attach(phases, _pair_bundle(0.5, (0.0, 0.0, 0.0)))


@pytest.mark.parametrize(
    ("weights", "match"),
    [
        ((0.4, 0.3, 0.2, 0.0), "sum to 1"),
        ((1.2, -0.2, 0.0, 0.0), "non-negative"),
        ((np.nan, 0.0, 0.0, 0.0), "non-finite"),
    ],
)
def test_finite_multiphase_attach_rejects_malformed_taylor_weights(weights, match) -> None:
    """Validated at attach because a ``@ti.func`` cannot raise."""
    phases = np.zeros(DIMS, dtype=np.int32)
    phases.reshape(-1)[7] = 10
    fractions = np.zeros((*DIMS, 4))
    fractions[..., 0] = 1.0
    fractions.reshape(-1, 4)[7] = weights
    bundle = SimpleNamespace(
        c_plus=np.zeros(DIMS), normal_xyz=np.zeros((*DIMS, 3)), physical_phase_fractions=fractions
    )
    with pytest.raises(ValueError, match=match):
        _finite_attach(phases, bundle)
