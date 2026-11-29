"""``attach_composite_compact_fields``: gather order, compact ``C_eff`` and ``K_eff`` uploads.

Every stored per-boxel tangent is checked slot by slot against the ticonstit
laminate / Voigt-mixture oracle at the boxel's own ``c+`` and normal.
"""

from __future__ import annotations

import combo_fixtures
import numpy as np
import pytest
import taichi as ti
from combo_builders import (
    ATOL,
    RTOL,
)
from combo_builders import (
    build_combo as _build_combo,
)
from combo_builders import (
    domain as _domain,
)
from combo_builders import (
    four_elastic as _four_elastic,
)
from combo_builders import (
    params_for_fixture as _params_for_fixture,
)
from combo_builders import (
    synthetic_pair_lattice as _synthetic_pair_lattice,
)
from combo_builders import (
    voigt6 as _voigt6,
)

from ticonstit.CompositeBoxel import (
    CompositeBoxelPairDescriptor,
    linear_composite_boxel,
    linear_composite_boxel_batch,
    linear_voigt_mixture,
    recover_linear_pair_fields,
)
from ticonstit.utils.elastic_tensor import (
    bulk_modulus_from_voigt_pattern2,
    bulk_modulus_from_voigt_pattern2_batch,
    tensor4_to_voigt_pattern2,
    validate_minor_major_symmetry,
    validate_spd_mandel,
)
from tifft.domains import (
    CompositeMixtureDomainData,
    MaterialDomainManager,
)
from tifft.domains.composite_boxel_fields import (
    attach_composite_compact_fields,
    pad_material_configs_for_composite,
    physical_c4s_from_models,
    unravel_flat_indices,
)
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    MULTIPHASE_RUNTIME,
    PAIR_RUNTIME,
    assemble_composite_boxel_bundle,
)

_VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _basis_strain(alpha: int) -> np.ndarray:
    i, j = _VOIGT_PAIRS[alpha]
    strain = np.zeros((3, 3), dtype=np.float64)
    strain[i, j] = 1.0
    strain[j, i] = 1.0
    return strain


def _named_field_shapes(root: object):
    stack: list[tuple[str, object]] = [("manager", root)]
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
        mapping = getattr(obj, "__dict__", None)
        if mapping is not None:
            for key, val in mapping.items():
                if not str(key).startswith("_"):
                    stack.append((f"{name}.{key}", val))
            # Include the private lattice shape so we can still walk domains.
            if "domains" in mapping:
                stack.append((f"{name}.domains", mapping["domains"]))
            if "_shape" in mapping:
                stack.append((f"{name}._shape", mapping["_shape"]))
        if isinstance(obj, list | tuple):
            for i, val in enumerate(obj):
                stack.append((f"{name}[{i}]", val))


def test_combo_phases_need_slot_padding() -> None:
    bundle = assemble_composite_boxel_bundle(_params_for_fixture("planar_x"))
    physical = _four_elastic()
    with pytest.raises(ValueError, match="phases array references material id"):
        MaterialDomainManager(phases=bundle.runtime_material_id, materials=physical)
    padded = pad_material_configs_for_composite(physical, bundle.runtime_material_id)
    assert padded[4].Elastic is None
    assert padded[4].phase == "composite_runtime_slot"
    manager = MaterialDomainManager(phases=bundle.runtime_material_id, materials=padded)
    manager.build_domains()
    assert {d.mat_id for d in manager.domains} == {0, 1, 4}


def test_four_phase_slab_all_six_pairs() -> None:
    combo_fixtures.requires("four_phase_slabs", "all_six_pairs")
    manager, bundle, models = _build_combo("four_phase_slabs")
    c4s = physical_c4s_from_models(models)
    present = {d.mat_id for d in manager.domains}
    for pair, runtime_id in PAIR_RUNTIME.items():
        assert runtime_id in present, f"missing pair domain {pair}"
        domain = _domain(manager, runtime_id)
        assert domain.constitutive_kind == "composite_pair"
        idx = domain.voxel_indices.to_numpy()
        i, j, k = unravel_flat_indices(idx, manager._shape)
        np.testing.assert_array_equal(
            domain.composite_data.c_plus.to_numpy(), bundle.c_plus[i, j, k]
        )
        np.testing.assert_array_equal(
            domain.composite_data.normal_xyz.to_numpy(), bundle.normal_xyz[i, j, k]
        )
        desc = models[runtime_id]
        stored = domain.composite_data.C_eff_p2.to_numpy()
        for slot in range(domain.n_voxels):
            ref = linear_composite_boxel(
                c4s[desc.phase_plus_id],
                c4s[desc.phase_minus_id],
                float(bundle.c_plus[i[slot], j[slot], k[slot]]),
                bundle.normal_xyz[i[slot], j[slot], k[slot]],
            )
            np.testing.assert_allclose(stored[slot], ref.C_eff_pattern2, rtol=RTOL, atol=ATOL)
            validate_minor_major_symmetry(ref.C_eff_tensor, atol=1e-10)
            validate_spd_mandel(ref.C_eff_tensor, eig_floor=-1e-12)


def test_junction_fallback_voigt_integrity() -> None:
    combo_fixtures.requires("multiphase_junction", "voigt_fallback")
    manager, bundle, models = _build_combo("multiphase_junction")
    domain = _domain(manager, MULTIPHASE_RUNTIME)
    assert domain.constitutive_kind == "composite_multiphase"
    assert isinstance(domain.composite_data, CompositeMixtureDomainData)
    idx = domain.voxel_indices.to_numpy()
    i, j, k = unravel_flat_indices(idx, manager._shape)
    fractions = domain.composite_data.phase_fractions.to_numpy()
    np.testing.assert_allclose(
        fractions, bundle.physical_phase_fractions[i, j, k], rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(fractions.sum(axis=1), 1.0, rtol=RTOL, atol=ATOL)
    stiffnesses = [physical_c4s_from_models(models)[p] for p in range(4)]
    stored = domain.composite_data.C_eff_p2.to_numpy()
    for slot, frac in enumerate(fractions):
        C4 = linear_voigt_mixture(stiffnesses, frac)
        np.testing.assert_allclose(
            stored[slot], tensor4_to_voigt_pattern2(C4), rtol=RTOL, atol=ATOL
        )
        validate_minor_major_symmetry(C4, atol=1e-10)
        validate_spd_mandel(C4, eig_floor=-1e-12)


def test_six_basis_perturbation_oracle_matches_stored_tangent() -> None:
    """Exact linear dσ/dε of the pair response (not a production FD)."""
    manager, bundle, models = _build_combo("planar_x")
    domain = _domain(manager, 4)
    desc = models[4]
    c4s = physical_c4s_from_models(models)
    idx = domain.voxel_indices.to_numpy()
    i, j, k = unravel_flat_indices(idx, manager._shape)
    stored = domain.composite_data.C_eff_p2.to_numpy()
    for slot in range(domain.n_voxels):
        c_plus = float(bundle.c_plus[i[slot], j[slot], k[slot]])
        normal = bundle.normal_xyz[i[slot], j[slot], k[slot]]
        for alpha in range(6):
            strain = _basis_strain(alpha)
            fields = recover_linear_pair_fields(
                c4s[desc.phase_plus_id],
                c4s[desc.phase_minus_id],
                c_plus,
                normal,
                strain,
            )
            eps6 = np.zeros(6, dtype=np.float64)
            eps6[alpha] = 1.0
            np.testing.assert_allclose(
                stored[slot] @ eps6,
                _voigt6(fields.stress_bar),
                rtol=RTOL,
                atol=ATOL,
            )


def test_no_full_lattice_tangent_field() -> None:
    manager, bundle, _models = _build_combo("four_phase_slabs")
    forbidden = (*tuple(int(s) for s in bundle.coarse_shape_xyz), 6, 6)
    hits = [name for name, shape in _named_field_shapes(manager) if shape == forbidden]
    assert hits == []
    for domain in manager.domains:
        if domain.composite_data is None:
            continue
        assert domain.composite_data.C_eff_p2.shape == (domain.n_voxels, 6, 6)


def test_omitted_pair_has_no_domain() -> None:
    manager, _bundle, _models = _build_combo("planar_x")
    mat_ids = {d.mat_id for d in manager.domains}
    assert 4 in mat_ids
    assert 5 not in mat_ids
    assert 6 not in mat_ids
    assert 7 not in mat_ids
    assert 8 not in mat_ids
    assert 9 not in mat_ids
    assert 10 not in mat_ids
    for domain in manager.domains:
        if domain.mat_id < 4:
            assert domain.constitutive_kind == "standard"
            assert domain.composite_data is None


def test_synthetic_non_half_c_plus_matches_scalar_oracle() -> None:
    manager, bundle, models, pairs, mixture = _synthetic_pair_lattice()
    attach_composite_compact_fields(
        manager,
        bundle,
        physical_c4s_from_models(models),
        pairs,
        ti.f64,
        mixture_descriptor=mixture,
    )
    domain = _domain(manager, 4)
    idx = domain.voxel_indices.to_numpy()
    i, j, k = unravel_flat_indices(idx, manager._shape)
    c_g = domain.composite_data.c_plus.to_numpy()
    n_g = domain.composite_data.normal_xyz.to_numpy()
    stored = domain.composite_data.C_eff_p2.to_numpy()
    assert len(np.unique(np.round(c_g, 12))) == domain.n_voxels
    assert {tuple(np.round(n, 12)) for n in n_g} == {
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    }
    assert 0.3 in set(np.round(c_g, 12))
    desc = models[4]
    c4s = physical_c4s_from_models(models)
    C_plus = c4s[desc.phase_plus_id]
    C_minus = c4s[desc.phase_minus_id]
    for slot in range(domain.n_voxels):
        np.testing.assert_allclose(
            c_g[slot], bundle.c_plus[i[slot], j[slot], k[slot]], rtol=0.0, atol=0.0
        )
        np.testing.assert_allclose(
            n_g[slot], bundle.normal_xyz[i[slot], j[slot], k[slot]], rtol=0.0, atol=0.0
        )
        ref = linear_composite_boxel(C_plus, C_minus, float(c_g[slot]), n_g[slot])
        np.testing.assert_allclose(stored[slot], ref.C_eff_pattern2, rtol=RTOL, atol=ATOL)


def test_plus_minus_swap_at_c_0_3_changes_and_complete_swap_is_invariant() -> None:
    manager, bundle, models, pairs, mixture = _synthetic_pair_lattice()
    attach_composite_compact_fields(
        manager,
        bundle,
        physical_c4s_from_models(models),
        pairs,
        ti.f64,
        mixture_descriptor=mixture,
    )
    domain = _domain(manager, 4)
    c_g = domain.composite_data.c_plus.to_numpy()
    n_g = domain.composite_data.normal_xyz.to_numpy()
    stored = domain.composite_data.C_eff_p2.to_numpy()
    desc = models[4]
    c4s = physical_c4s_from_models(models)
    C_plus = c4s[desc.phase_plus_id]
    C_minus = c4s[desc.phase_minus_id]
    slot = int(np.argmin(np.abs(c_g - 0.3)))
    assert abs(float(c_g[slot]) - 0.3) < 1e-12
    incomplete = linear_composite_boxel(C_minus, C_plus, float(c_g[slot]), n_g[slot]).C_eff_pattern2
    residual = float(np.linalg.norm(stored[slot] - incomplete))
    assert residual > 0.1
    complete = linear_composite_boxel(
        C_minus, C_plus, 1.0 - float(c_g[slot]), -n_g[slot]
    ).C_eff_pattern2
    np.testing.assert_allclose(stored[slot], complete, rtol=RTOL, atol=ATOL)

    swapped_pairs = {
        4: CompositeBoxelPairDescriptor(
            phase_plus_id=desc.phase_minus_id,
            phase_minus_id=desc.phase_plus_id,
        )
    }
    manager_swapped, bundle_swapped, _, _, mixture_s = _synthetic_pair_lattice()
    attach_composite_compact_fields(
        manager_swapped,
        bundle_swapped,
        physical_c4s_from_models(models),
        swapped_pairs,
        ti.f64,
        mixture_descriptor=mixture_s,
    )
    stored_swapped = _domain(manager_swapped, 4).composite_data.C_eff_p2.to_numpy()
    assert not np.allclose(stored, stored_swapped, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("fixture_name", ["four_phase_slabs", "planar_oblique"])
def test_route_b_attach_matches_route_a(fixture_name: str) -> None:
    if fixture_name == "planar_oblique":
        combo_fixtures.requires("planar_oblique", "compact_k")
    manager_a, _bundle_a, _models_a = _build_combo(fixture_name, route="A")
    manager_b, _bundle_b, _models_b = _build_combo(fixture_name, route="B")
    ids_a = {d.mat_id for d in manager_a.domains}
    ids_b = {d.mat_id for d in manager_b.domains}
    assert ids_a == ids_b
    for mat_id in ids_a:
        da = _domain(manager_a, mat_id)
        db = _domain(manager_b, mat_id)
        assert da.constitutive_kind == db.constitutive_kind
        if da.composite_data is None:
            continue
        np.testing.assert_allclose(
            db.composite_data.C_eff_p2.to_numpy(),
            da.composite_data.C_eff_p2.to_numpy(),
            rtol=RTOL,
            atol=ATOL,
        )


def test_route_b_attach_matches_route_a_on_synthetic_batch() -> None:
    c4s_holder = {}
    stored = {}
    for route in ("A", "B"):
        manager, bundle, models, pairs, mixture = _synthetic_pair_lattice()
        attach_composite_compact_fields(
            manager,
            bundle,
            physical_c4s_from_models(models),
            pairs,
            ti.f64,
            mixture_descriptor=mixture,
            route=route,
        )
        stored[route] = _domain(manager, 4).composite_data.C_eff_p2.to_numpy()
        c4s_holder[route] = physical_c4s_from_models(models)
    np.testing.assert_allclose(stored["B"], stored["A"], rtol=RTOL, atol=ATOL)
    host = linear_composite_boxel_batch(
        c4s_holder["A"][0],
        c4s_holder["A"][1],
        np.array([0.30, 0.11, 0.22, 0.37, 0.44, 0.58, 0.67, 0.81]),
        np.vstack([np.tile([1.0, 0.0, 0.0], (4, 1)), np.tile([0.0, 1.0, 0.0], (4, 1))]),
    )
    # voxel_indices are C-order flat, same as ravel of the synthetic lattice.
    np.testing.assert_allclose(stored["A"], host.C_eff_pattern2, rtol=RTOL, atol=ATOL)


def _linear_composite_domains(manager):
    return [
        d
        for d in manager.domains
        if d.constitutive_kind in ("composite_pair", "composite_multiphase")
    ]


def test_K_eff_is_attached_exactly_where_C_eff_is() -> None:
    manager, _bundle, _models = _build_combo("multiphase_junction")
    checked = 0
    for domain in _linear_composite_domains(manager):
        data = domain.composite_data
        if data.C_eff_p2 is None:
            assert data.K_eff is None, domain.mat_id
            continue
        assert data.K_eff is not None, domain.mat_id
        checked += 1
    assert checked > 0


def test_K_eff_matches_ticonstit_slot_for_slot_on_the_uploaded_C_eff() -> None:
    """Recomputed from the UPLOADED ``C_eff_p2``, so a reordered gather cannot pass."""
    manager, _bundle, _models = _build_combo("multiphase_junction")
    checked = 0
    for domain in _linear_composite_domains(manager):
        data = domain.composite_data
        if data.C_eff_p2 is None:
            continue
        C6 = np.asarray(data.C_eff_p2.to_numpy())
        got = np.asarray(data.K_eff.to_numpy())
        assert got.shape == (domain.n_voxels,)
        np.testing.assert_allclose(
            got, bulk_modulus_from_voigt_pattern2_batch(C6), rtol=1e-12, atol=0.0
        )
        for k in range(C6.shape[0]):
            assert got[k] == pytest.approx(bulk_modulus_from_voigt_pattern2(C6[k]), rel=1e-12)
        checked += C6.shape[0]
    assert checked > 0
