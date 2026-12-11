"""``MaterialDomainManager``: voxel partition, physics flags, PF assembly tag and dof maps.

Built from real ``MaterialConfig`` instances so the flag computation runs the
production path.
"""

from __future__ import annotations

import numpy as np
import pytest

from ticonstit.PFF.UniPF_Frac import compute_c_alpha
from tifft.domains import (
    PHYS_ELASTIC,
    PHYS_PFF,
    PHYS_SPALL,
    MaterialDomainManager,
)
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    MaterialConfig,
    PFModelParams,
    PFParams,
)


def _make_material(
    mat_id: int,
    *,
    with_pff: bool = False,
    Gc: float = 1.0,
    lc: float = 0.5,
) -> MaterialConfig:
    """Build a single :class:`MaterialConfig` for fixture use."""
    elastic = BulkShearElasticParams(K=10.0 + mat_id, G=4.0 + mat_id)
    pf_model = None
    if with_pff:
        pf_model = PFModelParams(
            pf_type="spall", params=PFParams(Gc=Gc, ell=lc, xi=1.0, a1=1.0, a2=0.0)
        )
    return MaterialConfig(id=mat_id, type="Elastic", Elastic=elastic, PF_model=pf_model)


def _make_phases_alt_4cubed() -> np.ndarray:
    """4³ alternating two-material phases (32 voxels per material)."""
    phases = np.zeros((4, 4, 4), dtype=np.int32)
    phases.reshape(-1)[1::2] = 1
    return phases


def test_wu_pfczm_coefficients_uploaded_per_material():
    K = 12.0
    G = 5.0
    E = 9.0 * K * G / (3.0 * K + G)
    Gc = 2.5
    ell = 0.4
    ft = 3.0
    material = MaterialConfig(
        id=0,
        type="Elastic",
        Elastic=BulkShearElasticParams(K=K, G=G),
        PF_model=PFModelParams(
            pf_type="spall",
            params=PFParams(
                model="wu_pfczm",
                Gc=Gc,
                ell=ell,
                ft=ft,
                softening="cornelissen",
            ),
        ),
    )

    mgr = MaterialDomainManager(phases=np.zeros((2, 2, 2), dtype=np.int32), materials=[material])

    expected_a1 = 4.0 * E * Gc / (np.pi * ell * ft * ft)
    assert mgr.xi_by_mat.to_numpy()[0] == pytest.approx(2.0)
    assert mgr.a1_by_mat.to_numpy()[0] == pytest.approx(expected_a1)
    assert mgr.a2_by_mat.to_numpy()[0] == pytest.approx(1.3868)
    assert mgr.a3_by_mat.to_numpy()[0] == pytest.approx(0.6567)
    assert mgr.c_alpha_by_mat.to_numpy()[0] == pytest.approx(compute_c_alpha(2.0))


def test_domains_partition_the_lattice_in_ascending_fft_order():
    """One domain per mat_id; every flat index exactly once, ascending (no Morton sort)."""
    mgr = MaterialDomainManager(
        phases=_make_phases_alt_4cubed(), materials=[_make_material(0), _make_material(1)]
    )
    mgr.build_domains()

    assert [d.n_voxels for d in mgr.domains] == [32, 32]
    all_idx = sorted(int(idx) for d in mgr.domains for idx in d.voxel_indices.to_numpy())
    assert all_idx == list(range(64))
    for d in mgr.domains:
        assert np.all(np.diff(d.voxel_indices.to_numpy()) > 0), d.domain_id


def test_phys_flags_encoding_elastic_vs_spall():
    mgr = MaterialDomainManager(
        phases=_make_phases_alt_4cubed(),
        materials=[_make_material(0), _make_material(1, with_pff=True)],
    )
    mgr.build_domains()

    assert mgr.domains[0].phys_flags == PHYS_ELASTIC
    assert mgr.domains[1].phys_flags == (PHYS_ELASTIC | PHYS_PFF | PHYS_SPALL)


def test_pff_dof_map_counts_pff_voxels_and_marks_the_rest_minus_one():
    phases = _make_phases_alt_4cubed()
    mgr = MaterialDomainManager(
        phases=phases, materials=[_make_material(0), _make_material(1, with_pff=True)]
    )
    mgr.build_domains()
    dof_map = mgr.build_pff_dof_map()
    voxel_to_dof = dof_map.voxel_to_dof.to_numpy().reshape(-1)
    flat_phases = phases.reshape(-1)
    assert dof_map.ndof == 32
    assert np.all(voxel_to_dof[flat_phases == 0] == -1)
    assert sorted(voxel_to_dof[flat_phases == 1].tolist()) == list(range(32))

    elastic = MaterialDomainManager(phases=phases, materials=[_make_material(0), _make_material(1)])
    elastic.build_domains()
    empty = elastic.build_pff_dof_map()
    assert empty.ndof == 0
    assert np.all(empty.voxel_to_dof.to_numpy() == -1)


@pytest.mark.parametrize(
    ("pff", "gc_1", "expected"),
    [(False, 1.0, "none"), (True, 1.0, "hom"), (True, 2.0, "het")],
)
def test_pf_assembly_tag_is_none_hom_or_het(pff, gc_1, expected):
    """Matching (Gc, lc) across PFF materials -> 'hom'; differing -> 'het'; no PFF -> 'none'."""
    mgr = MaterialDomainManager(
        phases=_make_phases_alt_4cubed(),
        materials=[
            _make_material(0, with_pff=pff, Gc=1.0, lc=0.5),
            _make_material(1, with_pff=pff, Gc=gc_1, lc=0.5),
        ],
    )
    mgr.build_domains()
    assert {d.pf_assembly for d in mgr.domains} == {expected}


def test_init_rejects_phase_id_outside_materials_list():
    """Fails up front, naming the id and the registered count, not as an IndexError later."""
    phases = np.zeros((2, 2, 2), dtype=np.int32)
    phases.reshape(-1)[0] = 1
    with pytest.raises(ValueError, match=r"material id 1.*1 materials are registered"):
        MaterialDomainManager(phases=phases, materials=[_make_material(0)])

    phases_neg = np.zeros((2, 2, 2), dtype=np.int32)
    phases_neg.reshape(-1)[0] = -1
    with pytest.raises(ValueError, match=r"material id"):
        MaterialDomainManager(phases=phases_neg, materials=[_make_material(0)])
