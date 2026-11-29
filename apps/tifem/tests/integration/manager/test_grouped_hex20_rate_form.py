"""Owner-specific PowerLaw return on an affine, three-element HEX20 column."""

import json

import numpy as np
import pytest
from _helpers.erosion_bar import hex20_column
from _helpers.powerlaw_reference import advance_powerlaw, compare_history, initial_state

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator
from tifem.Sim_managers.unified_manager import UnifiedSimManager

_E = 200000.0
_NU = 0.3
_STRAIN = 0.0035
_DT = 0.125
_T0 = 293.15
_T_MELT = 1793.0
_RATE_EXPONENT = 0.02
_YIELD = {7: 300.0, 101: 1500.0}
_RTOL, _ATOL = 1e-10, 1e-12


@pytest.fixture
def hex20_affine_column(tmp_path):
    meshio = pytest.importorskip("meshio")
    path = tmp_path / "grouped.inp"
    mesh = meshio.read(hex20_column(path, 3))
    mesh.cell_sets = {"7": [np.array([0, 2])], "101": [np.array([1])]}
    mesh.point_sets["all"] = np.arange(len(mesh.points))
    heights = np.unique(mesh.points[:, 2])
    for plane, height in enumerate(heights):
        mesh.point_sets[f"plane{plane}"] = np.flatnonzero(mesh.points[:, 2] == height)
    meshio.write(path, mesh, file_format="abaqus")
    return path, heights


def _config(path, heights, out, order):
    materials = [
        {
            "id": material,
            "regions": [material],
            "type": "PowerLawModel",
            "Elastic": {"E": _E, "nu": _NU, "rho": 7800.0},
            "Plastic": {
                "sigma0": _YIELD[material],
                "eps0": 0.001,
                "n": 0.3,
                "edot0": 1.0,
                "m": _RATE_EXPONENT,
                "k": 1.0,
                "T_ref": _T0,
                "T_melt": _T_MELT,
            },
            "Thermal": {"specific_heat": 460.0, "QT_factor": 0.9},
        }
        for material in order
    ]
    prescribed = [
        {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
        *(
            {
                "field": "displacement",
                "region": f"plane{plane}",
                "components": ["z"],
                "value": _STRAIN * float(height),
            }
            for plane, height in enumerate(heights)
        ),
    ]
    return SimConfig.model_validate(
        {
            "name": "grouped_hex20_affine",
            "mesh": {"file": path, "element_type": "hex20", "integration": "full"},
            "physics": {
                "mechanics": {"analysis_type": "quasi_static", "formulation": "small_strain"},
                "thermal": {"enabled": False, "initial_temperature": _T0},
            },
            "materials": materials,
            "boundary_conditions": {"dirichlet": prescribed},
            "solver": {"time": {"total": _DT, "dt": _DT}},
            "optimization": {"field_allocation": "global", "enable_morton_sort": False},
            "output": {
                "directory": out,
                "fields": ["displacement", "stress", "peeq"],
                "format": "npz",
            },
        }
    )


def _compare(actual, expected, scale, name):
    assert np.isfinite(actual).all(), name
    np.testing.assert_allclose(
        np.asarray(actual) / scale,
        np.asarray(expected) / scale,
        rtol=_RTOL,
        atol=_ATOL,
        err_msg=name,
    )


@pytest.mark.slow
def test_grouped_hex20_affine_trace_and_material_discrimination(tmp_path, hex20_affine_column):
    path, heights = hex20_affine_column
    shear = _E / (2.0 * (1.0 + _NU))
    lame = _E * _NU / ((1.0 + _NU) * (1.0 - 2.0 * _NU))
    trial_vm = 2.0 * shear * _STRAIN
    thermal_factor = 1.0 - _T0 / _T_MELT
    hard_initial_lower = _YIELD[101] * thermal_factor * (1e-12**_RATE_EXPONENT)
    assert _YIELD[7] * thermal_factor < trial_vm < hard_initial_lower

    strain = np.array([0.0, 0.0, _STRAIN, 0.0, 0.0, 0.0])
    hard_stress = np.array([lame, lame, lame + 2.0 * shear, 0.0, 0.0, 0.0]) * _STRAIN
    records = []
    oracle_evidence = {}
    for order in ((7, 101), (101, 7)):
        manager = UnifiedSimManager(config=_config(path, heights, tmp_path / str(order[0]), order))
        assert manager.element.nverts == 20
        assert manager.element.nGP == 8
        op = manager.components.fe_operators["mechanical"]
        assert isinstance(op, GroupedMechanicalOperator)
        np.testing.assert_array_equal(manager.domain_manager.perm2orig, [0, 2, 1])
        material_ids = np.asarray(order)[manager.domain_manager.mat_id_orig]
        np.testing.assert_array_equal(material_ids, [7, 101, 7])

        manager.run()

        assert manager.strategy.time == _DT
        assert op.stats()["n_residual_evals"] > 0
        assert manager.fields.metadata.mode == "global"
        positions = manager.position.to_numpy()
        displacement = manager.Displacement.to_numpy()
        reference_u = np.zeros_like(displacement)
        reference_u[:, 2] = _STRAIN * positions[:, 2]
        _compare(displacement, reference_u, float(heights[-1]), "affine displacement")
        stress = manager.Stress.to_numpy()
        strains = manager.Strain.to_numpy()
        peeq = manager.PEEQ.to_numpy()
        _compare(strains, np.broadcast_to(strain, strains.shape), 1.0, "uniform strain")
        _compare(
            stress[1], np.broadcast_to(hard_stress, stress[1].shape), _E, "hard elastic stress"
        )
        np.testing.assert_array_equal(peeq[1], 0.0)
        assert np.min(peeq[[0, 2]]) > 1e-4
        _compare(stress[0], stress[2], _E, "soft regions stress")
        _compare(peeq[0], peeq[2], 1.0, "soft regions PEEQ")
        np.testing.assert_array_equal(manager.PEEQ0.to_numpy(), peeq)
        np.testing.assert_array_equal(manager.Stress0.to_numpy(), stress)
        seed = initial_state(np.zeros((3, 8)), np.full((3, 8), _T0))
        cards = {card.id: card for card in manager.config.materials}
        # Quasi-static CPP uses unit pseudo-time for the prescribed strain increment.
        reference = advance_powerlaw(
            seed, np.broadcast_to(strain, (3, 8, 6)), 1.0, cards, (7, 101, 7)
        )
        actual = {name: manager.fields.to_original_numpy(name) for name in reference}
        oracle_evidence[str(order)] = compare_history(actual, reference, seed, _E, 1.0)
        (tmp_path / f"{order[0]}_normalized_config.json").write_text(
            manager.config.model_dump_json(indent=2) + "\n"
        )
        records.append((stress, peeq))

    _compare(records[1][0], records[0][0], _E, "card reorder stress")
    _compare(records[1][1], records[0][1], 1.0, "card reorder PEEQ")
    (tmp_path / "independent_history_errors.json").write_text(
        json.dumps(oracle_evidence, indent=2) + "\n"
    )


def test_hex20_compact_history_requires_mapped_element_support(tmp_path, hex20_affine_column):
    path, heights = hex20_affine_column
    config = _config(path, heights, tmp_path / "compact", (7, 101))
    config.optimization = config.optimization.model_copy(update={"field_allocation": "compact"})
    with pytest.raises(NotImplementedError, match=r"material IDs \[7, 101\].*full 3D HEX8"):
        UnifiedSimManager(config=config)
