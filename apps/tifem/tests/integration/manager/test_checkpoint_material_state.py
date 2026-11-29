"""Production checkpoint compatibility with material-owned history."""

import json

import numpy as np
import pytest

from tifem.Sim_managers.config.schema import SimConfig


def test_production_restart_restores_realized_yield_scatter(tmp_path, monkeypatch):
    from _helpers.tiny_hex8_mesh import hex8_box

    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    def build_mesh(_):
        mesh = hex8_box((3, 1, 1), (3, 1, 1), {"bottom": "x-"})
        mesh.El_dict["hexahedron"]["cell_sets"] = {1: np.arange(3)}
        return mesh

    monkeypatch.setattr(MeshFactory, "create", staticmethod(build_mesh))
    raw = {
        "name": "test_restart",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {"analysis_type": "quasi_static"},
        },
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "bottom",
                    "components": ["x", "y", "z"],
                    "value": 0.0,
                }
            ]
        },
        "solver": {"time": {"total": 1.0, "dt": 0.1}},
        "output": {
            "directory": str(tmp_path / "results"),
            "frequency": 5,
            "fields": ["displacement"],
        },
    }
    raw["materials"][0].update(
        type="PowerLawModel",
        Plastic={
            "sigma0": 350.0,
            "eps0": 1.0e-3,
            "n": 0.3,
            "edot0": 1.0,
            "m": 0.02,
            "k": 1.0,
            "T_ref": 293.0,
            "T_melt": 1793.0,
        },
        Thermal={"specific_heat": 460.0},
        yield_scatter_halfwidth=0.2,
    )
    directory = tmp_path / "scatter"
    raw["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": directory}
    source = UnifiedSimManager(config=SimConfig.model_validate(raw))
    source.strategy.initialize()
    expected = source.yield_scale_by_elem.to_numpy()
    source.strategy._time = 0.1
    source.strategy._checkpoint_save(1)

    raw["restart"] = {"restart_from": directory}
    target = UnifiedSimManager(config=SimConfig.model_validate(raw))
    target.strategy.initialize()
    target.yield_scale_by_elem.fill(1.0)
    assert target.strategy._checkpoint_load() == (1, 0.1, 0.1)
    np.testing.assert_array_equal(target.yield_scale_by_elem.to_numpy(), expected)

    path = directory / "step_00000001"
    archive = path / "fields.npz"
    with np.load(archive, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files if name != "yield_scale_by_elem"}
    np.savez_compressed(archive, **arrays)
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["field_names"] = sorted(arrays)
    metadata["n_fields"] = len(arrays)
    del metadata["field_schema"]["yield_scale_by_elem"]
    metadata_path.write_text(json.dumps(metadata))

    target.Stress.fill(-1)
    target.yield_scale_by_elem.fill(1.0)
    with pytest.raises(ValueError, match="Checkpoint field schema"):
        target.strategy._checkpoint_load()
    np.testing.assert_array_equal(target.Stress.to_numpy(), -1.0)
    np.testing.assert_array_equal(target.yield_scale_by_elem.to_numpy(), 1.0)
