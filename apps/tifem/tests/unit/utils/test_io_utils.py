"""``read_yaml`` splits a legacy run file into mesh path, element type, BCs, solver, output and materials."""

import yaml

from tifem.utils.io_utils import read_yaml


def test_read_yaml_returns_sections_with_paths_resolved(tmp_path):
    content = {
        "mesh": {"file": "test_mesh.msh", "type": "HEX8"},
        "boundary_conditions": {
            "displacement": {"left": [0.0, 0.0, 0.0], "right": [0.01, 0.0, 0.0]},
            "force": {"top": [0.0, -1000.0, 0.0]},
            "pressure": {"bottom": 500.0},
        },
        "solver": {"type": "nonlinear", "max_iterations": 100, "tolerance": 1e-6},
        "output": {"directory": "results/", "frequency": 1},
        "materials": [
            {"id": 1, "type": "Elastic", "E": 210000.0, "nu": 0.3, "rho": 7850.0},
            {"id": 2, "type": "ElastoPlastic", "E": 70000.0, "yield_stress": 250.0},
        ],
    }
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(yaml.dump(content))
    (tmp_path / "test_mesh.msh").write_text("# dummy\n")
    base = f"{tmp_path}/"

    mesh_file, element_type, bcs, sim_control, output_info, materials = read_yaml(
        str(yaml_path), base
    )

    assert mesh_file == f"{base}test_mesh.msh"
    assert element_type == "HEX8"
    assert bcs == content["boundary_conditions"]
    assert sim_control == content["solver"]
    assert output_info["directory"] == f"{base}results/"
    assert output_info["frequency"] == 1
    assert materials == content["materials"]
