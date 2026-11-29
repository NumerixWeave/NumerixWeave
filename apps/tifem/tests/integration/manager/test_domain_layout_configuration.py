"""Normal manager construction preserves interleaved material ownership."""

import numpy as np
import pytest

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime")


def _config(tmp_path, permutation, morton, allocation="global"):
    mesh = tmp_path / "interleaved.inp"
    nodes = [(i, j, k) for k in range(5) for j in range(2) for i in range(2)]
    lines = ["*NODE"]
    lines += [f"{n}, {i}, {j}, {k}" for n, (i, j, k) in enumerate(nodes, 1)]
    lines += ["*ELEMENT, TYPE=C3D8"]
    for e in range(4):
        ids = [4 * e + v for v in (1, 2, 4, 3, 5, 6, 8, 7)]
        lines.append(f"{e + 1}, " + ", ".join(map(str, ids)))
    lines += ["*ELSET, ELSET=7", "1, 3", "*ELSET, ELSET=101", "2, 4"]
    mesh.write_text("\n".join(lines) + "\n")
    # Pin a supported mechanics route for ownership checks; see lesson L20261112-xw4z.
    return SimConfig.model_validate(
        {
            "name": "interleaved",
            "mesh": {"file": str(mesh), "element_type": "hex8"},
            "physics": {
                "mechanics": {"analysis_type": "quasi_static", "formulation": "small_strain"}
            },
            "materials": [
                {
                    "id": mid,
                    "regions": [mid],
                    "type": "Elastic",
                    "Elastic": {"E": modulus, "nu": 0.3, "rho": 1.0},
                }
                for mid, modulus in [(7, 100.0), (101, 200.0)]
            ],
            "boundary_conditions": {},
            "solver": {
                "time": {"total": 1.0, "dt": 0.1},
                "mechanical": {
                    "type": "newton_krylov",
                    "linear_solver": "cg",
                    "preconditioner": "diagonal",
                    "load_predictor": "tangent",
                },
            },
            "output": {"directory": str(tmp_path / "out")},
            "optimization": {
                "field_allocation": allocation,
                "ti_type": "f64",
                "enable_permutation": permutation,
                "enable_morton_sort": morton,
            },
        }
    )


@pytest.mark.parametrize(
    "permutation,morton", [(False, False), (False, True), (True, False), (True, True)]
)
def test_manager_configuration_reaches_domain_ownership(tmp_path, permutation, morton):
    manager = UnifiedSimManager(config=_config(tmp_path, permutation, morton))
    dm = manager.domain_manager
    assert dm.enable_permutation is permutation
    assert dm.enable_morton_sort is (permutation and morton)
    assert len(dm.domains) == (2 if permutation else 4)
    ownership = np.empty(4, dtype=int)
    for binding in manager.domain_bindings:
        ownership[binding.elements.original] = binding.material_id
    np.testing.assert_array_equal(ownership, [7, 101, 7, 101])
    assert manager.fields.metadata.mode == "global"
    if not permutation:
        np.testing.assert_array_equal(dm.perm2orig, np.arange(4))


def test_manager_rejects_compact_before_field_allocation(tmp_path):
    with pytest.raises(NotImplementedError, match="field_allocation='compact'"):
        UnifiedSimManager(config=_config(tmp_path, True, True, "compact"))
