"""#1004: a manager build that would pass Taichi's SNode-tree limit raises instead of crashing.

Taichi 1.7.4 segfaults at the first kernel launch on a tree with id 512 or above,
and every ``UnifiedSimManager`` keeps its trees until ``ti.reset()``. The limit
test fills the program with placeholder trees in a child process, so a guard
that failed to fire would crash the child, not this pytest process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

_TESTS = Path(__file__).resolve().parents[1]


def _raw(output_dir: Path) -> dict:
    return {
        "name": "tree_budget",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {"mechanics": {"analysis_type": "quasi_static"}},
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
        "solver": {"time": {"total": 0.1, "dt": 0.1}},
        "output": {"directory": str(output_dir), "frequency": 5, "fields": ["displacement"]},
    }


def _mesh(_config):
    from _helpers.tiny_hex8_mesh import hex8_box

    mesh = hex8_box((2, 1, 1), (2, 1, 1), {"bottom": "x-"})
    mesh.El_dict["hexahedron"]["cell_sets"] = {1: np.arange(2)}
    return mesh


_CHILD = """
import json, sys, warnings
sys.path.insert(0, {tests!r})
sys.path.insert(0, {here!r})
import taichi as ti
ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, log_level=ti.ERROR)
from test_issue1004_snode_tree_limit import _mesh, _raw
from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.factories.mesh_factory import MeshFactory
from tifem.Sim_managers.unified_manager import UnifiedSimManager
from tisolvers.utils import snode_trees as st

MeshFactory.create = staticmethod(_mesh)
build = lambda: UnifiedSimManager(config=SimConfig.model_validate(_raw({out!r})))
keep = [build()]
per_build = st.snode_trees_in_use()
placeholders = []
def fill_to(n):
    while st.snode_trees_in_use() < n:
        fb = ti.FieldsBuilder()
        f = ti.field(ti.f64)
        fb.dense(ti.i, 1).place(f)
        placeholders.append((fb.finalize(), f))
fill_to(st.SNODE_TREE_LIMIT - 2 * per_build + 1)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    keep.append(build())  # fits, but leaves no room for another
warned = [str(w.message) for w in caught if issubclass(w.category, st.SNodeTreeBudgetWarning)]
in_use = st.snode_trees_in_use()
try:
    keep.append(build())
    refused = None
except st.SNodeTreeLimitError as exc:
    refused = str(exc)
print(json.dumps(dict(per_build=per_build, warned=warned, in_use=in_use, refused=refused,
                      after=st.snode_trees_in_use())))
"""


def test_build_past_the_tree_limit_raises_instead_of_crashing(tmp_path):
    code = _CHILD.format(tests=str(_TESTS), here=str(Path(__file__).parent), out=str(tmp_path))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=900
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    per_build, in_use = result["per_build"], result["in_use"]
    assert 0 < per_build < 100
    assert in_use == 512 - per_build + 1

    assert len(result["warned"]) == 1
    assert "the next one will be refused" in result["warned"][0]

    refused = result["refused"]
    assert refused is not None, "the third build was not refused"
    assert refused.startswith(
        f"tifem UnifiedSimManager: the Taichi program already uses {in_use} of its 512 "
        f"SNode trees, and this build needs about {per_build} more"
    )
    assert "Call ti.reset() and then ti.init(...) between runs" in refused
    assert "run each case in its own process" in refused
    assert result["after"] == in_use  # refused before allocating anything


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
def test_single_build_and_run_is_not_refused(tmp_path, monkeypatch):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager
    from tisolvers.utils import snode_trees as st

    monkeypatch.setattr(MeshFactory, "create", staticmethod(_mesh))
    with warnings.catch_warnings():
        warnings.simplefilter("error", st.SNodeTreeBudgetWarning)
        manager = UnifiedSimManager(config=SimConfig.model_validate(_raw(tmp_path)))
        manager.run()
    assert 0 < st.snode_trees_in_use() < 100
