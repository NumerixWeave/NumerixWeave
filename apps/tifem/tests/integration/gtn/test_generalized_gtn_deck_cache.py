"""A changed material card on a generalized GTN deck reuses every compiled kernel.

The deck is one explicit generalized GTN card (Hill48, Voce, adiabatic heating) on one
full-integration HEX8 element under prescribed motion, run through ``UnifiedSimManager``
for two steps. Run A compiles every kernel into a fresh offline cache; each later run
changes one card value (``sigma0``, Hill ``F``, ``E``, ``QT_factor``), must add no kernel
file and must change the result. The negative control turns adiabatic heating off, a
compile-time switch of the update (``QT_factor: 0``), and must add kernel files.

Cold, the update kernel compiles in minutes on CPU, and the test compiles it twice.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = pytest.mark.slow

_ROOT = Path(__file__).resolve().parents[5]


def _load_cache_helper():
    # By path: the members' ``tests`` packages collide on import.
    name = "_ticonstit_offline_cache"
    spec = importlib.util.spec_from_file_location(
        name, _ROOT / "libs/ticonstit/tests/_helpers/offline_cache.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cache = _load_cache_helper()

_DT = 0.01
_FRAMES = (
    np.eye(3),
    np.array([[1.004, 0.001, 0.0], [0.0, 0.999, 0.0003], [0.0, 0.0, 1.001]]),
    np.array([[1.006, 0.0014, 0.0002], [0.0, 0.9985, 0.0004], [0.0, 0.0, 1.0015]]),
)
_BASE = {"sigma0": 300.0, "F": 0.4, "E": 2.0e5, "QT": 0.9}


def _card(values):
    # QT_factor is always written: an omitted one takes the schema default 0.9.
    thermal = {"specific_heat": 1.0e-4, "QT_factor": values["QT"]}
    hill = (values["F"], 0.55, 0.5, 1.4, 1.6, 1.5)
    return {
        "id": 7,
        "regions": [7],
        "type": "VoceHardening",
        "Elastic": {"E": values["E"], "nu": 0.3, "rho": 7800.0},
        "Thermal": thermal,
        "Plastic": {
            "sigma0": values["sigma0"],
            "Q_inf": 0.0,
            "b": 6.0,
            "edot0": 0.001,
            "m": 0.0,
            "alpha": 0.0,
            "T_ref": 293.0,
        },
        "GTN": {"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25, "f_N": 0.0},
        "Criterion": {"model": "hill48", "params": dict(zip("FGHLMN", hill, strict=True))},
        "Behaviour": {
            "model": "GeneralizedAnisotropicGTN",
            "options": {"mode": "explicit", "max_iter": 60, "rel_tol": 1e-12},
        },
        "orientation": {
            "palette": [
                {"input_form": "axis_angle", "axis": [0, 0, 1], "angle": 0.0},
                {"input_form": "axis_angle", "axis": [0, 0, 1], "angle": 0.37},
            ],
            "assignments": [{"regions": [7], "orient_id": 1}],
        },
    }


def _deck(directory, values):
    directory.mkdir(parents=True)
    mesh = hex8_box((1, 1, 1), (1.0, 1.0, 1.0), {"bottom": "z-", "top": "z+"})
    xyz, conn = mesh.XYZnp, mesh.get_connectivity_per_type()[0]
    lines = ["*NODE", *(f"{n}, {x}, {y}, {z}" for n, (x, y, z) in enumerate(xyz, 1))]
    lines.append("*ELEMENT, TYPE=C3D8")
    lines.extend(", ".join(map(str, (e, *(nodes + 1)))) for e, nodes in enumerate(conn, 1))
    lines.extend(("*ELSET, ELSET=7", "1"))
    constraints = []
    for n, point in enumerate(xyz, 1):
        lines.extend((f"*NSET, NSET=n{n}", str(n)))
        for i, axis in enumerate("xyz"):
            table = [[j * _DT, float(((F - np.eye(3)) @ point)[i])] for j, F in enumerate(_FRAMES)]
            constraints.append(
                {
                    "field": "displacement",
                    "region": f"n{n}",
                    "components": [axis],
                    "value": {"type": "tabular", "table": table},
                }
            )
    mesh_path = directory / "cube.inp"
    mesh_path.write_text("\n".join(lines) + "\n")
    raw = {
        "name": "generalized_gtn_cache",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {"analysis_type": "explicit_dynamic", "formulation": "total_lagrangian"},
            "damage": {"enabled": True, "model": "gtn"},
        },
        "materials": [_card(values)],
        "boundary_conditions": {"dirichlet": constraints},
        "solver": {
            "time": {"total": (len(_FRAMES) - 1) * _DT, "dt": _DT, "cutback": {"enabled": False}},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": str(directory / "out"), "format": "npz", "fields": ["stress"]},
    }
    path = directory / "input.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def _runner(root):
    count = iter(range(1000))

    def build_and_run(values):
        manager = UnifiedSimManager(config_path=_deck(root / f"run{next(count)}", values))
        strategy = manager.strategy
        integrator = manager.components.fe_operators["mechanical"].integrator
        assert integrator._porous.heating == (values["QT"] > 0.0)
        strategy.initialize()
        for _ in range(len(_FRAMES) - 1):
            result = strategy._advance()
            assert result.converged
            strategy._time, strategy._step_count = result.time, result.step
        history = integrator._history.to_numpy()
        return np.concatenate(
            [
                manager.Stress.to_numpy().ravel(),
                history["alpha"].ravel(),
                history["f"].ravel(),
                history["T"].ravel(),
            ]
        )

    return build_and_run


def test_generalized_gtn_deck_card_change_reuses_compiled_kernels(tmp_path, monkeypatch):
    # On CUDA the start-state guard chooses between cloning on the device and copying to the
    # host from the free GPU memory, and the two paths compile different kernels. Report
    # ample free memory so every run takes the device path and the cache check compares
    # like with like. On CPU the guard never reads memory, so this has no effect.
    monkeypatch.setattr(
        "tifem.Sim_managers.strategies._initial_state._cuda_memory_info",
        lambda: (1 << 40, 1 << 40),
    )
    cache_dir = tmp_path / "ticache"
    cache_dir.mkdir()
    run = _runner(tmp_path)
    changed_sigma0 = {**_BASE, "sigma0": 330.0}
    base_out, _, _ = cache.assert_offline_cache_hit(run, _BASE, changed_sigma0, cache_dir)
    compiled = cache.kernel_files(cache_dir)
    for name, value in (("F", 0.45), ("E", 2.1e5), ("QT", 0.7)):
        out = cache.run_with_offline_cache(run, {**_BASE, name: value}, cache_dir)
        added = cache.kernel_files(cache_dir) - compiled
        assert not added, f"changing {name} recompiled: {sorted(map(str, added))}"
        assert not np.array_equal(out, base_out), f"changing {name} did not change the result"
    # Negative control: heating is compiled in or out, so turning it off must compile.
    out = cache.run_with_offline_cache(run, {**_BASE, "QT": 0.0}, cache_dir)
    assert cache.kernel_files(cache_dir) - compiled, "turning heating off did not recompile"
    assert not np.array_equal(out, base_out)
