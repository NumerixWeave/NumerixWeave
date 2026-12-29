"""A changed anisotropic material card reuses every compiled tifft kernel.

The deck is demo 07 (``examples/fft/demos/07_anisotropic_plasticity``): two plastic phases
on a 2x2x2 grid, one of them rotated, one strain step through ``UnifiedSimManager``. Run A
compiles every kernel into a fresh offline cache; each later run changes card values,
must add no kernel file and must change the result. The criterion, elastic, hardening and
orientation values of the small-strain block and the finite-strain Hencky brick live in
fields, so a new value is a field write.

The negative control of each case drops the orientation of phase 1. With no oriented
material, ``SimData.has_orientation`` is false, which is a compile-time switch of every
stress kernel, so that run must add kernel files.

Cold, on an arm64 CPU, the two Hill48 cases take about 7 minutes together and the Yld2004
case about 10 minutes (each case compiles its kernels twice), so the file runs in the
compile-bound lane with the other anisotropic tifft files.
"""

import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

pytestmark = pytest.mark.slow

_ROOT = Path(__file__).resolve().parents[5]
_DEMO = _ROOT / "examples/fft/demos/07_anisotropic_plasticity/config.yaml"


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

_YLD2004_COEFFICIENTS = [1.0] * 7 + [1.3, 0.7] + [1.0] * 7 + [1.2, 0.8]

# Finite-strain loading: a simple shear past first yield, as a deformation gradient.
_SHEAR = {("x", "y"): 0.03, ("x", "x"): 0.01}


def _deck(route, criterion):
    raw = yaml.safe_load(_DEMO.read_text(encoding="utf-8"))
    if criterion == "yld2004_18p":
        for card in raw["materials"]:
            card["Criterion"] = {
                "model": "yld2004_18p",
                "params": {"exponent": 8.0, "coefficients": list(_YLD2004_COEFFICIENTS)},
            }
    if route == "finite_strain":
        raw["physics"]["mechanics"]["formulation"] = "finite_strain"
        raw["loading"] = {
            "control": "deformation_gradient",
            "components": [
                {"field": f"F_{a}{b}", "value": float(a == b) + _SHEAR.get((a, b), 0.0)}
                for a in "xyz"
                for b in "xyz"
            ],
        }
        raw["output"]["fields"] = ["P", "F"]
        # The finite-strain plastic tangent is symmetric indefinite.
        raw["solver"]["mechanical"]["linear_solver"] = "minres"
        for card in raw["materials"]:
            card["Behaviour"] = {"model": "HenckyAssociativePlasticity"}
    return raw


def _apply(raw, changes):
    """Apply ``{(material_index, path...): value}`` to a copy of the deck."""

    raw = copy.deepcopy(raw)
    for key, value in changes.items():
        if key == "no_orientation":
            for card in raw["materials"]:
                card.pop("orientation", None)
            continue
        index, *path = key
        target = raw["materials"][index]
        for name in path[:-1]:
            target = target[name]
        target[path[-1]] = value
    return raw


def _runner(root, route, criterion):
    count = iter(range(1000))
    base = _deck(route, criterion)

    def build_and_run(changes):
        from tifft.Sim_managers.config.schema import SimConfig
        from tifft.Sim_managers.unified_manager import UnifiedSimManager

        raw = _apply(base, changes)
        out = root / f"run{next(count)}"
        out.mkdir(parents=True)
        phases = np.zeros((2, 2, 2), dtype=np.int32)
        phases.reshape(-1)[1::2] = 1
        np.savez(out / "phases.npz", phase=phases)
        raw["microstructure"]["params"]["path"] = str(out / "phases.npz")
        raw["output"]["directory"] = str(out / "fields")
        manager = UnifiedSimManager(config=SimConfig.model_validate(raw))
        expected = (
            "HenckyAssociativePlasticityBlock"
            if route == "finite_strain"
            else "AssociativeAnisotropicPlasticityBlock"
        )
        assert [type(manager.materials[i]).__name__ for i in (0, 1)] == [expected] * 2
        results = manager.run()
        assert results[-1].diagnostics["mech"]["converged"]
        data = manager._bridge.sim_data
        if route == "finite_strain":
            plastic = data.ep_t.to_numpy()
            # Bulk modulus changes PK1 under prescribed F without necessarily
            # changing the deformation gradient or equivalent plastic strain.
            fields = (data.strain.to_numpy(), plastic, manager._bridge._P.to_numpy())
        else:
            plastic = data.peeq_t.to_numpy()
            fields = (data.stress_t.to_numpy(), plastic)
        assert np.max(plastic) > 0.0, "the step stayed elastic"
        return np.concatenate([np.ravel(field) for field in fields])

    return build_and_run


def _check(tmp_path, route, criterion, first_change, later_changes):
    cache_dir = tmp_path / "ticache"
    cache_dir.mkdir()
    run = _runner(tmp_path / "runs", route, criterion)
    base_out, _, _ = cache.assert_offline_cache_hit(run, {}, first_change, cache_dir)
    compiled = cache.kernel_files(cache_dir)
    for label, changes in later_changes.items():
        out = cache.run_with_offline_cache(run, changes, cache_dir)
        added = cache.kernel_files(cache_dir) - compiled
        assert not added, f"changing {label} recompiled: {sorted(map(str, added))}"
        assert not np.array_equal(out, base_out), f"changing {label} did not change the result"
    out = cache.run_with_offline_cache(run, {"no_orientation": True}, cache_dir)
    assert cache.kernel_files(cache_dir) - compiled, "dropping the orientation did not recompile"
    assert not np.array_equal(out, base_out)


@pytest.mark.parametrize("route", ["small_strain", "finite_strain"])
def test_hill48_card_change_reuses_compiled_kernels(tmp_path, route):
    hill = ("Criterion", "params")
    _check(
        tmp_path,
        route,
        "hill48",
        {(0, *hill, "F"): 0.75, (1, *hill, "F"): 0.95},
        {
            "elastic K": {(0, "Elastic", "K"): 11000.0, (1, "Elastic", "K"): 8500.0},
            "PowerLawSimp sigma0": {(0, "Plastic", "sigma0"): 90.0},
            "orientation R": {
                (1, "orientation", "palette"): [
                    {"input_form": "axis_angle", "axis": [0, 0, 1], "angle": 0.5}
                ]
            },
        },
    )


def test_yld2004_card_change_reuses_compiled_kernels(tmp_path):
    # c'12: the deck has no xz or yz stress, so c'55 and c'44 would not move the result.
    coefficients = list(_YLD2004_COEFFICIENTS)
    coefficients[0] = 1.1
    yld = ("Criterion", "params")
    _check(
        tmp_path,
        "small_strain",
        "yld2004_18p",
        {(0, *yld, "coefficients"): coefficients},
        {"Yld exponent": {(0, *yld, "exponent"): 6.0, (1, *yld, "exponent"): 10.0}},
    )
