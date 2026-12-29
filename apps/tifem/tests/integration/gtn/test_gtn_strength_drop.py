"""A coalesced GTN point loses its strength on the quasi-static and implicit routes.

The columns are loaded in uniaxial strain, in MPa. The strength of a coalesced point falls with
the plastic strain since coalescence (``CoalStrain``, committed in ``CoalStrain0``) over
``GTN.coalescence_drop_strain``:

* a bar with one weak element, pulled past failure: its load falls to almost nothing and never
  rises again;
* the strain since coalescence follows a cut step, a restart, the thermal stagger, several
  cards and compact rows like the porosity does;
* the quasi-static thermal stagger cuts the steps that are too large for it;
* explicit dynamics does not have it and does not read the key.
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
from _helpers import gtn_stress_nucleation_rig as rig
from _helpers.layered_column import column_manager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_DROP = 0.02
_DT = 1.0 / 50
_STRAIN = 0.03  # nominal, over 50 steps
# Bound of the axial stress on the limit surface, over the flow stress: |p| <= 0.0703 and
# q <= 0.1 give at most 0.137 for the sum p + 2 q / 3.
_REST_STRENGTH = 0.138
_G_MIN = 1.0e-5
# Start porosity of the two elements: just below the limit of 0.2371, and far from it.
_POROSITY = np.repeat([[0.2365], [0.15]], 8, axis=1)


def _bar(directory, restart=None):
    """The two-element bar with a weak element, initialized."""
    manager = rig.build(
        directory,
        analysis="quasi_static",
        strain_table=[(0.0, 0.0), (1.0, _STRAIN)],
        dt=_DT,
        stress_nucleation=None,
        gtn={"q2": 1.0, "coalescence_drop_strain": _DROP},
        cutback=True,
        restart=restart,
    )
    manager.strategy.initialize()
    for name in ("VolFrc", "VolFrc0"):
        getattr(manager, name).from_numpy(_POROSITY)
    return manager


def _read(manager, name):
    return getattr(manager, name).to_numpy().copy()


def _flow(manager):
    """Matrix flow stress of the rig's linear hardening at the committed matrix strain."""
    return rig.SIGMA0 * (1.0 + _read(manager, "PEEQ0") / rig.EPS0)


def _share(strain, drop=_DROP):
    return np.maximum(1.0 - strain / drop, _G_MIN)


def test_the_load_of_a_bar_pulled_past_failure_falls_to_almost_nothing(tmp_path):
    manager = _bar(tmp_path)
    load = []
    for _ in range(50):
        start = _read(manager, "CoalStrain0")
        rig.step(manager)
        flow = _flow(manager)
        axial = _read(manager, "Stress")[..., 2]
        np.testing.assert_array_equal(_read(manager, "CoalStrain0"), _read(manager, "CoalStrain"))
        coalesced = start > 0.0
        bound = _REST_STRENGTH * _share(start) * flow
        assert (axial[coalesced] <= bound[coalesced]).all()
        load.append(axial.mean())
    load = np.array(load)
    print("load", load)
    peak = int(load.argmax())
    assert peak < 5 and load[peak] > 10.0
    assert (np.diff(load[peak:]) <= 1e-6 * load[peak]).all()
    strain = _read(manager, "CoalStrain")
    assert strain[0].min() > 1.2 * _DROP  # the weak element failed ...
    np.testing.assert_array_equal(strain[1], 0.0)  # ... and the other one unloaded
    assert abs(load[-1]) < 2e-5 * load[peak]
    # The output field is the remaining share, down to the one the law keeps.
    output = manager.strategy._get_output_fields()["gtn_strength"]
    np.testing.assert_allclose(output, _share(strain), rtol=1e-14)
    np.testing.assert_array_equal(output[0], _G_MIN)
    np.testing.assert_array_equal(output[1], 1.0)


def _advance_to_the_drop(manager):
    """Step until the weak element has lost part of its strength; return the step count."""
    count = 0
    while _read(manager, "CoalStrain0").max() <= 0.3 * _DROP:
        rig.step(manager)
        count += 1
        assert count < 50
    assert _read(manager, "CoalStrain0").max() < 0.7 * _DROP
    return count


def test_a_cut_step_starts_again_from_the_committed_strain(tmp_path, monkeypatch):
    reference = _bar(tmp_path / "reference")
    count = _advance_to_the_drop(reference)
    committed = _read(reference, "CoalStrain0")
    rig.step(reference)
    whole = _read(reference, "CoalStrain0")

    manager = _bar(tmp_path / "cut")
    for _ in range(count):
        rig.step(manager)
    np.testing.assert_allclose(_read(manager, "CoalStrain0"), committed, rtol=1e-9)
    strategy = manager.strategy
    integrator = manager.components.fe_operators["mechanical"].integrator
    assemble, nominal, starts = integrator.Calc_Inner_Force, float(strategy._dt), []

    def fails_at_the_nominal_step():
        assemble()
        if strategy._dt > 0.75 * nominal:
            integrator.accepted_return_flag()[None] = 1
        else:
            starts.append(_read(manager, "CoalStrain0"))

    monkeypatch.setattr(integrator, "Calc_Inner_Force", fails_at_the_nominal_step)
    before = _read(manager, "CoalStrain0")
    result = rig.step(manager)
    assert (result.metadata["cutback"]["cuts"], result.metadata["cutback"]["substeps"]) == (1, 2)
    np.testing.assert_array_equal(starts[0], before)
    after = _read(manager, "CoalStrain0")
    np.testing.assert_array_equal(after, _read(manager, "CoalStrain"))
    # The same stretch in two halves: the same strain, up to the elastic part of the step.
    increment = whole[0] - committed[0]
    assert (increment > 0.0).all()
    np.testing.assert_allclose(after[0] - before[0], increment, rtol=0.02)


def _saved_bar(tmp_path):
    """A bar in the middle of its drop with a checkpoint of that step."""
    checkpoint = tmp_path / "checkpoint"
    source = _bar(
        tmp_path / "source",
        restart={"checkpoint_frequency": 1, "checkpoint_directory": str(checkpoint)},
    )
    count = _advance_to_the_drop(source)
    source.strategy._checkpoint_save(count)
    return source, checkpoint, count


def _restarted(directory, checkpoint):
    target = _bar(directory, restart={"restart_from": str(checkpoint)})
    step, time, dt = target.strategy._checkpoint_load()
    target.strategy._time, target.strategy._step_count = time, step
    target.strategy.dt = dt
    return target


def test_a_restart_continues_the_drop(tmp_path):
    source, checkpoint, _count = _saved_bar(tmp_path)
    target = _restarted(tmp_path / "target", checkpoint)
    for name in ("CoalStrain", "CoalStrain0", "VolFrc0", "Stress0"):
        np.testing.assert_array_equal(_read(target, name), _read(source, name), err_msg=name)
    for _ in range(5):
        rig.step(source)
        rig.step(target)
    np.testing.assert_allclose(
        _read(target, "CoalStrain0"), _read(source, "CoalStrain0"), rtol=1e-9
    )
    np.testing.assert_allclose(_read(target, "Stress"), _read(source, "Stress"), atol=1e-7)


def test_a_checkpoint_without_the_strain_starts_the_drop_at_the_restart(tmp_path, caplog):
    """The form of a checkpoint written before the fields existed: neither its archive nor its
    metadata has them. One whose metadata lists them is incomplete and refused."""
    _source, checkpoint, count = _saved_bar(tmp_path)
    old = tmp_path / "old"
    shutil.copytree(checkpoint, old)
    directory = old / f"step_{count:08d}"
    with np.load(directory / "fields.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    added = {"CoalStrain", "CoalStrain0"}
    assert added <= arrays.keys()
    kept = {name: value for name, value in arrays.items() if name not in added}
    np.savez_compressed(directory / "fields.npz", **kept)
    with pytest.raises(ValueError, match=r"missing=\['CoalStrain', 'CoalStrain0'\]"):
        _restarted(tmp_path / "incomplete", old)
    path = directory / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["field_names"] = sorted(kept)
    metadata["field_schema"] = {
        name: value for name, value in metadata["field_schema"].items() if name not in added
    }
    assert "CoalStrain" not in json.dumps(metadata)
    path.write_text(json.dumps(metadata))

    with caplog.at_level("WARNING"):
        target = _restarted(tmp_path / "target", old)
    assert "CoalStrain, CoalStrain0 existed; they start from 0" in caplog.text
    np.testing.assert_array_equal(_read(target, "CoalStrain0"), 0.0)
    np.testing.assert_array_equal(_read(target, "VolFrc0"), arrays["VolFrc0"])
    rig.step(target)
    strain = _read(target, "CoalStrain0")
    assert (strain[0] > 0.0).all() and (strain[1] == 0.0).all()


_THERMAL_DROP = 0.004


def _thermal_bar(directory, analysis, dt, **options):
    """The bar with a coalesced element and heat conduction, initialized."""
    manager = rig.build(
        directory,
        analysis=analysis,
        strain_table=[(0.0, 0.0), (1.0, 0.01)],
        dt=dt,
        stress_nucleation=None,
        gtn={"q2": 1.0, "coalescence_drop_strain": _THERMAL_DROP},
        thermal=True,
        **options,
    )
    assert type(manager.strategy).__name__ == "StaggeredMultiPhysicsStrategy"
    manager.strategy.initialize()
    for name in ("VolFrc", "VolFrc0"):
        # One weak element: two equal ones without hardening share the stretch in no unique way.
        getattr(manager, name).from_numpy(np.repeat([[0.24], [0.05]], 8, axis=1))
    return manager


def test_the_quasi_static_thermal_stagger_cuts_a_step_it_cannot_follow(tmp_path):
    """The passes have no line search and diverge at dt = 0.1; the run goes through with cuts.

    At the end the bar carries no load, so the weak element holds the whole stretch of the bar
    and both runs end in one state. Their plastic strains may differ by the elastic strain that
    a step can misplace: the rest strength over E, 0.138 * 300 / 2e5 = 2e-4, is 1 % of the
    stretch of 0.02.
    """
    ends = {}
    for dt, cutback in ((0.1, True), (0.02, False)):
        manager = _thermal_bar(tmp_path / str(dt), "quasi_static", dt, cutback=cutback, max_cuts=8)
        cuts, strain = 0, _read(manager, "CoalStrain0")
        for _ in range(round(1.0 / dt)):
            result = rig.step(manager)
            cuts += result.metadata["cutback"]["cuts"] if cutback else 0
            start, strain = strain, _read(manager, "CoalStrain0")
            assert (strain >= start).all()
        assert manager.strategy._time == pytest.approx(1.0)
        assert (cuts > 0) is cutback
        assert manager.strategy._get_output_fields()["gtn_strength"].min() == _G_MIN
        axial = np.abs(_read(manager, "Stress")[..., 2])
        assert axial.max() < 5e-3 * _REST_STRENGTH * rig.SIGMA0
        ends[dt] = strain, _read(manager, "Displacement")
    (strain, u), (reference, u_reference) = ends[0.1], ends[0.02]
    np.testing.assert_array_equal(strain[1], 0.0)
    np.testing.assert_allclose(strain[0], reference[0], rtol=0.02)
    np.testing.assert_allclose(u, u_reference, rtol=0.0, atol=1e-4 * 0.02)


@pytest.mark.parametrize("analysis", ["quasi_static", "implicit_dynamic"])
def test_the_thermal_stagger_carries_the_strain(tmp_path, analysis):
    drop = _THERMAL_DROP
    manager = _thermal_bar(tmp_path, analysis, 0.02)
    for _ in range(50):
        start = _read(manager, "CoalStrain0")
        rig.step(manager)
        end, flow = _read(manager, "CoalStrain0"), _flow(manager)
        np.testing.assert_array_equal(end, _read(manager, "CoalStrain"))
        assert (end >= start).all()
        axial = np.abs(_read(manager, "Stress")[..., 2])
        bound = _REST_STRENGTH * _share(start, drop) * flow
        assert (axial[0] <= bound[0] * (1.0 + 1e-3)).all()  # the coalesced element
    assert end.max() > drop
    assert manager.strategy._get_output_fields()["gtn_strength"].min() == _G_MIN


@pytest.mark.parametrize("formulation", ["total_lagrangian", "small_strain"])
@pytest.mark.parametrize("layout", ["global", "compact"])
def test_each_card_of_several_uses_its_own_drop_strain(tmp_path, layout, formulation):
    elastic = {"type": "Elastic", "Elastic": {"E": 1.1e5, "nu": 0.21, "rho": 6000.0}}
    drops = {55: 0.004, 31: 0.02}

    def porous(drop):
        return {
            "type": "PowerLawModel",
            "Elastic": {"E": rig.E, "nu": rig.NU, "rho": rig.RHO},
            "Plastic": {
                "sigma0": rig.SIGMA0,
                "eps0": rig.EPS0,
                "n": rig.HARD_N,
                "edot0": 1.0,
                "m": 0.0,
                "k": 0.0,
                "T_melt": 1793.0,
            },
            "Thermal": {"specific_heat": 0.5, "QT_factor": 0.0},
            "GTN": {
                "q1": 1.5,
                "q2": 1.0,
                "fc": 0.15,
                "ff": 0.25,
                "f_N": 0.0,
                "initial_void_fraction": rig.F0,
                "update_flag": "implicit",
                "coalescence_drop_strain": drop,
            },
        }

    held = {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0}
    planes = [
        {
            "field": "displacement",
            "region": f"z{level}",
            "components": ["z"],
            "value": {
                "type": "ramp",
                "start": 0.0,
                "end": 0.008 * level,
                "t_start": 0.0,
                "t_end": 1.0,
            },
        }
        for level in range(4)
    ]
    manager = column_manager(
        tmp_path,
        {7: elastic, **{owner: porous(drop) for owner, drop in drops.items()}},
        (55, 7, 31),
        analysis="quasi_static",
        formulation=formulation,
        dirichlet=[held, *planes],
        time={"total": 1.0, "dt": 0.25},
        mechanical={"rtol": 1e-10, "atol": 1e-10, "load_predictor": "none", "maxiter": 40},
        damage={"enabled": True, "model": "gtn"},
        allocation=layout,
    )
    manager.strategy.initialize()
    fields = manager.fields
    for name in ("VolFrc", "VolFrc0"):
        fields.get(name).fill(0.24)
    drop = np.array([[0.004], [0.02]])
    for _ in range(4):
        start = fields.to_original_numpy("CoalStrain0")
        rig.step(manager)
        flow = rig.SIGMA0 * (1.0 + fields.to_original_numpy("PEEQ0") / rig.EPS0)
        axial = fields.to_original_numpy("Stress")[[0, 2], :, 2]
        bound = _REST_STRENGTH * np.maximum(1.0 - start[[0, 2]] / drop, _G_MIN) * flow[[0, 2]]
        assert (axial > 0.0).all() and (axial <= bound * (1.0 + 1e-3)).all()
    strain = fields.to_original_numpy("CoalStrain0")
    np.testing.assert_array_equal(strain[1], 0.0)
    assert (strain[0] > 0.004).all() and (strain[2] < 0.02).all()
    assert axial[0].max() < 1e-3 * axial[1].min()  # one card is through its drop, one is not
    share = manager.strategy._get_output_fields()["gtn_strength"]
    np.testing.assert_allclose(share[2], 1.0 - strain[2] / 0.02, rtol=1e-12)
    np.testing.assert_array_equal(share[:2], [[_G_MIN] * 8, [1.0] * 8])


@pytest.mark.bit_identity
def test_explicit_dynamics_neither_has_the_strain_nor_reads_the_key(tmp_path):
    states = []
    for number, extra in enumerate(({}, {"coalescence_drop_strain": 0.001})):
        manager = rig.build(
            tmp_path / str(number),
            analysis="explicit_dynamic",
            strain_table=[(0.0, 0.0), (1.0, 0.01)],
            dt=1.0 / 20,
            stress_nucleation=None,
            gtn={"q2": 1.0, **extra},
        )
        manager.strategy.initialize()
        manager.VolFrc.fill(0.236)
        for _ in range(20):
            rig.step(manager)
        assert not manager.fields.has_field("CoalStrain")
        assert not manager.fields.has_field("CoalStrain0")
        assert "gtn_strength" not in manager.strategy._get_output_fields()
        states.append(rig.gp_state(manager))
    for name, value in states[0].items():
        np.testing.assert_array_equal(states[1][name], value, err_msg=name)
