"""Explicit mechanics on the thermo-mechanical stagger moves like the plain explicit strategy.

With the thermal coupling inert (no thermal expansion, no Taylor-Quinney heat, no thermal
softening), a 1 x 1 x 3 HEX8 bar (1 mm cubes) driven by a prescribed face velocity, a prescribed
face displacement ramp or a nodal traction gives the same displacement, velocity and stress
histories through ``StaggeredMultiPhysicsStrategy`` (thermal enabled) as through the explicit
strategy without the thermal PDE: elastic, rate-dependent plastic and GTN bars, bitwise. The
stagger steps explicit mechanics with that strategy's own step, so the arithmetic is the same.
Thermal softening is off because the implicit thermal solve returns the uniform initial
temperature only to round-off, which a temperature-dependent flow stress would see.

The traction case also covers the thermal residual: the mechanical nodal force vectors are kept
out of the scalar thermal operator's boundary context.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
import taichi as ti

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

H = 1.0e-3  # element edge [m]
NZ = 3
RHO = 7850.0  # [kg/m^3]
E_YOUNG = 200.0e9  # [Pa]
DT = 1.0e-8  # [s], below the HEX8 P-wave limit h / c ~ 1.7e-7 s
NSTEPS = 6
V_FACE = 20.0  # [m/s]
TRACTION = 2.0e3  # nodal force on each top node [N]

_THERMAL_CARD = {
    "thermal_expansion": 0.0,
    "specific_heat": 460.0,
    "QT_factor": 0.0,
    "conductivity": 45.0,
}
_PLASTIC = {
    "sigma0": 50.0e6,
    "eps0": 1.0e-3,
    "n": 0.3,
    "edot0": 1.0,
    "m": 0.02,
    "k": 0.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
}
CARDS = {
    "elastic": {"type": "Elastic"},
    "powerlaw": {"type": "PowerLawModel", "Plastic": _PLASTIC},
    "gtn": {
        "type": "VoceHardening",
        "Plastic": {
            "sigma0": 50.0e6,
            "Q_inf": 200.0e6,
            "b": 10.0,
            "m": 0.0,
            "edot0": 1.0,
            "alpha": 0.0,
            "T_ref": 293.0,
        },
        "GTN": {
            "q1": 1.5,
            "q2": 1.0,
            "fc": 0.15,
            "ff": 0.25,
            "f_N": 0.04,
            "nucleation_strain": 0.3,
            "gaussian_width": 0.1,
            "initial_void_fraction": 0.001,
        },
    },
}
_HELD = {"field": "displacement", "region": "z0", "components": ["x", "y", "z"], "value": 0.0}
DRIVES = {
    "velocity": {
        "dirichlet": [
            _HELD,
            {"field": "velocity", "region": "zN", "components": ["z"], "value": V_FACE},
        ]
    },
    "displacement_ramp": {
        "dirichlet": [
            _HELD,
            {
                "field": "displacement",
                "region": "zN",
                "components": ["z"],
                "value": {
                    "type": "ramp",
                    "start": 0.0,
                    "end": V_FACE * DT * NSTEPS,
                    "t_start": 0.0,
                    "t_end": DT * NSTEPS,
                },
            },
        ]
    },
    "traction": {
        "dirichlet": [_HELD],
        "loads": [{"type": "traction", "region": "zN", "value": [0.0, 0.0, TRACTION]}],
    },
}


def _write_bar(path):
    nodes = [(i, j, k) for k in range(NZ + 1) for j in range(2) for i in range(2)]
    idx = {n: m + 1 for m, n in enumerate(nodes)}
    lines = ["*NODE"] + [f"{idx[n]}, {n[0]}.0, {n[1]}.0, {n[2]}.0" for n in nodes]
    lines.append("*ELEMENT, TYPE=C3D8")
    for e in range(NZ):
        conn = [(0, 0, e), (1, 0, e), (1, 1, e), (0, 1, e)]
        conn += [(0, 0, e + 1), (1, 0, e + 1), (1, 1, e + 1), (0, 1, e + 1)]
        lines.append(f"{e + 1}, " + ", ".join(str(idx[c]) for c in conn))
    lines += ["*ELSET, ELSET=0", ", ".join(str(e + 1) for e in range(NZ))]
    for name, ids in {
        "z0": [idx[n] for n in nodes if n[2] == 0],
        "zN": [idx[n] for n in nodes if n[2] == NZ],
    }.items():
        lines += [f"*NSET, NSET={name}", ", ".join(map(str, sorted(ids)))]
    path.write_text("\n".join(lines) + "\n")
    return path


def _manager(tmp_path, material, drive, *, thermal):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    tmp_path.mkdir(parents=True, exist_ok=True)
    card = deepcopy(CARDS[material])
    card.update(Elastic={"E": E_YOUNG, "nu": 0.3, "rho": RHO}, Thermal=dict(_THERMAL_CARD))
    physics = {
        "mechanics": {
            "enabled": True,
            "formulation": "total_lagrangian",
            "analysis_type": "explicit_dynamic",
        }
    }
    if material == "gtn":
        physics["damage"] = {"enabled": True, "model": "gtn"}
    solver = {
        # The end time lies beyond the compared steps, so no step is clipped to land on it.
        "time": {"total": DT * (NSTEPS + 10), "dt": DT, "cfl_factor": 0.8},
        "mechanical": {"type": "explicit_central_diff"},
    }
    if thermal:
        physics["thermal"] = {
            "enabled": True,
            "coupling": "staggered",
            "initial_temperature": 293.15,
        }
        solver["thermal"] = {
            "type": "implicit",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1e-13,
            "maxiter": 2000,
        }
    raw = {
        "name": "explicit_thermal_stagger_mechanics",
        "mesh": {
            "file": str(_write_bar(tmp_path / "bar.inp")),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1e-3,
        },
        "physics": physics,
        "materials": [{"id": 0, "regions": [0], **card}],
        "boundary_conditions": deepcopy(DRIVES[drive]),
        "solver": solver,
        "output": {"directory": str(tmp_path / "out"), "frequency": 10_000, "fields": []},
        "optimization": {"ti_type": "f64"},
    }
    manager = UnifiedSimManager(config=SimConfig(**raw))
    expected = "StaggeredMultiPhysicsStrategy" if thermal else None
    if expected is not None:
        assert type(manager.strategy).__name__ == expected
    return manager


def _history(manager):
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    states = []
    for step in range(1, NSTEPS + 1):
        strategy._step_count = step
        result = strategy._step()
        strategy._time = result.time
        states.append(
            {name: getattr(sim, name).to_numpy().copy() for name in ("Displacement", "Velocity")}
            | {"Stress": sim.Stress.to_numpy().copy(), "time": result.time}
        )
    return states


@pytest.mark.parametrize(("material", "drive"), [(m, d) for m in CARDS for d in DRIVES])
@pytest.mark.bit_identity
def test_inert_thermal_stagger_moves_like_plain_explicit(tmp_path, material, drive):
    plain = _history(_manager(tmp_path / "plain", material, drive, thermal=False))
    stagger = _history(_manager(tmp_path / "stagger", material, drive, thermal=True))
    # The bar moves: a route that dropped the drive would compare zero with zero.
    assert np.abs(plain[-1]["Displacement"]).max() > 1e-8
    for n, (ref, got) in enumerate(zip(plain, stagger, strict=True), start=1):
        assert got["time"] == ref["time"]
        for name in ("Displacement", "Velocity", "Stress"):
            np.testing.assert_array_equal(got[name], ref[name], err_msg=f"{name} at step {n}")


def test_deleted_points_take_no_update_on_the_stagger(tmp_path, monkeypatch):
    """An element with four failed points is deleted whole. Its points do not enter the law again,
    which rejects them here; a rejected live point stops the run."""
    manager = _manager(tmp_path, "gtn", "velocity", thermal=True)
    strategy = manager.strategy
    sim = strategy._get_sim()
    law = sim.Constit
    update = law.Stress_Update_substepped_elem
    rejected = ti.field(ti.i32, shape=())
    rejected[None] = -1

    @ti.func
    def reject(inp, element, max_substeps, cut_factor):
        out, used = update(inp, element, max_substeps, cut_factor)
        if element == rejected[None]:
            out.converged = 0
            out.failure = 1
        return out, used

    monkeypatch.setattr(law, "Stress_Update_substepped_elem", reject)
    strategy.initialize()
    porosity = sim.VolFrc.to_numpy()
    porosity[1, :4] = 0.24
    sim.VolFrc.from_numpy(porosity)

    def step(number):
        strategy._step_count = number
        strategy._time = strategy._step().time

    step(1)
    np.testing.assert_array_equal(sim.is_vanished.to_numpy(), [[0] * 8, [2] * 8, [0] * 8])
    rejected[None] = 1
    step(2)
    step(3)
    np.testing.assert_array_equal(sim.ramp_counter.to_numpy()[1], 47.0)
    rejected[None] = 2
    with pytest.raises(RuntimeError, match="local GTN return failed at element 2"):
        step(4)
