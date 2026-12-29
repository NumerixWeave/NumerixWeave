"""Independent full-energy EOS and forward-Euler spall check through a YAML manager."""

import gc
import hashlib
import json
import math
import os
from itertools import pairwise, product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.unified_manager import UnifiedSimManager

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_RHO = 7900.0
_YOUNG, _POISSON = 183.04e9, 0.28
_SHEAR = _YOUNG / (2 * (1 + _POISSON))
_T0, _MELT, _QT, _CP, _YIELD = 293.15, 1800.0, 0.9, 500.0, 300e6
_EOS = {"C0": 4570.0, "S1": 1.48, "gamma0": 1.75, "a": 0.25, "energy": "full"}
_EOS_BY_OWNER = {7: _EOS, 101: {**_EOS, "S1": 1.30, "gamma0": 1.5, "a": 0.1}}
_OWNERS = (7, 101, 7)
_VOLUMES = (1.0, 0.996, 1.008, 1.016, 1.020, 1.020, 1.015)
_DT, _SIDE, _VISCOSITY = 1.0e-9, 1.0e-4, 1.0e-7
_GC, _FT, _ELL, _KAPPA = 1000.0, 2.0e9, 1.0e-5, 1.0e-8


@pytest.fixture(autouse=True)
def cpu_runtime():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)


def _card(owner, rho, eos):
    return {
        "id": owner,
        "regions": [owner],
        "type": "JohnsonCook",
        "Physical": {"rho": rho, "cp": _CP, "taylor_quinney": _QT},
        "Elastic": {"E": _YOUNG, "nu": _POISSON},
        "Plastic": {
            "A": _YIELD,
            "B": 0.0,
            "n": 1.0,
            "C": 0.0,
            "m": 1.0,
            "edot0": 1.0,
            "T_ref": 293.0,
            "T_melt": 1.0e12,
        },
        "EOS": eos,
        "PF_model": {
            "pf_type": "spall",
            "params": {
                "model": "zhang_spall_pfczm",
                "Gf": _GC,
                "ft": _FT,
                "b": _ELL,
                "kappa": _KAPPA,
                "volumetric_tangent": "eos",
                "drive": {"elastic": True, "plastic": False, "eos_energy": "full"},
            },
        },
    }


def _input(tmp_path, *, dual=False, reverse=False, yielded=False, overrides=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    nz = len(_OWNERS) if dual else 1
    mesh = hex8_box((1, 1, nz), (_SIDE, _SIDE, nz * _SIDE), {"base": "z-"})
    xyz, conn = mesh.XYZnp, mesh.get_connectivity_per_type()[0]
    mesh_path = tmp_path / "column.inp"
    lines = ["*NODE", *(f"{n}, {x}, {y}, {z}" for n, (x, y, z) in enumerate(xyz, 1))]
    lines.append("*ELEMENT, TYPE=C3D8")
    for element, nodes in enumerate(conn, 1):
        lines.append(", ".join(map(str, (element, *(nodes + 1)))))
    owners = _OWNERS if dual else (7,)
    cards = []
    for owner in dict.fromkeys(owners):
        ids = (str(e) for e, value in enumerate(owners, 1) if value == owner)
        lines.extend((f"*ELSET, ELSET={owner}", ", ".join(ids)))
        cards.append(_card(owner, _RHO, dict(_EOS_BY_OWNER[owner])))
    if dual:
        for card in cards:
            card["Plastic"]["T_ref"] = _T0
            if yielded:
                card["Plastic"]["T_melt"] = _MELT
    if reverse:
        cards.reverse()
    bcs = []
    stretches = _VOLUMES if yielded else tuple(math.cbrt(J) for J in _VOLUMES)
    for n, point in enumerate(xyz, 1):
        region = f"n{n}"
        lines.extend((f"*NSET, NSET={region}", str(n)))
        for axis, coordinate in zip("xyz", point, strict=True):
            if yielded and axis != "z":
                bcs.append(
                    {"field": "displacement", "region": region, "components": [axis], "value": 0.0}
                )
                continue
            bcs.append(
                {
                    "field": "displacement",
                    "region": region,
                    "components": [axis],
                    "value": {
                        "type": "tabular",
                        "table": [
                            [step * _DT, float((stretch - 1.0) * coordinate)]
                            for step, stretch in enumerate(stretches)
                        ],
                    },
                }
            )
    mesh_path.write_text("\n".join(lines) + "\n")
    raw = {
        "name": "eos_full_energy_spall_baseline",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {"analysis_type": "explicit_dynamic", "formulation": "total_lagrangian"},
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "spall",
                "solver_approach": "explicit",
                "pf_viscosity": _VISCOSITY,
            },
        },
        "materials": cards,
        "boundary_conditions": {"dirichlet": bcs},
        "solver": {
            "time": {
                "total": (len(_VOLUMES) - 1) * _DT,
                "dt": _DT,
                "cutback": (
                    {"enabled": True, "factor": 0.5, "max_cuts": 1}
                    if yielded
                    else {"enabled": False}
                ),
                "integrator": {"type": "central_difference"},
            },
            "mechanical": {"type": "explicit_central_diff"},
        },
        "optimization": {
            "ti_type": "f64",
            "field_allocation": "global",
            "enable_permutation": reverse,
            "enable_morton_sort": False,
        },
        "output": {
            "directory": str(tmp_path / "out"),
            "format": "npz",
            "fields": ["stress", "e_int_eos", "psi_vol_eos_full", "phi"],
        },
    }
    if overrides is not None:
        overrides(raw)
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    normalized = SimConfig.model_validate(raw).model_dump_json(indent=2)
    assert SimConfig.model_validate_json(normalized).model_dump_json(indent=2) == normalized
    (tmp_path / "normalized_config.json").write_text(normalized + "\n")
    return path, xyz


def _pressure_parts(J, eos=_EOS):
    chi = 1 / J - 1
    a, gamma = eos["a"], eos["gamma0"]
    beta = 1.0
    if chi > 0.0:
        beta = (1.0 + (1.0 - gamma / 2) * chi - a * chi**2 / 2) / (
            1.0 - (eos["S1"] - 1.0) * chi
        ) ** 2
    return beta * _RHO * eos["C0"] ** 2 * chi, gamma + a * chi


def _pressure(J, energy, eos=_EOS):
    cold, slope = _pressure_parts(J, eos)
    return cold + slope * energy


def _degradation_and_slope(phi):
    reference_bulk = _RHO * _EOS["C0"] ** 2
    a1 = 4 * reference_bulk * _GC / (math.pi * _ELL * _FT**2)
    numerator = (1 - phi) ** 2.5
    numerator_slope = -2.5 * (1 - phi) ** 1.5
    denominator = numerator + a1 * phi * (1 + 0.1748 * phi)
    denominator_slope = numerator_slope + a1 * (1 + 2 * 0.1748 * phi)
    g = _KAPPA + (1 - _KAPPA) * numerator / denominator
    dg = (
        (1 - _KAPPA)
        * (numerator_slope * denominator - numerator * denominator_slope)
        / denominator**2
    )
    return g, dg


def _carried(pressure, wt):
    """Pressure the damaged point carries: ``wt p`` in tension, ``p`` in compression."""
    return wt * pressure if pressure < 0 else pressure


def _energy_and_drive(old_J, J, old_energy, old_drive, eos, plastic_heat=0.0, wt=1.0):
    """Trapezoidal first law with the carried pressure at both ends (this step's ``wt``).

    The end pressure is affine in the energy; the compression branch is kept when its pressure
    is non-negative, else the tension branch, which must then give a non-positive pressure.
    Returns the energy, the undegraded end pressure, the volumetric work and the drive.
    """
    dJ = J - old_J
    carried_old = _carried(_pressure(old_J, old_energy, eos), wt)
    cold, slope = _pressure_parts(J, eos)

    def branch(c):
        denominator = 1 + c * slope * dJ / 2
        assert denominator > 0.98
        return (old_energy + plastic_heat - (carried_old + c * cold) * dJ / 2) / denominator

    energy = branch(1.0)
    pressure = _pressure(J, energy, eos)
    if pressure < 0:
        energy = branch(wt)
        pressure = _pressure(J, energy, eos)
        assert pressure <= 0
    work = -(carried_old + _carried(pressure, wt)) * dJ / 2
    midpoint_J = math.sqrt(old_J * J)
    drive = old_drive - min(_pressure(midpoint_J, energy, eos), 0.0) * math.log(J / old_J)
    return energy, pressure, work, drive


def _reference_step(old_J, J, old_energy, old_drive, old_phi):
    degradation, degradation_slope = _degradation_and_slope(old_phi)
    energy, pressure, work, drive = _energy_and_drive(
        old_J, J, old_energy, old_drive, _EOS, wt=degradation
    )
    pressure_degraded = _carried(pressure, degradation)
    crack_scale = _GC / (math.pi * _ELL)
    residual_density = crack_scale * (2 - 2 * old_phi) + degradation_slope * drive
    phi = max(old_phi, min(1.0, old_phi - _DT * residual_density / (_VISCOSITY * crack_scale)))
    assert phi < 0.25
    return energy, pressure, work, drive, pressure_degraded, phi, residual_density


def _check(actual, expected, scale, key, errors, *, rtol=2e-9, atol=2e-13):
    desired = np.broadcast_to(expected, actual.shape)
    np.testing.assert_allclose(actual / scale, desired / scale, rtol=rtol, atol=atol, err_msg=key)
    errors[key] = float(np.max(np.abs(actual - desired)))


def test_yaml_explicit_spall_full_eos_advances_energy_pressure_and_phase(tmp_path):
    path, xyz = _input(tmp_path)
    manager = UnifiedSimManager(config_path=path)
    strategy = manager.strategy
    assert type(strategy).__name__ == "ExplicitForwardEulerPFFStrategy"
    strategy.initialize()
    for field in (manager.E_int_eos, manager.psi_vol_eos_full, manager.Phi, manager.PEEQ):
        np.testing.assert_array_equal(field.to_numpy(), 0.0)
    assert manager.Phi0 is manager.Phi
    initial_temperature = manager.El_Temp.to_numpy()
    np.testing.assert_array_equal(initial_temperature, 293.15)
    crack_scale = _GC / (math.pi * _ELL)
    expected_mass = _RHO * _SIDE**3 / 8
    expected_phi_mass = _VISCOSITY * crack_scale * _SIDE**3 / 8
    np.testing.assert_allclose(manager.Mass.to_numpy() / expected_mass, 1, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        manager.Mass_phi.to_numpy() / expected_phi_mass, 1, rtol=1e-10, atol=1e-12
    )
    signs = np.sign(xyz - xyz.mean(axis=0))
    pressure_scale = _RHO * _EOS["C0"] ** 2
    energy, drive, phi = 0.0, 0.0, 0.0
    accepted = []
    for index, (J0, J) in enumerate(pairwise(_VOLUMES), 1):
        old_energy = energy
        energy, pressure, work, drive, degraded, phi, residual_density = _reference_step(
            J0, J, energy, drive, phi
        )
        result = strategy._advance()
        assert result.converged and result.iterations == 1
        assert result.time == pytest.approx(index * _DT, rel=1e-12, abs=1e-21)
        assert result.dt == pytest.approx(_DT, rel=1e-12, abs=1e-21)
        strategy._time, strategy._step_count = result.time, result.step
        errors = {}
        _check(manager.E_int_eos.to_numpy(), energy, pressure_scale, "energy", errors)
        _check(manager.E_int_eos.to_numpy() - old_energy, work, pressure_scale, "work", errors)
        _check(manager.psi_vol_eos_full.to_numpy(), drive, pressure_scale, "tensile drive", errors)
        _check(manager.Phi.to_numpy(), phi, 1.0, "phase", errors)
        _check(
            manager.Stress_eff.to_numpy(),
            np.array([-pressure, -pressure, -pressure, 0.0, 0.0, 0.0]),
            pressure_scale,
            "effective stress",
            errors,
        )
        _check(
            manager.Stress.to_numpy(),
            np.array([-degraded, -degraded, -degraded, 0.0, 0.0, 0.0]),
            pressure_scale,
            "physical stress",
            errors,
        )
        expected_force = -degraded * J ** (2 / 3) * signs * _SIDE**2 / 4
        _check(
            manager.Force.to_numpy(),
            expected_force,
            pressure_scale * _SIDE**2,
            "force",
            errors,
            rtol=1e-10,
            atol=1e-12,
        )
        _check(
            manager.Force_phi.to_numpy(),
            residual_density * _SIDE**3 / 8,
            crack_scale * _SIDE**3,
            "PF residual",
            errors,
            rtol=1e-10,
            atol=1e-12,
        )
        np.testing.assert_array_equal(manager.PEEQ.to_numpy(), 0.0)
        np.testing.assert_array_equal(manager.El_Temp.to_numpy(), initial_temperature)
        accepted.append(
            {
                "time": result.time,
                "dt": result.dt,
                "J": J,
                "E": energy,
                "pressure": pressure,
                "tensile_drive": drive,
                "phi": phi,
                "max_abs_error": errors,
            }
        )
    assert accepted[0]["pressure"] > 0 and accepted[0]["E"] > 0
    assert accepted[0]["phi"] == accepted[1]["phi"] == 0
    assert accepted[3]["pressure"] < 0 and accepted[-1]["phi"] > 0.01
    assert accepted[-1]["tensile_drive"] < accepted[-2]["tensile_drive"]
    manifest = Path("source_manifest.json")
    evidence = {
        "source_content_sha256": json.loads(manifest.read_bytes())["content_sha256"]
        if manifest.is_file()
        else None,
        "config_sha256": hashlib.sha256(
            (tmp_path / "normalized_config.json").read_bytes()
        ).hexdigest(),
        "mesh_sha256": hashlib.sha256((tmp_path / "column.inp").read_bytes()).hexdigest(),
        "initial_E": 0.0,
        "accepted": accepted,
    }
    (tmp_path / "reference.json").write_text(json.dumps(evidence, indent=2) + "\n")


def _hex8_quadrature(corners):
    signs = np.sign(corners - corners.mean(axis=0))
    points = np.asarray(list(product((-1 / math.sqrt(3), 1 / math.sqrt(3)), repeat=3)))
    factors = 1 + points[:, None, :] * signs
    shape = np.prod(factors, axis=2) / 8
    gradient = np.stack(
        [
            signs[:, axis] * np.prod(np.delete(factors, axis, axis=2), axis=2) / (4 * _SIDE)
            for axis in range(3)
        ],
        axis=2,
    )
    return shape, gradient


def _grouped_reference(xyz, *, yielded, split_last=True):
    mesh = hex8_box((1, 1, len(_OWNERS)), (_SIDE, _SIDE, len(_OWNERS) * _SIDE), {})
    conn = mesh.get_connectivity_per_type()[0]
    quadrature = [_hex8_quadrature(xyz[nodes]) for nodes in conn]
    volume = _SIDE**3 / 8
    crack_scale = _GC / (math.pi * _ELL)
    mass = np.zeros(len(xyz))
    for nodes in conn:
        mass[nodes] += volume
    phase_mass = mass * _VISCOSITY * crack_scale

    # Energy and drive are per GP: the carried pressure in the -p dJ work degrades by the GP's
    # damage, which varies inside an element.
    energy = np.zeros((len(conn), 8))
    drive = np.zeros((len(conn), 8))
    peeq = np.zeros(len(conn))
    temperature = np.full(len(conn), _T0)
    phi = np.zeros(len(xyz))
    q = np.zeros(len(conn))
    steps = []
    frames = np.arange(len(_VOLUMES))
    accepted = (
        np.insert(frames.astype(float), -1, frames[-1] - 0.5) if yielded and split_last else frames
    )
    for old_frame, frame in pairwise(accepted):
        old_J, J = np.interp((old_frame, frame), frames, _VOLUMES)
        dt = (frame - old_frame) * _DT
        old_energy, old_temp = energy.copy(), temperature.copy()
        old_pressure = np.array(
            [
                [_pressure(old_J, e, _EOS_BY_OWNER[owner]) for e in row]
                for row, owner in zip(energy, _OWNERS, strict=True)
            ]
        )

        # With diagonal kinematics the corotational midpoint increment has zero spin.
        # The signed axial von Mises stress q gives s = q * diag(-1/3, -1/3, 2/3).
        plastic_heat = np.zeros(len(conn))
        yield_margin = None
        if yielded:
            trial = q + 2 * _SHEAR * (2 * (J - old_J) / (J + old_J))
            flow = _YIELD * (1 - np.clip((temperature - _T0) / (_MELT - _T0), 0, 1))
            excess = np.abs(trial) - flow
            dpeeq = np.maximum(excess, 0) / (3 * _SHEAR)
            if np.any(dpeeq > 0):
                yield_margin = float(np.min(excess[dpeeq > 0] / flow[dpeeq > 0]))
                assert yield_margin > 1e-6
            peeq += dpeeq
            q = trial - np.sign(trial) * 3 * _SHEAR * dpeeq
            plastic_heat = _QT * J * dpeeq * flow
            temperature += _QT * dpeeq * np.abs(q) / (_RHO * _CP)

        force = np.zeros_like(xyz)
        residual = np.zeros(len(xyz))
        stress = np.zeros((len(conn), 8, 6))
        effective = np.zeros_like(stress)
        work = np.zeros((len(conn), 8))
        wt = np.zeros((len(conn), 8))
        for e, (owner, nodes, (shape, gradient)) in enumerate(
            zip(_OWNERS, conn, quadrature, strict=True)
        ):
            phi_element = phi[nodes]
            damage = shape @ phi_element
            g, dg = _degradation_and_slope(damage)
            wt[e] = g
            pressure = np.zeros(8)
            for gp in range(8):
                energy[e, gp], pressure[gp], work[e, gp], drive[e, gp] = _energy_and_drive(
                    old_J,
                    J,
                    energy[e, gp],
                    drive[e, gp],
                    _EOS_BY_OWNER[owner],
                    plastic_heat[e],
                    wt=g[gp],
                )
            dev = q[e] * np.array([-1 / 3, -1 / 3, 2 / 3])
            effective[e, :, :3] = dev - pressure[:, None]
            pressure_physical = np.where(pressure < 0, g * pressure, pressure)
            stress[e, :, :3] = dev - pressure_physical[:, None]
            piola_scale = np.array([J, J, 1]) if yielded else J ** (2 / 3)
            force[nodes] += volume * np.einsum(
                "qia,qa->ia", gradient, stress[e, :, :3] * piola_scale
            )
            grad_phi = np.einsum("qia,i->qa", gradient, phi_element)
            residual[nodes] += volume * (
                (crack_scale * (2 - 2 * damage) + dg * drive[e]) @ shape
                + 2 * crack_scale * _ELL**2 * np.einsum("qia,qa->i", gradient, grad_phi)
            )
        phi = np.maximum(phi, np.minimum(1, phi - dt * residual / phase_mass))
        steps.append(
            {
                "time": frame * _DT,
                "dt": dt,
                "volume_change": J - old_J,
                "yield_margin": yield_margin,
                "old_pressure": old_pressure,
                "old_temperature": old_temp[:, None],
                "old_energy": old_energy,
                "E_int_eos": energy.copy(),
                "psi_vol_eos_full": drive.copy(),
                "work": work,
                "wt": wt,
                "plastic_heat": plastic_heat[:, None],
                "PEEQ": peeq[:, None].copy(),
                "El_Temp": temperature[:, None].copy(),
                "Stress_eff": effective,
                "Stress": stress,
                "Force": force,
                "Force_phi": residual,
                "Phi": phi,
            }
        )
    return mass * _RHO, phase_mass, steps


def _advance_grouped(manager, expected_dt):
    strategy = manager.strategy
    result = strategy._advance()
    assert result.converged and result.iterations == 1
    assert result.dt == pytest.approx(expected_dt, rel=1e-12, abs=1e-21)
    strategy._time, strategy._step_count = result.time, result.step
    return result


def _eos_state(manager):
    energy = manager.E_int_eos.to_numpy()
    pressure = -manager.Stress_eff.to_numpy()[..., :3].mean(axis=-1)
    return energy, pressure, manager.El_Temp.to_numpy()


def _check_grouped_step(manager, expected, old_state=None):
    bulk = _RHO * _EOS["C0"] ** 2
    scales = {
        "E_int_eos": bulk,
        "psi_vol_eos_full": bulk,
        "PEEQ": 1.0,
        "El_Temp": _T0,
        "Stress_eff": bulk,
        "Stress": bulk,
        "Force": bulk * _SIDE**2,
        "Force_phi": _GC / (math.pi * _ELL) * _SIDE**3,
        "Phi": 1.0,
    }
    errors = {}
    for name, scale in scales.items():
        actual = manager.fields.get(name).to_numpy()
        tol = {"rtol": 1e-10, "atol": 1e-12} if name.startswith("Force") else {}
        _check(actual, expected[name], scale, name, errors, **tol)
    if old_state is None:
        old_state = expected["old_energy"], expected["old_pressure"], expected["old_temperature"]
    old_energy, old_pressure, old_temp = old_state
    energy, pressure, temperature = _eos_state(manager)
    # Work of the carried pressure: wt p in tension, p in compression, this step's wt.
    wt = expected["wt"]
    carried_old = np.where(old_pressure < 0, wt * old_pressure, old_pressure)
    carried = np.where(pressure < 0, wt * pressure, pressure)
    work = -(carried_old + carried) * expected["volume_change"] / 2
    plastic_heat = energy - old_energy - work
    _check(work, expected["work"], bulk, "volumetric work", errors)
    _check(plastic_heat, expected["plastic_heat"], bulk, "plastic EOS heat", errors)
    _check(
        temperature - old_temp,
        expected["El_Temp"] - expected["old_temperature"],
        _T0,
        "temperature increment",
        errors,
    )
    _check(pressure, -expected["Stress_eff"][..., :3].mean(axis=-1), bulk, "pressure", errors)
    if np.any(expected["plastic_heat"] > 0):
        assert np.all(plastic_heat > 0) and np.all(temperature > old_temp)
    return errors


def _assert_grouped_binding(manager, reverse):
    mechanical = manager.components.fe_operators["mechanical"]
    phase = manager.components.fe_operators["phase_field"]
    assert {key for key, _ in mechanical.explicit_failure_flags} == {7, 101}
    assert manager.Phi0 is manager.Phi
    assert not manager.fields.has_field("KPF")
    cfl = manager.config.solver.time.cfl_factor
    bulk = _RHO * _EOS["C0"] ** 2
    shear = _YOUNG / (2 * (1 + _POISSON))
    # A bar one element wide is not stable at the default cfl_factor over 0.9.
    courant = min(cfl, 0.9 * manager.strategy._stable_courant)
    assert 0.5 < courant <= cfl
    assert manager.strategy._cfl_dt_mech0 == pytest.approx(
        courant * _SIDE * np.sqrt(_RHO / (bulk + 4 * shear / 3)), rel=1e-10, abs=1e-21
    )
    for sub, pf in zip(mechanical.group_operators, phase._assembly_integrators, strict=True):
        assert sub.integrator._owned_ids is pf._owned_ids
        assert sub.integrator._constit is pf._constitutive
        assert sub.integrator._acc_constit is pf._constitutive
        assert sub.integrator._eos_energy_full
    owners = [manager.config.materials[index].id for index in manager.domain_manager.mat_id_orig]
    assert tuple(owners) == _OWNERS
    np.testing.assert_array_equal(
        manager.domain_manager.orig2perm, [0, 2, 1] if reverse else [0, 1, 2]
    )
    return owners


def _assert_failed_trial_rolls_back(manager, monkeypatch):
    strategy = manager.strategy
    registry = strategy._grouped_step_snapshot._registry
    assert {"E_int_eos", "psi_vol_eos_full"} <= registry.fields.keys()
    before = {name: field.to_numpy() for name, field in registry.fields.items()}
    old_k2 = strategy._reaction_drivers[0].k2[0]
    run = strategy._advance_explicit_trial
    second_flag = dict(strategy._mech_op.explicit_failure_flags)[101]

    def failed_trial():
        result = run()
        assert np.all(manager.E_int_eos.to_numpy() > before["E_int_eos"])
        assert np.all(manager.psi_vol_eos_full.to_numpy() > before["psi_vol_eos_full"])
        second_flag[None] = 1
        return result

    with monkeypatch.context() as ctx:
        ctx.setattr(strategy, "_advance_explicit_trial", failed_trial)
        with pytest.raises(RuntimeError, match="VPF trial failed for material ID 101"):
            strategy._advance()
    for name, field in registry.fields.items():
        np.testing.assert_array_equal(field.to_numpy(), before[name], err_msg=name)
    assert strategy._reaction_drivers[0].k2[0] == old_k2
    assert manager.Phi0 is manager.Phi


def _advance_with_eos_retry(manager, monkeypatch, expected_dt, rejected):
    strategy = manager.strategy
    registry = strategy._grouped_step_snapshot._registry
    names = {"PEEQ", "El_Temp", "E_int_eos", "psi_vol_eos_full"}
    assert names <= registry.fields.keys()
    before = {name: field.to_numpy() for name, field in registry.fields.items()}
    old_k2 = strategy._reaction_drivers[0].k2[0]
    run, observe = strategy._advance_explicit_trial, strategy._observe_explicit_status
    second_flag = dict(strategy._mech_op.explicit_failure_flags)[101]
    attempts, outcomes = [], []

    def attempted():
        attempts.append(strategy.dt)
        if len(attempts) == 2:
            for name, field in registry.fields.items():
                if name != "dt_field":
                    np.testing.assert_array_equal(field.to_numpy(), before[name], err_msg=name)
            assert strategy._reaction_drivers[0].k2[0] == old_k2
            return run()
        result = run()
        _check_grouped_step(manager, rejected)
        assert np.all(manager.PEEQ.to_numpy() > before["PEEQ"])
        assert np.all(manager.El_Temp.to_numpy() > before["El_Temp"])
        assert np.all(manager.E_int_eos.to_numpy() < before["E_int_eos"])
        assert np.all(manager.psi_vol_eos_full.to_numpy() < before["psi_vol_eos_full"])
        second_flag[None] = 1
        return result

    def observed():
        outcome = observe()
        outcomes.append(outcome)
        return outcome

    with monkeypatch.context() as ctx:
        ctx.setattr(strategy, "_advance_explicit_trial", attempted)
        ctx.setattr(strategy, "_observe_explicit_status", observed)
        result = _advance_grouped(manager, expected_dt)
    assert attempts == pytest.approx([_DT, _DT / 2], rel=1e-12, abs=1e-21)
    assert outcomes == ["VPF trial failed for material ID 101", None]
    assert manager.Phi0 is manager.Phi
    return result


@pytest.mark.parametrize("yielded", [False, True], ids=["dilatational", "yielded"])
def test_yaml_grouped_full_eos_uses_distinct_cards_and_restarts_after_reordering(
    tmp_path, monkeypatch, yielded
):
    checkpoint = tmp_path / "checkpoint"

    def save(raw):
        raw["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": str(checkpoint)}

    path, xyz = _input(tmp_path / "original", dual=True, yielded=yielded, overrides=save)
    mechanical_mass, phase_mass, steps = _grouped_reference(xyz, yielded=yielded)
    rejected = _grouped_reference(xyz, yielded=True, split_last=False)[2][-1] if yielded else None
    manager = UnifiedSimManager(config_path=path)
    manager.strategy.initialize()
    _assert_grouped_binding(manager, reverse=False)
    np.testing.assert_allclose(manager.Mass.to_numpy() / mechanical_mass, 1, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(manager.Mass_phi.to_numpy() / phase_mass, 1, rtol=1e-10, atol=1e-12)
    for name in ("E_int_eos", "psi_vol_eos_full", "PEEQ", "Phi", "Stress_eff", "Stress"):
        np.testing.assert_array_equal(manager.fields.get(name).to_numpy(), 0.0)

    accepted = []
    for index, expected in enumerate(steps, 1):
        old_state = _eos_state(manager)
        if yielded and index == len(steps) - 1:
            result = _advance_with_eos_retry(manager, monkeypatch, expected["dt"], rejected)
        else:
            result = _advance_grouped(manager, expected["dt"])
        assert result.time == pytest.approx(expected["time"], rel=1e-12, abs=1e-21)
        accepted.append(_check_grouped_step(manager, expected, old_state))
        if index == 3:
            assert manager.Phi.to_numpy().max() > 0.0
            manager.strategy._checkpoint_save(index)
            if not yielded:
                _assert_failed_trial_rolls_back(manager, monkeypatch)

    assert abs(steps[0]["E_int_eos"][0, 0] - steps[0]["E_int_eos"][1, 0]) > 100
    assert abs(steps[3]["psi_vol_eos_full"][0, 0] - steps[3]["psi_vol_eos_full"][1, 0]) > 1000
    assert np.ptp(steps[3]["Phi"]) > 1e-5
    assert np.all(steps[-1]["psi_vol_eos_full"] < steps[-2]["psi_vol_eos_full"])
    if yielded:
        assert np.all(manager.PEEQ.to_numpy() > 0.01)
        assert np.all(manager.El_Temp.to_numpy() - _T0 > 0.5)
    else:
        np.testing.assert_array_equal(manager.PEEQ.to_numpy(), 0.0)
        np.testing.assert_array_equal(manager.El_Temp.to_numpy(), _T0)

    def load(raw):
        raw["restart"] = {"restart_from": str(checkpoint), "restart_step": 3}

    path, _ = _input(
        tmp_path / "reversed_permuted", dual=True, reverse=True, yielded=yielded, overrides=load
    )
    reordered = UnifiedSimManager(config_path=path)
    strategy = reordered.strategy
    strategy.initialize()
    _assert_grouped_binding(reordered, reverse=True)
    status = strategy._explicit_status
    reaction = strategy._reaction_drivers[0].reaction_max
    reads = {"status": 0, "reaction": 0, "material": 0}
    getitem = type(status).__getitem__

    def count_read(field, index):
        if field is status:
            reads["status"] += 1
        if field is reaction:
            reads["reaction"] += 1
        if any(field is flag for flag in strategy._explicit_material_flags):
            reads["material"] += 1
        return getitem(field, index)

    with patch.object(type(status), "__getitem__", count_read):
        step, time, dt = strategy._checkpoint_load()
    assert reads == {"status": 0, "reaction": 1, "material": 0}
    assert (step, time, dt) == pytest.approx((3, 3 * _DT, _DT), rel=1e-12, abs=1e-21)
    strategy._time, strategy._step_count = time, step
    _check_grouped_step(reordered, steps[2])
    resumed, communication = [], []
    for index, expected in enumerate(steps[3:], 4):
        old_state = _eos_state(reordered)
        reads.update(status=0, reaction=0, material=0)
        is_retry = yielded and index == len(steps) - 1
        with patch.object(type(status), "__getitem__", count_read):
            if is_retry:
                result = _advance_with_eos_retry(reordered, monkeypatch, expected["dt"], rejected)
            else:
                result = _advance_grouped(reordered, expected["dt"])
        assert result.time == pytest.approx(expected["time"], rel=1e-12, abs=1e-21)
        attempts = 2 if is_retry else 1
        assert reads == {"status": attempts, "reaction": attempts, "material": 0}
        communication.append(dict(reads))
        resumed.append(_check_grouped_step(reordered, expected, old_state))
    (tmp_path / "grouped_reference.json").write_text(
        json.dumps(
            {
                "owner_ids": _OWNERS,
                "expected_energy": [values["E_int_eos"].ravel().tolist() for values in steps],
                "expected_drive": [values["psi_vol_eos_full"].ravel().tolist() for values in steps],
                "expected_pressure": [
                    (-values["Stress_eff"][:, 0, :3].mean(axis=-1)).tolist() for values in steps
                ],
                "accepted_errors": accepted,
                "resumed_errors": resumed,
                "resume_scalar_reads": communication,
            },
            indent=2,
        )
        + "\n"
    )


@pytest.mark.parametrize(
    "unsupported",
    [
        "different_sound_speed",
        "plastic_work",
        "single_eos",
        "non_room_reference",
        "hardening",
        "rate_sensitivity",
        "hardening_exponent",
        "thermal_exponent",
    ],
)
def test_yaml_grouped_eos_refuses_other_compositions(tmp_path, unsupported):
    # The EOS composition is verified with constant Johnson-Cook strength only.
    strength = {
        "hardening": {"B": 50.0},
        "rate_sensitivity": {"C": 0.01},
        "hardening_exponent": {"n": 0.5},
        "thermal_exponent": {"m": 0.8},
    }

    def override(raw):
        second = raw["materials"][1]
        if unsupported in strength:
            for card in raw["materials"]:
                card["Plastic"].update(strength[unsupported])
        elif unsupported == "different_sound_speed":
            second["EOS"]["C0"] *= 1.1
        elif unsupported == "plastic_work":
            second["EOS"]["energy"] = "plastic_work"
        elif unsupported == "non_room_reference":
            for card in raw["materials"]:
                card["Plastic"]["T_ref"] = 293.0
        else:
            del second["EOS"]
            params = second["PF_model"]["params"]
            params["volumetric_tangent"] = "elastic_bulk"
            del params["drive"]["eos_energy"]

    path, _ = _input(tmp_path, dual=True, overrides=override)
    with pytest.raises(RuntimeError, match=r"'vpf' mechanical route.*binds one constitutive block"):
        UnifiedSimManager(config_path=path)


@pytest.mark.parametrize("invalid", ["cold_base", "energy_denominator"])
def test_yaml_grouped_eos_rejects_crossed_denominator_and_retries(tmp_path, monkeypatch, invalid):
    def override(raw):
        eos = next(card["EOS"] for card in raw["materials"] if card["id"] == 101)
        if invalid == "cold_base":
            eos["S1"] = 300.0
        else:
            eos.update(gamma0=600.0, a=0.0)
        raw["solver"]["time"]["total"] = 2 * _DT
        for condition in raw["boundary_conditions"]["dirichlet"]:
            table = condition["value"]["table"]
            table[:] = [[0.0, 0.0], [_DT, 0.0], [2 * _DT, table[1][1]]]

    path, _ = _input(tmp_path, dual=True, reverse=True, overrides=override)
    manager = UnifiedSimManager(config_path=path)
    strategy = manager.strategy
    strategy.initialize()
    _assert_grouped_binding(manager, reverse=True)
    _advance_grouped(manager, _DT)

    authored = {card.id: card.EOS.model_dump() for card in manager.config.materials}
    bad_eos = authored[101]
    attempted_J = _VOLUMES[1]
    chi = 1 / attempted_J - 1
    cold_base = 1 - (bad_eos["S1"] - 1) * chi
    energy_denominator = 1 + 0.5 * (bad_eos["gamma0"] + bad_eos["a"] * chi) * (attempted_J - 1)
    assert np.isfinite([cold_base, energy_denominator]).all()
    assert (cold_base < 0) == (invalid == "cold_base")
    assert (energy_denominator < 0) == (invalid == "energy_denominator")

    registry = strategy._grouped_step_snapshot._registry
    before = {name: field.to_numpy() for name, field in registry.fields.items()}
    old_k2 = strategy._reaction_drivers[0].k2[0]
    status = strategy._explicit_status
    reaction = strategy._reaction_drivers[0].reaction_max
    reads = {"status": 0, "reaction": 0, "material": 0}
    getitem = type(status).__getitem__

    def count_read(field, index):
        if field is status:
            reads["status"] += 1
        elif field is reaction:
            reads["reaction"] += 1
        elif any(field is flag for flag in strategy._explicit_material_flags):
            reads["material"] += 1
        return getitem(field, index)

    run = strategy._advance_explicit_trial
    skipped_fields = ("E_int_eos", "psi_vol_eos_full", "Stress", "Stress_eff", "Strain", "PEEQ")

    def checked_attempt():
        if strategy.dt == pytest.approx(_DT / 2, rel=1e-12, abs=1e-21):
            for name, field in registry.fields.items():
                if name != "dt_field":
                    np.testing.assert_array_equal(field.to_numpy(), before[name], err_msg=name)
            assert strategy._reaction_drivers[0].k2[0] == old_k2
            return run()
        result = run()
        for name in skipped_fields:
            np.testing.assert_array_equal(
                registry.fields[name].to_numpy()[1], before[name][1], err_msg=name
            )
        assert np.all(manager.E_int_eos.to_numpy()[[0, 2]] > 0.0)
        return result

    monkeypatch.setattr(strategy, "_advance_explicit_trial", checked_attempt)
    with (
        patch.object(type(status), "__getitem__", count_read),
        pytest.raises(RuntimeError, match="VPF trial failed for material ID 101"),
    ):
        strategy._advance()
    assert reads == {"status": 1, "reaction": 1, "material": 0}
    assert (strategy._time, strategy._step_count, strategy.dt) == (_DT, 1, _DT)
    assert strategy._reaction_drivers[0].k2[0] == old_k2
    for name, field in registry.fields.items():
        np.testing.assert_array_equal(field.to_numpy(), before[name], err_msg=name)

    cutback = manager.config.solver.time.cutback
    cutback.enabled, cutback.factor, cutback.max_cuts = True, 0.5, 1
    reads.update(status=0, reaction=0, material=0)
    with patch.object(type(status), "__getitem__", count_read):
        result = _advance_grouped(manager, _DT / 2)
    assert reads == {"status": 2, "reaction": 2, "material": 0}
    assert result.time == pytest.approx(1.5 * _DT, rel=1e-12, abs=1e-21)

    half_J = ((1 + math.cbrt(_VOLUMES[1])) / 2) ** 3
    errors = {}
    pressure_scale = _RHO * _EOS["C0"] ** 2
    for row, owner in enumerate(_OWNERS):
        eos = authored[owner]
        cold, slope = _pressure_parts(half_J, eos)
        assert 1 - (eos["S1"] - 1) * (1 / half_J - 1) > 0
        denominator = 1 + 0.5 * slope * (half_J - 1)
        assert denominator > 0
        energy = -0.5 * cold * (half_J - 1) / denominator
        pressure = cold + slope * energy
        stress = np.array([-pressure, -pressure, -pressure, 0.0, 0.0, 0.0])
        _check(
            manager.E_int_eos.to_numpy()[row], energy, pressure_scale, "half-step energy", errors
        )
        _check(
            manager.Stress_eff.to_numpy()[row], stress, pressure_scale, "half-step stress", errors
        )
        _check(manager.Stress.to_numpy()[row], stress, pressure_scale, "half-step physical", errors)
    for field in (manager.PEEQ, manager.Phi, manager.psi_vol_eos_full):
        np.testing.assert_array_equal(field.to_numpy(), 0.0)
