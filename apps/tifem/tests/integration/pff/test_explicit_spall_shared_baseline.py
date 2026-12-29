"""Ordinary single-owner reference for explicit Zhang spall without an EOS."""

import gc
import hashlib
import json
import os
import shutil
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import pairwise, product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.explicit_start import armed_after_start
from _helpers.tiny_hex8_mesh import hex8_box
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.unified_manager import UnifiedSimManager

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_SIDE, _DT, _ETA = 1e-4, 1e-9, 1e-7
_YOUNG, _NU, _T0, _TRACTION = 183.04e9, 0.28, 293.15, 25.0
_K, _MU = _YOUNG / (3 * (1 - 2 * _NU)), _YOUNG / (2 * (1 + _NU))
# rho, constant matrix strength, Gf, ft, b, kappa
_MATERIAL = {
    7: (7900.0, 300e6, 1000.0, 2e9, 1e-5, 1e-8),
    101: (8300.0, 450e6, 4000.0, 1.6e9, 4e-5, 2e-5),
}
_UNEQUAL_CAPACITY = {**_MATERIAL, 101: (8300.0, 450e6, 4000.0, 1.6e9, 1e-5, 2e-5)}
_VISCOSITY_MATERIALS = {**_MATERIAL, 101: (8300.0, 450e6, 4000.0, 1.6e9, 2e-5, 2e-5)}
_OWNER_VISCOSITIES = {7: 2e-8, 101: 3e-7}
_FRAMES = (
    (1.0, 1.0),
    (0.996, 0.998),
    (1.012, 1.010),
    (1.020, 1.016),
    (1.020, 1.016),
    (1.015, 1.012),
)
_UNEQUAL_DT = 5e-11
_UNEQUAL_FRAMES = (
    (1.0, 1.0, 1.0),
    (0.996, 0.998, 0.999),
    (1.012, 1.010, 1.008),
    (1.030, 1.014, 1.015),
    (1.032, 1.017, 1.017),
    (1.030, 1.014, 1.015),
    (1.024, 1.010, 1.012),
)
_POINTS = np.array(list(product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=3)))


@pytest.fixture(autouse=True)
def cpu_runtime():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)


def _card(owner, materials):
    rho, strength, gf, ft, b, kappa = materials[owner]
    return {
        "id": owner,
        "regions": [owner],
        "type": "JohnsonCook",
        "Physical": {"rho": rho, "cp": 500.0, "taylor_quinney": 0.0},
        "Elastic": {"E": _YOUNG, "nu": _NU},
        "Plastic": {
            "A": strength,
            "B": 0.0,
            "n": 1.0,
            "C": 0.0,
            "m": 1.0,
            "edot0": 1.0,
            "T_ref": _T0,
            "T_melt": 1.0e12,
        },
        "PF_model": {
            "pf_type": "spall",
            "deviatoric_spall_closure": "none",
            "params": {
                "model": "zhang_spall_pfczm",
                "Gf": gf,
                "ft": ft,
                "b": b,
                "kappa": kappa,
                "volumetric_tangent": "elastic_bulk",
                "drive": {"elastic": True, "plastic": False},
            },
        },
    }


def _input(
    tmp_path,
    *,
    dual=False,
    dead_load=0.0,
    reverse=None,
    frames=_FRAMES,
    overrides=None,
    first_height=None,
    materials=_MATERIAL,
    dt=_DT,
    owner_rows=None,
    viscosities=None,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    reverse = dual if reverse is None else reverse
    owners = owner_rows or ((7, 101, 7) if dual else (7, 7, 7))
    cells = len(owners)
    mesh = hex8_box((1, 1, cells), (_SIDE, _SIDE, cells * _SIDE), {"top": "z+"})
    xyz, conn = mesh.XYZnp, mesh.get_connectivity_per_type()[0]
    levels = np.rint(xyz[:, 2] / _SIDE).astype(int)
    if first_height is not None:
        xyz = xyz.copy()
        xyz[levels > 0, 2] -= _SIDE - first_height
    mesh_path = tmp_path / "column.inp"
    lines = ["*NODE", *(f"{n}, {x}, {y}, {z}" for n, (x, y, z) in enumerate(xyz, 1))]
    lines.append("*ELEMENT, TYPE=C3D8")
    for element, nodes in enumerate(conn, 1):
        lines.append(", ".join(map(str, (element, *(nodes + 1)))))
    cards = [_card(owner, materials) for owner in ((7, 101) if dual else (7,))]
    if reverse:
        cards.reverse()
    for card in cards:
        if viscosities is not None and card["id"] in viscosities:
            card["PF_model"]["explicit_time_viscosity"] = viscosities[card["id"]]
    for owner in dict.fromkeys(owners):
        element_ids = (str(e) for e, actual in enumerate(owners, 1) if actual == owner)
        lines.extend((f"*ELSET, ELSET={owner}", ", ".join(element_ids)))
    displacements = np.zeros((len(frames), cells + 1))
    for step, frame in enumerate(frames):
        if len(frame) == 2:
            a, b = frame
            frame = (a, b if dual else a, a)
        displacements[step, 1:] = _SIDE * np.cumsum(np.array(frame) - 1)
    bcs = []
    for level in range(cells + 1):
        region = f"z{level}" if level < cells else "top"
        lines.extend(
            (f"*NSET, NSET={region}", ", ".join(map(str, np.flatnonzero(levels == level) + 1)))
        )
        bcs.extend(
            [
                {"field": "displacement", "region": region, "components": ["x", "y"], "value": 0.0},
                {
                    "field": "displacement",
                    "region": region,
                    "components": ["z"],
                    "value": {
                        "type": "tabular",
                        "table": [
                            [step * dt, value]
                            for step, value in enumerate(displacements[:, level].tolist())
                        ],
                    },
                },
            ]
        )
    mesh_path.write_text("\n".join(lines) + "\n")
    raw = {
        "name": "explicit_spall_constant_matrix",
        # the spall card is below the PF-CZM onset-convexity floor for its l_ch
        "allow_pfczm_nonconvex_onset": True,
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {"analysis_type": "explicit_dynamic", "formulation": "total_lagrangian"},
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "spall",
                "solver_approach": "explicit",
                "pf_viscosity": _ETA,
            },
        },
        "materials": cards,
        "boundary_conditions": {
            "dirichlet": bcs,
            "loads": [{"type": "traction", "region": "top", "value": [0.0, 0.0, dead_load]}]
            if dead_load
            else [],
        },
        "solver": {
            "time": {
                "total": (len(frames) - 1) * dt,
                "dt": dt,
                "cutback": {"enabled": False},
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
            "fields": ["stress", "peeq", "phi"],
        },
    }
    if overrides is not None:
        overrides(raw)
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    normalized = SimConfig.model_validate(raw).model_dump_json(indent=2)
    assert SimConfig.model_validate_json(normalized).model_dump_json(indent=2) == normalized
    (tmp_path / "normalized_config.json").write_text(normalized + "\n")
    return path, xyz, conn, owners, levels, displacements


def _quadrature(corners):
    """Return reference trilinear shape values and gradients in mesh corner order."""
    signs = np.sign(corners - corners.mean(axis=0))
    factors = 1 + _POINTS[:, None, :] * signs
    shape = np.prod(factors, axis=2) / 8
    gradient = np.stack(
        [
            signs[:, axis] * np.prod(np.delete(factors, axis, axis=2), axis=2) / (4 * _SIDE)
            for axis in range(3)
        ],
        axis=2,
    )
    return shape, gradient


def _degradation(phi, ft, scale, kappa):
    a1 = 4 * _K * scale / ft**2
    n = (1 - phi) ** 2.5
    dn = -2.5 * (1 - phi) ** 1.5
    ddn = 3.75 * np.sqrt(1 - phi)
    d = n + a1 * phi * (1 + 0.1748 * phi)
    dd = dn + a1 * (1 + 2 * 0.1748 * phi)
    ddd = ddn + 2 * 0.1748 * a1
    slope_numerator = dn * d - n * dd
    g = kappa + (1 - kappa) * n / d
    dg = (1 - kappa) * slope_numerator / d**2
    ddg = (1 - kappa) * ((ddn * d - n * ddd) / d**2 - 2 * slope_numerator * dd / d**3)
    return g, dg, ddg


def _reference(
    xyz,
    conn,
    owners,
    levels,
    displacements,
    *,
    dead_load=0.0,
    materials=_MATERIAL,
    dt=_DT,
    active_owners=None,
    viscosities=None,
    prescribed=None,
):
    """Advance independent effective J2 stress and assembled nodal damage.

    ``prescribed`` is ``(node mask, value)``: after each sweep those nodes hold
    ``max(value, swept phase)``.
    """
    active_owners = set(owners) if active_owners is None else active_owners
    viscosities = viscosities or {}
    quadrature = [_quadrature(xyz[nodes]) for nodes in conn]
    volume = _SIDE**3 / 8
    mechanical_mass = np.zeros(len(xyz))
    phase_mass = np.zeros(len(xyz))
    diffusion = np.zeros((len(xyz), len(xyz)))
    normalized_mass = np.zeros(len(xyz))
    local_diffusions = []
    for nodes, owner, (_, gradient) in zip(conn, owners, quadrature, strict=True):
        rho, _, gf, _, b, _ = materials[owner]
        scale = gf / (np.pi * b)
        mechanical_mass[nodes] += rho * volume
        local_diffusion = np.zeros((8, 8))
        if owner in active_owners:
            viscosity = viscosities.get(owner, _ETA)
            phase_mass[nodes] += viscosity * scale * volume
            normalized_mass[nodes] += viscosity * volume
            local_diffusion = (
                2 * scale * b**2 * volume * np.einsum("qia,qja->ij", gradient, gradient)
            )
        local_diffusions.append(local_diffusion)
        diffusion[np.ix_(nodes, nodes)] += local_diffusion

    supported = phase_mass > 0.0
    supported_mass = phase_mass[supported]
    phi = np.zeros(len(xyz))
    peeq = np.zeros(len(conn))
    mean = np.zeros(len(conn))
    signed_vm = np.zeros(len(conn))
    steps = []
    axial_stretch = 1 + np.diff(displacements, axis=1) / _SIDE
    for J0, J in pairwise(axial_stretch):
        strain_increment = 2 * (J - J0) / (J + J0)
        mean += _K * strain_increment
        trial = signed_vm + 2 * _MU * strain_increment
        strength = np.array([materials[owner][1] for owner in owners])
        plastic_increment = np.maximum(abs(trial) - strength, 0) / (3 * _MU)
        peeq += plastic_increment
        signed_vm = trial - np.sign(trial) * 3 * _MU * plastic_increment

        stress = np.zeros((len(conn), 8, 6))
        effective = np.zeros_like(stress)
        force = np.zeros_like(xyz)
        force[levels == levels.max(), 2] = -dead_load
        gradient_residual = diffusion @ phi
        local_residual = np.zeros_like(phi)
        normalized_residual = np.zeros_like(phi)
        gradient_by_owner = {owner: np.zeros_like(phi) for owner in set(owners)}
        owner_reaction = dict.fromkeys(owners, 0.0)
        tangent = diffusion.copy()
        for e, (nodes, owner, (shape, gradient)) in enumerate(
            zip(conn, owners, quadrature, strict=True)
        ):
            _, _, gf, ft, b, kappa = materials[owner]
            scale = gf / (np.pi * b)
            if owner in active_owners:
                d = shape @ phi[nodes]
                g, dg, ddg = _degradation(d, ft, scale, kappa)
            else:
                g = np.ones(8)
            dev = signed_vm[e] * np.array([-1 / 3, -1 / 3, 2 / 3])
            effective[e, :, :3] = dev + mean[e]
            stress[e, :, :3] = dev + (g if mean[e] > 0 else np.ones(8))[:, None] * mean[e]
            diag_pk1 = stress[e, :, :3] * np.array([J[e], J[e], 1])
            force[nodes] += volume * np.einsum("qia,qa->ia", gradient, diag_pk1)
            if owner not in active_owners:
                continue
            H = 0.5 * _K * max(np.log(J[e]), 0) ** 2
            local = volume * (scale * (2 - 2 * d) + dg * H) @ shape
            gradient = local_diffusions[e] @ phi[nodes]
            local_residual[nodes] += local
            normalized_residual[nodes] += (local + gradient) / scale
            gradient_by_owner[owner][nodes] += gradient
            curvature = -2 * scale + ddg * H
            owner_reaction[owner] = max(owner_reaction[owner], float(np.max(curvature)))
            tangent[np.ix_(nodes, nodes)] += volume * np.einsum(
                "q,qi,qj->ij", curvature, shape, shape
            )
        phase_residual = local_residual + gradient_residual
        raw_increment = np.divide(
            -dt * phase_residual, phase_mass, out=np.zeros_like(phi), where=supported
        )
        normalized_increment = np.divide(
            -dt * normalized_residual, normalized_mass, out=np.zeros_like(phi), where=supported
        )
        phi = np.maximum(phi, np.minimum(1, phi + raw_increment))
        if prescribed is not None:
            held_nodes, held_value = prescribed
            phi[held_nodes] = np.maximum(held_value, phi[held_nodes])
        steps.append(
            {
                "effective_stress": effective,
                "stress": stress,
                "mechanical_force": force,
                "phase_residual": phase_residual,
                "gradient_residual": gradient_residual,
                "phase": phi,
                "peeq": peeq.copy(),
                "rate": plastic_increment / dt,
                "max_reaction": max(owner_reaction.values()),
                "owner_reaction": owner_reaction,
                "local_residual": local_residual,
                "gradient_by_owner": gradient_by_owner,
                "raw_increment": raw_increment,
                "normalized_increment": normalized_increment,
                "max_eigenvalue": float(
                    np.linalg.eigvalsh(
                        tangent[np.ix_(supported, supported)]
                        / np.sqrt(np.outer(supported_mass, supported_mass))
                    )[-1]
                ),
            }
        )
    return mechanical_mass, phase_mass, steps


def _check(actual, expected, scale, name, errors, *, assembly=False):
    errors[name] = float(np.max(np.abs(actual - expected)))
    rtol, atol = (1e-10, 1e-12) if assembly else (2e-9, 2e-13)
    np.testing.assert_allclose(actual / scale, expected / scale, rtol=rtol, atol=atol, err_msg=name)


def _evidence(owner_ids):
    return {"external_ownership": json.dumps(list(owner_ids))}


def _check_manager_reference(
    tmp_path,
    *,
    dead_load,
    dual=False,
    reverse=False,
    materials=_MATERIAL,
    viscosities=None,
):
    unequal = materials is _UNEQUAL_CAPACITY or viscosities is not None
    authored_viscosities = viscosities or {}
    effective_viscosities = {owner: authored_viscosities.get(owner, _ETA) for owner in materials}

    dt = _UNEQUAL_DT if unequal else _DT
    path, xyz, conn, owners, levels, displacements = _input(
        tmp_path,
        dual=dual,
        dead_load=dead_load,
        reverse=reverse,
        materials=materials,
        frames=_UNEQUAL_FRAMES if unequal else _FRAMES,
        dt=dt,
        viscosities=viscosities,
    )
    manager = UnifiedSimManager(config_path=path)
    strategy = manager.strategy
    assert type(strategy).__name__ == "ExplicitForwardEulerPFFStrategy"
    strategy.initialize()
    assert manager.Phi0 is manager.Phi
    if dual:
        mechanical = manager.components.fe_operators["mechanical"]
        phase = manager.components.fe_operators["phase_field"]
        assert phase.bc_context is None and mechanical.bc_context.loads
        assert not manager.fields.has_field("KPF")
        governing = max(
            materials,
            key=lambda owner: (
                materials[owner][4] ** 2 / effective_viscosities[owner],
                materials[owner][4],
            ),
        )
        b = materials[governing][4]
        diffusion_viscosity = effective_viscosities[governing]
        rho = min(mat[0] for mat in materials.values())
        cfl = manager.config.solver.time.cfl_factor
        assert phase.length_scale == b
        assert phase.diffusion_viscosity == diffusion_viscosity
        assert strategy._reaction_drivers[0].dt_diff == pytest.approx(
            cfl * diffusion_viscosity * _SIDE**2 / (12 * b**2), rel=1e-10, abs=1e-21
        )
        # A bar one element wide is not stable at the default cfl_factor over 0.9.
        courant = min(cfl, 0.9 * strategy._stable_courant)
        assert 0.5 < courant <= cfl
        assert strategy._cfl_dt_mech0 == pytest.approx(
            courant * _SIDE * np.sqrt(rho / (_K + 4 * _MU / 3)), rel=1e-10, abs=1e-21
        )
        for group, pf in zip(mechanical.group_operators, phase._assembly_integrators, strict=True):
            assert group.integrator._owned_ids is pf._owned_ids
            assert group.integrator._constit is pf._constitutive
            assert pf._f_reaction_max is phase.integrator._f_reaction_max
        np.testing.assert_array_equal(
            manager.domain_manager.orig2perm, [0, 2, 1] if reverse else [0, 1, 2]
        )
    old_phase = manager.Phi.to_numpy()
    np.testing.assert_array_equal(old_phase, 0)
    old_peeq = manager.PEEQ.to_numpy()
    np.testing.assert_array_equal(old_peeq, 0)
    owner_ids = [manager.config.materials[index].id for index in manager.domain_manager.mat_id_orig]
    assert tuple(owner_ids) == owners
    mechanical_mass, phase_mass, steps = _reference(
        xyz,
        conn,
        owners,
        levels,
        displacements,
        dead_load=dead_load,
        materials=materials,
        dt=dt,
        viscosities=effective_viscosities,
    )
    if viscosities is not None:
        _, default_capacity, default_steps = _reference(
            xyz,
            conn,
            owners,
            levels,
            displacements,
            dead_load=dead_load,
            materials=materials,
            dt=dt,
        )
        np.testing.assert_array_equal(
            steps[0]["phase_residual"], default_steps[0]["phase_residual"]
        )
        assert not np.array_equal(phase_mass, default_capacity)
        max_length = max(mat[4] for mat in materials.values())
        assert governing == 7 and b < max_length
        default_dt_diff = cfl * _ETA * _SIDE**2 / (12 * max_length**2)
        assert strategy._reaction_drivers[0].dt_diff < 0.9 * default_dt_diff
    evidence = _evidence(owner_ids)
    initial_errors = {}
    _check(
        manager.Mass.to_numpy(),
        mechanical_mass,
        mechanical_mass.max(),
        "mass",
        initial_errors,
        assembly=True,
    )
    _check(
        manager.Mass_phi.to_numpy(),
        phase_mass,
        phase_mass.max(),
        "phase mass",
        initial_errors,
        assembly=True,
    )
    if dead_load and not dual:
        output = ti.Vector.field(3, dtype=ti.f64, shape=len(xyz))
        mechanical = manager.components.fe_operators["mechanical"]
        mechanical.assemble_residual(x=None, state=manager, out_r=output)
        expected_load = np.zeros_like(xyz)
        expected_load[levels == 3, 2] = -dead_load
        np.testing.assert_array_equal(output.to_numpy(), expected_load)
        np.testing.assert_array_equal(manager.Force.to_numpy(), 0.0)
    accepted = []
    if unequal:
        status = strategy._explicit_status
        driver = strategy._reaction_drivers[0]
        read_scalar = type(status).__getitem__
        capacities = {
            owner: effective_viscosities[owner] * mat[2] / (np.pi * mat[4])
            for owner, mat in materials.items()
        }
        reaction_scale = 1.1 / min(capacities.values())
        assert driver.scale == pytest.approx(reaction_scale, rel=1e-12)
        assert driver.floor == 0.0
        assert manager.components.fe_operators["phase_field"].capacities == pytest.approx(
            [capacities[owner] for owner, _ in mechanical.explicit_failure_flags], rel=1e-12
        )
        interface = (levels == 1) | (levels == 2)
        interface_gradient = normalized_gap = reaction_gap = 0.0
        ids = tuple(map(id, strategy._grouped_step_snapshot._registry.fields.values()))
        trees = ti.lang.impl.get_runtime().prog.get_snode_tree_size()
    for step, expected in enumerate(steps, 1):
        if unequal:
            reads = {"status": 0, "reaction": 0, "owner": 0}

            def observe(field, index):
                if field is status:
                    reads["status"] += 1
                elif field is driver.reaction_max:
                    reads["reaction"] += 1
                elif any(field is flag for flag in strategy._explicit_material_flags):
                    reads["owner"] += 1
                return read_scalar(field, index)

            lagged = steps[step - 2]["max_reaction"] if step > 1 else 0.0
            with patch.object(type(status), "__getitem__", observe):
                result = strategy._advance()
            assert reads == {"status": 1, "reaction": 2 if step == 1 else 1, "owner": 0}
            assert tuple(map(id, strategy._grouped_step_snapshot._registry.fields.values())) == ids
            assert ti.lang.impl.get_runtime().prog.get_snode_tree_size() == trees
        else:
            result = strategy._advance()
        assert result.converged and result.iterations == 1
        assert result.time == pytest.approx(step * dt, rel=1e-12, abs=1e-21)
        assert result.dt == pytest.approx(dt, rel=1e-12, abs=1e-21)
        strategy._time, strategy._step_count = result.time, result.step
        errors = {}
        _check(
            manager.Displacement.to_numpy()[:, 2],
            displacements[step, levels],
            _SIDE,
            "displacement",
            errors,
        )
        _check(
            manager.Stress_eff.to_numpy(),
            expected["effective_stress"],
            _K,
            "effective stress",
            errors,
        )
        _check(manager.Stress.to_numpy(), expected["stress"], _K, "physical stress", errors)
        _check(
            manager.Force.to_numpy(),
            expected["mechanical_force"],
            _K * _SIDE**2,
            "force",
            errors,
            assembly=True,
        )
        phase_force = manager.Force_phi.to_numpy()
        _check(
            phase_force,
            expected["phase_residual"],
            materials[7][2] * _SIDE**3 / (np.pi * materials[7][4]),
            "phase residual",
            errors,
            assembly=True,
        )
        if unequal:
            phase_scale = max(mat[2] / (np.pi * mat[4]) for mat in materials.values())
            _check(
                phase_force - expected["local_residual"],
                expected["gradient_residual"],
                phase_scale * _SIDE**3,
                "gradient residual",
                errors,
                assembly=True,
            )
            _check(
                -result.dt * phase_force / phase_mass,
                expected["raw_increment"],
                1.0,
                "raw phase increment",
                errors,
            )
            shared_gradient = min(
                np.max(np.abs(part[interface])) for part in expected["gradient_by_owner"].values()
            )
            interface_gradient = max(interface_gradient, shared_gradient)
            normalized_gap = max(
                normalized_gap,
                np.max(
                    np.abs(expected["raw_increment"] - expected["normalized_increment"])[interface]
                ),
            )
            diffusion_bound = 2 * cfl / driver.dt_diff
            reaction_bound = reaction_scale * expected["max_reaction"]
            separately_scaled = max(
                1.1 * value / capacities[owner]
                for owner, value in expected["owner_reaction"].items()
            )
            reaction_gap = max(reaction_gap, reaction_bound - separately_scaled)
            assert expected["max_eigenvalue"] <= diffusion_bound + reaction_bound
            assert result.dt == pytest.approx(
                min(dt, 2 * cfl / (diffusion_bound + reaction_scale * lagged)),
                rel=1e-12,
                abs=1e-21,
            )
        phase = manager.Phi.to_numpy()
        assert np.all(phase >= old_phase)
        _check(phase, expected["phase"], 1, "phase", errors)
        old_phase = phase
        peeq = manager.PEEQ.to_numpy()
        _check(
            peeq,
            np.repeat(expected["peeq"][:, None], 8, axis=1),
            0.02,
            "PEEQ",
            errors,
        )
        _check(
            (peeq - old_peeq) / result.dt,
            np.repeat(expected["rate"][:, None], 8, axis=1),
            0.02 / dt,
            "plastic rate",
            errors,
        )
        old_peeq = peeq
        np.testing.assert_array_equal(manager.El_Temp.to_numpy(), _T0)
        if dual:
            _check(
                strategy._reaction_drivers[0].k2[0],
                expected["max_reaction"],
                materials[7][2] / (np.pi * materials[7][4]),
                "lagged reaction maximum",
                errors,
            )
        entry = {
            "time": result.time,
            "dt": result.dt,
            "reference_phi_max": float(expected["phase"].max()),
            "reference_peeq": expected["peeq"].tolist(),
            "reference_max_reaction": expected["max_reaction"],
            "max_abs_error": errors,
        }
        if unequal:
            assert expected["max_reaction"] >= 0.0
            entry.update(
                reads=reads,
                reference_frozen_eigenvalue=expected["max_eigenvalue"],
                reference_owner_reaction=expected["owner_reaction"],
                diffusion_bound=diffusion_bound,
                reaction_bound=reaction_bound,
            )
        accepted.append(entry)
    assert accepted[0]["reference_phi_max"] == accepted[1]["reference_phi_max"] == 0
    if not unequal:
        assert accepted[3]["reference_phi_max"] > 0.025
        assert accepted[4]["reference_phi_max"] == accepted[3]["reference_phi_max"]
    evidence.update({"initial_max_abs_error": initial_errors, "accepted": accepted})
    if unequal:
        assert max(entry["reference_phi_max"] for entry in accepted) > 1e-3
        assert interface_gradient > 1e-12
        assert normalized_gap > 1e-4
        assert reaction_gap > 1e9
        assert max(step["owner_reaction"][101] for step in steps) > 0
        evidence.update(
            interface_gradient=interface_gradient,
            normalized_increment_gap=normalized_gap,
            reaction_scale=reaction_scale,
            reaction_bound_gap=reaction_gap,
            owner_capacities=capacities,
        )
    if viscosities is not None:
        evidence.update(
            owner_viscosities=effective_viscosities,
            diffusion_owner=governing,
            diffusion_viscosity=diffusion_viscosity,
            diffusion_length=b,
        )
    (tmp_path / "reference.json").write_text(json.dumps(evidence, indent=2) + "\n")


def test_yaml_single_owner_explicit_spall_matches_independent_no_eos_step(
    tmp_path,
):
    _check_manager_reference(tmp_path, dead_load=0.0)


def test_yaml_single_owner_explicit_spall_uses_dead_load_only_in_mechanics(
    tmp_path,
):
    _check_manager_reference(tmp_path, dead_load=_TRACTION)


@pytest.mark.parametrize("reverse", [False, True], ids=["original_order", "reversed_permuted"])
def test_yaml_grouped_explicit_spall_matches_loaded_owner_reference(tmp_path, reverse):
    _check_manager_reference(tmp_path, dead_load=_TRACTION, dual=True, reverse=reverse)


@pytest.mark.parametrize("reverse", [False, True], ids=["original_order", "reversed_permuted"])
def test_yaml_grouped_explicit_spall_uses_unequal_owner_capacities(tmp_path, reverse):
    _check_manager_reference(
        tmp_path,
        dead_load=_TRACTION,
        dual=True,
        reverse=reverse,
        materials=_UNEQUAL_CAPACITY,
    )


@pytest.mark.parametrize("reverse", [False, True], ids=["original_order", "reversed_permuted"])
def test_yaml_grouped_explicit_spall_uses_owner_time_viscosities(tmp_path, reverse):
    _check_manager_reference(
        tmp_path,
        dead_load=_TRACTION,
        dual=True,
        reverse=reverse,
        materials=_VISCOSITY_MATERIALS,
        viscosities=_OWNER_VISCOSITIES,
    )


_HARDENING = {"B": 5.0e8, "n": 0.3, "C": 0.014, "T_ref": 250.0, "T_melt": 1800.0}


def test_identical_grouped_explicit_spall_cards_with_hardening_match_one_card(tmp_path):
    from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

    frames = tuple((a, a) for a, _ in _FRAMES)
    same = {**_MATERIAL, 101: _MATERIAL[7]}

    def harden(raw):
        for card in raw["materials"]:
            card["Plastic"].update(_HARDENING)
            card["Physical"]["taylor_quinney"] = 0.9
            # Identical cards share one parameter row, so the copy's specific heat differs
            # by 1e-12 relative (this route requires common elastic moduli).
            if card["id"] == 101:
                card["Physical"]["cp"] *= 1 + 1e-12

    runs = {}
    for label, dual in (("single", False), ("grouped", True)):
        path, *_ = _input(
            tmp_path / label,
            dual=dual,
            reverse=False,
            frames=frames,
            materials=same,
            overrides=harden,
        )
        manager = UnifiedSimManager(config_path=path)
        operator = manager.components.fe_operators["mechanical"]
        assert isinstance(operator, GroupedMechanicalOperator) == dual
        manager.strategy.initialize()
        for _ in range(len(frames) - 1):
            _advance(manager)
        runs[label] = {
            name: manager.fields.to_original_numpy(name)
            for name in ("Displacement", "Stress", "PEEQ", "El_Temp", "Phi")
        }
    single, grouped = runs["single"], runs["grouped"]
    assert np.max(single["PEEQ"]) > 0 and np.max(single["El_Temp"]) > _T0
    for name, value in single.items():
        scale = max(np.abs(value).max(), 1e-30)
        np.testing.assert_allclose(
            grouped[name] / scale, value / scale, rtol=1e-9, atol=1e-11, err_msg=name
        )


# Owner hardening, rate, thermal and heating parameters; every value differs between owners.
_OWNER_STRENGTH = {
    7: ({"B": 5.0e8, "n": 0.3, "C": 0.014, "m": 1.0, "T_ref": 250.0, "T_melt": 1800.0}, 0.9, 500.0),
    101: (
        {"B": 2.0e8, "n": 0.5, "C": 0.03, "m": 0.7, "T_ref": 220.0, "T_melt": 1700.0},
        0.6,
        420.0,
    ),
}
# Compressive stretches per element (7, 101, 7): the matrix yields and heats, and the spall
# drive stays zero, so no element is coupled to its neighbours through the phase field.
_COMPRESSION = (
    (1.0, 1.0, 1.0),
    (0.996, 0.994, 0.996),
    (0.990, 0.986, 0.990),
    (0.985, 0.979, 0.985),
    (0.982, 0.975, 0.982),
)


def test_grouped_explicit_spall_elements_match_their_owner_card(tmp_path):
    """Each element of two clearly different spall cards matches its owner's one-card run.

    Every node is prescribed and the phase field stays zero in compression, so an element's
    state depends only on its own card. The owners differ in strength, hardening, rate,
    thermal exponent, reference temperature, density, heat capacity and heating fraction.
    """
    from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

    def strengthen(mapping):
        def apply(raw):
            for card in raw["materials"]:
                plastic, heating, capacity = _OWNER_STRENGTH[mapping[card["id"]]]
                card["Plastic"].update(plastic)
                card["Physical"].update(taylor_quinney=heating, cp=capacity)

        return apply

    runs = {}
    for label, dual, materials, mapping in (
        ("grouped", True, _MATERIAL, {7: 7, 101: 101}),
        ("single_7", False, _MATERIAL, {7: 7}),
        ("single_101", False, {7: _MATERIAL[101]}, {7: 101}),
    ):
        path, *_ = _input(
            tmp_path / label,
            dual=dual,
            reverse=False,
            frames=_COMPRESSION,
            owner_rows=(7, 101, 7) if dual else (7, 7, 7),
            materials=materials,
            overrides=strengthen(mapping),
        )
        manager = UnifiedSimManager(config_path=path)
        operator = manager.components.fe_operators["mechanical"]
        assert isinstance(operator, GroupedMechanicalOperator) == dual
        manager.strategy.initialize()
        for _ in range(len(_COMPRESSION) - 1):
            _advance(manager)
        runs[label] = {
            name: manager.fields.to_original_numpy(name) for name in ("Stress", "PEEQ", "El_Temp")
        }
        runs[label]["El_Temp"] = runs[label]["El_Temp"] - _T0
        assert np.max(np.abs(manager.Phi.to_numpy())) == 0.0
    singles = {7: runs["single_7"], 101: runs["single_101"]}
    owners = (7, 101, 7)
    for name in ("Stress", "PEEQ", "El_Temp"):
        scale = max(np.abs(singles[7][name]).max(), np.abs(singles[101][name]).max(), 1e-30)
        assert np.abs(singles[7][name] - singles[101][name]).max() > 1e-3 * scale, name
        expected = np.stack([singles[owner][name][e] for e, owner in enumerate(owners)])
        np.testing.assert_allclose(
            runs["grouped"][name] / scale, expected / scale, rtol=0, atol=1e-9, err_msg=name
        )
    assert np.all(runs["grouped"]["PEEQ"] > 0) and np.all(runs["grouped"]["El_Temp"] > 0)


def test_yaml_spall_cards_differing_only_in_viscosity_get_an_accurate_refusal(tmp_path):
    path, *_ = _input(
        tmp_path,
        dual=True,
        reverse=False,
        materials={**_MATERIAL, 101: _MATERIAL[7]},
        viscosities=_OWNER_VISCOSITIES,
    )
    with pytest.raises(RuntimeError, match="differ only in explicit_time_viscosity"):
        UnifiedSimManager(config_path=path)


def test_yaml_grouped_explicit_spall_refuses_zero_thermal_exponent(tmp_path):
    """The schema refuses Johnson-Cook m = 0 on the grouped spall card, before any route is built."""

    def zero_m(raw):
        raw["materials"][1]["Plastic"]["m"] = 0.0

    with pytest.raises(ValidationError, match=r"Johnson-Cook m must be > 0"):
        _input(tmp_path, dual=True, reverse=False, overrides=zero_m)


def test_yaml_grouped_explicit_spall_erosion_refuses_unequal_crack_scales(tmp_path):
    def erosion(raw):
        raw["physics"]["damage"]["erosion"] = {
            "enabled": True,
            "field": "spall",
            "min_jacobian": 0.98,
        }

    path, *_ = _input(tmp_path, dual=True, overrides=erosion, materials=_UNEQUAL_CAPACITY)
    with pytest.raises(RuntimeError, match=r"erosion requires identical Gf/\(pi b\)"):
        UnifiedSimManager(config_path=path)


_HELD_PHASE = 0.3


def test_yaml_grouped_explicit_spall_holds_prescribed_phase(tmp_path):
    """Two distinct Johnson-Cook spall owners with the bottom level's phase held at 0.3.

    After every forward-Euler sweep the held nodes take ``max(0.3, swept phase)``; the next step's
    residual, degradation and stress read the pinned phase. The column with the owners' cards
    exchanged must differ by more than 1e-3 in phase.
    """
    from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator
    from tifem.Sim_managers.strategies._prescribed_phase import (
        PrescribedPhase,
        prescribed_phase_of,
    )

    def prescribe_phase(raw):
        raw["boundary_conditions"]["dirichlet"].append(
            {"field": "phase_field", "region": "z0", "value": _HELD_PHASE}
        )

    path, xyz, conn, owners, levels, displacements = _input(
        tmp_path, dual=True, dead_load=_TRACTION, overrides=prescribe_phase
    )
    manager = UnifiedSimManager(config_path=path)
    strategy = manager.strategy
    assert type(strategy).__name__ == "ExplicitForwardEulerPFFStrategy"
    assert isinstance(manager.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    assert isinstance(
        prescribed_phase_of(manager.components.fe_operators["phase_field"]), PrescribedPhase
    )
    strategy.initialize()
    held = (levels == 0, _HELD_PHASE)
    _, _, steps = _reference(
        xyz, conn, owners, levels, displacements, dead_load=_TRACTION, prescribed=held
    )
    swapped_cards = {7: _MATERIAL[101], 101: _MATERIAL[7]}
    _, _, swapped = _reference(
        xyz,
        conn,
        owners,
        levels,
        displacements,
        dead_load=_TRACTION,
        materials=swapped_cards,
        prescribed=held,
    )
    errors = {}
    for expected in steps:
        result = _advance(manager)
        assert result.dt == pytest.approx(_DT, rel=1e-12, abs=1e-21)
        _check(manager.Phi.to_numpy(), expected["phase"], 1, "phase", errors)
        _check(manager.Stress.to_numpy(), expected["stress"], _K, "physical stress", errors)
    assert np.all(steps[-1]["phase"][levels == 0] >= _HELD_PHASE)
    assert steps[-1]["phase"][levels == 1].max() > 0.0
    margin = max(
        np.abs(step["phase"] - other["phase"]).max()
        for step, other in zip(steps, swapped, strict=True)
    )
    assert margin > 1e-3, margin


@pytest.mark.parametrize("erosion", [False, True], ids=["partial_owner", "erosion"])
def test_yaml_grouped_explicit_spall_refuses_unverified_phase_dirichlet(tmp_path, erosion):
    def prescribe_phase(raw):
        raw["boundary_conditions"]["dirichlet"].append(
            {"field": "phase_field", "region": "top", "value": 0.5}
        )
        if erosion:
            raw["physics"]["damage"]["erosion"] = {
                "enabled": True,
                "field": "spall",
                "min_jacobian": 0.98,
            }
        else:
            del raw["materials"][1]["PF_model"]
            raw["physics"]["damage"]["model"] = "auto"

    path, *_ = _input(tmp_path, dual=True, reverse=False, overrides=prescribe_phase)
    reason = "damage.erosion enabled" if erosion else "an owner without a spall phase field"
    with pytest.raises(RuntimeError, match=reason):
        UnifiedSimManager(config_path=path)


def _advance(manager):
    strategy = manager.strategy
    result = strategy._advance()
    assert result.converged
    strategy._time, strategy._step_count = result.time, result.step
    return result


def _trial_arrays(manager):
    registry = manager.strategy._grouped_step_snapshot._registry
    return {name: field.to_numpy() for name, field in registry.fields.items()}


def _assert_trial_arrays(expected, actual, *, ignore=()):
    assert expected.keys() == actual.keys()
    for name in expected.keys() - set(ignore):
        np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)


def test_yaml_grouped_explicit_spall_second_owner_return_failure_retries(tmp_path, monkeypatch):
    def cutback(raw):
        raw["solver"]["time"]["cutback"] = {"enabled": True, "factor": 0.5, "max_cuts": 1}

    path, *_ = _input(tmp_path, dual=True, reverse=False, dead_load=_TRACTION, overrides=cutback)
    manager = UnifiedSimManager(config_path=path)
    strategy = manager.strategy
    law = manager._materials[101]
    sim = manager
    # The start-acceleration evaluation in initialize() runs the same assembly, so the
    # shortened budget is switched off while it runs.
    armed = armed_after_start(strategy)

    @ti.func
    def short_return(element, GPi, Dv, sigv_eff_prev, d_s, d_t, yield_scale_e, J_np1):
        dt = sim.dt_field[None]
        inp = law._make_input_pf(
            Dv, sigv_eff_prev, sim.PEEQ[element, GPi], sim.El_Temp[element, GPi], dt, d_s, d_t
        )
        inp.yield_scale = yield_scale_e
        if armed[None] != 0 and dt > 0.75 * _DT:
            inp.max_iter = -1
        out = law.Stress_Update(inp)
        return (
            out.stress,
            out.stress_eff,
            out.peeq,
            out.edot,
            out.El_Temp,
            out.VM,
            out.plastic_strain_inc,
        )

    # Patch the second owner's return before initialize() compiles the residual kernel.
    mech = manager.components.fe_operators["mechanical"]
    second = next(sub.integrator for sub in mech.group_operators if sub.integrator._constit is law)
    monkeypatch.setattr(second, "_gp_stress_update", short_return)
    strategy.initialize()
    _advance(manager)  # The second owner stays elastic during the initial compression.
    before = _trial_arrays(manager)
    old_k2 = strategy._reaction_drivers[0].k2[0]
    run, observe = strategy._advance_explicit_trial, strategy._observe_explicit_status
    attempts, outcomes = [], []

    def attempted():
        attempts.append(strategy.dt)
        _assert_trial_arrays(before, _trial_arrays(manager), ignore=("dt_field",))
        assert strategy._reaction_drivers[0].k2[0] == old_k2
        return run()

    def observed():
        outcome = observe()
        outcomes.append(outcome)
        if len(outcomes) == 1:
            peeq = manager.PEEQ.to_numpy()
            assert np.all(peeq[[0, 2]] > before["PEEQ"][[0, 2]])
            np.testing.assert_array_equal(peeq[1], before["PEEQ"][1])
        return outcome

    monkeypatch.setattr(strategy, "_advance_explicit_trial", attempted)
    monkeypatch.setattr(strategy, "_observe_explicit_status", observed)
    result = _advance(manager)
    assert attempts == pytest.approx([_DT, _DT / 2], rel=1e-12, abs=1e-21)
    assert outcomes == ["VPF trial failed for material ID 101", None]
    assert result.time == pytest.approx(1.5 * _DT, rel=1e-12, abs=1e-21)
    assert np.any(manager.PEEQ.to_numpy()[1] > before["PEEQ"][1])


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "minus_inf"])
def test_yaml_grouped_explicit_spall_rejects_nonfinite_phase_candidate(
    tmp_path, monkeypatch, invalid
):
    path, *_ = _input(tmp_path, dual=True, dead_load=_TRACTION)
    manager = UnifiedSimManager(config_path=path)
    strategy = manager.strategy
    strategy.initialize()
    for _ in range(3):
        _advance(manager)
    before = _trial_arrays(manager)
    before_k2 = strategy._reaction_drivers[0].k2[0]
    before_controls = strategy.dt, strategy._dt_base, strategy._landing
    phase = manager.components.fe_operators["phase_field"]
    assemble = phase.assemble_residual

    def corrupt_phase(*args, **kwargs):
        assemble(*args, **kwargs)
        manager.Force_phi[4] = invalid

    monkeypatch.setattr(phase, "assemble_residual", corrupt_phase)
    with pytest.raises(RuntimeError, match="nonfinite explicit phase state"):
        strategy._advance()
    _assert_trial_arrays(before, _trial_arrays(manager))
    assert strategy._reaction_drivers[0].k2[0] == before_k2
    assert (strategy.dt, strategy._dt_base, strategy._landing) == before_controls


def _check_spall_reordered_restart(tmp_path, *, unequal=False):
    options = (
        {"materials": _UNEQUAL_CAPACITY, "frames": _UNEQUAL_FRAMES, "dt": _UNEQUAL_DT}
        if unequal
        else {}
    )
    expected_dt = options.get("dt", _DT)
    checkpoint = tmp_path / "checkpoint"

    def save(raw):
        raw["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": str(checkpoint)}

    path, *_ = _input(
        tmp_path / "source",
        dual=True,
        reverse=False,
        dead_load=_TRACTION,
        overrides=save,
        **options,
    )
    source = UnifiedSimManager(config_path=path)
    source.strategy.initialize()
    for _ in range(3):
        _advance(source)
    assert source.Phi.to_numpy().max() > 0.0
    source.strategy._checkpoint_save(3)

    def load(raw):
        raw["restart"] = {"restart_from": str(checkpoint), "restart_step": 3}

    path, *_ = _input(
        tmp_path / "target", dual=True, reverse=True, dead_load=_TRACTION, overrides=load, **options
    )
    target = UnifiedSimManager(config_path=path)
    target.strategy.initialize()
    driver = target.strategy._reaction_drivers[0]
    dst_reaction = driver.reaction_max
    status = target.strategy._explicit_status
    reads = {"reaction": 0, "status": 0}
    getitem = type(dst_reaction).__getitem__

    def count_read(field, index):
        if field is dst_reaction:
            reads["reaction"] += 1
        elif field is status:
            reads["status"] += 1
        return getitem(field, index)

    with patch.object(type(dst_reaction), "__getitem__", count_read):
        step, time, dt = target.strategy._checkpoint_load()
    assert reads == {"reaction": 1, "status": 0}
    target.strategy._step_count, target.strategy._time = step, time
    assert step == 3 and dt == pytest.approx(expected_dt, rel=1e-12, abs=1e-21)
    for name in ("PEEQ", "El_Temp", "Stress", "Stress_eff", "Phi", "Force_phi", "Mass_phi"):
        np.testing.assert_array_equal(
            target.fields.get(name).to_numpy(), source.fields.get(name).to_numpy()
        )
    src_reaction = source.strategy._reaction_drivers[0].reaction_max
    np.testing.assert_array_equal(dst_reaction.to_numpy(), src_reaction.to_numpy())
    assert driver.k2[0] == source.strategy._reaction_drivers[0].k2[0]
    assert target.Phi0 is target.Phi
    for _ in range(2):
        reads.update(reaction=0, status=0)
        with patch.object(type(dst_reaction), "__getitem__", count_read):
            result = _advance(target)
        assert reads == {"reaction": 1, "status": 1}
        assert result.dt == _advance(source).dt
        for name in (
            "Displacement",
            "Velocity",
            "Acceleration",
            "PEEQ",
            "Stress",
            "Stress_eff",
            "Phi",
            "Force",
            "Force_phi",
        ):
            np.testing.assert_array_equal(
                target.fields.get(name).to_numpy(), source.fields.get(name).to_numpy()
            )
        np.testing.assert_array_equal(dst_reaction.to_numpy(), src_reaction.to_numpy())

    step_path = checkpoint / "step_00000003"
    metadata_path = step_path / "metadata.json"
    archive_path = step_path / "fields.npz"
    metadata = json.loads(metadata_path.read_bytes())
    with np.load(archive_path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    del arrays["PF_Reaction_Max"]
    metadata["field_names"] = sorted(arrays)
    metadata["n_fields"] = len(arrays)
    np.savez(archive_path, **arrays)
    metadata_path.write_text(json.dumps(metadata))
    accepted = _trial_arrays(target)
    with pytest.raises(ValueError, match=r"required fields.*PF_Reaction_Max"):
        target.strategy._checkpoint_load()
    _assert_trial_arrays(accepted, _trial_arrays(target))


def test_yaml_grouped_explicit_spall_restarts_lagged_reaction_across_reordering(tmp_path):
    _check_spall_reordered_restart(tmp_path)


def test_yaml_grouped_explicit_spall_restarts_unequal_capacity_across_reordering(tmp_path):
    _check_spall_reordered_restart(tmp_path, unequal=True)


def test_yaml_grouped_explicit_spall_restarts_owner_viscosity_across_reordering(
    tmp_path,
    monkeypatch,
):
    checkpoint_index = 2
    checkpoint_dir = tmp_path / "checkpoints"
    options = {
        "dual": True,
        "dead_load": _TRACTION,
        "frames": _UNEQUAL_FRAMES,
        "materials": _VISCOSITY_MATERIALS,
        "dt": _UNEQUAL_DT,
        "viscosities": _OWNER_VISCOSITIES,
    }

    def writer_config(raw):
        raw["restart"] = {
            "checkpoint_frequency": checkpoint_index,
            "checkpoint_directory": str(checkpoint_dir),
        }

    writer_dir = tmp_path / "writer"
    path, xyz, conn, owners, levels, displacement = _input(
        writer_dir, reverse=False, overrides=writer_config, **options
    )
    writer = UnifiedSimManager(config_path=path)
    strategy = writer.strategy
    save = strategy._checkpoint_save
    archived = {}
    history = []
    fields = (
        "Displacement",
        "Velocity",
        "Acceleration",
        "Stress",
        "Stress_eff",
        "PEEQ",
        "El_Temp",
        "Force",
        "Phi",
        "Force_phi",
        "Mass_phi",
    )
    advance = strategy._advance_execution_step

    def capture_step(index):
        result = advance(index)
        assert result.converged
        history.append({name: writer.fields.get(name).to_numpy() for name in fields})
        return result

    def capture_checkpoint(index):
        save(index)
        if index == checkpoint_index:
            manager = strategy._checkpoint_mgr
            registry = manager._state_registry(strategy._checkpoint_fields)
            archived.update(
                fields=manager._collect_arrays(registry),
                aliases=registry.aliases,
                reaction=strategy._reaction_drivers[0].k2[0],
                time=strategy._time,
                dt=strategy.dt,
            )

    monkeypatch.setattr(strategy, "_advance_execution_step", capture_step)
    monkeypatch.setattr(strategy, "_checkpoint_save", capture_checkpoint)
    writer.run()
    assert len(history) == len(_UNEQUAL_FRAMES) - 1
    assert archived["fields"]["Phi"].max() > 0.0
    assert archived["reaction"] > 0.0

    def reader_config(raw):
        raw["restart"] = {"restart_from": str(checkpoint_dir), "restart_step": checkpoint_index}

    reader_dir = tmp_path / "reader"
    path, *_ = _input(reader_dir, reverse=True, overrides=reader_config, **options)
    reader = UnifiedSimManager(config_path=path)
    resumed = reader.strategy
    load, advance = resumed._checkpoint_load, resumed._advance_execution_step
    _, phase_mass, reference = _reference(
        xyz,
        conn,
        owners,
        levels,
        displacement,
        dead_load=_TRACTION,
        materials=_VISCOSITY_MATERIALS,
        dt=_UNEQUAL_DT,
        viscosities=_OWNER_VISCOSITIES,
    )
    np.testing.assert_array_equal(reader.domain_manager.orig2perm, [0, 2, 1])
    minimum_capacity = min(
        _OWNER_VISCOSITIES[owner] * gf / (np.pi * b)
        for owner, (_, _, gf, _, b, _) in _VISCOSITY_MATERIALS.items()
    )
    reaction_scale = 1.1 / minimum_capacity
    cfl = reader.config.solver.time.cfl_factor
    reads = []
    errors = []

    def read_counts(operation):
        driver = resumed._reaction_drivers[0]
        status = resumed._explicit_status
        getitem = type(status).__getitem__
        counts = {"reaction": 0, "status": 0, "owner": 0}

        def count(field, index):
            if field is driver.reaction_max:
                counts["reaction"] += 1
            elif field is status:
                counts["status"] += 1
            elif any(field is flag for flag in resumed._explicit_material_flags):
                counts["owner"] += 1
            return getitem(field, index)

        with patch.object(type(status), "__getitem__", count):
            result = operation()
        return result, counts

    def check_load():
        result, counts = read_counts(load)
        assert counts == {"reaction": 1, "status": 0, "owner": 0}
        assert result == (checkpoint_index, archived["time"], archived["dt"])
        manager = resumed._checkpoint_mgr
        registry = manager._state_registry(resumed._checkpoint_fields)
        _assert_trial_arrays(archived["fields"], manager._collect_arrays(registry))
        assert registry.aliases == archived["aliases"] and reader.Phi0 is reader.Phi
        assert resumed._reaction_drivers[0].k2[0] == archived["reaction"]
        return result

    def check_step(index):
        result, counts = read_counts(lambda: advance(index))
        assert counts == {"reaction": 1, "status": 1, "owner": 0}
        assert result.converged
        assert result.time == pytest.approx((index + 1) * _UNEQUAL_DT, rel=1e-12, abs=1e-21)
        driver = resumed._reaction_drivers[0]
        assert driver.scale == pytest.approx(reaction_scale, rel=1e-12)
        lagged = reference[index - 1]["max_reaction"]
        diffusion_bound = 2 * cfl / driver.dt_diff
        expected_dt = min(_UNEQUAL_DT, 2 * cfl / (diffusion_bound + reaction_scale * lagged))
        assert result.dt == pytest.approx(expected_dt, rel=1e-12, abs=1e-21)
        actual = {name: reader.fields.get(name).to_numpy() for name in fields}
        target = reference[index]
        step_errors = {}
        phase_scale = _VISCOSITY_MATERIALS[7][2] * _SIDE**3 / (np.pi * _VISCOSITY_MATERIALS[7][4])
        for name, expected, scale, assembly in (
            ("Displacement", displacement[index + 1, levels], _SIDE, False),
            ("Stress", target["stress"], _K, False),
            ("Stress_eff", target["effective_stress"], _K, False),
            ("PEEQ", np.repeat(target["peeq"][:, None], 8, axis=1), 0.02, False),
            ("Force", target["mechanical_force"], _K * _SIDE**2, True),
            ("Phi", target["phase"], 1.0, False),
            ("Force_phi", target["phase_residual"], phase_scale, True),
            ("Mass_phi", phase_mass, phase_mass.max(), True),
        ):
            values = actual[name][:, 2] if name == "Displacement" else actual[name]
            _check(values, expected, scale, name, step_errors, assembly=assembly)
        for name in fields:
            np.testing.assert_array_equal(actual[name], history[index][name], err_msg=name)
        reaction = float(driver.reaction_max.to_numpy()[0])
        _check(reaction, target["max_reaction"], _K, "reaction maximum", step_errors, assembly=True)
        assert driver.k2[0] == reaction
        reads.append(counts)
        errors.append(step_errors)
        return result

    monkeypatch.setattr(resumed, "_checkpoint_load", check_load)
    monkeypatch.setattr(resumed, "_advance_execution_step", check_step)
    reader.run()
    assert len(reads) == len(reference) - checkpoint_index - 1
    assert resumed._time == strategy._time
    writer_hashes = _evidence(owners)
    reader_hashes = _evidence(owners)
    (tmp_path / "viscosity_restart_reference.json").write_text(
        json.dumps(
            {
                "writer": writer_hashes,
                "reader": reader_hashes,
                "checkpoint_index": checkpoint_index,
                "restored_reaction_cache": archived["reaction"],
                "step_reads": reads,
                "errors": errors,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def test_yaml_grouped_explicit_spall_rejects_invalid_owner_reaction_before_max(
    tmp_path, monkeypatch
):
    path, *_ = _input(tmp_path, dual=True, reverse=False, dead_load=_TRACTION)
    manager = UnifiedSimManager(config_path=path)
    strategy = manager.strategy
    strategy.initialize()
    owner = manager._materials[101].PF_Spall
    original = owner.ddomega
    invalid = ti.field(ti.i32, shape=())

    @ti.func
    def corrupt_tangent(phi):
        curvature = original(phi)
        if invalid[None]:
            curvature = ti.bit_cast(ti.u64(0x7FF8000000000000), ti.f64)
        return curvature

    monkeypatch.setattr(owner, "ddomega", corrupt_tangent)
    for _ in range(3):
        _advance(manager)
    accepted = _trial_arrays(manager)
    old_k2 = strategy._reaction_drivers[0].k2[0]
    assert old_k2 > 0.0
    invalid.fill(1)
    with pytest.raises(RuntimeError, match="nonfinite explicit phase state"):
        strategy._advance()
    _assert_trial_arrays(accepted, _trial_arrays(manager))
    assert strategy._reaction_drivers[0].k2[0] == old_k2


def test_yaml_grouped_explicit_spall_rejects_inversion_in_second_owner(tmp_path):
    frames = (_FRAMES[0], _FRAMES[1], (_FRAMES[2][0], -0.8))
    path, *_ = _input(tmp_path, dual=True, reverse=False, dead_load=_TRACTION, frames=frames)
    manager = UnifiedSimManager(config_path=path)
    strategy = manager.strategy
    strategy.initialize()
    _advance(manager)
    accepted = _trial_arrays(manager)
    old_k2 = strategy._reaction_drivers[0].k2[0]
    with pytest.raises(RuntimeError, match="VPF trial failed for material ID 101"):
        strategy._advance()
    _assert_trial_arrays(accepted, _trial_arrays(manager))
    assert strategy._reaction_drivers[0].k2[0] == old_k2


_EROSION_J = (1.0, 0.97, 0.95, 1.005, 0.90, 0.91, 0.92)
_EROSION_TRIGGER = 0.98
_DELETE_J = 0.92


def _erosion_input(tmp_path, *, mode, dual, reverse, stretches=_EROSION_J, overrides=None):
    def override(raw):
        raw["physics"]["damage"]["erosion"] = {
            "enabled": True,
            "field": "spall",
            "min_jacobian": _EROSION_TRIGGER,
            "mode": mode,
            "log_interval": 1,
        }
        if mode == "compression_only":
            raw["physics"]["damage"]["erosion"]["delete_jacobian"] = _DELETE_J
        for bc in raw["boundary_conditions"]["dirichlet"]:
            if bc["components"] == ["z"]:
                level = 3 if bc["region"] == "top" else int(bc["region"][-1])
                for step, (point, stretch) in enumerate(
                    zip(bc["value"]["table"], stretches, strict=True)
                ):
                    point[1] = _SIDE * (0.001 * step + ((stretch - 1) if level else 0.0))

        if overrides is not None:
            overrides(raw)

    frames = tuple((1.0, 1.0) for _ in stretches)
    return _input(tmp_path, dual=dual, reverse=reverse, frames=frames, overrides=override)


def _erosion_reference(xyz, conn, owners, levels, pressure_only, stretches=_EROSION_J):
    """Advance element force and work using the prescribed axial trajectory."""
    gradients = [_quadrature(xyz[nodes])[1] for nodes in conn]
    previous_u = np.zeros_like(xyz)
    previous_element_force = np.zeros((len(conn), 8, 3))
    work = np.zeros(len(conn))
    state = 0
    deleted = False
    frozen_displacement = 0.0
    mean = q = peeq = 0.0
    reference_volume = _SIDE**3
    rows = []
    for step, J in enumerate(stretches[1:], 1):
        u = np.zeros_like(xyz)
        u[:, 2] = _SIDE * (0.001 * step + np.where(levels > 0, J - 1.0, 0.0))
        if deleted:
            u[levels == 0, 2] = frozen_displacement
        effective = np.zeros((len(conn), 8, 6))
        stress = np.zeros_like(effective)
        if state == 0:
            old_J = stretches[step - 1]
            axial_increment = 2 * (J - old_J) / (J + old_J)
            trial = q + 2 * _MU * axial_increment
            strength = _MATERIAL[owners[0]][1]
            plastic_increment = max(abs(trial) - strength, 0.0) / (3 * _MU)
            peeq += plastic_increment
            q = trial - np.sign(trial) * 3 * _MU * plastic_increment
            mean += _K * axial_increment
            effective[0, :, :3] = mean + q * np.array([-1 / 3, -1 / 3, 2 / 3])
            stress[:] = effective
        elif pressure_only and not deleted:
            pressure = max(-_K * np.log(max(J, _DELETE_J)), 0.0)
            stress[0, :, :3] = -pressure
        element_force = np.zeros_like(previous_element_force)
        diag_pk1 = stress[0, :, :3] * np.array([J, J, 1])
        element_force[0] = reference_volume / 8 * np.einsum("qia,qa->ia", gradients[0], diag_pk1)
        force = np.zeros_like(xyz)
        for e, nodes in enumerate(conn):
            force[nodes] += element_force[e]
            work[e] += 0.5 * np.sum(
                (previous_element_force[e] + element_force[e]) * (u[nodes] - previous_u[nodes])
            )
        previous_u, previous_element_force = u, element_force

        reason = 0
        if state == 0 and J < _EROSION_TRIGGER:
            state, reason = 1, 2
        if pressure_only and state == 1 and J < _DELETE_J:
            state, reason = 2, 3
        if reason:
            stress.fill(0.0)
            effective.fill(0.0)
        if not deleted and state == (2 if pressure_only else 1):
            frozen_displacement = u[levels == 0, 2][0]
            deleted = True
        mass = np.zeros(len(xyz))
        phase_mass = np.zeros(len(xyz))
        for e, nodes in enumerate(conn):
            rho, _, gf, _, ell, _ = _MATERIAL[owners[e]]
            if e or not deleted:
                mass[nodes] += rho * reference_volume / 8
            if e or not state:
                phase_mass[nodes] += _ETA * gf / (np.pi * ell) * reference_volume / 8
        rows.append(
            {
                "displacement": u,
                "force": force,
                "stress": stress,
                "effective": effective,
                "peeq": peeq,
                "state": state,
                "reason": reason,
                "mass": mass,
                "phase_mass": phase_mass,
                "work": work.copy(),
            }
        )
    return rows


@contextmanager
def _erosion_traffic(manager):
    """Count inherited host transfers of shared fields during one accepted step."""
    driver = manager.strategy._erosion
    keys = (
        "position",
        "Displacement",
        "Velocity",
        "Acceleration",
        "Force",
        "Mass",
        "Mass_phi",
        "Phi",
    )
    tracked = {id(getattr(manager, name)): name for name in keys}
    tracked[id(driver.mech.eroded)] = "erosion_mask"
    fields = (manager.Mass, manager.Displacement)
    transfers = Counter()
    with ExitStack() as stack:
        for cls in {type(field) for field in fields}:
            for method in ("to_numpy", "from_numpy"):
                original = getattr(cls, method)

                def observe(field, *args, original=original, method=method, **kwargs):
                    name = tracked.get(id(field))
                    if name is not None:
                        transfers[f"{name}.{method}"] += 1
                    return original(field, *args, **kwargs)

                stack.enter_context(patch.object(cls, method, observe))
        yield transfers


def _erosion_host_observation(driver):
    values, nodal, _, _ = driver.capture_host_state()
    arrays = {name: value.copy() for name, value in values.items() if isinstance(value, np.ndarray)}
    # The ledger's previous-step copies live on the device; a rejected step restores them too.
    for name in ("_u_prev", "_v_prev", "_a_prev", "_F_prev", "_R_prev"):
        arrays[name] = getattr(driver, name).copy()
    scalars = {name: value for name, value in values.items() if isinstance(value, (int, float))}
    nodal = tuple(value.copy() if isinstance(value, np.ndarray) else value for value in nodal)
    return arrays, scalars, nodal, json.dumps(driver.rows), json.dumps(driver.events)


def _assert_erosion_host_observation(before, after):
    old_arrays, old_scalars, old_nodal, old_rows, old_events = before
    new_arrays, new_scalars, new_nodal, new_rows, new_events = after
    _assert_trial_arrays(old_arrays, new_arrays)
    assert old_scalars == new_scalars
    for old, new in zip(old_nodal, new_nodal, strict=True):
        np.testing.assert_array_equal(old, new)
    assert (old_rows, old_events) == (new_rows, new_events)


def _check_erosion_acceptance_rollback(manager, monkeypatch, *, during_flush, check_staged=None):
    strategy = manager.strategy
    driver = strategy._erosion
    fields = _trial_arrays(manager)
    before = _erosion_host_observation(driver)
    step, time, dt = strategy.step_count, strategy._time, strategy.dt
    reaction = strategy._reaction_drivers[0].k2[0]
    csv_path = driver._log_path
    csv_before = csv_path.read_bytes() if csv_path.exists() else None
    write_row = driver._write_row
    injected = False

    def fail_after_row(*args, **kwargs):
        write_row(*args, **kwargs)
        assert json.dumps(driver.events) != before[4]
        assert json.dumps(driver.rows) != before[3]
        raise OSError("injected erosion row staging failure")

    class FailingFlush:
        def __init__(self, handle):
            self.handle = handle

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def flush(self):
            nonlocal injected
            injected = True
            self.handle.flush()
            assert csv_path.stat().st_size > len(csv_before)
            if check_staged is not None:
                check_staged()
            raise OSError("injected erosion append flush failure")

    with monkeypatch.context() as ctx:
        if during_flush:
            assert csv_before
            ctx.setattr(driver, "_log_handle", FailingFlush(driver._log_handle))
        else:
            ctx.setattr(driver, "_write_row", fail_after_row)
        with pytest.raises(OSError, match=r"injected erosion (append flush|row staging) failure"):
            strategy._advance()
    assert injected == during_flush
    _assert_trial_arrays(fields, _trial_arrays(manager))
    _assert_erosion_host_observation(before, _erosion_host_observation(driver))
    assert (strategy.step_count, strategy._time, strategy.dt) == (step, time, dt)
    assert strategy._reaction_drivers[0].k2[0] == reaction
    csv_after = csv_path.read_bytes() if csv_path.exists() else None
    if during_flush:
        # The diagnostics log is not rolled back: a failed write may leave the row behind.
        assert csv_after.startswith(csv_before)
    else:
        assert csv_after == csv_before


def _check_erosion_rejected_attempt(manager, monkeypatch, *, nonfinite_work=False):
    strategy = manager.strategy
    driver = strategy._erosion
    before = _erosion_host_observation(driver)
    fields = _trial_arrays(manager)
    attempt = strategy._advance_explicit_trial
    flag = dict(strategy._mech_op.explicit_failure_flags)[101]

    def failed_trial():
        result = attempt()
        assert np.any(driver.mech.erosion_element_work() != 0.0)
        if nonfinite_work:
            driver.mech.state.work[0] = np.inf
        else:
            flag[None] = 1
        return result

    def must_not_run(*args, **kwargs):
        pytest.fail("The accepted erosion pass ran on a rejected attempt")

    with monkeypatch.context() as ctx:
        ctx.setattr(strategy, "_advance_explicit_trial", failed_trial)
        ctx.setattr(driver, "pass_", must_not_run)
        failure = (
            "nonfinite integration-point or erosion state"
            if nonfinite_work
            else "VPF trial failed for material ID 101"
        )
        with pytest.raises(RuntimeError, match=failure):
            strategy._advance()
    _assert_trial_arrays(fields, _trial_arrays(manager))
    _assert_erosion_host_observation(before, _erosion_host_observation(driver))
    assert (strategy.step_count, strategy._time) == (0, 0.0)
    assert not driver._log_path.exists()


@pytest.mark.parametrize(
    ("mode", "reverse"),
    [("compression_only", True), ("delete", False)],
    ids=["pressure_reversed_permuted", "delete_original_order"],
)
def test_yaml_grouped_spall_erosion_matches_prescribed_lifecycle(
    tmp_path, monkeypatch, mode, reverse
):
    path, xyz, conn, owners, levels, _ = _erosion_input(
        tmp_path, mode=mode, dual=True, reverse=reverse
    )
    pressure_only = mode == "compression_only"
    expected = _erosion_reference(xyz, conn, owners, levels, pressure_only)
    manager = UnifiedSimManager(config_path=path)
    strategy = manager.strategy
    strategy.initialize()
    driver = strategy._erosion
    mechanical = manager.components.fe_operators["mechanical"]
    phase = manager.components.fe_operators["phase_field"]
    assert driver.mech is mechanical.erosion
    for sub, pf in zip(mechanical.group_operators, phase._assembly_integrators, strict=True):
        integ = sub.integrator
        assert integ.eroded is mechanical.erosion.eroded is pf._f_eroded
        assert integ._ero_w is mechanical.erosion.state.work
        assert integ._ero_f0 is mechanical.erosion.state.force0
    np.testing.assert_array_equal(
        manager.domain_manager.orig2perm, [0, 2, 1] if reverse else [0, 1, 2]
    )
    actual_owners = [
        manager.config.materials[index].id for index in manager.domain_manager.mat_id_orig
    ]
    assert tuple(actual_owners) == owners
    evidence = _evidence(actual_owners)
    allocated = ti.lang.impl.get_runtime().prog.get_snode_tree_size()
    state_registry = strategy._grouped_step_snapshot._registry
    copies = strategy._grouped_step_snapshot._copies
    field_ids = tuple(map(id, (*state_registry.fields.values(), *copies.values())))
    frozen = strategy._frozen_dev
    prior_state = 0
    errors_by_step = []
    counts, transfers = [], []
    for step, target in enumerate(expected, 1):
        if step == 1:
            _check_erosion_rejected_attempt(manager, monkeypatch)
            if pressure_only:
                _check_erosion_rejected_attempt(manager, monkeypatch, nonfinite_work=True)
        if (pressure_only and target["state"] == 2 and prior_state == 1) or (
            not pressure_only and target["state"] == 1 and prior_state == 0
        ):
            _check_erosion_acceptance_rollback(manager, monkeypatch, during_flush=pressure_only)
        observed = {"status": 0, "reaction": 0, "material": 0, "erosion": 0}
        status = strategy._explicit_status
        reaction = strategy._reaction_drivers[0].reaction_max
        erosion_count = mechanical.erosion.state.count
        getitem = type(status).__getitem__

        def count_read(field, index):
            if field is status:
                observed["status"] += 1
            elif field is reaction:
                observed["reaction"] += 1
            elif field is erosion_count:
                observed["erosion"] += 1
            elif any(field is flag for flag in strategy._explicit_material_flags):
                observed["material"] += 1
            return getitem(field, index)

        with (
            patch.object(type(status), "__getitem__", count_read),
            _erosion_traffic(manager) as step_transfers,
        ):
            result = _advance(manager)
        transfers.append(dict(step_transfers))
        assert observed == {
            "status": 1,
            "reaction": 2 if step == 1 else 1,
            "material": 0,
            "erosion": 1,
        }
        counts.append(observed)
        assert result.time == pytest.approx(step * _DT, rel=1e-12, abs=1e-21)
        np.testing.assert_array_equal(driver.mech.erosion_state(), [target["state"], 0, 0])
        np.testing.assert_array_equal(driver.mech.erosion_new_reasons(), [target["reason"], 0, 0])
        errors = {}
        for name, value, scale, kind in (
            ("Displacement", target["displacement"], _SIDE, False),
            ("Force", target["force"], _K * _SIDE**2, True),
            ("Stress", target["stress"], _K, False),
            ("Stress_eff", target["effective"], _K, False),
        ):
            _check(manager.fields.get(name).to_numpy(), value, scale, name, errors, assembly=kind)
        for name, key in (("Mass", "mass"), ("Mass_phi", "phase_mass")):
            actual = manager.fields.get(name).to_numpy()
            mass = target[key]
            live = mass > 0.0
            _check(actual[live], mass[live], mass.max(), name, errors, assembly=True)
            np.testing.assert_array_equal(actual[~live], 1.0)
        _check(
            driver.m_kin,
            target["mass"],
            target["mass"].max(),
            "physical mass",
            errors,
            assembly=True,
        )
        _check(
            driver.mech.erosion_element_work(),
            target["work"],
            _K * _SIDE**3,
            "element work",
            errors,
        )
        _check(manager.PEEQ.to_numpy()[0], target["peeq"], 1.0, "frozen PEEQ", errors)
        np.testing.assert_array_equal(manager.Phi.to_numpy(), target["phase_mass"] == 0)
        orphan = target["mass"] == 0
        np.testing.assert_array_equal(driver.orphans, orphan)
        for name in ("Velocity", "Acceleration"):
            np.testing.assert_array_equal(manager.fields.get(name).to_numpy()[orphan], 0.0)
        if prior_state:
            np.testing.assert_array_equal(manager.Force_phi.to_numpy()[levels == 0], 0.0)
        ledger = driver.rows[-1]
        assert abs(ledger["W_loads"]) < 1e-10 * _K * _SIDE**3
        assert abs(ledger["balance"]) < 1e-10 * _K * _SIDE**3
        assert ti.lang.impl.get_runtime().prog.get_snode_tree_size() == allocated
        assert strategy._frozen_dev is frozen and strategy._mass_dev is manager.Mass
        assert tuple(map(id, (*state_registry.fields.values(), *copies.values()))) == field_ids
        prior_state = target["state"]
        errors_by_step.append(errors)
    assert len(driver.events) == (2 if pressure_only else 1)
    (tmp_path / "erosion_reference.json").write_text(
        json.dumps(
            {
                "inputs": evidence,
                "errors": errors_by_step,
                "reads": counts,
                "transfers": transfers,
                "events": driver.events,
            },
            indent=2,
        )
        + "\n"
    )


def test_yaml_single_owner_spall_erosion_traffic_baseline(tmp_path):
    path, *_ = _erosion_input(tmp_path, mode="compression_only", dual=False, reverse=False)
    manager = UnifiedSimManager(config_path=path)
    manager.strategy.initialize()
    driver = manager.strategy._erosion
    transfers = []
    for _ in _EROSION_J[1:]:
        with _erosion_traffic(manager) as step_transfers:
            _advance(manager)
        transfers.append(dict(step_transfers))
    assert len(driver.events) == 2
    (tmp_path / "erosion_reference.json").write_text(
        json.dumps({"transfers": transfers, "events": driver.events}, indent=2) + "\n"
    )


_WALL_RAMP_END = 3 * _DT


@dataclass(frozen=True)
class _WallCase:
    speed: float
    min_jacobian: float
    delete_jacobian: float
    steps: int
    first_height: float | None = None


_WALL_DELETION = _WallCase(500.0, 0.986, 0.94, 312)
_WALL_UNLOADING = _WallCase(150.0, 0.96, 0.95, 312, _SIDE / 4)


def _wall_erosion_input(
    tmp_path, case=_WALL_DELETION, *, preactivation=False, reverse=True, overrides=None
):
    def override(raw):
        raw["physics"]["damage"]["erosion"] = {
            "enabled": True,
            "field": "spall",
            "min_jacobian": 0.995 if preactivation else case.min_jacobian,
            "mode": "delete" if preactivation else "compression_only",
            "log_interval": 1 if preactivation else 8,
        }
        if not preactivation:
            raw["physics"]["damage"]["erosion"]["delete_jacobian"] = case.delete_jacobian
        for card in raw["materials"]:
            card["PF_model"]["params"]["ft"] = 1e12
        bcs = raw["boundary_conditions"]
        bcs["dirichlet"] = [bc for bc in bcs["dirichlet"] if bc["components"] == ["x", "y"]]
        bcs["dirichlet"].append(
            {
                "field": "velocity",
                "region": "z0",
                "components": ["z"],
                "value": {
                    "type": "ramp",
                    "start": -case.speed,
                    "end": 0.0,
                    "t_start": 0.0,
                    "t_end": _WALL_RAMP_END,
                },
                "after_ramp": "contact",
            }
        )
        bcs["initial_velocity"] = [{"region": "all", "components": ["z"], "value": -case.speed}]
        time = raw["solver"]["time"]
        time["total"] = (case.steps - 0.5) * _DT
        time["cutback"] = {"enabled": not preactivation, "factor": 0.5, "max_cuts": 1}
        if overrides is not None:
            overrides(raw)

    return _input(
        tmp_path, dual=True, reverse=reverse, overrides=override, first_height=case.first_height
    )


def _wall_erosion_reference(owners, case):
    """Advance a symmetric axial column with one unknown per transverse node plane."""
    rho = np.asarray([_MATERIAL[owner][0] for owner in owners])
    yield_stress = np.asarray([_MATERIAL[owner][1] for owner in owners])
    lengths = np.array([case.first_height or _SIDE, _SIDE, _SIDE])
    x = np.r_[0.0, np.cumsum(lengths)]
    element_mass = rho * _SIDE**2 * lengths / 8
    element_phase_mass = (
        np.asarray([_ETA * _MATERIAL[owner][2] / (np.pi * _MATERIAL[owner][4]) for owner in owners])
        * _SIDE**2
        * lengths
        / 8
    )
    face_area = _SIDE**2 / 4
    mass = np.zeros(4)
    mass[:-1] += element_mass
    mass[1:] += element_mass
    u = np.zeros(4)
    v = np.full(4, -case.speed)
    a = np.zeros(4)
    stretch = np.ones(3)
    q, mean, peeq = np.zeros(3), np.zeros(3), np.zeros(3)
    work = np.zeros(3)
    old_axial = np.zeros(3)
    old_force = np.zeros(4)
    old_reaction = np.zeros(4)
    initial_ke = 2 * np.sum(mass * v**2)
    ledger = dict.fromkeys(
        ("E_kin_eroded", "E_wall", "E_bc_kin", "E_kin_other", "W_F", "W_R", "C"), 0.0
    )
    nodes = np.array([0])
    plane = None
    time = 0.0
    state = np.zeros(3, dtype=np.int8)
    rows = []
    for step in range(case.steps):
        dt = _DT / 2 if step == 3 else _DT
        v_previous, a_previous = v.copy(), a.copy()
        if step < 3:
            v_old = -case.speed * (1 - time / _WALL_RAMP_END)
            v_bc = -case.speed * (1 - (time + dt) / _WALL_RAMP_END)
            a_bc = (v_bc - v_old) / dt
            # The predictor starts from the wall velocity at the start of the step.
            v[0], a[0] = v_old, a_bc
        elif plane is None:
            plane = u[0]
            v[0] = a[0] = 0.0
        time += dt

        old_u = u
        u = u + dt * v + 0.5 * dt**2 * a
        touching = np.zeros(4, dtype=bool)
        if plane is not None:
            wall = plane - x[nodes]
            touching[nodes] = u[nodes] <= wall
            u[nodes] = np.maximum(u[nodes], wall)
        new_stretch = 1 + np.diff(u) / lengths
        sigma_z = np.zeros(3)
        pressure = np.zeros(3)
        for e in range(3):
            if state[e] == 2:
                continue
            if state[e] == 1:
                pressure[e] = max(-_K * np.log(max(new_stretch[e], case.delete_jacobian)), 0.0)
                sigma_z[e] = -pressure[e]
                continue
            increment = 2 * (new_stretch[e] - stretch[e]) / (new_stretch[e] + stretch[e])
            mean[e] += _K * increment
            trial = q[e] + 2 * _MU * increment
            plastic = max(abs(trial) - yield_stress[e], 0.0) / (3 * _MU)
            q[e] = trial - np.sign(trial) * 3 * _MU * plastic
            peeq[e] += plastic
            sigma_z[e] = mean[e] + 2 * q[e] / 3
        stretch = new_stretch
        axial = face_area * sigma_z
        force = np.zeros(4)
        force[1:] += axial
        force[:-1] -= axial
        work += 2 * (old_axial + axial) * np.diff(u - old_u)
        old_axial = axial

        a_new = np.zeros(4)
        np.divide(-force, mass, out=a_new, where=mass > 0.0)
        v = v + 0.5 * dt * (a + a_new)
        a = a_new
        if step < 3:
            v[0], a[0] = v_bc, a_bc
        held = touching & (v < 0.0)
        v[held] = a[held] = 0.0

        h = dt**2 / 8
        du = u - old_u
        du_correction = du - dt * v_previous - 0.5 * dt**2 * a_previous
        v_free = v_previous + 0.5 * dt * (a_previous + a)
        # Four nodes share each axial plane. The lateral constraints do no work.
        loss = 2 * mass * (v_free**2 - v**2 + (a_previous + a) * du_correction)
        bc = (np.arange(4) == 0) & (step < 3)
        ledger["E_wall"] += np.sum(loss[touching])
        ledger["E_bc_kin"] += np.sum(loss[bc])
        ledger["E_kin_other"] += np.sum(loss[~(touching | bc)])
        reaction = mass * a + force
        ledger["W_F"] += 2 * np.dot(old_force + force, du)
        ledger["W_R"] += 2 * np.dot(old_reaction + reaction, du)
        ledger["C"] += 4 * h * np.dot(mass, a**2 - a_previous**2)
        old_force, old_reaction = force, reaction

        wave_speed = np.sqrt(_K * np.maximum(stretch, case.delete_jacobian) / rho)
        thickness = lengths * stretch / np.maximum(1, lengths * stretch / _SIDE)
        guard = (stretch < case.delete_jacobian) | (thickness < wave_speed * dt)
        latch = (state == 0) & (stretch < case.min_jacobian)
        delete = (latch | (state == 1)) & guard
        reason = np.where(delete, 3, np.where(latch, 2, 0))
        state[latch] = 1
        state[delete] = 2
        pressure[reason != 0] = 0.0
        if delete.any():
            kinetic_before = 4 * np.dot(mass, 0.5 * v**2 - h * a**2)
            accel_before = 4 * h * np.dot(mass, a**2)
            old_mass = mass
            mass = np.zeros(4)
            surviving_mass = np.where(state == 2, 0.0, element_mass)
            mass[:-1] += surviving_mass
            mass[1:] += surviving_mass
            live = mass > 0.0
            a[live] *= old_mass[live] / mass[live]
            v[~live] = a[~live] = 0.0
            ledger["E_kin_eroded"] += kinetic_before - 4 * np.dot(mass, 0.5 * v**2 - h * a**2)
            ledger["C"] += 4 * h * np.dot(mass, a**2) - accel_before
            old_reaction[~live] = old_force[~live]
            nodes = np.flatnonzero(live)
            touching = np.zeros(4, dtype=bool)
            touching[nodes] = u[nodes] <= plane - x[nodes]
        phase_mass = np.zeros(4)
        surviving_phase_mass = np.where(state == 0, element_phase_mass, 0.0)
        phase_mass[:-1] += surviving_phase_mass
        phase_mass[1:] += surviving_phase_mass
        kinetic = 2 * np.dot(mass, v**2)
        eroded_work = np.sum(work[state != 0])
        balance = (
            kinetic
            + ledger["E_kin_eroded"]
            + ledger["E_wall"]
            + ledger["E_bc_kin"]
            + ledger["W_F"]
            - ledger["W_R"]
            - ledger["C"]
            - initial_ke
        )
        rows.append(
            {
                "energy": {
                    **ledger,
                    "KE": kinetic,
                    "E_int_live": np.sum(work) - eroded_work,
                    "E_int_eroded": eroded_work,
                    "W_loads": np.sum(work) - ledger["W_F"],
                    "balance": balance,
                },
                "initial_ke": initial_ke,
                "time": time,
                "dt": dt,
                "u": u.copy(),
                "v": v.copy(),
                "a": a.copy(),
                "force": force,
                "axial_stress": sigma_z,
                "gap": None if plane is None else x + u - plane,
                "mass": mass.copy(),
                "work": work.copy(),
                "peeq": peeq.copy(),
                "pressure": pressure,
                "state": state.copy(),
                "phase_mass": phase_mass,
                "reason": reason,
                "plane": plane,
                "nodes": nodes.copy(),
                "touching": touching.copy(),
            }
        )
    return rows


def _wall_trial_observation(updater):
    wall = updater.contact
    return (
        updater.released,
        wall.armed,
        wall.wall_plane,
        wall.seed_tolerance,
        wall.topology_version,
        wall.max_active_nodes,
        wall.nodes.copy(),
        None if wall.wall is None else wall.wall.copy(),
        wall.touching.copy(),
    )


def _assert_wall_trial_observation(before, after):
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old, new)


def _wall_activation_retry(manager, updater, monkeypatch):
    strategy = manager.strategy
    driver = strategy._erosion
    trial = strategy._advance_explicit_trial
    fields = _trial_arrays(manager)
    host = _erosion_host_observation(driver)
    wall = _wall_trial_observation(updater)
    old_k2 = strategy._reaction_drivers[0].k2[0]
    flag = dict(strategy._mech_op.explicit_failure_flags)[101]
    attempts = []

    def rejected_activation():
        attempts.append(strategy.dt)
        _assert_wall_trial_observation(wall, _wall_trial_observation(updater))
        _assert_trial_arrays(fields, _trial_arrays(manager), ignore=("dt_field",))
        _assert_erosion_host_observation(host, _erosion_host_observation(driver))
        assert strategy._reaction_drivers[0].k2[0] == old_k2
        result = trial()
        assert updater.released and updater.contact.active
        if len(attempts) == 1:
            flag[None] = 1
        return result

    with monkeypatch.context() as ctx:
        ctx.setattr(strategy, "_advance_explicit_trial", rejected_activation)
        result = _advance(manager)
    assert attempts == pytest.approx([_DT, _DT / 2], rel=1e-12, abs=1e-21)
    return result


def _check_wall_deletion_rollback(manager, updater, levels, old_nodes, new_nodes, monkeypatch):
    wall = updater.contact
    before = _wall_trial_observation(updater)
    plane, version = wall.wall_plane, wall.topology_version
    sim = wall._sim
    assert wall.active
    np.testing.assert_array_equal(np.unique(levels[wall.nodes]), old_nodes)

    def check_staged():
        assert wall.active and wall.topology_version == version + 1
        assert wall._sim is sim
        assert wall.wall_plane == plane
        np.testing.assert_array_equal(np.unique(levels[wall.nodes]), new_nodes)

    _check_erosion_acceptance_rollback(
        manager, monkeypatch, during_flush=True, check_staged=check_staged
    )
    _assert_wall_trial_observation(before, _wall_trial_observation(updater))
    assert wall._sim is sim


def _run_wall_erosion_case(tmp_path, monkeypatch, case):
    path, xyz, conn, owners, levels, _ = _wall_erosion_input(tmp_path, case)
    expected = _wall_erosion_reference(owners, case)
    np.testing.assert_allclose(
        np.unique(xyz[:, 2]),
        [
            0,
            case.first_height or _SIDE,
            (case.first_height or _SIDE) + _SIDE,
            (case.first_height or _SIDE) + 2 * _SIDE,
        ],
        rtol=1e-12,
        atol=1e-18,
    )
    manager = UnifiedSimManager(config_path=path)
    strategy = manager.strategy
    strategy.initialize()
    driver = strategy._erosion
    updater = driver._wall_trial.updater
    contact = updater.contact
    state = strategy._mech_op.erosion.state
    status = strategy._explicit_status
    reaction = strategy._reaction_drivers[0].reaction_max
    getitem = type(status).__getitem__
    fields = strategy._grouped_step_snapshot._registry.fields
    field_ids = tuple(map(id, fields.values()))
    allocated = ti.lang.impl.get_runtime().prog.get_snode_tree_size()
    assert np.ptp(strategy._sim.position.to_numpy()[contact.nodes, contact.comp]) == 0.0
    reads, errors_by_step, touched_steps, transfers = [], [], [], []
    unloading = None
    if case is _WALL_UNLOADING:
        expected_touching = [step for step, row in enumerate(expected, 1) if row["touching"][1]]
        assert expected_touching == list(range(202, 300))
        release_step = expected_touching[-1] + 6
        compression_step = (expected_touching[0] + expected_touching[-1]) // 2
        assert expected[compression_step - 1]["axial_stress"][1] < 0.0
    for step, target in enumerate(expected, 1):
        if np.any(target["reason"] == 3):
            _check_wall_deletion_rollback(
                manager, updater, levels, expected[step - 2]["nodes"], target["nodes"], monkeypatch
            )
        observed = {"status": 0, "reaction": 0, "material": 0, "erosion": 0}

        def count_read(field, index):
            if field is status:
                observed["status"] += 1
            elif field is reaction:
                observed["reaction"] += 1
            elif field is state.count:
                observed["erosion"] += 1
            elif any(field is flag for flag in strategy._explicit_material_flags):
                observed["material"] += 1
            return getitem(field, index)

        with patch.object(type(status), "__getitem__", count_read):
            if step == 4:
                result = _wall_activation_retry(manager, updater, monkeypatch)
                transfers.append(None)
            else:
                with _erosion_traffic(manager) as observed_transfers:
                    result = _advance(manager)
                transfers.append(dict(observed_transfers))
        assert observed == {
            "status": 2 if step == 4 else 1,
            "reaction": 2 if step in {1, 4} else 1,
            "material": 0,
            "erosion": 1,
        }
        reads.append(observed)
        assert result.time == pytest.approx(target["time"], rel=1e-12, abs=1e-21)
        assert result.dt == pytest.approx(target["dt"], rel=1e-12, abs=1e-21)
        np.testing.assert_array_equal(driver.mech.erosion_state(), target["state"])
        np.testing.assert_array_equal(driver.mech.erosion_new_reasons(), target["reason"])
        errors = {}
        for name, key, scale, assembly in (
            ("Displacement", "u", _SIDE, False),
            ("Velocity", "v", case.speed, False),
            ("Acceleration", "a", case.speed / _DT, False),
            ("Force", "force", _K * _SIDE**2, True),
        ):
            actual = manager.fields.get(name).to_numpy()[:, 2]
            _check(actual, target[key][levels], scale, name, errors, assembly=assembly)
        _check(
            driver.m_kin,
            target["mass"][levels],
            target["mass"].max(),
            "mass",
            errors,
            assembly=True,
        )
        _check(driver.mech.erosion_element_work(), target["work"], _K * _SIDE**3, "work", errors)
        peeq = manager.PEEQ.to_numpy()
        _check(peeq, np.broadcast_to(target["peeq"][:, None], peeq.shape), 1.0, "PEEQ", errors)
        eroded = target["state"] != 0
        if eroded.any():
            stress = manager.Stress.to_numpy()[eroded]
            pressure = np.broadcast_to(
                target["pressure"][eroded, None, None], stress[:, :, :3].shape
            )
            _check(stress[:, :, :3], -pressure, _K, "pressure-only stress", errors)
            np.testing.assert_array_equal(stress[:, :, 3:], 0.0)
        phase_mass = target["phase_mass"][levels]
        phase_pinned = phase_mass == 0.0
        actual_phase_mass = manager.Mass_phi.to_numpy()
        np.testing.assert_array_equal(actual_phase_mass[phase_pinned], 1.0)
        _check(
            actual_phase_mass[~phase_pinned],
            phase_mass[~phase_pinned],
            phase_mass.max(),
            "phase mass",
            errors,
            assembly=True,
        )
        np.testing.assert_array_equal(manager.Phi.to_numpy(), phase_pinned)
        assert contact.active == (target["plane"] is not None)
        np.testing.assert_array_equal(np.unique(levels[contact.nodes]), target["nodes"])
        if contact.active:
            assert contact.wall_plane == pytest.approx(target["plane"], abs=1e-13)
            # Exact touching at gap zero is sensitive to round-off at a turning point.
            gap = contact.gap(manager.Displacement.to_numpy())
            assert np.min(gap) >= -1e-12
            separated = gap > 1e-11
            assert not np.any(contact.touching[separated])
            if target["state"][0] == 2 and np.any(contact.touching):
                touched_steps.append(step)
        if case is _WALL_UNLOADING and step == compression_step:
            stress = manager.Stress.to_numpy()[1, :, 2]
            assert np.max(stress) < 0.0
            _check(stress, target["axial_stress"][1], _K, "live contact stress", errors)
        if case is _WALL_UNLOADING and step == release_step:
            surviving_face = levels[contact.nodes] == 1
            np.testing.assert_array_equal(contact.touching[surviving_face], False)
            assert np.min(gap[surviving_face]) > 1e-9
            outward = manager.Velocity.to_numpy()[contact.nodes[surviving_face], 2]
            assert np.min(outward) > 1.0
            _check(gap[surviving_face], target["gap"][1], _SIDE, "release gap", errors)
            _check(outward, target["v"][1], case.speed, "outward velocity", errors)
            unloading = {
                "compression_step": compression_step,
                "release_check_step": step,
                "minimum_gap": float(np.min(gap[surviving_face])),
                "minimum_outward_velocity": float(np.min(outward)),
            }
        assert ti.lang.impl.get_runtime().prog.get_snode_tree_size() == allocated
        assert tuple(map(id, fields.values())) == field_ids
        errors_by_step.append(errors)
    expected_events = [target for target in expected if target["reason"].any()]
    assert [event["time"] for event in driver.events] == pytest.approx(
        [target["time"] for target in expected_events], rel=1e-12, abs=1e-21
    )
    for event, target in zip(driver.events, expected_events, strict=True):
        assert event["n_distortion"] == np.count_nonzero(target["reason"] == 2)
        assert event["n_inverted"] == np.count_nonzero(target["reason"] == 3)
        assert event["n_eroded"] == np.count_nonzero(target["state"])
    if case is _WALL_UNLOADING:
        assert unloading is not None and touched_steps == expected_touching
        np.testing.assert_array_equal(expected[-1]["state"], [2, 0, 0])
        assert contact.topology_version == 1
    else:
        assert any(target["reason"][1] == 2 for target in expected_events)
        assert contact.topology_version == 2
    assert driver.contact_nodes_added == 12
    assert not np.any(driver.orphans[contact.nodes])
    expected_first = next(step for step, row in enumerate(expected, 1) if row["touching"][1])
    assert touched_steps[0] == expected_first
    assert touched_steps[-1] < case.steps and not np.any(contact.touching)
    energy = driver.energies()
    expected_energy = expected[-1]["energy"]
    energy_errors = {}
    _check(driver.KE0, expected[-1]["initial_ke"], driver.KE0, "KE0", energy_errors)
    for term, value in expected_energy.items():
        _check(energy[term], value, driver.KE0, term, energy_errors)
    assert expected_energy["E_wall"] > 0.0
    assert expected_energy["E_kin_eroded"] != 0.0
    assert abs(energy["balance"]) < 1e-10 * driver.KE0
    np.testing.assert_array_equal(driver.conn, conn)
    evidence = _evidence(owners)
    (tmp_path / "wall_reference.json").write_text(
        json.dumps(
            {
                "inputs": evidence,
                "errors": errors_by_step,
                "reads": reads,
                "energy": energy,
                "expected_energy": expected_energy,
                "energy_errors": energy_errors,
                "touching_steps": touched_steps,
                "unloading": unloading,
                "transfers": transfers,
            },
            indent=2,
        )
        + "\n"
    )


def test_yaml_grouped_spall_erosion_wall_handoff_and_activation_retry(
    tmp_path,
    monkeypatch,
):
    _run_wall_erosion_case(tmp_path, monkeypatch, _WALL_DELETION)


def test_yaml_grouped_spall_erosion_wall_surviving_face_unloads(
    tmp_path,
    monkeypatch,
):
    _run_wall_erosion_case(tmp_path, monkeypatch, _WALL_UNLOADING)


def _assert_wall_terminal_rollback(path, monkeypatch, *, accepted_steps, error_type, message):
    manager = UnifiedSimManager(config_path=path)
    strategy = manager.strategy
    diagnostics = strategy._record_step_diagnostics
    baseline = {}
    accepted = []

    def observe_accepted_state(*, step, result, wrote_output):
        diagnostics(step=step, result=result, wrote_output=wrote_output)
        assert step == len(accepted)
        accepted.append(strategy.step_count)
        assert strategy.step_count == step + 1
        assert strategy.time == pytest.approx((step + 1) * _DT, rel=1e-12, abs=1e-21)
        driver = strategy._erosion
        updater = driver._wall_trial.updater
        assert not updater.released and not updater.contact.active
        baseline.update(
            fields=_trial_arrays(manager),
            host=_erosion_host_observation(driver),
            contact=_wall_trial_observation(updater),
            wall_sim=updater.contact._sim,
            clock=(strategy.step_count, strategy.time, strategy.dt),
            reaction=strategy._reaction_drivers[0].k2[0],
            csv=driver._log_path.read_bytes(),
        )
        assert [row["step"] for row in driver.rows] == accepted
        assert [int(row.split(",", 1)[0]) for row in baseline["csv"].decode().splitlines()[1:]] == (
            accepted
        )

    monkeypatch.setattr(strategy, "_record_step_diagnostics", observe_accepted_state)
    with pytest.raises(error_type, match=message):
        manager.run()
    assert accepted == list(range(1, accepted_steps + 1))
    driver = strategy._erosion
    updater = driver._wall_trial.updater
    _assert_trial_arrays(baseline["fields"], _trial_arrays(manager))
    _assert_erosion_host_observation(baseline["host"], _erosion_host_observation(driver))
    _assert_wall_trial_observation(baseline["contact"], _wall_trial_observation(updater))
    assert updater.contact._sim is baseline["wall_sim"]
    assert (strategy.step_count, strategy.time, strategy.dt) == baseline["clock"]
    assert strategy._reaction_drivers[0].k2[0] == baseline["reaction"]
    assert driver._log_path.read_bytes() == baseline["csv"]


def test_yaml_grouped_spall_erosion_refuses_preactivation_seed_loss(tmp_path, monkeypatch):
    path, *_ = _wall_erosion_input(tmp_path, preactivation=True)
    _assert_wall_terminal_rollback(
        path,
        monkeypatch,
        accepted_steps=2,
        error_type=RuntimeError,
        message="Erosion removes a HEX8 contact seed before wall activation",
    )


def test_yaml_grouped_spall_erosion_refuses_nonplanar_wall_activation(tmp_path, monkeypatch):
    path, _, _, _, levels, _ = _wall_erosion_input(tmp_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    wall = next(
        bc for bc in raw["boundary_conditions"]["dirichlet"] if bc.get("after_ramp") == "contact"
    )
    wall["region"] = "nonplanar_seed"
    seed = np.r_[np.flatnonzero(levels == 0), np.flatnonzero(levels == 1)[0]] + 1
    with Path(raw["mesh"]["file"]).open("a") as handle:
        handle.write("*NSET, NSET=nonplanar_seed\n" + ", ".join(map(str, seed)) + "\n")
    raw["physics"]["damage"]["erosion"].update(
        log_interval=1, min_jacobian=0.5, delete_jacobian=0.1
    )
    raw["solver"]["time"]["total"] = 4 * _DT
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    (tmp_path / "normalized_config.json").write_text(
        SimConfig.model_validate(raw).model_dump_json(indent=2) + "\n"
    )
    _assert_wall_terminal_rollback(
        path,
        monkeypatch,
        accepted_steps=3,
        error_type=ValueError,
        message="needs a finite planar activation seed",
    )


_PARTIAL_OWNERS = (7, 101, 101, 7)
_PARTIAL_FRAMES = (
    (1.0, 1.0, 1.0, 1.0),
    (0.996, 0.998, 0.997, 0.999),
    (1.012, 1.010, 1.009, 1.011),
    (1.020, 1.016, 1.015, 1.018),
    (1.024, 1.018, 1.015, 1.022),
    (1.023, 1.018, 1.015, 1.021),
)


def _partial_spall_input(tmp_path, reverse, *, restart=None):
    def partial(raw):
        raw["physics"]["damage"]["model"] = "auto"
        inactive = next(card for card in raw["materials"] if card["id"] == 101)
        inactive.pop("PF_model")
        if restart is not None:
            raw["restart"] = restart

    return _input(
        tmp_path,
        dual=True,
        dead_load=_TRACTION,
        reverse=reverse,
        frames=_PARTIAL_FRAMES,
        overrides=partial,
        owner_rows=_PARTIAL_OWNERS,
    )


def _check_inactive_phase_rollback(manager, phase_op, node, monkeypatch):
    strategy = manager.strategy
    baseline = _trial_arrays(manager)
    clock = strategy.step_count, strategy.time, strategy.dt
    lagged = strategy._reaction_drivers[0].k2[0]
    assemble = phase_op.assemble_residual
    for field, invalid in product((manager.Force_phi, manager.Phi), (1.0, np.nan, np.inf)):

        def invalid_phase(*args, **kwargs):
            assemble(*args, **kwargs)
            assert field[node] == 0.0
            field[node] = invalid

        with monkeypatch.context() as ctx:
            ctx.setattr(phase_op, "assemble_residual", invalid_phase)
            with pytest.raises(
                RuntimeError, match="invalid explicit phase state or inactive support"
            ):
                strategy._advance()
        _assert_trial_arrays(baseline, _trial_arrays(manager))
        assert (strategy.step_count, strategy.time, strategy.dt) == clock
        assert strategy._reaction_drivers[0].k2[0] == lagged


@pytest.mark.parametrize("reverse", [False, True], ids=["original_order", "reversed_permuted"])
def test_yaml_partial_explicit_spall_keeps_inactive_owner_intact(tmp_path, monkeypatch, reverse):
    path, xyz, conn, owners, levels, displacements = _partial_spall_input(tmp_path, reverse)
    mass, phase_mass, reference = _reference(
        xyz, conn, owners, levels, displacements, dead_load=_TRACTION, active_owners={7}
    )
    supported = levels != 2
    shared = (levels == 1) | (levels == 3)
    np.testing.assert_array_equal(phase_mass > 0.0, supported)
    manager = UnifiedSimManager(config_path=path)
    strategy = manager.strategy
    strategy.initialize()
    phase_op = manager.components.fe_operators["phase_field"]
    mechanical = manager.components.fe_operators["mechanical"]
    assert phase_op.partial_support and len(phase_op._assembly_integrators) == 1
    assert len(mechanical.group_operators) == 2
    assert not manager.fields.has_field("KPF") and manager.Phi is manager.Phi0
    assert manager.fields.phase_support is None
    owner_ids = [manager.config.materials[i].id for i in manager.domain_manager.mat_id_orig]
    assert tuple(owner_ids) == owners
    np.testing.assert_array_equal(
        manager.domain_manager.orig2perm, [0, 2, 3, 1] if reverse else [0, 1, 2, 3]
    )
    errors = {}
    _check(manager.Mass.to_numpy(), mass, mass.max(), "mass", errors, assembly=True)
    _check(
        manager.Mass_phi.to_numpy(),
        phase_mass,
        phase_mass.max(),
        "phase capacity",
        errors,
        assembly=True,
    )
    np.testing.assert_array_equal(manager.Mass_phi.to_numpy()[~supported], 0.0)
    status = strategy._explicit_status
    reaction = strategy._reaction_drivers[0].reaction_max
    getitem = type(status).__getitem__
    ids = tuple(map(id, strategy._grouped_step_snapshot._registry.fields.values()))
    trees = ti.lang.impl.get_runtime().prog.get_snode_tree_size()
    accepted = []
    for step, target in enumerate(reference, 1):
        if step == 5 and reverse:
            assert np.max(manager.Phi.to_numpy()[shared]) > 0.0
            _check_inactive_phase_rollback(
                manager, phase_op, np.flatnonzero(~supported)[0], monkeypatch
            )
        reads = {"status": 0, "reaction": 0, "owner": 0}

        def observe(field, index):
            if field is status:
                reads["status"] += 1
            elif field is reaction:
                reads["reaction"] += 1
            elif any(field is flag for flag in strategy._explicit_material_flags):
                reads["owner"] += 1
            return getitem(field, index)

        with patch.object(type(status), "__getitem__", observe):
            result = _advance(manager)
        assert result.time == pytest.approx(step * _DT, rel=1e-12, abs=1e-21)
        assert reads == {"status": 1, "reaction": 2 if step == 1 else 1, "owner": 0}
        assert tuple(map(id, strategy._grouped_step_snapshot._registry.fields.values())) == ids
        assert ti.lang.impl.get_runtime().prog.get_snode_tree_size() == trees
        phi, residual = manager.Phi.to_numpy(), manager.Force_phi.to_numpy()
        stress, effective = manager.Stress.to_numpy(), manager.Stress_eff.to_numpy()
        np.testing.assert_array_equal(phi[~supported], 0.0)
        np.testing.assert_array_equal(residual[~supported], 0.0)
        np.testing.assert_array_equal(stress[1:3], effective[1:3])
        step_errors = {}
        _check(phi, target["phase"], 1.0, "phase", step_errors)
        _check(
            residual,
            target["phase_residual"],
            _MATERIAL[7][2] * _SIDE**3 / (np.pi * _MATERIAL[7][4]),
            "phase residual",
            step_errors,
            assembly=True,
        )
        _check(stress, target["stress"], _K, "physical stress", step_errors)
        _check(effective, target["effective_stress"], _K, "effective stress", step_errors)
        _check(
            manager.Force.to_numpy(),
            target["mechanical_force"],
            _K * _SIDE**2,
            "force",
            step_errors,
            assembly=True,
        )
        _check(
            manager.PEEQ.to_numpy(),
            np.repeat(target["peeq"][:, None], 8, axis=1),
            0.02,
            "PEEQ",
            step_errors,
        )
        accepted.append({"time": result.time, "reads": reads, "max_abs_error": step_errors})
    assert np.max(phi[shared]) > 0.01 and np.max(target["peeq"][1:3]) > 0.0
    assert np.max(np.abs(stress[[0, 3]] - effective[[0, 3]])) > 1e6
    evidence = _evidence(owner_ids)
    evidence.update(
        unsupported_nodes=np.flatnonzero(~supported).tolist(),
        shared_nodes=np.flatnonzero(shared).tolist(),
        initial_max_abs_error=errors,
        accepted=accepted,
    )
    (tmp_path / "partial_reference.json").write_text(json.dumps(evidence, indent=2) + "\n")


def test_yaml_grouped_spall_erosion_restarts_active_wall_across_reordering(
    tmp_path,
    monkeypatch,
):
    case = _WallCase(500.0, 0.986, 0.94, 225)
    checkpoint_index = 7
    checkpoint_dir = tmp_path / "checkpoints"
    out = tmp_path / "writer" / "out"

    def writer_config(raw):
        raw["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": str(checkpoint_dir)}

    path, _, _, owners, levels, _ = _wall_erosion_input(
        tmp_path / "writer", case, reverse=False, overrides=writer_config
    )
    expected = _wall_erosion_reference(owners, case)
    assert [i for i, row in enumerate(expected, 1) if row["reason"].any()] == [5, 15, 214, 224]
    assert expected[checkpoint_index]["state"].tolist() == [1, 0, 0]
    writer = UnifiedSimManager(config_path=path)
    strategy = writer.strategy
    run_trial = strategy._advance_explicit_trial
    save = strategy._checkpoint_save
    accepted = {}
    injected = False

    def activation_retry():
        nonlocal injected
        result = run_trial()
        if strategy.step_count == 4 and not injected:
            dict(strategy._mech_op.explicit_failure_flags)[101][None] = 1
            injected = True
        return result

    def device_state(current):
        checkpoint = current._checkpoint_mgr
        registry = checkpoint._state_registry(current._checkpoint_fields)
        return checkpoint._collect_arrays(registry)

    def host_state(current):
        driver = current._erosion
        checkpoint = current._checkpoint_mgr._erosion_checkpoint
        return (
            json.loads(json.dumps(checkpoint.snapshot())),
            driver.m_kin.copy(),
            driver.orphans.copy(),
            driver._deleted.copy(),
            current._lumped_mass.copy(),
            current._frozen_dofs.copy(),
            driver._u_prev.copy(),
            driver._v_prev.copy(),
            driver._a_prev.copy(),
            driver._F_prev.copy(),
        )

    def checkpoint_once(index):
        if index != checkpoint_index:
            return
        save(index)
        accepted["device"] = device_state(strategy)
        accepted["host"] = host_state(strategy)
        accepted["k2"] = strategy._reaction_drivers[0].k2[0]
        accepted["time"] = strategy._time
        accepted["dt"] = strategy.dt
        accepted["rows"] = len(strategy._erosion.rows)
        accepted["events"] = len(strategy._erosion.events)

    monkeypatch.setattr(strategy, "_advance_explicit_trial", activation_retry)
    monkeypatch.setattr(strategy, "_checkpoint_save", checkpoint_once)
    writer.run()
    assert injected and strategy.step_count == case.steps
    assert accepted["host"][0]["wall"]["released"]
    uninterrupted = strategy._erosion.energies()
    writer_rows = [row.copy() for row in strategy._erosion.rows]
    original_csv = out / "erosion_log.csv"
    original_bytes = original_csv.read_bytes()
    selected = f"step_{checkpoint_index:08d}"
    path_saved = checkpoint_dir / selected
    np.testing.assert_array_equal(accepted["device"]["mechanical.erosion_latch"], [1, 0, 0])

    invalid_roots = {}
    for error in ("wall", "missing", "row_counter"):
        root = tmp_path / error
        candidate = root / selected
        shutil.copytree(path_saved, candidate)
        metadata_file = candidate / "metadata.json"
        metadata = json.loads(metadata_file.read_bytes())
        if error == "wall":
            nodes = metadata["erosion"]["wall"]["nodes"]
            nodes[1] = nodes[0]
        elif error == "row_counter":
            metadata["erosion"]["steps_since_row"] = -1
        else:
            archive = candidate / "fields.npz"
            with np.load(archive, allow_pickle=False) as data:
                required = {name: data[name] for name in data if name != "erosion_frozen"}
            np.savez_compressed(archive, **required)
            metadata["field_names"] = sorted(required)
            metadata["n_fields"] = len(required)
        metadata_file.write_text(json.dumps(metadata))
        invalid_roots[error] = root

    def reader_config(raw):
        raw["restart"] = {"restart_from": str(checkpoint_dir), "restart_step": checkpoint_index}
        raw["output"]["directory"] = str(out)

    path, *_ = _wall_erosion_input(tmp_path / "reader", case, overrides=reader_config)
    reader = UnifiedSimManager(config_path=path)
    resumed = reader.strategy
    checkpoint = resumed._checkpoint_mgr
    config = checkpoint._config

    def reject_upload(*_args):
        pytest.fail("Malformed wall reached device upload")

    with monkeypatch.context() as ctx:
        ctx.setattr(
            checkpoint,
            "_config",
            config.model_copy(update={"restart_from": str(invalid_roots["wall"])}),
        )
        ctx.setattr(checkpoint, "_upload_state", reject_upload)
        with pytest.raises(ValueError, match="wall state"):
            reader.run()
    failed_driver = resumed._erosion
    assert original_csv.read_bytes() == original_bytes
    assert not list(out.glob("erosion_log.restart-*.csv"))
    load = resumed._checkpoint_load
    advance = resumed._advance_execution_step
    segment = None
    restart_reads = {"reaction": 0, "status": 0}
    step_reads = []
    errors = {}

    def load_and_check():
        nonlocal segment
        checkpoint = resumed._checkpoint_mgr
        owner = resumed._checkpoint_fields
        assert resumed._erosion is not failed_driver
        assert checkpoint._erosion_checkpoint.driver is resumed._erosion
        config = checkpoint._config
        upload = checkpoint._upload_state
        observed_uploads = []

        def observe_upload(*args):
            observed_uploads.append(True)
            return upload(*args)

        with monkeypatch.context() as ctx:
            ctx.setattr(checkpoint, "_upload_state", observe_upload)
            for error, pattern in (
                ("missing", "required fields"),
                ("row_counter", "diagnostic counters"),
            ):
                ctx.setattr(
                    checkpoint,
                    "_config",
                    config.model_copy(update={"restart_from": str(invalid_roots[error])}),
                )
                with pytest.raises(ValueError, match=pattern):
                    checkpoint.load(
                        owner, step=checkpoint_index, controls=resumed._checkpoint_controls()
                    )
                assert not observed_uploads
                assert original_csv.read_bytes() == original_bytes
                assert not list(out.glob("erosion_log.restart-*.csv"))

        reaction = resumed._reaction_drivers[0].reaction_max
        status = resumed._explicit_status
        getitem = type(reaction).__getitem__

        def observe_read(field, index):
            if field is reaction:
                restart_reads["reaction"] += 1
            elif field is status:
                restart_reads["status"] += 1
            return getitem(field, index)

        wall = resumed._erosion._wall_trial.wall
        with (
            patch.object(type(reaction), "__getitem__", observe_read),
            monkeypatch.context() as ctx,
        ):

            def reject_activation(*_args, **_kwargs):
                pytest.fail("Restart reactivated the accepted wall")

            ctx.setattr(wall, "activate", reject_activation)
            result = load()
        assert result == (checkpoint_index, accepted["time"], accepted["dt"])
        assert resumed._sim.dt == accepted["dt"]
        assert restart_reads == {"reaction": 1, "status": 0}
        _assert_trial_arrays(accepted["device"], device_state(resumed))
        actual_host = host_state(resumed)
        assert actual_host[0] == accepted["host"][0]
        for actual, expected_value in zip(actual_host[1:], accepted["host"][1:], strict=True):
            np.testing.assert_array_equal(actual, expected_value)
        assert resumed._reaction_drivers[0].k2[0] == accepted["k2"]
        assert wall._sim is resumed._sim and not resumed._mass_dev_stale
        assert not resumed._frozen_dev_stale
        np.testing.assert_array_equal(reader.domain_manager.orig2perm, [0, 2, 1])
        segment = resumed._erosion._log_path
        assert segment != original_csv and not segment.exists()
        return result

    def observe_continuation(index):
        if not step_reads:
            assert (resumed._time, resumed.step_count) == (accepted["time"], checkpoint_index + 1)
        driver = resumed._erosion
        status = resumed._explicit_status
        reaction = resumed._reaction_drivers[0].reaction_max
        getitem = type(status).__getitem__
        observed = {"status": 0, "reaction": 0, "owner": 0}

        def read(field, item):
            if field is status:
                observed["status"] += 1
            elif field is reaction:
                observed["reaction"] += 1
            elif any(field is flag for flag in resumed._explicit_material_flags):
                observed["owner"] += 1
            return getitem(field, item)

        with patch.object(type(status), "__getitem__", read):
            result = advance(index)
        assert observed == {"status": 1, "reaction": 1, "owner": 0}
        step_reads.append(observed)
        target = expected[index]
        np.testing.assert_array_equal(driver.mech.erosion_state(), target["state"])
        np.testing.assert_array_equal(driver.mech.erosion_new_reasons(), target["reason"])
        step_errors = {}
        for name, key, scale, assembly in (
            ("Displacement", "u", _SIDE, False),
            ("Velocity", "v", case.speed, False),
            ("Acceleration", "a", case.speed / _DT, False),
            ("Force", "force", _K * _SIDE**2, True),
        ):
            actual = reader.fields.get(name).to_numpy()[:, 2]
            _check(actual, target[key][levels], scale, name, step_errors, assembly=assembly)
        _check(driver.m_kin, target["mass"][levels], target["mass"].max(), "mass", step_errors)
        phase_mass = target["phase_mass"][levels]
        pinned = phase_mass == 0.0
        actual_mass = reader.Mass_phi.to_numpy()
        np.testing.assert_array_equal(actual_mass[pinned], 1.0)
        _check(
            actual_mass[~pinned],
            phase_mass[~pinned],
            phase_mass.max(),
            "phase mass",
            step_errors,
            assembly=True,
        )
        np.testing.assert_array_equal(reader.Phi.to_numpy(), pinned)
        pressure_only = target["state"] == 1
        if pressure_only.any():
            stress = reader.Stress.to_numpy()[pressure_only, :, :3]
            expected_pressure = np.broadcast_to(
                target["pressure"][pressure_only, None, None], stress.shape
            )
            _check(stress, -expected_pressure, _K, "pressure", step_errors)
        for name, value in step_errors.items():
            errors[name] = max(errors.get(name, 0.0), value)
        contact = driver._wall_trial.wall
        np.testing.assert_array_equal(np.unique(levels[contact.nodes]), target["nodes"])
        assert contact.wall_plane == pytest.approx(target["plane"], abs=1e-13)
        gap = contact.gap(reader.Displacement.to_numpy())
        assert np.min(gap) >= -1e-12
        assert not np.any(contact.touching[gap > 1e-11])
        assert result.time == pytest.approx(target["time"], rel=1e-12, abs=1e-21)
        return result

    monkeypatch.setattr(resumed, "_checkpoint_load", load_and_check)
    monkeypatch.setattr(resumed, "_advance_execution_step", observe_continuation)
    reader.run()
    assert resumed.step_count == strategy.step_count == case.steps
    assert resumed._time == strategy._time
    actual = resumed._erosion.energies()
    oracle = expected[-1]["energy"]
    for term, expected_value in oracle.items():
        _check(actual[term], expected_value, resumed._erosion.KE0, term, errors)
        _check(
            actual[term], uninterrupted[term], resumed._erosion.KE0, f"uninterrupted {term}", errors
        )
    # A restart keeps only the rows and events after its checkpoint.
    assert resumed._erosion.events == strategy._erosion.events[accepted["events"] :]
    assert original_csv.read_bytes() == original_bytes
    assert list(out.glob("erosion_log.restart-*.csv")) == [segment]
    assert segment is not None and segment.is_file()
    original_lines = original_bytes.decode().splitlines()
    continued_lines = segment.read_text().splitlines()
    assert continued_lines[0] == original_lines[0]
    prior_count = accepted["rows"]
    assert [int(line.split(",")[0]) for line in continued_lines[1:]] == [
        row["step"] for row in writer_rows[prior_count:]
    ]
    assert len(continued_lines) - 1 == len(resumed._erosion.rows)
    evidence = _evidence(owners)
    (tmp_path / "restart_reference.json").write_text(
        json.dumps(
            {
                "writer": evidence,
                "reader_config_sha256": hashlib.sha256(
                    (tmp_path / "reader" / "normalized_config.json").read_bytes()
                ).hexdigest(),
                "restart_reads": restart_reads,
                "step_reads": step_reads,
                "checkpoint_accepted_step": checkpoint_index + 1,
                "old_csv_sha256": hashlib.sha256(original_bytes).hexdigest(),
                "new_csv_sha256": hashlib.sha256(segment.read_bytes()).hexdigest(),
                "errors": errors,
            },
            indent=2,
        )
        + "\n"
    )


def _checkpoint_arrays(manager):
    registry = manager.strategy._checkpoint_mgr._state_registry(manager.fields)
    return {name: field.to_numpy() for name, field in registry.fields.items()}, registry.aliases


def _assert_checkpoint_bytes(actual, expected):
    assert actual.keys() == expected.keys()
    for name, array in actual.items():
        reference = expected[name]
        assert array.shape == reference.shape and array.dtype == reference.dtype, name
        assert array.tobytes() == reference.tobytes(), name


def _check_partial_restart_state(manager, target, phase_mass, supported):
    phi = manager.Phi.to_numpy()
    residual = manager.Force_phi.to_numpy()
    stress = manager.Stress.to_numpy()
    effective = manager.Stress_eff.to_numpy()
    peeq = manager.PEEQ.to_numpy()
    force = manager.Force.to_numpy()
    capacity = manager.Mass_phi.to_numpy()
    np.testing.assert_array_equal(phi[~supported], 0.0)
    np.testing.assert_array_equal(residual[~supported], 0.0)
    np.testing.assert_array_equal(capacity[~supported], 0.0)
    np.testing.assert_array_equal(stress[1:3], effective[1:3])
    errors = {}
    _check(
        manager.Mass_phi.to_numpy(),
        phase_mass,
        phase_mass.max(),
        "phase capacity",
        errors,
        assembly=True,
    )
    _check(phi, target["phase"], 1.0, "phase", errors)
    _check(
        residual,
        target["phase_residual"],
        _MATERIAL[7][2] * _SIDE**3 / (np.pi * _MATERIAL[7][4]),
        "phase residual",
        errors,
        assembly=True,
    )
    _check(stress, target["stress"], _K, "physical stress", errors)
    _check(effective, target["effective_stress"], _K, "effective stress", errors)
    _check(
        manager.Force.to_numpy(),
        target["mechanical_force"],
        _K * _SIDE**2,
        "force",
        errors,
        assembly=True,
    )
    _check(peeq, np.repeat(target["peeq"][:, None], 8, axis=1), 0.02, "PEEQ", errors)
    return {
        "phase": phi,
        "phase residual": residual,
        "physical stress": stress,
        "effective stress": effective,
        "force": force,
        "PEEQ": peeq,
    }, errors


def _reject_partial_archives(reader, checkpoint, tmp_path, inactive_node, monkeypatch):
    meta_path = checkpoint / "metadata.json"
    array_path = checkpoint / "fields.npz"
    with np.load(array_path, allow_pickle=False) as archive:
        original = {name: archive[name] for name in archive.files}
    strategy = reader.strategy
    driver = strategy._reaction_drivers[0]
    original_state, _ = _checkpoint_arrays(reader)
    controls = strategy._checkpoint_controls()
    clock = strategy.step_count, strategy.time, strategy.dt
    lagged = driver.k2[0]

    def unexpected_upload(*args):
        pytest.fail("Invalid partial phase checkpoint reached state upload")

    def reject(case, metadata, arrays, message):
        path = tmp_path / case / checkpoint.name
        path.mkdir(parents=True)
        (path / meta_path.name).write_text(json.dumps(metadata) + "\n")
        np.savez_compressed(path / array_path.name, **arrays)
        with monkeypatch.context() as guard:
            guard.setattr(reader.config.restart, "restart_from", path.parent)
            guard.setattr(strategy._checkpoint_mgr, "_upload_state", unexpected_upload)
            with pytest.raises(ValueError, match=message):
                strategy._checkpoint_load()
        _assert_checkpoint_bytes(_checkpoint_arrays(reader)[0], original_state)
        assert strategy._checkpoint_controls() == controls
        assert (strategy.step_count, strategy.time, strategy.dt) == clock
        assert driver.k2[0] == lagged

    metadata = json.loads(meta_path.read_bytes())
    arrays = {name: value for name, value in original.items() if name != "PF_Reaction_Max"}
    metadata["field_names"].remove("PF_Reaction_Max")
    metadata["n_fields"] -= 1
    del metadata["field_schema"]["PF_Reaction_Max"]
    reject("missing_reaction", metadata, arrays, "Checkpoint field schema")

    support = strategy._checkpoint_mgr._layout.identity["explicit_spall_support"]
    for field in ("original_node_ids", "original_element_ids"):
        metadata = json.loads(meta_path.read_bytes())
        # A shortened list (the form older checkpoints stored) must not match.
        metadata["identity"]["explicit_spall_support"][field] = support[field][:-1]
        reject(
            f"changed_{field}",
            metadata,
            original,
            "Checkpoint layout mismatch for explicit_spall_support",
        )

    for case, invalid in (("zero", 0.0), ("negative", -1.0), ("nan", np.nan), ("infinite", np.inf)):
        metadata = json.loads(meta_path.read_bytes())
        active_node = support["original_node_ids"][0]
        altered = original["Mass_phi"].copy()
        altered[active_node] = invalid
        reject(
            f"active_capacity_{case}",
            metadata,
            {**original, "Mass_phi": altered},
            "Checkpoint Mass_phi must be positive and finite",
        )

    for field in ("Phi", "Force_phi", "PF_Reaction_Max", "Stress"):
        for case, invalid in (("nan", np.nan), ("infinite", np.inf)):
            metadata = json.loads(meta_path.read_bytes())
            altered = original[field].copy()
            index = active_node if field in ("Phi", "Force_phi") else 0
            altered[index] = invalid
            reject(
                f"nonfinite_{field}_{case}",
                metadata,
                {**original, field: altered},
                f"Checkpoint {field} must contain finite state",
            )

    for case, field, index, invalid, message in (
        ("negative_phase", "Phi", active_node, -0.01, r"Checkpoint Phi must lie in \[0, 1\]"),
        ("excess_phase", "Phi", active_node, 1.01, r"Checkpoint Phi must lie in \[0, 1\]"),
        ("negative_reaction", "PF_Reaction_Max", 0, -1.0, "must be nonnegative"),
    ):
        metadata = json.loads(meta_path.read_bytes())
        altered = original[field].copy()
        altered[index] = invalid
        reject(case, metadata, {**original, field: altered}, message)

    for field, invalid in (("Phi", np.nan), ("Force_phi", np.inf), ("Mass_phi", 1.0)):
        metadata = json.loads(meta_path.read_bytes())
        altered = original[field].copy()
        altered[inactive_node] = invalid
        reject(
            f"inactive_{field}",
            metadata,
            {**original, field: altered},
            f"Checkpoint {field} must be zero",
        )


@pytest.mark.parametrize("reverse", [False, True], ids=["original_order", "reversed_permuted"])
@pytest.mark.slow
def test_yaml_partial_explicit_spall_restarts_across_reordering(tmp_path, monkeypatch, reverse):
    archive = tmp_path / "checkpoints"
    checkpoint_step = 2
    path, xyz, conn, owners, levels, displacements = _partial_spall_input(
        tmp_path / "writer",
        reverse,
        restart={"checkpoint_frequency": 1, "checkpoint_directory": str(archive), "keep_last": 5},
    )
    _, phase_mass, reference = _reference(
        xyz, conn, owners, levels, displacements, dead_load=_TRACTION, active_owners={7}
    )
    supported = levels != 2
    shared = (levels == 1) | (levels == 3)
    np.testing.assert_array_equal(phase_mass > 0.0, supported)
    writer = UnifiedSimManager(config_path=path)
    writer_strategy = writer.strategy
    saved = {}
    writer_steps = {}
    original_save = writer_strategy._checkpoint_save
    writer_advance = writer_strategy._advance_execution_step

    def capture_save(step):
        if step == checkpoint_step:
            saved["arrays"], saved["aliases"] = _checkpoint_arrays(writer)
            saved["controls"] = writer_strategy._checkpoint_controls()
            saved["time_dt"] = writer_strategy.time, writer_strategy.dt
            saved["lagged_reaction"] = writer_strategy._reaction_drivers[0].k2[0]
        original_save(step)

    def capture_writer_advance(step):
        result = writer_advance(step)
        assert result.converged
        state, errors = _check_partial_restart_state(writer, reference[step], phase_mass, supported)
        writer_steps[step] = (result.time, result.dt, state, errors)
        return result

    with monkeypatch.context() as observer:
        observer.setattr(writer_strategy, "_checkpoint_save", capture_save)
        observer.setattr(writer_strategy, "_advance_execution_step", capture_writer_advance)
        writer.run()
    assert tuple(writer_steps) == tuple(range(len(reference)))
    checkpoint = archive / f"step_{checkpoint_step:08d}"
    assert not (archive / "step_00000000").exists()
    metadata = json.loads((checkpoint / "metadata.json").read_bytes())
    assert metadata["identity"]["storage"] == "global-original"
    from tifem.Sim_managers.strategies.checkpoint import identity_array_digest

    assert metadata["identity"]["explicit_spall_support"] == {
        "original_node_ids": identity_array_digest(np.flatnonzero(supported)),
        "original_element_ids": identity_array_digest([0, 3]),
    }
    assert metadata["identity"]["material_ids"] == identity_array_digest(list(owners))
    assert (metadata["step"], metadata["time"], metadata["dt"]) == (
        checkpoint_step,
        *saved["time_dt"],
    )
    assert metadata["controls"] == saved["controls"]
    assert metadata["aliases"] == saved["aliases"]
    with np.load(checkpoint / "fields.npz", allow_pickle=False) as arrays:
        original = {name: arrays[name] for name in arrays.files}
    _assert_checkpoint_bytes(original, saved["arrays"])
    assert original["PF_Reaction_Max"][0] > 0.0
    assert np.max(original["Phi"][shared]) > 0.0

    path, *_ = _partial_spall_input(
        tmp_path / "reader",
        not reverse,
        restart={"restart_from": str(archive), "restart_step": checkpoint_step},
    )
    reader = UnifiedSimManager(config_path=path)
    assert writer.config.materials[0].id != reader.config.materials[0].id
    for manager, is_permuted in ((writer, reverse), (reader, not reverse)):
        assert [manager.config.materials[i].id for i in manager.domain_manager.mat_id_orig] == list(
            owners
        )
        np.testing.assert_array_equal(
            manager.domain_manager.orig2perm, [0, 2, 3, 1] if is_permuted else [0, 1, 2, 3]
        )
    reader_strategy = reader.strategy
    original_load = reader_strategy._checkpoint_load
    reader_advance = reader_strategy._advance_execution_step
    reader_steps = {}

    def check_load():
        driver = reader_strategy._reaction_drivers[0]
        reaction = driver.reaction_max
        getitem = type(reaction).__getitem__
        reads = []

        def count_read(field, index):
            if field is reaction:
                reads.append(index)
            return getitem(field, index)

        with patch.object(type(reaction), "__getitem__", count_read):
            result = original_load()
        assert len(reads) == 1
        assert result == (checkpoint_step, *saved["time_dt"])
        restored, aliases = _checkpoint_arrays(reader)
        assert aliases == saved["aliases"] and reader.Phi is reader.Phi0
        _assert_checkpoint_bytes(restored, original)
        assert reader_strategy._checkpoint_controls() == saved["controls"]
        assert driver.k2[0] == saved["lagged_reaction"]
        return result

    def capture_reader_advance(step):
        result = reader_advance(step)
        assert result.converged
        state, errors = _check_partial_restart_state(reader, reference[step], phase_mass, supported)
        assert (result.time, result.dt) == writer_steps[step][:2]
        for name, scale in (
            ("phase", 1.0),
            ("phase residual", _MATERIAL[7][2] * _SIDE**3 / (np.pi * _MATERIAL[7][4])),
            ("physical stress", _K),
            ("effective stress", _K),
            ("force", _K * _SIDE**2),
            ("PEEQ", 0.02),
        ):
            _check(
                state[name],
                writer_steps[step][2][name],
                scale,
                f"continued {name}",
                errors,
                assembly=name in {"phase residual", "force"},
            )
        reader_steps[step] = errors
        return result

    with monkeypatch.context() as observer:
        observer.setattr(reader_strategy, "_checkpoint_load", check_load)
        observer.setattr(reader_strategy, "_advance_execution_step", capture_reader_advance)
        reader.run()
    assert tuple(reader_steps) == tuple(range(checkpoint_step + 1, len(reference)))
    assert np.max(reader.Phi.to_numpy()[shared]) > 0.01
    assert np.max(reader.PEEQ.to_numpy()[1:3]) > 0.0
    _reject_partial_archives(
        reader, checkpoint, tmp_path, np.flatnonzero(~supported)[0], monkeypatch
    )

    evidence = {
        "writer": _evidence(owners),
        "reader": _evidence(owners),
        "checkpoint_identity": metadata["identity"],
        "checkpoint_archive_sha256": hashlib.sha256(
            (checkpoint / "fields.npz").read_bytes()
        ).hexdigest(),
        "checkpoint_metadata_sha256": hashlib.sha256(
            (checkpoint / "metadata.json").read_bytes()
        ).hexdigest(),
        "checkpoint_step_time_dt": [metadata["step"], metadata["time"], metadata["dt"]],
        "registered_fields": sorted(original),
        "aliases": metadata["aliases"],
        "controls": metadata["controls"],
        "raw_reaction": float(original["PF_Reaction_Max"][0]),
        "resumed_errors": reader_steps,
    }
    (tmp_path / "partial_restart_reference.json").write_text(json.dumps(evidence, indent=2) + "\n")


def _grouped_erosion_checkpoint_snapshot(strategy):
    checkpoint = strategy._checkpoint_mgr
    registry = checkpoint._state_registry(strategy._checkpoint_fields)
    driver = strategy._erosion
    return (
        checkpoint._collect_arrays(registry),
        json.loads(json.dumps(checkpoint._erosion_checkpoint.snapshot())),
        {
            "physical_mass": driver.m_kin.copy(),
            "mechanical_orphans": driver.orphans.copy(),
            "deleted": driver._deleted.copy(),
            "solver_mass": strategy._lumped_mass.copy(),
            "solver_frozen": strategy._frozen_dofs.copy(),
            **{
                name: getattr(driver, name).copy()
                for name in ("_u_prev", "_v_prev", "_a_prev", "_F_prev", "_R_prev")
            },
        },
        strategy._checkpoint_controls(),
        strategy._reaction_drivers[0].k2[0],
    )


def _observe_restart_activation_retry(strategy, monkeypatch):
    run = strategy._advance_explicit_trial
    attempts = []

    def observed():
        result = run()
        if strategy.step_count == 4:
            attempts.append(strategy.dt)
            if len(attempts) == 1:
                dict(strategy._mech_op.explicit_failure_flags)[101][None] = 1
        return result

    monkeypatch.setattr(strategy, "_advance_explicit_trial", observed)
    return attempts


def _check_short_erosion_restart_step(manager, expected, levels, wall, errors):
    driver = manager.strategy._erosion
    if wall:
        state, reason = expected["state"], expected["reason"]
        mass = expected["mass"][levels]
        phase_mass = expected["phase_mass"][levels]
        current = driver._wall_trial.wall
        assert current.active == (expected["plane"] is not None)
        np.testing.assert_array_equal(np.unique(levels[current.nodes]), expected["nodes"])
        if current.active:
            assert current.wall_plane == pytest.approx(expected["plane"], abs=1e-13)
            gap = current.gap(manager.Displacement.to_numpy())
            assert np.min(gap) >= -1e-12
            assert not np.any(current.touching[gap > 1e-11])
        for field, key, scale, assembly in (
            ("Displacement", "u", _SIDE, False),
            ("Velocity", "v", 500.0, False),
            ("Acceleration", "a", 500.0 / _DT, False),
            ("Force", "force", _K * _SIDE**2, True),
        ):
            _check(
                manager.fields.get(field).to_numpy()[:, 2],
                expected[key][levels],
                scale,
                field,
                errors,
                assembly=assembly,
            )
        pressure = state == 1
        if pressure.any():
            actual = manager.Stress.to_numpy()[pressure, :, :3]
            target = np.broadcast_to(expected["pressure"][pressure, None, None], actual.shape)
            _check(actual, -target, _K, "pressure-only stress", errors)
    else:
        state, reason = [expected["state"], 0, 0], [expected["reason"], 0, 0]
        mass, phase_mass = expected["mass"], expected["phase_mass"]
        for field, key, scale, assembly in (
            ("Displacement", "displacement", _SIDE, False),
            ("Force", "force", _K * _SIDE**2, True),
            ("Stress", "stress", _K, False),
            ("Stress_eff", "effective", _K, False),
        ):
            _check(
                manager.fields.get(field).to_numpy(),
                expected[key],
                scale,
                field,
                errors,
                assembly=assembly,
            )
    np.testing.assert_array_equal(driver.mech.erosion_state(), state)
    np.testing.assert_array_equal(driver.mech.erosion_new_reasons(), reason)
    _check(driver.m_kin, mass, mass.max(), "mass", errors, assembly=True)
    _check(driver.mech.erosion_element_work(), expected["work"], _K * _SIDE**3, "work", errors)
    pinned = phase_mass == 0.0
    actual = manager.Mass_phi.to_numpy()
    np.testing.assert_array_equal(actual[pinned], 1.0)
    np.testing.assert_array_equal(manager.Phi.to_numpy(), pinned)
    _check(
        actual[~pinned],
        phase_mass[~pinned],
        phase_mass.max(),
        "phase mass",
        errors,
        assembly=True,
    )


@pytest.mark.parametrize("wall", [False, True], ids=["delete_no_wall", "before_wall_activation"])
def test_yaml_grouped_spall_erosion_restarts_before_transition(tmp_path, monkeypatch, wall):
    checkpoint_index = 1
    checkpoints = tmp_path / "checkpoints"
    out = tmp_path / "writer" / "out"
    stretches = (1.0, 1.0, *_EROSION_J)
    wall_case = _WallCase(500.0, 0.986, 0.94, 16)

    def config(raw, reverse):
        raw["output"].update(directory=str(out), frequency=1000)
        raw["restart"] = (
            {"restart_from": str(checkpoints), "restart_step": checkpoint_index}
            if reverse
            else {"checkpoint_frequency": 1, "checkpoint_directory": str(checkpoints)}
        )

    def inputs(folder, reverse):
        def customize(raw):
            config(raw, reverse)

        if wall:
            return _wall_erosion_input(folder, wall_case, reverse=reverse, overrides=customize)
        return _erosion_input(
            folder,
            mode="delete",
            dual=True,
            reverse=reverse,
            stretches=stretches,
            overrides=customize,
        )

    path, xyz, conn, owners, levels, _ = inputs(tmp_path / "writer", False)
    if wall:
        expected = _wall_erosion_reference(owners, wall_case)
        assert [step for step, row in enumerate(expected, 1) if row["reason"].any()] == [5, 15]
    else:
        expected = _erosion_reference(xyz, conn, owners, levels, False, stretches)
        assert [step for step, row in enumerate(expected, 1) if row["reason"]] == [3]

    writer = UnifiedSimManager(config_path=path)
    strategy = writer.strategy
    writer_attempts = _observe_restart_activation_retry(strategy, monkeypatch) if wall else []
    save = strategy._checkpoint_save
    accepted = {}

    def save_once(index):
        if index == checkpoint_index:
            save(index)
            accepted["snapshot"] = _grouped_erosion_checkpoint_snapshot(strategy)
            accepted["time"] = strategy._time
            accepted["dt"] = strategy.dt
            accepted["rows"] = len(strategy._erosion.rows)
            accepted["events"] = len(strategy._erosion.events)

    monkeypatch.setattr(strategy, "_checkpoint_save", save_once)
    writer.run()
    assert strategy.step_count == len(expected)
    if wall:
        assert writer_attempts == pytest.approx([_DT, _DT / 2], rel=1e-12, abs=1e-21)
    fields, host, mirrors, controls, cache = accepted["snapshot"]
    np.testing.assert_array_equal(fields["mechanical.erosion_latch"], 0)
    if wall:
        assert not host["wall"]["armed"] and not host["wall"]["released"]
        assert host["wall"]["wall_plane"] is None and host["wall"]["wall"] is None
    else:
        assert host["wall"] is None
    old_csv = out / "erosion_log.csv"
    old_bytes = old_csv.read_bytes()
    prior_rows = accepted["rows"]
    uninterrupted = strategy._erosion.energies()

    path, *_ = inputs(tmp_path / "reader", True)
    reader = UnifiedSimManager(config_path=path)
    resumed = reader.strategy
    reader_attempts = _observe_restart_activation_retry(resumed, monkeypatch) if wall else []
    load = resumed._checkpoint_load
    advance = resumed._advance_execution_step
    restart_reads = {"reaction": 0, "status": 0}
    step_reads = []
    activation_times = []
    errors = {}

    def load_checked():
        status = resumed._explicit_status
        reaction = resumed._reaction_drivers[0].reaction_max
        getitem = type(status).__getitem__
        update = resumed._update_bcs

        def forbid_replay(*_args, **_kwargs):
            pytest.fail("Checkpoint re-evaluated the prescribed motion or wall ramp")

        def read(field, item):
            if field is reaction:
                restart_reads["reaction"] += 1
            elif field is status:
                restart_reads["status"] += 1
            return getitem(field, item)

        with monkeypatch.context() as ctx, patch.object(type(status), "__getitem__", read):
            ctx.setattr(resumed, "_update_bcs", forbid_replay)
            result = load()
        assert resumed._update_bcs == update
        assert result == (checkpoint_index, accepted["time"], accepted["dt"])
        assert restart_reads == {"reaction": 1, "status": 0}
        restored_fields, restored_host, restored_mirrors, restored_controls, restored_cache = (
            _grouped_erosion_checkpoint_snapshot(resumed)
        )
        _assert_trial_arrays(fields, restored_fields)
        _assert_trial_arrays(mirrors, restored_mirrors)
        assert (restored_host, restored_controls, restored_cache) == (host, controls, cache)
        np.testing.assert_array_equal(reader.domain_manager.orig2perm, [0, 2, 1])
        assert old_csv.read_bytes() == old_bytes
        assert not list(out.glob("erosion_log.restart-*.csv"))
        if wall:
            contact = resumed._erosion._wall_trial.wall
            activate = contact.activate
            assert not contact.active and contact._sim is None

            def activation(*args, **kwargs):
                activation_times.append(resumed._time)
                return activate(*args, **kwargs)

            monkeypatch.setattr(contact, "activate", activation)
        return result

    def observe_step(index):
        if not step_reads:
            assert (resumed._time, resumed.step_count) == (accepted["time"], checkpoint_index + 1)
        status = resumed._explicit_status
        reaction = resumed._reaction_drivers[0].reaction_max
        getitem = type(status).__getitem__
        reads = {"status": 0, "reaction": 0, "owner": 0}

        def read(field, item):
            if field is status:
                reads["status"] += 1
            elif field is reaction:
                reads["reaction"] += 1
            elif any(field is flag for flag in resumed._explicit_material_flags):
                reads["owner"] += 1
            return getitem(field, item)

        with patch.object(type(status), "__getitem__", read):
            result = advance(index)
        attempts = 2 if wall and index == 3 else 1
        assert reads == {"status": attempts, "reaction": attempts, "owner": 0}
        step_reads.append(reads)
        row = expected[index]
        expected_time = row["time"] if wall else (index + 1) * _DT
        assert result.time == pytest.approx(expected_time, rel=1e-12, abs=1e-21)
        step_errors = {}
        _check_short_erosion_restart_step(reader, row, levels, wall, step_errors)
        for name, value in step_errors.items():
            errors[name] = max(value, errors.get(name, 0.0))
        return result

    monkeypatch.setattr(resumed, "_checkpoint_load", load_checked)
    monkeypatch.setattr(resumed, "_advance_execution_step", observe_step)
    reader.run()
    assert resumed.step_count == strategy.step_count == len(expected)
    assert resumed._time == strategy._time
    if wall:
        assert reader_attempts == pytest.approx(writer_attempts, rel=1e-12, abs=1e-21)
        assert activation_times == pytest.approx([_WALL_RAMP_END] * 2, rel=1e-12, abs=1e-21)
        reference_energy = expected[-1]["energy"]
    else:
        assert resumed._erosion._wall_trial is None
        work = expected[-1]["work"]
        reference_energy = {"E_int_eroded": work[0], "E_int_live": sum(work[1:])}
    energy = resumed._erosion.energies()
    scale = resumed._erosion.KE0 if wall else _K * _SIDE**3
    for name, target in reference_energy.items():
        _check(energy[name], target, scale, name, errors)
    for name, target in uninterrupted.items():
        _check(energy[name], target, scale, f"uninterrupted {name}", errors)
    assert resumed._erosion.events == strategy._erosion.events[accepted["events"] :]
    assert old_csv.read_bytes() == old_bytes
    segment = out / "erosion_log.restart-step-00000002.csv"
    rows = segment.read_text().splitlines()
    assert rows[0] == old_bytes.decode().splitlines()[0]
    assert [int(line.split(",")[0]) for line in rows[1:]] == [
        row["step"] for row in strategy._erosion.rows[prior_rows:]
    ]
    evidence = _evidence(owners)
    (tmp_path / "restart_reference.json").write_text(
        json.dumps(
            {
                "writer": evidence,
                "reader_config_sha256": hashlib.sha256(
                    (tmp_path / "reader" / "normalized_config.json").read_bytes()
                ).hexdigest(),
                "checkpoint_accepted_step": 2,
                "old_csv_sha256": hashlib.sha256(old_bytes).hexdigest(),
                "new_csv_sha256": hashlib.sha256(segment.read_bytes()).hexdigest(),
                "restart_reads": restart_reads,
                "step_reads": step_reads,
                "activation_times": activation_times,
                "errors": errors,
            },
            indent=2,
        )
        + "\n"
    )
