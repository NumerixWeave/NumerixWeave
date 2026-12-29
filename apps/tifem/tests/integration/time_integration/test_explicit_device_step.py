"""The explicit TL phase-field step runs on the device, bitwise equal to the numpy fallback.

Route: total-Lagrangian ``explicit_dynamic`` + coupled phase field with the forward-Euler sweep
(``ExplicitForwardEulerPFFStrategy`` over ``MechanicalVPFIntegrator``), Johnson-Cook + EOS,
a fixed face (displacement BC rates) and a pulled face (velocity BC). Checks: no per-node or
per-element field crosses to the host during a step with output off; the device central
difference, BC rates and state swap reproduce the numpy fallback bit for bit; the route
allocates none of the fields it never reads; its in-place archives (``Velocity0``,
``Stress_eff0``, ``Phi0(_shear)`` aliasing their current fields) and the dropped ``dPhi(_shear)``
reproduce the separately archived route bit for bit; a NaN in a damage drive or in the internal
force stops the step instead of passing as "no damage growth".
"""

from __future__ import annotations

import gc
import os
from typing import Any

import numpy as np
import pytest
from _helpers.tiny_hex8_mesh import hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_DT = 2.0e-10
_N_STEPS = 4


@pytest.fixture(scope="module", autouse=True)
def _fresh_taichi_after_module():
    """Collect this module's managers, then hand the next module a fresh runtime.

    A later module's bare ``ti.reset()`` would otherwise free fields that this module's cyclic
    garbage still finalises into (see lesson L507).
    """
    yield
    import taichi as ti

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)


def _raw(tmp_path, *, moving_fixed_face: bool = False) -> dict[str, Any]:
    """The route's config; ``moving_fixed_face`` drives the fixed face by a cosine ramp."""
    pf_params = {
        "asb": {
            "model": "canonical",
            "Gc": 7600.0,
            "ell": 1.0e-4,
            "xi": 0.0,
            "m": 2.0,
            "a1": 0.8,
            "a2": -0.5,
            "a3": 0.0,
            "c_alpha": 2.0,
            "kappa": 0.0,
            "eta_d": 0.0,
            "drive": {"elastic": True, "plastic": True, "plastic_work": "full"},
        },
        "spall": {
            "model": "zhang_spall_pfczm",
            "Gf": 1000.0,
            "ft": 2.0e9,
            "b": 1.0e-4,
            "volumetric_tangent": "eos",
            "kappa": 0.0,
            "eta_d": 0.0,
            "drive": {"elastic": True, "eos_energy": "full"},
        },
    }
    material = {
        "id": 0,
        "regions": [0],
        "type": "JohnsonCook",
        "Physical": {"rho": 7900.0, "cp": 500.0, "taylor_quinney": 0.9},
        "Elastic": {"E": 187.43e9, "nu": 0.3107},
        "Plastic": {
            "A": 0.1e9,
            "B": 1.072e9,
            "n": 0.34,
            "C": 0.05,
            "edot0": 1.0,
            "m": 1.0,
            "T_ref": 293.0,
            "T_melt": 1.0e12,
        },
        "EOS": {"eos_type": "Gruneisen", "C0": 4570.0, "S1": 1.48, "gamma0": 1.75, "a": 0.0},
        "PF_model": {"pf_type": "coupled", "params": pf_params},
    }
    return {
        "name": "explicit_device_step",
        # the spall card is below the PF-CZM onset-convexity floor for its l_ch
        "allow_pfczm_nonconvex_onset": True,
        "mesh": {"file": "unused.inp", "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "explicit_dynamic",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "coupled",
                "pf_coupling": "coupled",
                "solver_approach": "explicit",
                "pf_viscosity": 5.0e-9,
                "pf_viscosity_asb": 1.0e-8,
            },
        },
        "materials": [material],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "fixed",
                    "components": ["x", "y", "z"],
                    # nonlinear in t, so the BC rates' acceleration is nonzero every step
                    "value": (
                        {
                            "type": "cosine_ramp",
                            "start": 0.0,
                            "end": -2.0e-7,
                            "t_start": 0.0,
                            "t_end": 1.0e-8,
                        }
                        if moving_fixed_face
                        else 0.0
                    ),
                },
                {"field": "velocity", "region": "pulled", "components": ["x"], "value": 50.0},
            ]
        },
        "solver": {
            "time": {
                "total": 1.0e-6,
                "dt": _DT,
                "n_steps": _N_STEPS,
                "integrator": {"type": "central_difference"},
            },
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {
            "directory": str(tmp_path / "out"),
            "mode": "step_count",
            "frequency": 10**9,
            "fields": [],
        },
        "optimization": {"ti_type": "f64"},
    }


def _manager(
    tmp_path,
    *,
    separate_archives: bool = False,
    moving_fixed_face: bool = False,
    spall_only: bool = False,
    subcycling: bool = False,
) -> Any:
    """The route's manager.

    ``separate_archives`` allocates its step archives and ``dPhi``; ``spall_only`` drops the
    shear damage; ``subcycling`` advances the damage in sub-sweeps.
    """
    import dataclasses

    import taichi as ti

    import tifem.Sim_managers.allocation.field_allocator as allocator_mod
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    # Free the previous program's cyclic garbage before the reset (see lesson L507).
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    mesh = hex8_box((4, 2, 2), (4.0e-4, 2.0e-4, 2.0e-4), {"fixed": "x-", "pulled": "x+"})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MeshFactory, "create", staticmethod(lambda _c: mesh))
        if separate_archives:
            route_of = allocator_mod.allocation_route
            mp.setattr(
                allocator_mod,
                "allocation_route",
                lambda c: dataclasses.replace(route_of(c), step_archive=True, pf_increment=True),
            )
        raw = _raw(tmp_path, moving_fixed_face=moving_fixed_face)
        if spall_only:
            damage = raw["physics"]["damage"]
            damage["pf_type"] = "spall"
            del damage["pf_coupling"], damage["pf_viscosity_asb"]
            params = raw["materials"][0]["PF_model"]["params"]["spall"]
            raw["materials"][0]["PF_model"] = {"pf_type": "spall", "params": params}
        if subcycling:
            raw["solver"]["time"]["damage_subcycling"] = {"enabled": True}
        manager = UnifiedSimManager(config=SimConfig(**raw))
    return manager


def _run(manager, n_steps: int) -> None:
    strategy = manager.strategy
    for _ in range(n_steps):
        strategy._step_count += 1
        result = strategy._step()
        strategy._time = result.time


def _state(manager) -> dict[str, np.ndarray]:
    return {name: f.to_numpy() for name, f in sorted(manager.fields._fields.items())}


def test_route_allocates_no_dead_fields(tmp_path):
    manager = _manager(tmp_path)
    allocated = set(manager.fields.field_names)
    dead = {
        "Ktangent",
        "GlobalDiag",
        "dU",
        "KPF",
        "KPF_shear",
        "PF_GlobalDiag",
        "PF_GlobalDiag_shear",
        "Stress0",
        "Strain0",
        "EPrate",
        "material",
        "dPhi",
        "dPhi_shear",
    }
    in_place = {
        "Velocity0": "Velocity",
        "Stress_eff0": "Stress_eff",
        "Phi0": "Phi",
        "Phi0_shear": "Phi_shear",
    }
    assert not (allocated & (dead | set(in_place)))
    assert {"Stress_eff", "Phi_shear", "Velocity", "Mass_phi"} <= allocated
    assert manager.fields.aliases == in_place
    for old, current in in_place.items():
        assert getattr(manager, old) is getattr(manager, current)
    assert manager.strategy.components.solvers.linear is None


def test_step_has_no_host_round_trip_of_a_mesh_field(tmp_path):
    """No ``to_numpy`` / ``from_numpy`` of a per-node or per-element field inside a step."""
    from taichi.lang.field import ScalarField
    from taichi.lang.matrix import MatrixField

    manager = _manager(tmp_path)
    strategy = manager.strategy
    strategy.initialize()
    _run(manager, 1)  # JIT and the first-step allocations (BC snapshots, device mass)

    sizes = {int(manager.Nnodes), int(manager.NELM)}
    calls: list[str] = []

    def _spy(original, name):
        def wrapper(self, *args, **kwargs):
            shape = tuple(getattr(self, "shape", ()) or ())
            if shape and shape[0] in sizes:
                calls.append(f"{name}{shape}")
            return original(self, *args, **kwargs)

        return wrapper

    with pytest.MonkeyPatch.context() as mp:
        for cls in (ScalarField, MatrixField):
            for name in ("to_numpy", "from_numpy"):
                mp.setattr(cls, name, _spy(getattr(cls, name), name))
        manager.Velocity.to_numpy()  # the spy sees a nodal transfer
        assert calls == [f"to_numpy({manager.Nnodes},)"]
        calls.clear()
        _run(manager, _N_STEPS - 1)
    assert calls == []


# Relative tolerance of the device-step parity checks on a GPU backend. On the CPU (one
# thread for the digests, any count here: the scatter is per-node) the comparisons are
# bitwise. On CUDA two routes cannot be bitwise equal: LLVM contracts mul-adds despite
# fast_math=False (lesson L504) and the atomic force scatter has no fixed order. An A100
# run measured ~1e-16 relative between the device step and the numpy fallback and up to
# 8.5e-12 between in-place and separate archives; 1e-10 of each field's largest entry
# separates that from a wrong formula (owner decision D42).
_GPU_RTOL = 1.0e-10


def _assert_same(actual: np.ndarray, desired: np.ndarray, name: str) -> None:
    """Bitwise on the CPU; within ``_GPU_RTOL`` of the field's largest entry on a GPU."""
    import taichi as ti

    arch = ti.lang.impl.current_cfg().arch
    if arch in (ti.x64, ti.arm64):
        np.testing.assert_array_equal(actual, desired, err_msg=name)
        return
    scale = float(np.max(np.abs(desired))) if desired.size else 0.0
    np.testing.assert_allclose(
        actual, desired, rtol=_GPU_RTOL, atol=_GPU_RTOL * scale, err_msg=name
    )


def test_device_step_matches_numpy_fallback_bitwise(bit_identity_env, tmp_path):
    """Device predictor / corrector / BC rates / swap == the numpy fallback, every field.

    Bitwise on the CPU, within ``_GPU_RTOL`` on a GPU (see ``_assert_same``).
    """
    import tifem.Sim_managers.strategies.base as base_mod

    manager = _manager(tmp_path)
    manager.strategy.initialize()
    _run(manager, _N_STEPS)
    device = _state(manager)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(base_mod, "DEVICE_STATE_OPS", False)
        manager = _manager(tmp_path)
        manager.strategy.initialize()
        _run(manager, _N_STEPS)
        host = _state(manager)

    assert device.keys() == host.keys()
    for name in device:
        _assert_same(device[name], host[name], name)
    assert np.any(device["Displacement"] != 0.0)


@pytest.mark.parametrize("device", [True, False], ids=["device", "numpy"])
def test_in_place_archives_match_separate_archives_bitwise(bit_identity_env, tmp_path, device):
    """In-place ``Velocity0`` / ``Stress_eff0`` / ``Phi0(_shear)`` and no ``dPhi`` == separate copies.

    The ramped "fixed" face exercises the displacement-BC rates ``a = (v_bc - v_n) / dt``, which
    read the start-of-step velocity after the corrector (kept on those DOFs, or a host copy on
    the numpy path); the pulled face the velocity BC written before the predictor.
    """
    import tifem.Sim_managers.strategies.base as base_mod

    states = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(base_mod, "DEVICE_STATE_OPS", device)
        for separate in (False, True):
            manager = _manager(tmp_path, separate_archives=separate, moving_fixed_face=True)
            assert bool(manager.fields.aliases) is not separate
            manager.strategy.initialize()
            # Enough steps for the pull to reach the fixed face (one node layer per step).
            _run(manager, 3 * _N_STEPS)
            states[separate] = _state(manager)
            fixed = _fixed_dofs(manager)

    in_place, separate = states[False], states[True]
    assert set(separate) - set(in_place) == {
        "Velocity0",
        "Stress_eff0",
        "Phi0",
        "Phi0_shear",
        "dPhi",
        "dPhi_shear",
    }
    for name in in_place:
        _assert_same(in_place[name], separate[name], name)
    assert np.any(in_place["Velocity"] != 0.0)
    assert np.any(in_place["Stress_eff"] != 0.0)
    # The ramp accelerates the face: a wrong start-of-step velocity would show in a.
    assert np.any(in_place["Acceleration"][fixed] != 0.0)


def _fixed_dofs(manager) -> np.ndarray:
    constraints = manager.strategy._get_constraints("displacement")
    return constraints.mask.to_numpy() != 0


@pytest.mark.parametrize(
    ("route", "poisoned", "named"),
    [
        ({}, ("psi_vol_eos_full", "W_p_dev"), ("Phi (Force_phi)", "Phi_shear (Force_phi_shear)")),
        (
            {"subcycling": True},
            ("psi_vol_eos_full", "W_p_dev"),
            ("Phi (Force_phi)", "Phi_shear (Force_phi_shear)"),
        ),
        ({"spall_only": True}, ("psi_vol_eos_full",), ("Phi (Force_phi)",)),
        # The spall drive does not read the stress, so its residual stays finite.
        ({"spall_only": True}, ("Force",), ("internal force (Force)",)),
    ],
    ids=["coupled", "coupled_subcycled", "spall", "spall_force"],
)
def test_a_nan_stops_the_step(tmp_path, route, poisoned, named):
    """A NaN in one Gauss-point drive per damage field, or in one nodal force, ends the run.

    The sweep takes ``max(phi - dt R / m, phi)`` and ``max`` returns its finite operand, so
    without the check the damage keeps its old value and the run goes on.
    """
    manager = _manager(tmp_path, **route)
    strategy = manager.strategy
    strategy.initialize()
    _run(manager, 1)

    if poisoned == ("Force",):
        assemble = strategy._assemble_internal_forces
        points = manager.position.to_numpy()
        inner = int(np.argmin(np.linalg.norm(points - points.mean(axis=0), axis=1)))

        def poison():
            assemble()
            manager.Force[inner] = [np.nan, 0.0, 0.0]

        strategy._assemble_internal_forces = poison
    else:
        for name in poisoned:
            getattr(manager, name)[0, 0] = np.nan
    before = manager.Phi.to_numpy()
    try:
        _run(manager, 1)
    except RuntimeError as error:
        message = str(error)
    else:
        grown = int(np.count_nonzero(manager.Phi.to_numpy() != before))
        lost = int(np.count_nonzero(~np.isfinite(manager.Phi.to_numpy())))
        pytest.fail(f"the step was accepted: {grown} Phi values changed, {lost} are nonfinite")
    assert "explicit step 2 (t = " in message and "nonfinite" in message
    for text in named:
        assert text in message
