"""Reusable material-point harness adapter for SpatialPorousBehaviour_v1."""

from collections.abc import Mapping

import numpy as np
import taichi as ti

from ticonstit.bricks.behaviour_contracts import SPATIAL_POROUS_BEHAVIOUR_CONTRACT
from ticonstit.criteria import criterion_param_values
from ticonstit.GTN.generalized_stress_return import STATE_FIELDS, STATUS_ELASTIC, STATUS_PLASTIC


@ti.data_oriented
class SpatialPorousBehaviourAdapter:
    """Allocate once, preserve pre-split history, reject numerical failures.

    The adapter owns testing storage and launch only. MaterialPointDriver sees
    assembly stress and exact scalar history. Rotation and old PF values are
    supplied data and remain fixed for a mechanical tangent check.
    """

    internal_variables = ("sigma_pre", *STATE_FIELDS)

    def __init__(
        self,
        behaviour,
        *,
        criterion_params=None,
        rotation=None,
        d_s_old=0.0,
        d_t_old=0.0,
        yield_scale=1.0,
    ):
        if getattr(behaviour, "contract", None) != SPATIAL_POROUS_BEHAVIOUR_CONTRACT:
            raise TypeError("adapter requires SpatialPorousBehaviour_v1")
        if tuple(behaviour.state_fields) != STATE_FIELDS:
            raise TypeError("porous history must retain the complete core state contract")
        self.behaviour = behaviour
        self.float_ti = behaviour.float_ti
        self._sigma_n = ti.Vector.field(6, self.float_ti, shape=())
        self._deps = ti.Vector.field(6, self.float_ti, shape=())
        self._rotation = ti.Matrix.field(3, 3, self.float_ti, shape=())
        self._state = behaviour.state_type.field(shape=())
        self._result = behaviour.result_type.field(shape=())
        self._inputs = ti.field(self.float_ti, shape=4)
        self._peak = ti.field(self.float_ti, shape=())
        param_type = behaviour.criterion.make_param_type(self.float_ti)
        factory = getattr(param_type, "field", None)
        self._criterion_params = (
            factory(shape=()) if callable(factory) else ti.field(param_type, shape=())
        )
        chosen = behaviour.criterion_params if criterion_params is None else criterion_params
        if chosen is None:
            raise ValueError("criterion_params must be normalized before harness construction")
        # The scalar placeholder selects the criterion's own row (Hill48, Yld).
        row = criterion_param_values(behaviour.criterion)
        if row is not None and isinstance(chosen, (int, float)):
            chosen = list(row)
        self._criterion_params[None] = chosen
        rot = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
        if rot.shape != (3, 3) or not np.all(np.isfinite(rot)):
            raise ValueError("rotation must be a finite 3x3 proper orthogonal matrix")
        if (
            not np.allclose(rot.T @ rot, np.eye(3), rtol=0, atol=1e-12)
            or abs(np.linalg.det(rot) - 1) > 1e-12
        ):
            raise ValueError("rotation must be a proper orthogonal matrix")
        self._rotation[None] = rot
        for i, value in enumerate((d_s_old, d_t_old, yield_scale), start=1):
            if not np.isfinite(value):
                raise ValueError("old PF values and yield_scale must be finite")
            self._inputs[i] = value
        self.field_ids = tuple(
            id(f)
            for f in (
                self._sigma_n,
                self._deps,
                self._rotation,
                self._state,
                self._result,
                self._inputs,
                self._criterion_params,
                self._peak,
            )
        )
        self.last_diagnostics = {}

    def initial_state(self, *, alpha=0.0, f=0.0, T=293.0, sigma_pre=None, chi_max=None):
        """Fresh G0 history, or an explicit committed peak for a prescribed state."""
        sigma = np.zeros(6) if sigma_pre is None else np.asarray(sigma_pre, dtype=float)
        if sigma.shape != (6,) or not np.all(np.isfinite(sigma)):
            raise ValueError("initial sigma_pre must be a finite raw Voigt-6 vector")
        state = {
            "sigma_pre": sigma.copy(),
            "alpha": alpha,
            "f": f,
            "T": T,
            "alphadot": 0.0,
            "W": 0.0,
            "chi_max": 0.0,
            "isnuc": 0,
            "material_failed": 0,
        }
        if chi_max is None:
            self._sigma_n[None] = sigma
            self._state[None] = {key: state[key] for key in STATE_FIELDS}
            self._seed_peak()
            state["chi_max"] = float(self._peak[None])
        else:
            if not np.isfinite(chi_max):
                raise ValueError("initial chi_max must be finite")
            state["chi_max"] = float(chi_max)
        return state

    @ti.kernel
    def _seed_peak(self):
        _row, payload = self.behaviour.gather()
        self._peak[None] = self.behaviour.initial_peak(
            self._sigma_n[None],
            self._state[None].alpha,
            self._state[None].T,
            self._inputs[1],
            self._inputs[2],
            self._inputs[3],
            payload,
        )

    @ti.kernel
    def _run(self):
        row, payload = self.behaviour.gather()
        self._result[None] = self.behaviour.update(
            self._sigma_n[None],
            self._deps[None],
            self._state[None],
            self._inputs[0],
            self._inputs[1],
            self._inputs[2],
            self._inputs[3],
            payload,
            row,
            self._rotation[None],
        )

    def integrate(self, state, delta_eps, dt, *, tangent=False, **kwargs):
        if kwargs:
            raise TypeError(f"unsupported porous harness options: {sorted(kwargs)}")
        if not isinstance(state, Mapping) or set(state) != set(self.internal_variables):
            raise ValueError("state must contain sigma_pre and every exact core history field")
        sigma = np.asarray(state["sigma_pre"], dtype=float)
        deps = np.asarray(delta_eps, dtype=float)
        if sigma.shape != (6,) or deps.shape != (6,) or not np.all(np.isfinite(np.r_[sigma, deps])):
            raise ValueError("sigma_pre and increment must be finite raw Voigt-6 vectors")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        self._sigma_n[None] = sigma
        self._deps[None] = deps
        self._state[None] = {key: state[key] for key in STATE_FIELDS}
        self._inputs[0] = dt
        self._run()
        result = self._result[None]
        mechanical = result.mechanical
        self.last_diagnostics = {
            key: getattr(mechanical, key)
            for key in (
                "status",
                "converged",
                "tangent_ok",
                "knot_landings",
                "knot_skips",
                "beta",
                "fstar",
                "lam",
                "dalpha",
            )
        }
        if mechanical.converged != 1 or mechanical.status < 0:
            raise RuntimeError(f"porous constitutive return rejected: {self.last_diagnostics}")
        if (
            tangent
            and self.behaviour.implicit
            and mechanical.status in (STATUS_ELASTIC, STATUS_PLASTIC)
            and result.tangent_ok != 1
        ):
            raise RuntimeError("exact porous tangent unavailable; inspect tangent_ok diagnostics")
        out_state = {key: getattr(mechanical, key) for key in STATE_FIELDS}
        out_state["sigma_pre"] = result.sigma_pre.to_numpy().copy()
        stress = result.sigma.to_numpy().copy()
        if tangent:
            return stress, out_state, result.Cep.to_numpy().copy()
        return stress, out_state
