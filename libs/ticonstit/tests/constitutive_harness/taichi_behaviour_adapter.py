"""Single-point Taichi adapter for direct behaviour-brick certification.

This is a test-harness utility, not a shipped material builder.  It adapts the
exact device result contract established by
``AssociativeAnisotropicPlasticityBlock`` to the NumPy object protocol used by
``MaterialPointDriver`` and ``check_tangent``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import taichi as ti

from ticonstit.criteria import criterion_param_values

_VOIGT_DIM = 6
_STATE_KEYS = ("sigma", "peeq", "edot", "temperature", "plastic_work")
_RESULT_FIELDS = (
    "stress",
    "peeq",
    "edot",
    "eqv_stress",
    "j2_vm",
    "dlam",
    "plastic_work_increment",
    "iterations",
    "substeps",
    "converged",
)


@ti.data_oriented
class TaichiBehaviourAdapter:
    """Adapt one anisotropic behaviour instance to the harness host protocol.

    All device storage is allocated during construction and reused by every
    call.  The surrounding pytest session owns Taichi initialization and
    teardown.
    """

    internal_variables = _STATE_KEYS

    def __init__(
        self,
        behaviour: object,
        *,
        criterion_params: Any,
        temperature: float = 293.15,
        yield_scale: float = 1.0,
    ) -> None:
        if tuple(getattr(behaviour, "result_fields", ())) != _RESULT_FIELDS:
            raise TypeError(
                "behaviour.result_fields must match the associative anisotropic "
                f"device contract {_RESULT_FIELDS}."
            )
        if tuple(getattr(behaviour, "internal_variables", ())) != _STATE_KEYS:
            raise TypeError(
                f"behaviour.internal_variables must match the adapter state contract {_STATE_KEYS}."
            )
        criterion = getattr(behaviour, "criterion", None)
        make_param_type = getattr(criterion, "make_param_type", None)
        if not callable(make_param_type):
            raise TypeError("behaviour.criterion must expose make_param_type(ti_type).")

        self.behaviour = behaviour
        self.float_ti = getattr(behaviour, "float_ti", ti.f64)
        self.default_temperature = self._finite_scalar(temperature, "temperature")
        self.yield_scale = self._finite_scalar(yield_scale, "yield_scale")
        self._allocate_single_point_fields(make_param_type(self.float_ti))
        # The scalar placeholder selects the criterion's own row (Hill48, Yld).
        row = criterion_param_values(criterion)
        if row is not None and isinstance(criterion_params, (int, float)):
            criterion_params = list(row)
        try:
            self._criterion_params[None] = criterion_params
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "criterion_params is incompatible with criterion.make_param_type()."
            ) from exc
        self._field_ids = tuple(id(field) for field in self._all_fields())

    @staticmethod
    def _finite_scalar(value: Any, name: str) -> float:
        scalar = float(value)
        if not np.isfinite(scalar):
            raise ValueError(f"{name} must be finite, got {value!r}.")
        return scalar

    def _allocate_single_point_fields(self, parameter_type: Any) -> None:
        self._sigma_n = ti.Vector.field(_VOIGT_DIM, self.float_ti, shape=())
        self._delta_eps = ti.Vector.field(_VOIGT_DIM, self.float_ti, shape=())
        self._stress = ti.Vector.field(_VOIGT_DIM, self.float_ti, shape=())
        self._tangent = ti.Matrix.field(_VOIGT_DIM, _VOIGT_DIM, self.float_ti, shape=())
        self._peeq_n = ti.field(self.float_ti, shape=())
        self._dt = ti.field(self.float_ti, shape=())
        self._temperature = ti.field(self.float_ti, shape=())
        self._yield_scale = ti.field(self.float_ti, shape=())
        self._peeq = ti.field(self.float_ti, shape=())
        self._edot = ti.field(self.float_ti, shape=())
        self._eqv_stress = ti.field(self.float_ti, shape=())
        self._j2_vm = ti.field(self.float_ti, shape=())
        self._dlam = ti.field(self.float_ti, shape=())
        self._plastic_work_increment = ti.field(self.float_ti, shape=())
        self._iterations = ti.field(ti.i32, shape=())
        self._substeps = ti.field(ti.i32, shape=())
        self._converged = ti.field(ti.i32, shape=())
        field_factory = getattr(parameter_type, "field", None)
        if callable(field_factory):
            self._criterion_params = field_factory(shape=())
        else:
            self._criterion_params = ti.field(parameter_type, shape=())

    def _all_fields(self) -> tuple[object, ...]:
        return (
            self._sigma_n,
            self._delta_eps,
            self._stress,
            self._tangent,
            self._peeq_n,
            self._dt,
            self._temperature,
            self._yield_scale,
            self._peeq,
            self._edot,
            self._eqv_stress,
            self._j2_vm,
            self._dlam,
            self._plastic_work_increment,
            self._iterations,
            self._substeps,
            self._converged,
            self._criterion_params,
        )

    @property
    def field_ids(self) -> tuple[int, ...]:
        """Stable identities used to audit allocation reuse in focused tests."""

        return self._field_ids

    def initial_state(self) -> dict[str, Any]:
        """Return a fresh NumPy-compatible zero state for the harness."""

        return {
            "sigma": np.zeros(_VOIGT_DIM, dtype=np.float64),
            "peeq": 0.0,
            "edot": 0.0,
            "temperature": self.default_temperature,
            "plastic_work": 0.0,
        }

    @staticmethod
    def _coerce_voigt(value: Any, name: str) -> np.ndarray:
        raw = np.asarray(value)
        vector = np.asarray(value, dtype=np.float64).reshape(-1)
        if vector.shape != (_VOIGT_DIM,):
            raise ValueError(
                f"{name} must be a Voigt-{_VOIGT_DIM} vector in canonical "
                f"[xx,yy,zz,xy,xz,yz] order; got shape {raw.shape}."
            )
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} contains non-finite entries.")
        return vector.copy()

    @classmethod
    def _validate_state(cls, state: Any) -> dict[str, Any]:
        if not isinstance(state, Mapping):
            raise TypeError(f"state must be a mapping, got {type(state).__name__}.")
        missing = [name for name in _STATE_KEYS if name not in state]
        if missing:
            raise ValueError(f"state is missing required keys: {missing}.")
        return {
            "sigma": cls._coerce_voigt(state["sigma"], "state['sigma']"),
            "peeq": cls._finite_scalar(state["peeq"], "state['peeq']"),
            "edot": cls._finite_scalar(state["edot"], "state['edot']"),
            "temperature": cls._finite_scalar(state["temperature"], "state['temperature']"),
            "plastic_work": cls._finite_scalar(state["plastic_work"], "state['plastic_work']"),
        }

    def _upload(
        self,
        state: dict[str, Any],
        delta_eps: np.ndarray,
        dt: float,
        temperature: float,
    ) -> None:
        self._sigma_n[None] = state["sigma"]
        self._delta_eps[None] = delta_eps
        self._peeq_n[None] = state["peeq"]
        self._dt[None] = dt
        self._temperature[None] = temperature
        self._yield_scale[None] = self.yield_scale

    @ti.kernel
    def _step(self):
        (
            stress,
            peeq,
            edot,
            eqv_stress,
            j2_vm,
            dlam,
            work_increment,
            iterations,
            substeps,
            converged,
        ) = self.behaviour.update(
            self._sigma_n[None],
            self._delta_eps[None],
            self._peeq_n[None],
            self._dt[None],
            self._temperature[None],
            self._yield_scale[None],
            self._criterion_params[None],
        )
        self._stress[None] = stress
        self._peeq[None] = peeq
        self._edot[None] = edot
        self._eqv_stress[None] = eqv_stress
        self._j2_vm[None] = j2_vm
        self._dlam[None] = dlam
        self._plastic_work_increment[None] = work_increment
        self._iterations[None] = iterations
        self._substeps[None] = substeps
        self._converged[None] = 1 if converged else 0

    @ti.kernel
    def _step_with_tangent(self):
        (
            stress,
            peeq,
            edot,
            eqv_stress,
            j2_vm,
            dlam,
            work_increment,
            iterations,
            substeps,
            converged,
            tangent,
        ) = self.behaviour.update_with_tangent(
            self._sigma_n[None],
            self._delta_eps[None],
            self._peeq_n[None],
            self._dt[None],
            self._temperature[None],
            self._yield_scale[None],
            self._criterion_params[None],
        )
        self._stress[None] = stress
        self._peeq[None] = peeq
        self._edot[None] = edot
        self._eqv_stress[None] = eqv_stress
        self._j2_vm[None] = j2_vm
        self._dlam[None] = dlam
        self._plastic_work_increment[None] = work_increment
        self._iterations[None] = iterations
        self._substeps[None] = substeps
        self._converged[None] = 1 if converged else 0
        self._tangent[None] = tangent

    def _download(self, prior_state: dict[str, Any], temperature: float, *, tangent: bool) -> tuple:
        if int(self._converged[None]) != 1:
            raise RuntimeError(
                "Taichi behaviour device update reported converged=False; "
                "stress, state, and tangent were discarded."
            )
        sigma = self._stress[None].to_numpy().astype(np.float64, copy=True)
        new_state = {
            "sigma": sigma.copy(),
            "peeq": float(self._peeq[None]),
            "edot": float(self._edot[None]),
            "temperature": temperature,
            "plastic_work": prior_state["plastic_work"] + float(self._plastic_work_increment[None]),
        }
        if tangent:
            matrix = self._tangent[None].to_numpy().astype(np.float64, copy=True)
            return sigma, new_state, matrix
        return sigma, new_state

    def integrate(
        self,
        state: Mapping[str, Any],
        delta_eps: Any,
        dt: float,
        T: float | None = None,
        tangent: bool = False,
    ) -> tuple:
        """Run one device update without mutating caller-owned inputs."""

        copied_state = self._validate_state(state)
        copied_delta = self._coerce_voigt(delta_eps, "delta_eps")
        run_dt = self._finite_scalar(dt, "dt")
        if run_dt <= 0.0:
            raise ValueError(f"dt must be a finite positive float, got {dt!r}.")
        temperature = copied_state["temperature"] if T is None else T
        temperature = self._finite_scalar(temperature, "T")
        self._upload(copied_state, copied_delta, run_dt, temperature)
        if tangent:
            self._step_with_tangent()
        else:
            self._step()
        return self._download(copied_state, temperature, tangent=bool(tangent))


__all__ = ["TaichiBehaviourAdapter"]
