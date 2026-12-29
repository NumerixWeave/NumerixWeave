"""Material-point driver for ``UserLaw_v1`` laws (small strain, f64).

:class:`MaterialPoints` holds a batch of points of one law structure, each with its own
runtime rows, committed state and trial state. ``evaluate`` computes the trial result,
``step`` also commits it, for all points together and only when every point converged.

The path functions drive one point:

- :func:`run_strain_path`: every strain component prescribed.
- :func:`run_mixed_path`: some components prescribed in stress; their strain increments
  are solved by Newton, with the law's consistent tangent as the Jacobian when the law
  declares one and a finite-difference Jacobian otherwise, so any law of the contract works.
- :func:`run_uniaxial_stress` (axial strain prescribed, the five other stresses zero) and
  :func:`run_uniaxial_stress_controlled` (axial stress prescribed).

At large strain, on the Hencky route (:mod:`ticonstit.user_law.hencky`), for laws that
declare the ``"hencky"`` kinematics: :class:`HenckyPoints` holds a batch as
:class:`MaterialPoints` does, with ``F``, ``b_e``, the Kirchhoff stress and the state;
:func:`run_deformation_path` prescribes every component of ``F``,
:func:`run_mixed_deformation_path` finds some from zero first Piola or Cauchy stress
components, and :func:`run_uniaxial_stress_hencky` is uniaxial stress.

Needs ``ti.init()`` with ``default_fp=ti.f64`` (or f64 support) before use.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import taichi as ti

from .contract import STATUS_CONVERGED, STATUS_NAMES, ResolvedLaw, UserLawError
from .device import LawInput, vec6

_TINY = float(np.finfo(np.float64).tiny)
_LINE_SEARCH_HALVINGS = 30


def _norm(v: np.ndarray) -> float:
    """Euclidean norm without overflow or underflow (scaled by the largest magnitude)."""
    amax = float(np.max(np.abs(v))) if v.size else 0.0
    if amax == 0.0 or not np.isfinite(amax):
        return amax
    return amax * float(np.sqrt(np.sum((v / amax) ** 2)))


class MaterialPointFailure(RuntimeError):
    """A step that did not converge at one or more points; nothing was committed."""

    def __init__(self, message: str, statuses: np.ndarray) -> None:
        super().__init__(message)
        self.statuses = statuses


@dataclass
class StepResult:
    """Trial outputs of one step for every point (numpy arrays, first axis = point)."""

    sigma: np.ndarray
    state: np.ndarray
    status: np.ndarray
    iterations: np.ndarray
    residual: np.ndarray
    delta_p: np.ndarray
    d_eps_p: np.ndarray
    plastic_work: np.ndarray
    accepted: bool
    tangent: np.ndarray | None = None


def _spec_for(resolved: ResolvedLaw, spec):
    if spec is not None:
        return spec
    from ..registry import get_law

    return get_law(resolved.name)


class _TrialRecord:
    """The trial a batch may commit with ``commit_row``.

    ``commit_row`` copies the trial of point 0 to every point, without evaluating again. It
    is meant for the private batch of the path functions, whose other points are difference
    probes of point 0, and refuses anything else: a public batch, a trial that was never
    evaluated, one evaluated before a reset, a change of state or rows or a commit, a row
    that is not the last trial of point 0 bit for bit, and a trial of point 0 that did not
    converge. The probes may have failed; they are not committed.
    """

    def __init__(self) -> None:
        self.private = False
        self.row: np.ndarray | None = None

    def invalidate(self) -> None:
        self.row = None

    def record(self, row: np.ndarray) -> None:
        self.row = np.array(row, dtype=np.float64, copy=True)

    def check(self, row, status_column: int) -> np.ndarray:
        """The row to commit, or ``ValueError``."""
        if not self.private:
            raise ValueError(
                "commit_row copies point 0 to every point and is reserved for the private "
                "batch of the path functions; use step"
            )
        if self.row is None:
            raise ValueError(
                "commit_row has no trial to commit: none was evaluated since the last reset, "
                "change of state or rows, or commit"
            )
        given = np.ascontiguousarray(row, dtype=np.float64)
        if given.shape != self.row.shape or given.tobytes() != self.row.tobytes():
            raise ValueError("commit_row takes the last trial row of point 0, unchanged")
        if not given[status_column] == float(STATUS_CONVERGED):
            raise ValueError("commit_row needs a converged trial of point 0")
        return given


@ti.data_oriented
class MaterialPoints:
    """A batch of points sharing one law structure; rows may differ per point."""

    def __init__(self, resolved: ResolvedLaw | Sequence[ResolvedLaw], spec=None) -> None:
        items = [resolved] if isinstance(resolved, ResolvedLaw) else list(resolved)
        if not items:
            raise ValueError("MaterialPoints needs at least one resolved law")
        structures = {r.structure for r in items}
        if len(structures) != 1:
            raise UserLawError(
                f"Law {items[0].name!r}",
                [f"all points of a batch need one structure; got {sorted(map(str, structures))}"],
            )
        if items[0].dtype_name != "f64":
            raise UserLawError(f"Law {items[0].name!r}", ["the driver runs f64 only"])
        self.resolved = tuple(items)
        self.spec = _spec_for(items[0], spec)
        self.law = self.spec.build(items[0], ti.f64)
        #: The law returns ``C_alg`` (``update_with_tangent``) and declares it.
        self.has_tangent = items[0].capabilities.tangent == "consistent" and hasattr(
            self.law, "update_with_tangent"
        )
        self.layout = items[0].layout
        self.n = len(items)
        S = items[0].state_size
        L = len(items[0].law_row)
        n = self.n

        self.sigma = ti.Vector.field(6, ti.f64, shape=n)
        self.state = ti.Vector.field(S, ti.f64, shape=n)
        self.elastic_rows = ti.Vector.field(2, ti.f64, shape=n)
        self.law_rows = ti.Vector.field(L, ti.f64, shape=n)
        # Trial outputs packed in one row per point, written straight into a numpy array:
        # sigma(6), state(S), status, iterations, residual, delta_p, d_eps_p(6), plastic_work.
        self._S = S
        self._width = S + 17
        self._out = np.zeros((n, self._width))
        self._trial = _TrialRecord()

        self.elastic_rows.from_numpy(np.array([r.elastic_row for r in items], dtype=np.float64))
        self.law_rows.from_numpy(np.array([r.law_row for r in items], dtype=np.float64))
        self.reset()

    def set_all_rows(self, resolved: ResolvedLaw) -> None:
        """Give every point the rows of ``resolved`` (same structure; no recompile)."""
        if resolved.structure != self.resolved[0].structure:
            raise UserLawError(
                f"Law {resolved.name!r}", ["set_all_rows needs the batch's structure"]
            )
        self.elastic_rows.from_numpy(
            np.tile(np.asarray(resolved.elastic_row, np.float64), (self.n, 1))
        )
        self.law_rows.from_numpy(np.tile(np.asarray(resolved.law_row, np.float64), (self.n, 1)))
        self.resolved = (resolved,) * self.n
        self._trial.invalidate()

    def reset(self) -> None:
        """Zero stress and set every point to the law's initial state."""
        self._trial.invalidate()
        self.sigma.from_numpy(np.zeros((self.n, 6)))
        self.state.from_numpy(
            np.array([r.initial_state() for r in self.resolved], dtype=np.float64)
        )

    def set_rows(self, index: int, resolved: ResolvedLaw) -> None:
        """Replace the rows of one point by those of ``resolved`` (same structure; no recompile)."""
        if resolved.structure != self.resolved[0].structure:
            raise UserLawError(f"Law {resolved.name!r}", ["set_rows needs the batch's structure"])
        rows = self.elastic_rows.to_numpy()
        rows[index] = resolved.elastic_row
        self.elastic_rows.from_numpy(rows)
        law_rows = self.law_rows.to_numpy()
        law_rows[index] = resolved.law_row
        self.law_rows.from_numpy(law_rows)
        items = list(self.resolved)
        items[index] = resolved
        self.resolved = tuple(items)
        self._trial.invalidate()

    def set_state(self, sigma: np.ndarray, state: np.ndarray) -> None:
        """Overwrite the committed stress and state (``(n, 6)`` and ``(n, S)``)."""
        self._trial.invalidate()
        self.sigma.from_numpy(np.ascontiguousarray(sigma, dtype=np.float64).reshape(self.n, 6))
        self.state.from_numpy(
            np.ascontiguousarray(state, dtype=np.float64).reshape(self.n, self.layout.size)
        )

    @property
    def committed_stress(self) -> np.ndarray:
        return self.sigma.to_numpy()

    @property
    def committed_state(self) -> np.ndarray:
        return self.state.to_numpy()

    @ti.kernel
    def _trial_kernel(
        self,
        dt: ti.f64,
        d_eps: ti.types.ndarray(dtype=ti.f64, ndim=2),
        out: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ):
        for i in range(self.n):
            d = vec6(ti.f64(0.0))
            for k in ti.static(range(6)):
                d[k] = d_eps[i, k]
            inp = LawInput(sigma_n=self.sigma[i], d_eps=d, dt=dt)
            res, st = self.law.update(inp, self.state[i], self.elastic_rows[i], self.law_rows[i])
            S = ti.static(self._S)
            for k in ti.static(range(6)):
                out[i, k] = res.sigma[k]
                out[i, S + 10 + k] = res.d_eps_p[k]
            for k in ti.static(range(S)):
                out[i, 6 + k] = st[k]
            out[i, S + 6] = ti.cast(res.status, ti.f64)
            out[i, S + 7] = ti.cast(res.iterations, ti.f64)
            out[i, S + 8] = res.residual
            out[i, S + 9] = res.delta_p
            out[i, S + 16] = res.plastic_work

    @ti.kernel
    def _tangent_kernel(
        self,
        dt: ti.f64,
        d_eps: ti.types.ndarray(dtype=ti.f64, ndim=2),
        out: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ):
        for i in range(self.n):
            d = vec6(ti.f64(0.0))
            for k in ti.static(range(6)):
                d[k] = d_eps[i, k]
            inp = LawInput(sigma_n=self.sigma[i], d_eps=d, dt=dt)
            res, st, C_alg = self.law.update_with_tangent(
                inp, self.state[i], self.elastic_rows[i], self.law_rows[i]
            )
            S = ti.static(self._S)
            for k in ti.static(range(6)):
                out[i, k] = res.sigma[k]
                out[i, S + 10 + k] = res.d_eps_p[k]
            for k in ti.static(range(S)):
                out[i, 6 + k] = st[k]
            out[i, S + 6] = ti.cast(res.status, ti.f64)
            out[i, S + 7] = ti.cast(res.iterations, ti.f64)
            out[i, S + 8] = res.residual
            out[i, S + 9] = res.delta_p
            out[i, S + 16] = res.plastic_work
            for r in ti.static(range(6)):
                for c in ti.static(range(6)):
                    out[i, S + 17 + 6 * r + c] = C_alg[r, c]

    @ti.kernel
    def _commit_kernel(self, out: ti.types.ndarray(dtype=ti.f64, ndim=2)):
        for i in range(self.n):
            for k in ti.static(range(6)):
                self.sigma[i][k] = out[i, k]
            for k in ti.static(range(self._S)):
                self.state[i][k] = out[i, 6 + k]

    def evaluate(self, d_eps: np.ndarray, dt: float = 1.0, tangent: bool = False) -> StepResult:
        """Trial result for strain increments ``d_eps`` (``(n, 6)`` or ``(6,)`` for all).

        With ``tangent`` the law's ``update_with_tangent`` runs and ``StepResult.tangent``
        holds ``C_alg`` per point, ``(n, 6, 6)`` in raw tensorial Voigt components.
        """
        d = np.ascontiguousarray(np.broadcast_to(np.asarray(d_eps, dtype=np.float64), (self.n, 6)))
        C_alg = None
        if tangent:
            if not self.has_tangent:
                raise UserLawError(
                    f"Law {self.resolved[0].name!r}", ["the law declares no consistent tangent"]
                )
            out = np.zeros((self.n, self._width + 36))
            self._tangent_kernel(float(dt), d, out)
            C_alg = out[:, self._width :].reshape(self.n, 6, 6)
        else:
            out = np.zeros((self.n, self._width))
            self._trial_kernel(float(dt), d, out)
        self._out = out
        self._trial.record(out[0, : self._width])
        return self._result(out, C_alg)

    def _result(self, out: np.ndarray, C_alg=None) -> StepResult:
        S = self._S
        status = out[:, S + 6].astype(np.int32)
        return StepResult(
            sigma=out[:, :6],
            state=out[:, 6 : 6 + S],
            status=status,
            iterations=out[:, S + 7].astype(np.int32),
            residual=out[:, S + 8],
            delta_p=out[:, S + 9],
            d_eps_p=out[:, S + 10 : S + 16],
            plastic_work=out[:, S + 16],
            accepted=bool(np.all(status == STATUS_CONVERGED)),
            tangent=C_alg,
        )

    def last_trial_row(self) -> np.ndarray:
        """The packed output row of point 0 from the last ``evaluate``, for :meth:`commit_row`."""
        return self._out[0, : self._width].copy()

    def commit_row(self, row: np.ndarray) -> StepResult:
        """Commit the last trial of point 0 (the row from :meth:`last_trial_row`) to every
        point, as it was computed, without evaluating again. Only the private batch of the
        path functions may do this, and only with a converged trial that is still current
        (see :class:`_TrialRecord`); anything else raises ``ValueError``."""
        given = self._trial.check(row, self._S + 6)
        out = np.ascontiguousarray(np.tile(given, (self.n, 1)))
        result = self._result(out)
        self._commit_kernel(out)
        self._trial.invalidate()
        return result

    def step(self, d_eps: np.ndarray, dt: float = 1.0, tangent: bool = False) -> StepResult:
        """Evaluate and commit, all points together, only when every point converged."""
        result = self.evaluate(d_eps, dt, tangent)
        if result.accepted:
            self._commit_kernel(self._out)
            self._trial.invalidate()
        return result


# Compiled batches of the path functions, reused across calls in one Taichi runtime;
# the rows are runtime values, so only the structure and the batch size are keys.
_PATH_POINTS: dict = {}


def _path_points(resolved: ResolvedLaw, n: int, spec) -> MaterialPoints:
    from taichi.lang import impl

    runtime = impl.get_runtime()
    spec = _spec_for(resolved, spec)
    key = (resolved.structure, n, type(spec))
    cached = _PATH_POINTS.get(key)
    if cached is not None and cached[0] is runtime and cached[1].spec is spec:
        points = cached[1]
        points.set_all_rows(resolved)
        points.reset()
        return points
    points = MaterialPoints([resolved] * n, spec)
    points._trial.private = True
    _PATH_POINTS[key] = (runtime, points)
    return points


@dataclass
class PathResult:
    """History of one point: ``strain``/``stress``/``state`` have one row per step plus the
    start; the per-step arrays have one row per step."""

    layout: object
    strain: np.ndarray
    stress: np.ndarray
    state: np.ndarray
    delta_p: np.ndarray
    plastic_work: np.ndarray
    iterations: np.ndarray
    residual: np.ndarray
    solver_iterations: np.ndarray
    solver_residuals: list
    jacobian: str

    def state_var(self, name: str) -> np.ndarray:
        """History of one state variable, ``(steps + 1,)`` or ``(steps + 1, 6)``."""
        for var, off in zip(self.layout.variables, self.layout.offsets, strict=True):
            if var.name == name:
                block = self.state[:, off : off + var.size]
                return block[:, 0] if var.shape == () else block
        raise KeyError(f"no state variable {name!r}")


def _failure(step: int, result: StepResult) -> MaterialPointFailure:
    bad = sorted({int(s) for s in result.status if s != STATUS_CONVERGED})
    names = [STATUS_NAMES.get(s, str(s)) for s in bad]
    return MaterialPointFailure(f"step {step}: law returned status {names}", result.status)


def _as_steps(array, n_steps: int | None, name: str) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"{name} must have shape (steps, 6); got {arr.shape}")
    if n_steps is not None and arr.shape[0] != n_steps:
        raise ValueError(f"{name} has {arr.shape[0]} steps, expected {n_steps}")
    return arr


def _mixed_residual(points, d, free, target, dt, step, scale_floor):
    """Stress residual on the controlled components, its Jacobian, and the stress scale of
    the tolerance. A batch of one point takes the Jacobian from the law's ``C_alg``; a
    batch of ``1 + m`` points from forward differences."""
    m = free.size
    if points.n == 1:
        trial = points.evaluate(d[None, :], dt, tangent=True)
        if not trial.accepted:
            raise _failure(step, trial)
        r = trial.sigma[0, free] - target[free]
        J = trial.tangent[0][np.ix_(free, free)]
        scale = max(scale_floor, float(np.max(np.abs(trial.sigma[0]))))
        return r, J, scale
    h = max(1.0e-6 * float(np.max(np.abs(d))), 1.0e-12)
    batch = np.tile(d, (1 + m, 1))
    for j, k in enumerate(free):
        batch[1 + j, k] += h
    trial = points.evaluate(batch, dt)
    if not trial.accepted:
        raise _failure(step, trial)
    r = trial.sigma[0, free] - target[free]
    J = (trial.sigma[1:, free] - trial.sigma[0, free]).T / h
    scale = max(scale_floor, float(np.max(np.abs(trial.sigma[0]))))
    return r, J, scale


def run_strain_path(
    resolved: ResolvedLaw, strain_increments, dt: float = 1.0, spec=None
) -> PathResult:
    """Drive one point through prescribed strain increments ``(steps, 6)``."""
    return run_mixed_path(
        resolved,
        strain_increments,
        np.zeros_like(np.asarray(strain_increments)),
        [False] * 6,
        dt,
        spec,
    )


def run_mixed_path(
    resolved: ResolvedLaw,
    strain_increments,
    stress_targets,
    stress_controlled: Sequence[bool],
    dt: float = 1.0,
    spec=None,
    *,
    rtol: float = 1.0e-10,
    max_iter: int = 40,
    jacobian: str = "auto",
) -> PathResult:
    """Drive one point with mixed control.

    For a component with ``stress_controlled[k]`` the stress at the end of each step equals
    ``stress_targets[step, k]`` and its strain increment is solved; the other components
    take ``strain_increments[step, k]``. The solve stops when every controlled stress is
    within ``rtol`` times a scale made of the controlled targets and the computed stresses
    (committed, elastic increment, current); targets of strain-controlled components are
    ignored. ``solver_iterations`` counts corrections; ``solver_residuals[step]`` holds the
    largest controlled-stress residual before each correction and after the last, in Pa.

    ``jacobian``: ``"law"`` takes the law's consistent tangent, ``"fd"`` forward
    differences (the law's stress must then be piecewise smooth in the strain increment),
    ``"auto"`` the tangent when the law declares one (``capabilities.tangent ==
    "consistent"``) and differences otherwise. ``PathResult.jacobian`` records the choice.

    Raises:
        MaterialPointFailure: the law failed, or the stress solve did not converge.
    """
    d_known = _as_steps(strain_increments, None, "strain_increments")
    n_steps = d_known.shape[0]
    targets = _as_steps(stress_targets, n_steps, "stress_targets")
    mask = np.asarray(stress_controlled, dtype=bool)
    if mask.shape != (6,):
        raise ValueError("stress_controlled needs 6 flags")
    free = np.flatnonzero(mask)
    m = free.size
    if jacobian not in ("auto", "law", "fd"):
        raise ValueError(f"jacobian must be 'auto', 'law' or 'fd'; got {jacobian!r}")
    declared = resolved.capabilities.tangent == "consistent"
    if jacobian == "law" and not declared:
        raise UserLawError(f"Law {resolved.name!r}", ["the law declares no consistent tangent"])
    use_law = m > 0 and (jacobian == "law" or (jacobian == "auto" and declared))
    points = _path_points(resolved, 1 if use_law else 1 + m, spec)
    K, G = resolved.elastic_row
    C_el = np.zeros((6, 6))
    C_el[:3, :3] = K - 2.0 * G / 3.0
    C_el += np.diag([2.0 * G] * 6)

    S = resolved.state_size
    strain = np.zeros((n_steps + 1, 6))
    stress = np.zeros((n_steps + 1, 6))
    state = np.zeros((n_steps + 1, S))
    state[0] = points.committed_state[0]
    delta_p = np.zeros(n_steps)
    work = np.zeros(n_steps)
    iters = np.zeros(n_steps, dtype=np.int64)
    resid = np.zeros(n_steps)
    solver_iters = np.zeros(n_steps, dtype=np.int64)
    solver_resid: list = [np.zeros(0) for _ in range(n_steps)]

    known = np.flatnonzero(~mask)
    for step in range(n_steps):
        d = d_known[step].copy()
        sigma_n = stress[step]
        if m:
            # Start from the elastic predictor; Newton with the law's tangent or a
            # finite-difference Jacobian (see _mixed_residual), and step halving on the stress
            # residual. The trial that passes the test is the one committed.
            rhs = targets[step, free] - sigma_n[free] - C_el[np.ix_(free, known)] @ d[known]
            d[free] = np.linalg.solve(C_el[np.ix_(free, free)], rhs)
            # Tolerance scale: the targets of the controlled components, and the computed
            # stresses (committed, elastic increment, current) of all components, since the
            # round-off of the return map spreads across components. Targets of
            # strain-controlled components never enter.
            scale_floor = max(
                float(np.max(np.abs(targets[step, free]))),
                float(np.max(np.abs(sigma_n))),
                float(np.max(np.abs(C_el @ d))),
                _TINY,
            )
            r, J, scale = _mixed_residual(points, d, free, targets[step], dt, step, scale_floor)
            accepted_row = points.last_trial_row()
            converged = bool(np.max(np.abs(r)) <= rtol * scale)
            history = [float(np.max(np.abs(r)))]
            for it in range(max_iter):
                if converged:
                    break
                try:
                    delta = np.linalg.solve(J, r)
                except np.linalg.LinAlgError:
                    delta = np.linalg.solve(C_el[np.ix_(free, free)], r)
                norm = _norm(r)
                lam = 1.0
                descended = False
                rejected = None
                for _ in range(_LINE_SEARCH_HALVINGS):
                    d_try = d.copy()
                    d_try[free] -= lam * delta
                    try:
                        r_try, J_try, scale_try = _mixed_residual(
                            points, d_try, free, targets[step], dt, step, scale_floor
                        )
                    except MaterialPointFailure as failure:
                        # The law rejected this trial: a shorter step is tried.
                        rejected = failure
                        lam *= 0.5
                        continue
                    if _norm(r_try) < norm:
                        descended = True
                        break
                    lam *= 0.5
                if not descended:
                    detail = f"; the last rejected trial: {rejected}" if rejected else ""
                    raise MaterialPointFailure(
                        f"step {step}: the line search of the stress solve found no decrease "
                        f"(residual {np.max(np.abs(r)):.3e} Pa, tolerance {rtol * scale:.3e} Pa)"
                        + detail,
                        rejected.statuses
                        if rejected is not None
                        else np.ones(points.n, dtype=np.int32),
                    ) from rejected
                d, r, J, scale = d_try, r_try, J_try, scale_try
                accepted_row = points.last_trial_row()
                solver_iters[step] = it + 1
                history.append(float(np.max(np.abs(r))))
                converged = bool(np.max(np.abs(r)) <= rtol * scale)
            solver_resid[step] = np.array(history)
            if not converged:
                raise MaterialPointFailure(
                    f"step {step}: the stress solve did not converge in {max_iter} iterations",
                    np.ones(points.n, dtype=np.int32),
                )
            result = points.commit_row(accepted_row)
        else:
            result = points.step(np.tile(d, (points.n, 1)), dt)
            if not result.accepted:
                raise _failure(step, result)
        strain[step + 1] = strain[step] + d
        stress[step + 1] = result.sigma[0]
        state[step + 1] = result.state[0]
        delta_p[step] = result.delta_p[0]
        work[step] = result.plastic_work[0]
        iters[step] = result.iterations[0]
        resid[step] = result.residual[0]
    return PathResult(
        layout=resolved.layout,
        strain=strain,
        stress=stress,
        state=state,
        delta_p=delta_p,
        plastic_work=work,
        iterations=iters,
        residual=resid,
        solver_iterations=solver_iters,
        solver_residuals=solver_resid,
        jacobian="law" if use_law else ("fd" if m else "none"),
    )


def run_uniaxial_stress(
    resolved: ResolvedLaw,
    axial_strain_increments,
    dt: float = 1.0,
    spec=None,
    *,
    jacobian: str = "auto",
) -> PathResult:
    """Uniaxial stress along ``xx``: axial strain prescribed, the other five stresses zero."""
    inc = np.asarray(axial_strain_increments, dtype=np.float64).reshape(-1)
    d = np.zeros((inc.size, 6))
    d[:, 0] = inc
    return run_mixed_path(
        resolved,
        d,
        np.zeros_like(d),
        [False, True, True, True, True, True],
        dt,
        spec,
        jacobian=jacobian,
    )


def run_uniaxial_stress_controlled(
    resolved: ResolvedLaw,
    axial_stress,
    dt: float = 1.0,
    spec=None,
    *,
    jacobian: str = "auto",
) -> PathResult:
    """Uniaxial stress along ``xx`` with the axial stress at the end of each step prescribed."""
    s = np.asarray(axial_stress, dtype=np.float64).reshape(-1)
    targets = np.zeros((s.size, 6))
    targets[:, 0] = s
    return run_mixed_path(
        resolved, np.zeros_like(targets), targets, [True] * 6, dt, spec, jacobian=jacobian
    )


def piecewise_linear(points, steps_per_segment: int) -> np.ndarray:
    """Values along straight segments between ``points``; returns ``(segments * steps + 1, ...)``.

    ``np.diff`` of the result gives the increments for the path functions.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < 2 or steps_per_segment < 1:
        raise ValueError("need at least two points and one step per segment")
    out = [pts[:1]]
    for a, b in pairwise(pts):
        t = np.arange(1, steps_per_segment + 1) / steps_per_segment
        out.append(a + np.multiply.outer(t, b - a))
    return np.concatenate(out, axis=0)


# Large strain: the Hencky route of J2 laws with backstresses.


@dataclass
class HenckyStepResult:
    """Trial outputs of one large-strain step for every point (first axis = point).

    ``P`` (first Piola), ``tau`` (Kirchhoff), ``cauchy`` and ``b_e`` are ``(n, 3, 3)``;
    ``d_eps_p`` is the increment of the spatial logarithmic plastic strain in Voigt form.
    """

    P: np.ndarray
    tau: np.ndarray
    cauchy: np.ndarray
    b_e: np.ndarray
    state: np.ndarray
    status: np.ndarray
    iterations: np.ndarray
    residual: np.ndarray
    delta_p: np.ndarray
    d_eps_p: np.ndarray
    plastic_work: np.ndarray
    accepted: bool


@ti.data_oriented
class HenckyPoints:
    """A batch of large-strain points sharing one law structure; rows may differ per point.

    Each point holds its committed deformation gradient ``F_t``, ``b_e``, Kirchhoff stress
    and state, starting from ``F = b_e = I``, zero stress and the law's initial state.
    ``evaluate(F)`` computes the trial step to ``F`` (see :mod:`ticonstit.user_law.hencky`);
    ``step(F)`` also commits it, for all points together and only when every point
    converged. A rejected step leaves every committed value as it was.

    The law must declare the ``"hencky"`` kinematics and be built on ``J2KinematicLaw``.
    """

    def __init__(self, resolved: ResolvedLaw | Sequence[ResolvedLaw], spec=None) -> None:
        from .hencky import HenckyJ2Kinematic, require_hencky

        items = [resolved] if isinstance(resolved, ResolvedLaw) else list(resolved)
        if not items:
            raise ValueError("HenckyPoints needs at least one resolved law")
        structures = {r.structure for r in items}
        if len(structures) != 1:
            raise UserLawError(
                f"Law {items[0].name!r}",
                [f"all points of a batch need one structure; got {sorted(map(str, structures))}"],
            )
        if items[0].dtype_name != "f64":
            raise UserLawError(f"Law {items[0].name!r}", ["the driver runs f64 only"])
        for item in items:
            require_hencky(item)
        self.resolved = tuple(items)
        self.spec = _spec_for(items[0], spec)
        law = self.spec.build(items[0], ti.f64)
        try:
            self.route = HenckyJ2Kinematic(law)
        except TypeError as exc:
            raise UserLawError(f"Law {items[0].name!r}", [str(exc)]) from exc
        self.layout = items[0].layout
        self.n = len(items)
        S = items[0].state_size
        L = len(items[0].law_row)
        n = self.n
        self.F_t = ti.Matrix.field(3, 3, ti.f64, shape=n)
        self.b_e = ti.Matrix.field(3, 3, ti.f64, shape=n)
        self.tau = ti.Matrix.field(3, 3, ti.f64, shape=n)
        self.state = ti.Vector.field(S, ti.f64, shape=n)
        self.elastic_rows = ti.Vector.field(2, ti.f64, shape=n)
        self.law_rows = ti.Vector.field(L, ti.f64, shape=n)
        # One packed row per point: P(9), tau(9), b_e(9), state(S), status, iterations,
        # residual, delta_p, d_eps_p(6), plastic_work, F(9). A point that failed carries
        # its committed F there, so the row holds nothing nonfinite.
        self._S = S
        self._width = 27 + S + 20
        self._out = np.zeros((n, self._width))
        self._trial = _TrialRecord()
        self.elastic_rows.from_numpy(np.array([r.elastic_row for r in items], dtype=np.float64))
        self.law_rows.from_numpy(np.array([r.law_row for r in items], dtype=np.float64))
        self.reset()

    def reset(self) -> None:
        """``F_t = b_e = I``, zero stress and the law's initial state at every point."""
        self._trial.invalidate()
        eye = np.tile(np.eye(3), (self.n, 1, 1))
        self.F_t.from_numpy(eye)
        self.b_e.from_numpy(eye.copy())
        self.tau.from_numpy(np.zeros((self.n, 3, 3)))
        self.state.from_numpy(
            np.array([r.initial_state() for r in self.resolved], dtype=np.float64)
        )

    def set_all_rows(self, resolved: ResolvedLaw) -> None:
        """Give every point the rows of ``resolved`` (same structure, declaring the Hencky
        kinematics; no recompile)."""
        from .hencky import require_hencky

        if resolved.structure != self.resolved[0].structure:
            raise UserLawError(
                f"Law {resolved.name!r}", ["set_all_rows needs the batch's structure"]
            )
        require_hencky(resolved)
        self._trial.invalidate()
        self.elastic_rows.from_numpy(
            np.tile(np.asarray(resolved.elastic_row, np.float64), (self.n, 1))
        )
        self.law_rows.from_numpy(np.tile(np.asarray(resolved.law_row, np.float64), (self.n, 1)))
        self.resolved = (resolved,) * self.n

    def set_rows(self, index: int, resolved: ResolvedLaw) -> None:
        """Replace the rows of one point (same structure, declaring the Hencky kinematics;
        no recompile)."""
        from .hencky import require_hencky

        if resolved.structure != self.resolved[0].structure:
            raise UserLawError(f"Law {resolved.name!r}", ["set_rows needs the batch's structure"])
        require_hencky(resolved)
        self._trial.invalidate()
        rows = self.elastic_rows.to_numpy()
        rows[index] = resolved.elastic_row
        self.elastic_rows.from_numpy(rows)
        law_rows = self.law_rows.to_numpy()
        law_rows[index] = resolved.law_row
        self.law_rows.from_numpy(law_rows)
        items = list(self.resolved)
        items[index] = resolved
        self.resolved = tuple(items)

    def set_state(self, F_t: np.ndarray, b_e: np.ndarray, state: np.ndarray, tau=None) -> None:
        """Overwrite the committed ``F_t``, ``b_e`` (``(n, 3, 3)``), state (``(n, S)``) and,
        if given, the Kirchhoff stress."""
        self._trial.invalidate()
        n = self.n
        self.F_t.from_numpy(np.ascontiguousarray(F_t, dtype=np.float64).reshape(n, 3, 3))
        self.b_e.from_numpy(np.ascontiguousarray(b_e, dtype=np.float64).reshape(n, 3, 3))
        self.state.from_numpy(
            np.ascontiguousarray(state, dtype=np.float64).reshape(n, self.layout.size)
        )
        if tau is not None:
            self.tau.from_numpy(np.ascontiguousarray(tau, dtype=np.float64).reshape(n, 3, 3))

    @property
    def committed_F(self) -> np.ndarray:
        return self.F_t.to_numpy()

    @property
    def committed_b_e(self) -> np.ndarray:
        return self.b_e.to_numpy()

    @property
    def committed_tau(self) -> np.ndarray:
        return self.tau.to_numpy()

    @property
    def committed_state(self) -> np.ndarray:
        return self.state.to_numpy()

    @ti.kernel
    def _trial_kernel(
        self,
        dt: ti.f64,
        F_in: ti.types.ndarray(dtype=ti.f64, ndim=3),
        out: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ):
        for i in range(self.n):
            F = ti.Matrix.zero(ti.f64, 3, 3)
            for r, c in ti.static(ti.ndrange(3, 3)):
                F[r, c] = F_in[i, r, c]
            P, tau, b_new, st, res = self.route.step(
                F,
                self.F_t[i],
                self.b_e[i],
                self.state[i],
                dt,
                self.elastic_rows[i],
                self.law_rows[i],
            )
            S = ti.static(self._S)
            F_row = self.route.finite_or_identity(self.F_t[i])
            if res.status == STATUS_CONVERGED:
                F_row = F
            for r, c in ti.static(ti.ndrange(3, 3)):
                out[i, 3 * r + c] = P[r, c]
                out[i, 9 + 3 * r + c] = tau[r, c]
                out[i, 18 + 3 * r + c] = b_new[r, c]
                out[i, 27 + S + 11 + 3 * r + c] = F_row[r, c]
            for k in ti.static(range(S)):
                out[i, 27 + k] = st[k]
            out[i, 27 + S] = ti.cast(res.status, ti.f64)
            out[i, 27 + S + 1] = ti.cast(res.iterations, ti.f64)
            out[i, 27 + S + 2] = res.residual
            out[i, 27 + S + 3] = res.delta_p
            for k in ti.static(range(6)):
                out[i, 27 + S + 4 + k] = res.d_eps_p[k]
            out[i, 27 + S + 10] = res.plastic_work

    @ti.kernel
    def _commit_kernel(self, out: ti.types.ndarray(dtype=ti.f64, ndim=2)):
        for i in range(self.n):
            S = ti.static(self._S)
            for r, c in ti.static(ti.ndrange(3, 3)):
                self.tau[i][r, c] = out[i, 9 + 3 * r + c]
                self.b_e[i][r, c] = out[i, 18 + 3 * r + c]
                self.F_t[i][r, c] = out[i, 27 + S + 11 + 3 * r + c]
            for k in ti.static(range(S)):
                self.state[i][k] = out[i, 27 + k]

    def evaluate(self, F: np.ndarray, dt: float = 1.0) -> HenckyStepResult:
        """Trial result for deformation gradients ``F`` (``(n, 3, 3)`` or ``(3, 3)`` for all)."""
        F_arr = np.ascontiguousarray(
            np.broadcast_to(np.asarray(F, dtype=np.float64), (self.n, 3, 3))
        )
        out = np.zeros((self.n, self._width))
        self._trial_kernel(float(dt), F_arr, out)
        self._out = out
        self._trial.record(out[0])
        return self._result(out)

    def _result(self, out: np.ndarray) -> HenckyStepResult:
        S = self._S
        n = out.shape[0]
        tau = out[:, 9:18].reshape(n, 3, 3)
        F = out[:, 27 + S + 11 : 27 + S + 20].reshape(n, 3, 3)
        status = out[:, 27 + S].astype(np.int32)
        cauchy = np.zeros_like(tau)
        ok = status == STATUS_CONVERGED
        if np.any(ok):
            cauchy[ok] = tau[ok] / np.linalg.det(F[ok])[:, None, None]
        return HenckyStepResult(
            P=out[:, 0:9].reshape(n, 3, 3),
            tau=tau,
            cauchy=cauchy,
            b_e=out[:, 18:27].reshape(n, 3, 3),
            state=out[:, 27 : 27 + S],
            status=status,
            iterations=out[:, 27 + S + 1].astype(np.int32),
            residual=out[:, 27 + S + 2],
            delta_p=out[:, 27 + S + 3],
            d_eps_p=out[:, 27 + S + 4 : 27 + S + 10],
            plastic_work=out[:, 27 + S + 10],
            accepted=bool(np.all(ok)),
        )

    def last_trial_row(self) -> np.ndarray:
        """The packed output row of point 0 from the last ``evaluate``, for :meth:`commit_row`."""
        return self._out[0].copy()

    def commit_row(self, row: np.ndarray) -> HenckyStepResult:
        """Commit the last trial of point 0 (the row from :meth:`last_trial_row`) to every
        point, as it was computed. Only the private batch of the path functions may do
        this, and only with a converged trial that is still current (see
        :class:`_TrialRecord`); anything else raises ``ValueError``."""
        given = self._trial.check(row, 27 + self._S)
        out = np.ascontiguousarray(np.tile(given, (self.n, 1)))
        result = self._result(out)
        self._commit_kernel(out)
        self._trial.invalidate()
        return result

    def step(self, F: np.ndarray, dt: float = 1.0) -> HenckyStepResult:
        """Evaluate and commit, all points together, only when every point converged."""
        result = self.evaluate(F, dt)
        if result.accepted:
            self._commit_kernel(self._out)
            self._trial.invalidate()
        return result


# Compiled batches of the large-strain path functions, one per law structure and spectral
# path (the kernel fixes the path when it is compiled). The batch has room for the base
# point and one difference point per component of F, so every path function shares one
# kernel; unused points repeat the base point. A batch is reset at the start of each path
# call and holds its state between steps, so two path calls must not run at the same time.
_HENCKY_POINTS: dict = {}
_HENCKY_BATCH = 10


def _hencky_points(resolved: ResolvedLaw, spec) -> HenckyPoints:
    from taichi.lang import impl

    from ..utils.tensor_spectral import spectral_selected_path
    from .hencky import require_hencky

    # Checked here, not only when a batch is built: a cached batch of the same structure
    # says nothing about the capabilities of this resolved law.
    require_hencky(resolved)
    runtime = impl.get_runtime()
    spec = _spec_for(resolved, spec)
    n = _HENCKY_BATCH
    key = (resolved.structure, type(spec), spectral_selected_path())
    cached = _HENCKY_POINTS.get(key)
    if cached is not None and cached[0] is runtime and cached[1].spec is spec:
        points = cached[1]
        points.set_all_rows(resolved)
        points.reset()
        return points
    points = HenckyPoints([resolved] * n, spec)
    points._trial.private = True
    _HENCKY_POINTS[key] = (runtime, points)
    return points


@dataclass
class HenckyPathResult:
    """History of one large-strain point: one row per step plus the start for ``F``,
    ``P``, ``tau``, ``cauchy``, ``b_e`` and ``state``; one row per step for the rest."""

    layout: object
    F: np.ndarray
    P: np.ndarray
    tau: np.ndarray
    cauchy: np.ndarray
    b_e: np.ndarray
    state: np.ndarray
    delta_p: np.ndarray
    plastic_work: np.ndarray
    iterations: np.ndarray
    residual: np.ndarray
    solver_iterations: np.ndarray

    def state_var(self, name: str) -> np.ndarray:
        """History of one state variable, ``(steps + 1,)`` or ``(steps + 1, 6)``."""
        for var, off in zip(self.layout.variables, self.layout.offsets, strict=True):
            if var.name == name:
                block = self.state[:, off : off + var.size]
                return block[:, 0] if var.shape == () else block
        raise KeyError(f"no state variable {name!r}")


def _as_gradients(F_path) -> np.ndarray:
    arr = np.asarray(F_path, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (3, 3):
        raise ValueError(f"F_path must have shape (steps, 3, 3); got {arr.shape}")
    return arr


def _hencky_failure(step: int, result: HenckyStepResult) -> MaterialPointFailure:
    bad = sorted({int(s) for s in result.status if s != STATUS_CONVERGED})
    names = [STATUS_NAMES.get(s, str(s)) for s in bad]
    return MaterialPointFailure(f"step {step}: law returned status {names}", result.status)


def run_deformation_path(
    resolved: ResolvedLaw, F_path, dt: float = 1.0, spec=None
) -> HenckyPathResult:
    """Drive one large-strain point through the deformation gradients ``F_path``
    (``(steps, 3, 3)``, the value at the end of each step; the start is ``F = I``).

    Raises:
        MaterialPointFailure: a step did not converge; nothing of it was committed.
    """
    return run_mixed_deformation_path(resolved, F_path, np.zeros((3, 3), dtype=bool), dt=dt,
                                      spec=spec)  # fmt: skip


# Round-off floor of the large-strain stress solve: the logarithm of a stretch near 1 carries
# an absolute error of a few eps, and F itself is resolved to an ulp, so a controlled stress
# cannot be brought below a few ulps of the elastic stiffness times the size of F.
_STRESS_ULPS = 16.0
_EPS = float(np.finfo(np.float64).eps)
# A difference probe that leaves the domain of the law is tried again turned, then at a
# quarter and a sixteenth of its length in both directions.
#: Largest change of ``ln F_ii`` in one iteration of the mixed large-strain solve.
_MAX_LOG_STEP = 1.0
_PROBE_FACTORS = (-1.0, 0.25, -0.25, 0.0625, -0.0625)


def run_mixed_deformation_path(
    resolved: ResolvedLaw,
    F_path,
    free,
    measure: str = "pk1",
    dt: float = 1.0,
    spec=None,
    *,
    rtol: float = 1.0e-10,
    max_iter: int = 40,
) -> HenckyPathResult:
    """Drive one large-strain point with some components of ``F`` found from zero stress.

    ``free`` is a ``(3, 3)`` mask. For a free component ``(i, j)`` the value of ``F_path``
    is ignored; ``F_ij`` is solved so that the stress component ``(i, j)`` is zero at the
    end of the step: the first Piola ``P_ij`` with ``measure = "pk1"``, the Cauchy
    ``sigma_ij`` with ``measure = "cauchy"`` (then ``(i, j)`` and ``(j, i)`` cannot both be
    free, since the Cauchy stress is symmetric). The other components follow ``F_path``.

    A zero Cauchy component is solved as the zero Kirchhoff component ``tau_ij = J
    sigma_ij``: the Cauchy stress also falls when the volume grows, so a residual in Cauchy
    stress can be reduced by inflating the point instead of by finding the root.

    Newton with a forward-difference Jacobian (the route has no tangent yet) and step
    halving on the residual, in ``ln F_ii`` for a free diagonal component, which therefore
    stays positive; each step starts from the free components of the previous
    one. The residual of the base point is tested before its difference probes are used,
    and a probe that leaves the domain of the law is turned, then shortened. The solve
    stops when every controlled stress is within the larger of ``rtol`` times a Kirchhoff
    stress scale (the committed and current Kirchhoff stresses and ``G`` times the change of
    ``F``; per reference volume, so it does not shrink when the volume grows) and a
    round-off floor of ``16 eps (K + 4 G / 3) max(1, max |F_ij|)``. ``solver_iterations``
    counts corrections.

    The residual of a free diagonal component with ``"pk1"`` is ``F_ii P_ii``, which also
    goes to zero with ``F_ii``. A step is therefore accepted only when the prescribed stress
    itself is within the tolerance: ``sigma_ij``, or ``P_ij``, where the tolerance of
    ``P_ii`` is multiplied by ``max(1, |F^-T e_i|)``, the factor from Kirchhoff to Piola
    traction.

    Raises:
        MaterialPointFailure: the law failed at the base point, no probe of a free
        component stayed in the domain of the law, or the stress solve did not converge;
        the message gives the last residual. The committed values stay at the last
        accepted step.
    """
    F_known = _as_gradients(F_path)
    n_steps = F_known.shape[0]
    mask = np.asarray(free, dtype=bool)
    if mask.shape != (3, 3):
        raise ValueError("free must be a (3, 3) mask")
    if measure not in ("pk1", "cauchy"):
        raise ValueError(f"measure must be 'pk1' or 'cauchy'; got {measure!r}")
    if measure == "cauchy" and np.any(mask & mask.T & ~np.eye(3, dtype=bool)):
        raise ValueError(
            "with measure 'cauchy', (i, j) and (j, i) cannot both be free: the Cauchy "
            "stress is symmetric"
        )
    free_idx = np.flatnonzero(mask.ravel())
    m = free_idx.size
    points = _hencky_points(resolved, spec)
    K, G = resolved.elastic_row
    modulus = K + 4.0 * G / 3.0
    S = resolved.state_size

    F_hist = np.zeros((n_steps + 1, 3, 3))
    F_hist[0] = np.eye(3)
    P_hist = np.zeros((n_steps + 1, 3, 3))
    tau_hist = np.zeros((n_steps + 1, 3, 3))
    cauchy_hist = np.zeros((n_steps + 1, 3, 3))
    b_hist = np.zeros((n_steps + 1, 3, 3))
    b_hist[0] = points.committed_b_e[0]
    state = np.zeros((n_steps + 1, S))
    state[0] = points.committed_state[0]
    delta_p = np.zeros(n_steps)
    work = np.zeros(n_steps)
    iters = np.zeros(n_steps, dtype=np.int64)
    resid = np.zeros(n_steps)
    solver_iters = np.zeros(n_steps, dtype=np.int64)

    # Free diagonal components are solved in their logarithm: they stay positive, so the
    # solve cannot end in the mirror solution with two of them negative (a half turn, which
    # also has zero stress).
    diagonal = np.isin(free_idx, (0, 4, 8))

    def evaluate(F_flat, probes) -> tuple[HenckyStepResult, np.ndarray]:
        """The base point ``F_flat`` at 0, then ``F_flat + h e_k`` for each ``(k, h)``, and
        the controlled components of every point: ``tau``, or ``P`` with its diagonal
        components times ``F_ii > 0`` (on the scale of ``tau``; it also vanishes with
        ``F_ii``, so ``check`` tests ``P_ii`` itself)."""
        batch = np.tile(F_flat, (points.n, 1))
        for j, (k, h) in enumerate(probes):
            batch[1 + j, k] += h
        result = points.evaluate(batch.reshape(points.n, 3, 3), dt)
        values = (result.P if measure == "pk1" else result.tau).reshape(points.n, 9)[:, free_idx]
        if measure == "pk1":
            values = np.where(diagonal, values * batch[:, free_idx], values)
        return result, values

    def base(F_flat, step):
        """Residual at ``F_flat``, the trial of its batch with its values, and the probes."""
        h = 1.0e-7 * max(1.0, float(np.max(np.abs(F_flat))))
        probes = [(k, h) for k in free_idx]
        trial, values = evaluate(F_flat, probes)
        if trial.status[0] != STATUS_CONVERGED:
            raise _hencky_failure(step, trial)
        return values[0], (trial, values), probes

    def check(F_flat, r, evaluated, tol) -> tuple[bool, float]:
        """Whether the residual and the prescribed stress itself are within the tolerance,
        and the largest prescribed stress."""
        result = evaluated[0]
        stress = np.abs((result.P if measure == "pk1" else result.cauchy)[0].ravel()[free_idx])
        limit = np.full(m, tol)
        if measure == "pk1":
            # P e_i = tau (F^-T e_i), and F^-T e_i is row i of F^-1.
            rows = np.linalg.norm(np.linalg.inv(F_flat.reshape(3, 3)), axis=1)
            limit[diagonal] *= np.maximum(1.0, rows[free_idx[diagonal] // 4])
        within = np.max(np.abs(r)) <= tol and np.all(stress <= limit)
        return bool(within), float(np.max(stress))

    def jacobian(F_flat, r, evaluated, probes, step):
        trial, values = evaluated
        J = np.zeros((m, m))
        pending = []
        for j, (k, h) in enumerate(probes):
            if trial.status[1 + j] == STATUS_CONVERGED:
                J[:, j] = (values[1 + j] - r) / h
            else:
                pending.append((j, k, h))
        last = trial
        for factor in _PROBE_FACTORS:
            if not pending:
                break
            last, again = evaluate(F_flat, [(k, factor * h) for _j, k, h in pending])
            still = []
            for slot, (j, k, h) in enumerate(pending):
                if last.status[1 + slot] == STATUS_CONVERGED:
                    J[:, j] = (again[1 + slot] - r) / (factor * h)
                else:
                    still.append((j, k, h))
            pending = still
        if pending:
            names = ", ".join(f"F_{k // 3 + 1}{k % 3 + 1}" for _j, k, _h in pending)
            raise MaterialPointFailure(
                f"step {step}: every difference probe of {names} leaves the domain of the "
                f"law (residual {np.max(np.abs(r)):.3e})",
                last.status,
            )
        return J

    for step in range(n_steps):
        F_flat = F_known[step].ravel().copy()
        F_prev = F_hist[step].ravel()
        F_flat[free_idx] = F_prev[free_idx]
        r, trial, probes = base(F_flat, step)
        if m:
            scale_floor = max(
                float(np.max(np.abs(tau_hist[step]))),
                G * float(np.max(np.abs(F_flat - F_prev))),
                _TINY,
            )

            def tolerance(F_now, evaluated, floor=scale_floor):
                kirchhoff = float(np.max(np.abs(evaluated[0].tau[0])))
                roundoff = _STRESS_ULPS * _EPS * modulus * max(1.0, float(np.max(np.abs(F_now))))
                return max(rtol * max(floor, kirchhoff), roundoff)

            tol = tolerance(F_flat, trial)
            converged, stress = check(F_flat, r, trial, tol)
            for it in range(max_iter):
                if converged:
                    break
                J = jacobian(F_flat, r, trial, probes, step)
                J[:, diagonal] *= F_flat[free_idx][diagonal]  # d / d ln F_ii
                try:
                    delta = np.linalg.solve(J, r)
                except np.linalg.LinAlgError as exc:
                    raise MaterialPointFailure(
                        f"step {step}: the stress Jacobian is singular "
                        f"(residual {np.max(np.abs(r)):.3e})",
                        np.ones(points.n, dtype=np.int32),
                    ) from exc
                largest = float(np.max(np.abs(delta[diagonal]), initial=0.0))
                delta /= max(1.0, largest / _MAX_LOG_STEP)
                norm = _norm(r)
                lam = 1.0
                descended = False
                rejected = None
                for _ in range(_LINE_SEARCH_HALVINGS):
                    F_try = F_flat.copy()
                    now = F_flat[free_idx]
                    growth = np.exp(np.where(diagonal, -lam * delta, 0.0))
                    F_try[free_idx] = np.where(diagonal, now * growth, now - lam * delta)
                    try:
                        attempt = base(F_try, step)
                    except MaterialPointFailure as failure:
                        rejected = failure
                        lam *= 0.5
                        continue
                    if _norm(attempt[0]) < norm:
                        descended = True
                        break
                    lam *= 0.5
                if not descended:
                    detail = f"; the last rejected trial: {rejected}" if rejected else ""
                    raise MaterialPointFailure(
                        f"step {step}: the line search of the stress solve found no decrease "
                        f"(residual {np.max(np.abs(r)):.3e}, tolerance {tol:.3e}, largest "
                        f"prescribed stress {stress:.3e})" + detail,
                        rejected.statuses
                        if rejected is not None
                        else np.ones(points.n, dtype=np.int32),
                    ) from rejected
                F_flat = F_try
                r, trial, probes = attempt
                solver_iters[step] = it + 1
                tol = tolerance(F_flat, trial)
                converged, stress = check(F_flat, r, trial, tol)
            if not converged:
                raise MaterialPointFailure(
                    f"step {step}: the stress solve did not converge in {max_iter} iterations "
                    f"(residual {np.max(np.abs(r)):.3e}, tolerance {tol:.3e}, largest "
                    f"prescribed stress {stress:.3e})",
                    np.ones(points.n, dtype=np.int32),
                )
        # The last evaluation is the batch of the accepted base point.
        result = points.commit_row(points.last_trial_row())
        F_hist[step + 1] = F_flat.reshape(3, 3)
        P_hist[step + 1] = result.P[0]
        tau_hist[step + 1] = result.tau[0]
        cauchy_hist[step + 1] = result.cauchy[0]
        b_hist[step + 1] = result.b_e[0]
        state[step + 1] = result.state[0]
        delta_p[step] = result.delta_p[0]
        work[step] = result.plastic_work[0]
        iters[step] = result.iterations[0]
        resid[step] = result.residual[0]
    return HenckyPathResult(
        layout=resolved.layout,
        F=F_hist,
        P=P_hist,
        tau=tau_hist,
        cauchy=cauchy_hist,
        b_e=b_hist,
        state=state,
        delta_p=delta_p,
        plastic_work=work,
        iterations=iters,
        residual=resid,
        solver_iterations=solver_iters,
    )


def run_uniaxial_stress_hencky(
    resolved: ResolvedLaw, stretches, measure: str = "pk1", dt: float = 1.0, spec=None
) -> HenckyPathResult:
    """Uniaxial stress at large strain: ``F_11`` follows ``stretches`` (one value per step),
    ``F_22`` and ``F_33`` are found from zero stress, the shear components stay zero."""
    lam = np.asarray(stretches, dtype=np.float64).reshape(-1)
    F_path = np.tile(np.eye(3), (lam.size, 1, 1))
    F_path[:, 0, 0] = lam
    free = np.zeros((3, 3), dtype=bool)
    free[1, 1] = free[2, 2] = True
    return run_mixed_deformation_path(resolved, F_path, free, measure, dt, spec)
