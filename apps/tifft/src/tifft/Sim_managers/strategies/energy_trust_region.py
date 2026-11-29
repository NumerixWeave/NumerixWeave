"""Transactional wiring for the bound energy trust-region solver.

Frozen local factors come from the evaluator and are never re-solved inside HVPs.
"""

from tisolvers.nonlinear.bound_trust_region import BoundTrustRegion

from .energy_plbfgs import TransactionalProjectedEnergyProblem


class TransactionalTrustRegionProblem(TransactionalProjectedEnergyProblem):
    def __init__(self, *args, free_face, box_step_limit, curvature_diagnostic, **kwargs):
        super().__init__(*args, **kwargs)
        self._free_face = free_face
        self._box_step_limit = box_step_limit
        self._curvature_diagnostic = curvature_diagnostic

    def freeze_hessian(self, evaluation):
        return self.evaluator.freeze_hessian(evaluation.payload)

    def apply_hessian(self, out, direction, generation):
        self.evaluator.apply_hessian(out, direction, token=generation)

    def free_face(self, point):
        return self._free_face(point)

    def box_step_limit(self, point, direction):
        return self._box_step_limit(point, direction)

    def curvature_diagnostic(self, state, evaluation, generation, budget):
        return self._curvature_diagnostic(self, state, evaluation, generation, budget)


def solve_transactional_energy_trust_region(problem, state, *, settings=None):
    """Advance optimizer iterates without committing physical histories."""
    return BoundTrustRegion(problem, settings).solve(state)
