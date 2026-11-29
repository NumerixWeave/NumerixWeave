"""Small-strain Hill (1948) ``HillPlasticity`` surface over ``AssociativeAnisotropicPlasticityBlock``.

Vectors/matrices use raw tensorial Voigt order [xx, yy, zz, xy, xz, yz]; an optional
rotation ``R`` pulls strain into the material frame and pushes stress/tangent back.
On non-convergence ``stress_update`` returns the last-converged stress (never the elastic
predictor, see ``elastic_trial``); see lesson L104.
"""

import numpy as np
import taichi as ti

from ..bricks.anisotropic_plasticity import AssociativeAnisotropicPlasticityBlock
from ..criteria import Hill48Criterion, make_criterion_param_field
from ..utils.exact_zero import exact_zero_like

# Imported from ElasticAnisotropic, not ``orientation``: that module imports this package (cycle).
from .ElasticAnisotropic import _validate_rotation

_SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def hill_P_tensor_np(F, G, H, L, M, N) -> np.ndarray:
    """Material-frame Hill metric ``P`` (3x3x3x3) with ``sigma_eq^2 = sigma_ij P_ijkl sigma_kl``.

    ``(F, G, H, L, M, N) = (0.5, 0.5, 0.5, 1.5, 1.5, 1.5)`` is the von Mises limit.
    """
    P = np.zeros((3, 3, 3, 3), dtype=float)
    Q = np.array(
        [[G + H, -H, -G], [-H, F + H, -F], [-G, -F, F + G]],
        dtype=float,
    )
    for a in range(3):
        for b in range(3):
            P[a, a, b, b] = Q[a, b]
    pair_w = {(0, 1): N, (0, 2): M, (1, 2): L}
    for (i, j), w in pair_w.items():
        half = w / 2.0
        for p, q in ((i, j), (j, i)):
            for r, s in ((i, j), (j, i)):
                P[p, q, r, s] = half
    return P


def _isotropic_raw_stiffness(elastic) -> np.ndarray:
    mu = float(elastic.mu)
    lam = float(elastic.Lame)
    matrix = np.full((6, 6), 0.0, dtype=float)
    matrix[:3, :3] = lam
    matrix[range(3), range(3)] += 2.0 * mu
    matrix[3:, 3:] = np.eye(3) * 2.0 * mu
    return matrix


def _raw_rotation_matrix(rotation: np.ndarray, *, pullback: bool) -> np.ndarray:
    transform = np.empty((6, 6), dtype=float)
    for column, (i, j) in enumerate(_SYM):
        basis = np.zeros((3, 3), dtype=float)
        basis[i, j] = 1.0
        basis[j, i] = 1.0
        rotated = rotation.T @ basis @ rotation if pullback else rotation @ basis @ rotation.T
        for row, (k, l) in enumerate(_SYM):
            transform[row, column] = rotated[k, l]
    return transform


class _LegacyElasticAdapter:
    def __init__(self, elastic):
        self._matrix = _isotropic_raw_stiffness(elastic)

    def raw_voigt_matrix(self):
        return self._matrix.copy()


@ti.data_oriented
class _LegacyHardeningAdapter:
    def __init__(self, hardening):
        self.impl = hardening

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        value = self.impl.get_R(peeq, yield_scale)
        slope = self.impl.get_dR(peeq, yield_scale)
        zero = exact_zero_like(peeq)
        one = zero + 1.0
        return value, one, one, slope, zero, zero

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return (
            self.impl.get_R(peeq, yield_scale),
            self.impl.get_dR(peeq, yield_scale),
        )

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return self.impl.get_dR(peeq, yield_scale)

    @ti.func
    def get_dH(self, edot):
        return exact_zero_like(edot)

    @ti.func
    def get_dQ(self, temperature):
        return exact_zero_like(temperature)


class _LegacyStressCarrier:
    def __init__(self, elastic, hardening):
        self.elastic = _LegacyElasticAdapter(elastic)
        self.plastic = _LegacyHardeningAdapter(hardening)


# Convergence controls are per-call on ``stress_update``; a construction-time knob would be dead.
_DEPRECATED_CONSTRUCTION_CONTROLS = ("max_iter", "tol", "rel_tol", "abs_tol")


def _reject_legacy_construction_controls(kwargs: dict) -> None:
    """Reject convergence-control kwargs at construction."""

    deprecated = sorted(k for k in kwargs if k in _DEPRECATED_CONSTRUCTION_CONTROLS)
    if deprecated:
        raise TypeError(
            f"HillPlasticity convergence control(s) {deprecated} are not accepted "
            "at construction (they would be silently ignored). Pass max_iter=/tol= "
            "per call to stress_update(...), which forwards them into the delegated "
            "Newton return; tol is the dimensionless residual threshold."
        )
    if kwargs:
        raise TypeError(f"HillPlasticity got unexpected keyword argument(s): {sorted(kwargs)}.")


@ti.data_oriented
class HillPlasticity:
    """Hill48 plasticity backed by one generic material-frame anisotropic behaviour."""

    def __init__(self, elastic, hardening, coeffs, R=None, ti_type=ti.f64, **legacy_controls):
        _reject_legacy_construction_controls(legacy_controls)
        self.float_ti = ti_type
        self.elastic = elastic
        self.hardening = hardening
        self.criterion = Hill48Criterion(coeffs, ti_type)
        self.coeffs = self.criterion.coeffs

        if R is None:
            rotation = np.eye(3)
        else:
            rotation = np.asarray(R, dtype=float)
            _validate_rotation(rotation)
            rotation = rotation.copy()
        self.R = rotation

        matrix_type = ti.types.matrix(6, 6, ti_type)
        self._pullback = matrix_type(_raw_rotation_matrix(rotation, pullback=True).tolist())
        self._pushforward = matrix_type(_raw_rotation_matrix(rotation, pullback=False).tolist())

        stress_model = _LegacyStressCarrier(elastic, hardening)
        self.behaviour = AssociativeAnisotropicPlasticityBlock(
            stress_model,
            self.criterion,
            ti_type=ti_type,
            max_iter=50,
            rel_tol=1.0e-12,
            abs_tol=1.0e-12,
        )
        # Host copy of the elastic matrix; kernels read the block's field.
        self.Cmat6 = self.behaviour.C
        self._block = self.behaviour
        # The wrapper's own criterion row, passed to the criterion and the block.
        self.criterion_params = make_criterion_param_field(self.criterion, ti_type)

    @ti.func
    def _sigma_eq(self, sigma):
        sigma_material = self._pullback @ sigma
        return self.criterion.value(sigma_material, 0.0, self.criterion_params[None])

    @ti.func
    def _flow_dir(self, sigma, seq):
        sigma_material = self._pullback @ sigma
        _q, normal_material, _q_p = self.criterion.value_grad(
            sigma_material, 0.0, self.criterion_params[None]
        )
        return self._pushforward @ normal_material

    @ti.func
    def stress_update(
        self,
        eps_tr,
        peeq,
        yield_scale: ti.f64 = 1.0,
        max_iter: ti.i32 = 50,
        tol: ti.f64 = 1e-12,
    ):
        """Return ``(sigma, peeq_new, dlam, plastic, converged)`` for a total trial strain.

        ``max_iter`` / ``tol`` (dimensionless residual) go to the delegated Newton return;
        ``max_iter <= 0`` forces the transactional elastic fallback.
        """

        eps_material = self._pullback @ eps_tr
        zero_stress = exact_zero_like(eps_material)
        result = self.behaviour.update(
            zero_stress,
            eps_material,
            peeq,
            1.0,
            0.0,
            yield_scale,
            self.criterion_params[None],
            max_iter,
            tol,
        )
        sigma_material = result[0]
        peeq_new = result[1]
        dlam = result[5]
        converged = ti.cast(result[9], ti.i32)
        # Failed returns reset dlam; keep the trial classification. see lesson L107
        plastic = ti.cast((dlam > 0.0) or (converged == 0), ti.i32)

        # On failure ``behaviour.update`` already reverted to the last-converged stress.
        sigma_global = self._pushforward @ sigma_material
        if ((max_iter <= 0) or (converged == 0)) and (plastic == 1):
            peeq_new = peeq
            dlam = ti.cast(0.0, self.float_ti)
            converged = ti.cast(0, ti.i32)
        return sigma_global, peeq_new, dlam, plastic, converged

    @ti.func
    def elastic_trial(self, eps_tr):
        """Global-frame elastic predictor ``pushforward @ C @ pullback @ eps_tr``."""

        eps_material = self._pullback @ eps_tr
        return self._pushforward @ (self._block.elastic_operator() @ eps_material)

    @ti.func
    def consistent_tangent(
        self, sigma, peeq_new, dlam, plastic, converged, yield_scale: ti.f64 = 1.0
    ):
        """Return ``(tangent, tangent_ok)`` from the state ``stress_update`` converged.

        Factors the preserved local system once (no second solve). A singular Jacobian
        gives zero with ``tangent_ok == 0``; a non-converged step gives the elastic tangent
        with ``tangent_ok == 0``.
        """

        sigma_material = self._pullback @ sigma
        # Elastic (or failed plastic) step: the elastic operator, valid only if converged.
        tangent_material = self._block.elastic_operator()
        tangent_ok = ti.cast(1, ti.i32)
        if plastic == 1:
            if converged == 1:
                peeq_n = peeq_new - dlam
                tangent_material, tangent_ok = self.behaviour.factored_consistent_tangent(
                    sigma_material,
                    dlam,
                    peeq_n,
                    1.0,
                    0.0,
                    yield_scale,
                    self.criterion_params[None],
                )
            else:
                tangent_ok = ti.cast(0, ti.i32)
        tangent_global = self._pushforward @ tangent_material @ self._pullback
        return tangent_global, tangent_ok
