"""Spatial phase-field consumer for the generalized GTN return.

``GeneralizedGTNPhaseField`` pulls spatial stress/strain into the material frame,
calls the core return, and pushes the result back. Damage is the committed
old-step value, held fixed through the return and its tangent; the persistent
stress is the spatial pre-split ``sigma_pre``.
"""

import taichi as ti

from ticonstit.bricks.damage_coupling import PFDamageCoupling, degrade_stress_voigt, tension_weight

from .generalized_stress_return import (
    STATUS_ALREADY_FAILED,
    STATUS_ELASTIC,
    STATUS_INADMISSIBLE_INPUT,
    STATUS_PLASTIC,
    GeneralizedGTNReturn,
)


@ti.func
def rotate_raw_tensor(value, rotation):
    """Rotate raw tensor components (xx, yy, zz, xy, xz, yz)."""
    tensor = ti.Matrix(
        [
            [value[0], value[3], value[4]],
            [value[3], value[1], value[5]],
            [value[4], value[5], value[2]],
        ]
    )
    rotated = rotation @ tensor @ rotation.transpose()
    return ti.Vector(
        [rotated[0, 0], rotated[1, 1], rotated[2, 2], rotated[0, 1], rotated[0, 2], rotated[1, 2]]
    )


@ti.func
def push_raw_tangent(tangent, rotation):
    """Push a raw stress/strain operator as T C T^-1, without shear rescaling."""
    out = tangent * 0.0
    for j in ti.static(range(6)):
        basis = ti.Vector([tangent[k, 0] * 0.0 for k in range(6)])
        basis[j] = 1.0
        local_basis = rotate_raw_tensor(basis, rotation.transpose())
        spatial_action = rotate_raw_tensor(tangent @ local_basis, rotation)
        for i in ti.static(range(6)):
            out[i, j] = spatial_action[i]
    return out


@ti.func
def split_spatial_tangent(tangent, stress_pre, ws, wt):
    """Fixed-damage split tangent ``L Cep`` with ``L = ws I6 + (wh-ws) delta delta^T/3``.

    ``wh = wt`` for mean stress >= 0, else 1. No symmetrization is applied.
    """
    h = (stress_pre[0] + stress_pre[1] + stress_pre[2]) / 3.0
    wh = tension_weight(h, wt)
    out = ws * tangent
    for j in ti.static(range(6)):
        column_sum = tangent[0, j] + tangent[1, j] + tangent[2, j]
        for i in ti.static(range(3)):
            out[i, j] += (wh - ws) * column_sum / 3.0
    return out


@ti.data_oriented
class GeneralizedGTNPhaseField:
    """Device consumer of a tangent or explicit GTN return under phase-field damage.

    ``rotation`` maps material to spatial coordinates and must be a validated
    proper rotation (not checked here). Commit ``result.sigma_pre`` and
    ``result.mechanical``; ``result.sigma`` is the degraded assembly stress and
    must never be fed back as history. PF history is not updated. On failure
    ``sigma_pre`` is the old stress. Explicit cores return zero tangents.
    """

    def __init__(self, core, coupling):
        if not isinstance(coupling, PFDamageCoupling):
            raise TypeError("coupling must be an already-constructed PFDamageCoupling.")
        if not isinstance(core, GeneralizedGTNReturn):
            raise TypeError("core must be a material-frame spatial-Cauchy GeneralizedGTNReturn.")
        self.core = core
        self.coupling = coupling
        self.float_ti = core.float_ti
        self.implicit = bool(getattr(core, "want_tangent", False))
        if self.implicit and not callable(getattr(core, "material_tangent", None)):
            raise TypeError("implicit core must expose the named material_tangent policy.")
        self.result_type = ti.types.struct(
            mechanical=core.result_type,
            sigma_pre=ti.types.vector(6, self.float_ti),
            sigma=ti.types.vector(6, self.float_ti),
            Cep=ti.types.matrix(6, 6, self.float_ti),
            material_tangent=ti.types.matrix(6, 6, self.float_ti),
            ws=self.float_ti,
            wt=self.float_ti,
            tangent_ok=ti.i32,
        )

    @ti.func
    def integrate_step_p(
        self,
        sigma_n,
        delta_eps,
        state_n,
        dt,
        d_s_old,
        d_t_old,
        yield_scale,
        crit_params,
        row,
        max_iter_override,
        tol_override,
        rotation,
    ):
        """Integrate one step with fixed old damage; inputs and outputs are spatial."""
        ws, wt = self.coupling.degradation_pair(d_s_old, d_t_old)
        zero = ti.cast(0.0, self.float_ti)
        sigma_local = rotate_raw_tensor(sigma_n, rotation.transpose())
        deps_local = rotate_raw_tensor(delta_eps, rotation.transpose())
        weights_ok = (ws == ws) and (wt == wt)
        weights_ok = weights_ok and ws > zero and wt >= zero
        weights_ok = weights_ok and self.core._finite(ws) and self.core._finite(wt)
        # A zero strength is fail-loud at the existing core entry gate.
        scale = zero
        if weights_ok:
            # The return has no trial yet: the spall closure tests the start-of-step mean stress.
            h_n = (sigma_n[0] + sigma_n[1] + sigma_n[2]) / 3.0
            scale = yield_scale * self.coupling.deviatoric_weight(ws, wt, h_n)
        mechanical = self.core.integrate_step_p(
            sigma_local,
            deps_local,
            state_n,
            dt,
            scale,
            crit_params,
            row,
            max_iter_override,
            tol_override,
        )
        if not weights_ok:
            mechanical.converged = 0
            mechanical.tangent_ok = 0
            mechanical.status = STATUS_INADMISSIBLE_INPUT
        out = self.result_type(mechanical=mechanical, ws=ws, wt=wt)
        out.sigma_pre = sigma_n
        if mechanical.converged == 1 and mechanical.status != STATUS_ALREADY_FAILED:
            out.sigma_pre = rotate_raw_tensor(mechanical.sigma, rotation)
        # Stress and tangent share the closure branch of the committed mean stress.
        h_pre = (out.sigma_pre[0] + out.sigma_pre[1] + out.sigma_pre[2]) / 3.0
        ws = self.coupling.deviatoric_weight(ws, wt, h_pre)
        out.ws = ws
        out.sigma = out.sigma_pre
        if weights_ok:
            out.sigma = degrade_stress_voigt(out.sigma_pre, ws, wt)
        out.tangent_ok = mechanical.tangent_ok
        if ti.static(self.implicit):  # compile-time pruning of absent explicit tangent methods
            if mechanical.converged == 1 and (
                mechanical.status == STATUS_ELASTIC or mechanical.status == STATUS_PLASTIC
            ):
                if mechanical.tangent_ok == 1:
                    spatial_cep = push_raw_tangent(mechanical.Cep, rotation)
                    out.Cep = split_spatial_tangent(spatial_cep, out.sigma_pre, ws, wt)
                    out.material_tangent = out.Cep
                else:
                    spatial_policy = push_raw_tangent(
                        self.core.material_tangent(mechanical, crit_params), rotation
                    )
                    out.material_tangent = split_spatial_tangent(
                        spatial_policy, out.sigma_pre, ws, wt
                    )
        return out


__all__ = [
    "GeneralizedGTNPhaseField",
    "push_raw_tangent",
    "rotate_raw_tensor",
    "split_spatial_tangent",
]
