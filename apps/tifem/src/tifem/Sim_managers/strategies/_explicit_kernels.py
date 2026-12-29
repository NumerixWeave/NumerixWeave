"""Device kernels for explicit kinematics, boundary rates and trial status.

The kinematic kernels preserve the NumPy fallback's operand order and host-computed
scalars so both paths agree bitwise on f64 fields. Import after ``ti.init()``.
Taichi needs evaluated annotations to resolve ``ti.template()`` at kernel extraction.
"""

import taichi as ti


@ti.kernel
def predictor_kernel(
    u: ti.template(),
    u0: ti.template(),
    v: ti.template(),
    a: ti.template(),
    dt: ti.f64,
    half_dt2: ti.f64,
):
    """``u = u0 + dt v + half_dt2 a`` (``half_dt2 = 0.5 * dt**2`` from the host)."""
    for i in u:
        u[i] = u0[i] + dt * v[i] + half_dt2 * a[i]


@ti.kernel
def corrector_kernel(
    v: ti.template(),
    a: ti.template(),
    f: ti.template(),
    v0: ti.template(),
    mass: ti.template(),
    frozen: ti.template(),
    dt: ti.f64,
    c_old: ti.f64,
    c_new: ti.f64,
    mass_per_dof: ti.template(),
    has_frozen: ti.template(),
    keep: ti.template(),
    has_keep: ti.template(),
):
    """``a = -f / m``, ``v = v0 + dt (c_old a_old + c_new a)``; frozen DOFs get ``v = a = 0``.

    ``mass`` is a nodal scalar field (``mass_per_dof`` False) or a per-DOF vector field.
    ``frozen`` is a per-DOF i8 vector field, read only when ``has_frozen``. ``keep`` (a per-DOF
    mask, read only when ``has_keep``) leaves ``v`` and ``a`` untouched on its DOFs: the
    displacement-BC DOFs when ``v0`` is ``v`` itself (in-place archive), whose old velocity
    ``displacement_bc_rates_kernel`` reads after this kernel and then overwrites ``v`` and ``a``.
    """
    for i in v:
        m = mass[i]
        a_new = -f[i] / m
        v_new = v0[i] + dt * (c_old * a[i] + c_new * a_new)
        if ti.static(has_frozen):
            for c in ti.static(range(v.n)):
                if frozen[i][c] != 0:
                    a_new[c] = 0.0
                    v_new[c] = 0.0
        if ti.static(has_keep):
            v_old = v[i]
            a_old = a[i]
            for c in ti.static(range(v.n)):
                if keep[i][c] != 0:
                    a_new[c] = a_old[c]
                    v_new[c] = v_old[c]
        v[i] = v_new
        a[i] = a_new


@ti.kernel
def clear_frozen_constraints(mask: ti.template(), frozen: ti.template()):
    """Remove constraint pairs on mechanically orphaned nodes."""
    for node in mask:
        for component in ti.static(range(mask.n)):
            if frozen[node][component] != 0:
                mask[node][component] = 0


@ti.kernel
def constrained_value_kernel(v: ti.template(), mask: ti.template(), x: ti.template()):
    """``v[mask] = x`` (the prescribed velocity at one end of the step)."""
    for i in v:
        for c in ti.static(range(v.n)):
            if mask[i][c] != 0:
                v[i][c] = x[i][c]


@ti.kernel
def constrained_rate_kernel(
    a: ti.template(),
    mask: ti.template(),
    x_curr: ti.template(),
    x_prev: ti.template(),
    dt: ti.f64,
):
    """``a[mask] = (x_curr - x_prev) / dt`` (velocity-BC acceleration)."""
    for i in a:
        for c in ti.static(range(a.n)):
            if mask[i][c] != 0:
                a[i][c] = (x_curr[i][c] - x_prev[i][c]) / dt


@ti.kernel
def displacement_bc_rates_kernel(
    v: ti.template(),
    a: ti.template(),
    v0: ti.template(),
    mask: ti.template(),
    x_curr: ti.template(),
    x_prev: ti.template(),
    dt: ti.f64,
):
    """On displacement-BC DOFs: ``v = (x_curr - x_prev) / dt``, then ``a = (v - v0) / dt``.

    ``v0`` is read before ``v`` is written: it may be ``v`` itself (in-place archive), whose
    start-of-step value the corrector kept on these DOFs.
    """
    for i in v:
        for c in ti.static(range(v.n)):
            if mask[i][c] != 0:
                v_old = v0[i][c]
                vb = (x_curr[i][c] - x_prev[i][c]) / dt
                v[i][c] = vb
                a[i][c] = (vb - v_old) / dt


# The low bits encode the first failing material index plus one. The upper
# bits report independent finite-state checks without another status read.
INVALID_PHASE_STATE = 1 << 28
INVALID_NODAL_STATE = 1 << 29
INVALID_GP_STATE = 1 << 30
FAILED_MATERIAL_MASK = INVALID_PHASE_STATE - 1


@ti.kernel
def reset_explicit_trial_flags(material_flags: ti.template(), status: ti.template()):
    """Clear the sticky flags before starting a new trial."""
    for flag in ti.static(material_flags):
        flag[None] = 0
    status[None] = 0


@ti.kernel
def reduce_explicit_material_flags(material_flags: ti.template(), status: ti.template()):
    """Record the first reported return-map failure in material execution order."""
    failed = 0
    for index, flag in ti.static(enumerate(material_flags)):
        if failed == 0 and flag[None] != 0:
            failed = index + 1
    status[None] = failed


@ti.kernel
def reduce_explicit_phase_status(phase_failure: ti.template(), status: ti.template()):
    """Add the phase trial's finite-state failure to the common status."""
    if phase_failure[None] != 0:
        ti.atomic_or(status[None], INVALID_PHASE_STATE)


@ti.func
def _nonfinite_vector(vector):
    bad = False
    for component in ti.static(range(vector.n)):
        value = vector[component]
        bad = bad or ti.math.isnan(value) or ti.math.isinf(value)
    return bad


@ti.kernel
def reduce_explicit_nodal_status(
    displacement: ti.template(),
    velocity: ti.template(),
    acceleration: ti.template(),
    force: ti.template(),
    status: ti.template(),
):
    """Add a flag if any updated nodal component is nonfinite."""
    for node in displacement:
        if (
            _nonfinite_vector(displacement[node])
            or _nonfinite_vector(velocity[node])
            or _nonfinite_vector(acceleration[node])
            or _nonfinite_vector(force[node])
        ):
            ti.atomic_or(status[None], INVALID_NODAL_STATE)


@ti.kernel
def ungrouped_step_status(
    displacement: ti.template(),
    velocity: ti.template(),
    acceleration: ti.template(),
    force: ti.template(),
    failed_returns: ti.template(),
    status: ti.template(),
):
    """Set ``status`` nonzero if a nodal component is nonfinite or an entry of a field of the
    tuple ``failed_returns`` is nonzero; else set it to 0."""
    status[None] = 0
    for flags in ti.static(failed_returns):
        for entry in ti.static(range(flags.shape[0])):
            status[None] |= flags[entry]
    for node in displacement:
        if (
            _nonfinite_vector(displacement[node])
            or _nonfinite_vector(velocity[node])
            or _nonfinite_vector(acceleration[node])
            or _nonfinite_vector(force[node])
        ):
            ti.atomic_or(status[None], INVALID_NODAL_STATE)


@ti.kernel
def reduce_explicit_gp_status(
    stress: ti.template(),
    strain: ti.template(),
    scalar_fields: ti.template(),
    status: ti.template(),
):
    """Add a flag if any updated integration-point component is nonfinite."""
    for gp in ti.grouped(stress):
        if _nonfinite_vector(stress[gp]) or _nonfinite_vector(strain[gp]):
            ti.atomic_or(status[None], INVALID_GP_STATE)
    # Plastic scalars may be compact while stress and strain use original rows.
    for field in ti.static(scalar_fields):
        for gp in ti.grouped(field):
            value = field[gp]
            if ti.math.isnan(value) or ti.math.isinf(value):
                ti.atomic_or(status[None], INVALID_GP_STATE)


# Bits of ``explicit_phase_nonfinite_kernel``; residual ``k`` sets ``NONFINITE_PHASE_RESIDUAL << k``.
NONFINITE_FORCE = 1 << 0
NONFINITE_DRIVE = 1 << 1
NONFINITE_PHASE_RESIDUAL = 1 << 2


@ti.kernel
def explicit_phase_nonfinite_kernel(
    forces: ti.template(),
    residuals: ti.template(),
    drives: ti.template(),
    eroded: ti.template(),
    has_eroded: ti.template(),
) -> ti.i32:
    """Which of the inputs of an explicit phase-field step hold a NaN or an infinity, as bits.

    ``forces`` (nodal vectors), ``residuals`` (nodal scalars) and ``drives`` (element and
    Gauss-point scalars) are static tuples, possibly empty. Eroded elements are skipped in
    ``drives``. The damage update itself cannot tell: ``ti.max`` returns its finite operand.
    ``ti.math.isnan`` / ``isinf`` read the bits, which fast math cannot fold away (see lesson
    L392).
    """
    status = ti.i32(0)
    for force in ti.static(forces):
        for node in ti.grouped(force):
            if _nonfinite_vector(force[node]):
                ti.atomic_or(status, NONFINITE_FORCE)
    for k, residual in ti.static(enumerate(residuals)):
        for node in ti.grouped(residual):
            value = residual[node]
            if ti.math.isnan(value) or ti.math.isinf(value):
                ti.atomic_or(status, NONFINITE_PHASE_RESIDUAL << k)
    for drive in ti.static(drives):
        for gp in ti.grouped(drive):
            if ti.static(has_eroded):
                if eroded[gp[0]] != 0:
                    continue
            value = drive[gp]
            if ti.math.isnan(value) or ti.math.isinf(value):
                ti.atomic_or(status, NONFINITE_DRIVE)
    return status
