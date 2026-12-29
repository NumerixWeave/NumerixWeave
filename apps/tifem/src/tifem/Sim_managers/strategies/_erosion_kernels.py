"""Device kernels of the erosion pass (``_erosion.ErosionDriver``): ledger, collapse latch, events.

A step in which nothing erodes reads only scalars back: the energy-ledger increments are one
reduction over the nodal fields and the driver's previous-step copies, the kinetic and element
energies of a log row another, and the collapse trigger compares each live element's current
``V / A_max`` (``_cfl_kernels.element_dilatational_length``, the length the deformed-mesh CFL
uses) with its reference on the device.

An erosion event compacts its new elements into a fixed buffer, finds the orphans from integer
live-element counts per node (exact in any order), keeps the old mass on the nodes no new
element touches, restates the acceleration and the masses elementwise (``a m_old / m_new``, as
numpy forms it, no fused sums; see lesson L504) and applies the freeze, the phase pin, the
previous-copy restatement and the damage-lump fill as masked assignments. All of these equal
the numpy event bit for bit; the event's kinetic work is a sum like the ledger's.

The sums accumulate in f64 by atomic adds, so their last bits depend on the thread schedule;
the collapse comparison is per element and does not.

Imported lazily (after ``ti.init()``); no ``from __future__ import annotations`` here: string
annotations break ``ti.template()`` resolution at kernel extraction.
"""

import taichi as ti

from tifem.Sim_managers.strategies._cfl_kernels import element_dilatational_length
from tifem.Sim_managers.strategies._explicit_kernels import _nonfinite_vector
from tisolvers.utils.reductions import finite

# ``mask_kind`` of a Dirichlet mask: absent, i8 vector field (node)[c], scalar field (node),
# scalar field (node, c).
MASK_NONE, MASK_VECTOR, MASK_NODE, MASK_NODE_COMP = 0, 1, 2, 3


@ti.kernel
def element_lengths_kernel(
    pos: ti.template(),
    u: ti.template(),
    icon: ti.template(),
    use_u: ti.template(),
    out: ti.template(),
):
    """``out[e]`` = dilatational length of every element at ``pos (+ u when use_u)``."""
    for e in range(icon.shape[0]):
        out[e] = element_dilatational_length(pos, u, use_u, icon, e)


@ti.kernel
def collapse_latch_kernel(
    pos: ti.template(),
    u: ti.template(),
    icon: ti.template(),
    eroded: ti.template(),
    reason: ti.template(),
    length_ref: ti.template(),
    ratio: ti.f64,
    state: ti.i32,
    code: ti.i32,
) -> ti.i32:
    """Latch the live elements whose length at ``pos + u`` is below ``ratio x length_ref``.

    They get ``eroded = state`` and ``reason = code``; returns how many. A nonfinite length
    never compares below, as in the numpy form.
    """
    count = 0
    for e in range(icon.shape[0]):
        if eroded[e] == 0:
            length = element_dilatational_length(pos, u, True, icon, e)
            if length < ratio * length_ref[e]:
                eroded[e] = ti.cast(state, ti.i8)
                reason[e] = ti.cast(code, ti.i8)
                count += 1
    return count


@ti.func
def _masked(mask: ti.template(), kind: ti.template(), node, comp):
    hit = False
    if ti.static(kind == MASK_VECTOR):
        hit = mask[node][comp] != 0
    elif ti.static(kind == MASK_NODE):
        hit = mask[node] != 0
    elif ti.static(kind == MASK_NODE_COMP):
        hit = mask[node, comp] != 0
    return hit


@ti.kernel
def ledger_step_kernel(
    u: ti.template(),
    force: ti.template(),
    acc: ti.template(),
    vel: ti.template(),
    mass: ti.template(),
    u_prev: ti.template(),
    f_prev: ti.template(),
    r_prev: ti.template(),
    a_prev: ti.template(),
    v_prev: ti.template(),
    wall: ti.template(),
    has_wall: ti.template(),
    mask_a: ti.template(),
    kind_a: ti.template(),
    mask_b: ti.template(),
    kind_b: ti.template(),
    owned: ti.template(),
    owned_only: ti.template(),
    dt: ti.f64,
) -> ti.types.vector(6, ti.f64):
    """Ledger increments of one accepted step; then ``u, F, R = M a + F, a`` become the previous copies.

    Returns ``sum (F_prev + F) . du``, ``sum (R_prev + R) . du``, ``sum m (a.a - a_prev.a_prev)``
    and the kinematic defect ``m [1/2 (v.v - v*.v*) - 1/2 (a_prev + a) . du~]`` summed over the
    touching wall dofs (``wall``), the other Dirichlet dofs (``mask_a`` / ``mask_b``) and the
    rest (module docstring of ``_erosion``). ``mass`` is the corrector's nodal mass. The previous
    velocity copy is left to the caller: it is taken after the erosion pass. With ``owned_only``
    the sums run over the nodes with ``owned != 0`` (a node on a cut is held by several ranks and
    counted by its owner); the previous copies are written on every node either way.
    """
    sums = ti.Vector.zero(ti.f64, 6)
    half_dt2 = 0.5 * dt * dt
    for i in u:
        m = ti.cast(mass[i], ti.f64)
        ui = ti.cast(u[i], ti.f64)
        fi = ti.cast(force[i], ti.f64)
        ai = ti.cast(acc[i], ti.f64)
        vi = ti.cast(vel[i], ti.f64)
        u0 = u_prev[i]
        a0 = a_prev[i]
        v0 = v_prev[i]
        du = ui - u0
        ri = m * ai + fi
        w_f = ((f_prev[i] + fi) * du).sum()
        w_r = ((r_prev[i] + ri) * du).sum()
        c = (m * (ai * ai - a0 * a0)).sum()
        du_tilde = ui - (u0 + dt * v0 + half_dt2 * a0)
        v_star = v0 + 0.5 * dt * (a0 + ai)
        defect = m * (0.5 * (vi * vi - v_star * v_star) - 0.5 * (a0 + ai) * du_tilde)
        e_wall = 0.0
        e_bc = 0.0
        e_other = 0.0
        for k in ti.static(range(3)):
            on_wall = False
            if ti.static(has_wall):
                on_wall = wall[i][k] != 0
            if on_wall:
                e_wall += defect[k]
            elif _masked(mask_a, kind_a, i, k) or _masked(mask_b, kind_b, i, k):
                e_bc += defect[k]
            else:
                e_other += defect[k]
        if ti.static(owned_only):
            # A weight, not a branch: see ledger_row_kernel on branch-dependent adds.
            weight = ti.select(owned[i] != 0, ti.f64(1.0), ti.f64(0.0))
            sums += weight * ti.Vector([w_f, w_r, c, e_wall, e_bc, e_other], dt=ti.f64)
        else:
            sums += ti.Vector([w_f, w_r, c, e_wall, e_bc, e_other], dt=ti.f64)
        u_prev[i] = ui
        f_prev[i] = fi
        r_prev[i] = ri
        a_prev[i] = ai
    return sums


@ti.kernel
def reaction_kernel(
    mass: ti.template(), acc: ti.template(), force: ti.template(), out: ti.template()
):
    """``out = M a + F`` with the corrector's nodal mass."""
    for i in out:
        out[i] = ti.cast(mass[i], ti.f64) * ti.cast(acc[i], ti.f64) + ti.cast(force[i], ti.f64)


@ti.kernel
def copy_vector_kernel(src: ti.template(), dst: ti.template()):
    for i in dst:
        dst[i] = ti.cast(src[i], ti.f64)


@ti.kernel
def copy_vectors_kernel(src: ti.template(), dst: ti.template()):
    """Copy each field of the static tuple ``src`` into the same-position field of ``dst``."""
    for k in ti.static(range(len(src))):
        for i in dst[k]:
            dst[k][i] = src[k][i]


@ti.kernel
def ledger_row_kernel(
    vel: ti.template(), mass: ti.template(), work: ti.template(), eroded: ti.template()
) -> ti.types.vector(4, ti.f64):
    """``sum m v.v`` (physical mass), live and eroded ``sum W_e``, and the eroded count.

    Each sum is a scalar with one unconditional add per iteration: Taichi then reduces it per
    thread before the atomic add. Branch-dependent adds to vector components were not reduced
    and serialized on the atomics (3.7 s per call at 2.9 M elements on the CPU, against 0.9 ms).
    The accumulators are f64 whatever ``default_fp`` is: an f32 run would otherwise sum the
    ledger in f32 (and count past 2^24 inexactly).
    """
    zero = ti.cast(0.0, ti.f64)
    one = ti.cast(1.0, ti.f64)
    kinetic = zero
    live = zero
    gone = zero
    count = zero
    for i in vel:
        v = ti.cast(vel[i], ti.f64)
        kinetic += ti.cast(mass[i], ti.f64) * v.dot(v)
    for e in work:
        w = ti.cast(work[e], ti.f64)
        eroded_e = eroded[e] != 0
        live += ti.select(eroded_e, zero, w)
        gone += ti.select(eroded_e, w, zero)
        count += ti.select(eroded_e, one, zero)
    return ti.Vector([kinetic, live, gone, count], dt=ti.f64)


@ti.kernel
def zero_on_mask_kernel(fields: ti.template(), mask: ti.template()):
    """Every component of every field of the static tuple ``fields`` := 0 where ``mask != 0``.

    Assigned, not scaled, as the numpy ``data[mask] = 0.0`` (a NaN would survive ``*= 0``).
    """
    for k in ti.static(range(len(fields))):
        for i in mask:
            if mask[i] != 0:
                for c in ti.static(range(fields[k].n)):
                    fields[k][i][c] = 0.0


@ti.kernel
def fill_on_mask_kernel(fields: ti.template(), mask: ti.template(), value: ti.f64):
    """Every scalar field of the static tuple ``fields`` := ``value`` where ``mask != 0``."""
    for k in ti.static(range(len(fields))):
        for i in mask:
            if mask[i] != 0:
                fields[k][i] = value


@ti.kernel
def restate_frozen_reaction_kernel(
    r_prev: ti.template(), f_prev: ti.template(), mask: ti.template()
):
    """``R_prev := F_prev`` where ``mask != 0``: the reaction ``M a + F`` of a frozen node (``a = 0``)."""
    for i in mask:
        if mask[i] != 0:
            r_prev[i] = f_prev[i]


@ti.kernel
def phase_mass_violations_kernel(mass: ti.template(), orphan: ti.template()) -> ti.i32:
    """Nodes where a rebuilt damage lump breaks its support.

    Nonfinite, not positive on a live node, or nonzero on an orphan (``orphan != 0``). The
    nonfinite test reads the exponent bits, which fast math cannot fold away (see lesson L392).
    """
    count = 0
    for i in mass:
        m = ti.cast(mass[i], ti.f64)
        bad = not finite(m)
        if orphan[i] != 0:
            bad = bad or m != 0.0
        else:
            bad = bad or not m > 0.0
        if bad:
            count += 1
    return count


@ti.kernel
def nonfinite_vectors_kernel(fields: ti.template()) -> ti.i32:
    """Number of nodes with a nonfinite component in any field of the static tuple ``fields``."""
    count = 0
    for k in ti.static(range(len(fields))):
        for i in fields[k]:
            if _nonfinite_vector(fields[k][i]):
                count += 1
    return count


@ti.kernel
def referenced_nodes_kernel(icon: ti.template(), referenced: ti.template()):
    """``referenced[node] = 1`` for every node of the connectivity ``icon`` (nelem, nverts)."""
    for e, a in icon:
        referenced[icon[e, a]] = ti.cast(1, ti.i8)


@ti.kernel
def orphan_masks_kernel(
    icon: ti.template(),
    eroded: ti.template(),
    referenced: ti.template(),
    count_mech: ti.template(),
    count_pf: ti.template(),
    orphan_mech: ti.template(),
    orphan_pf: ti.template(),
    pressure_only: ti.template(),
) -> ti.types.vector(2, ti.i32):
    """Orphan masks from integer live-element counts per node; returns how many of each.

    A node is an orphan when some element references it and none of those is live. Mechanical
    live means ``eroded == 0``, or ``eroded != 2`` under ``compression_only`` (a pressure-only
    element keeps its mass); phase-field live means ``eroded == 0``. Without
    ``pressure_only`` the two are the same and only the mechanical mask is written. Integer
    atomic counts are exact in any order.
    """
    for i in count_mech:
        count_mech[i] = 0
        if ti.static(pressure_only):
            count_pf[i] = 0
    for e, a in icon:
        node = icon[e, a]
        state = eroded[e]
        if ti.static(pressure_only):
            if state != 2:
                ti.atomic_add(count_mech[node], 1)
            if state == 0:
                ti.atomic_add(count_pf[node], 1)
        else:
            if state == 0:
                ti.atomic_add(count_mech[node], 1)
    n_mech = 0
    n_pf = 0
    for i in count_mech:
        used = referenced[i] != 0
        mech = used and count_mech[i] == 0
        orphan_mech[i] = ti.cast(mech, ti.i8)
        if mech:
            n_mech += 1
        if ti.static(pressure_only):
            pf = used and count_pf[i] == 0
            orphan_pf[i] = ti.cast(pf, ti.i8)
            if pf:
                n_pf += 1
    if ti.static(not pressure_only):
        n_pf = n_mech
    return ti.Vector([n_mech, n_pf])


@ti.kernel
def compact_new_elements_kernel(
    reason: ti.template(), eroded: ti.template(), slot: ti.template(), out: ti.template()
) -> ti.types.vector(3, ti.i32):
    """Write ``(element, reason, latch)`` of every element with ``reason != 0`` into ``out``.

    Slots are taken by an atomic counter (``slot``, 0-d), so the order of the entries is not
    defined; entries past ``out``'s capacity are dropped. Returns the number of new elements
    (all of them, also those dropped), the number of eroded elements and the number of
    deleted ones (latch 2).
    """
    slot[None] = 0
    n_new = 0
    n_eroded = 0
    n_deleted = 0
    for e in reason:
        if eroded[e] != 0:
            n_eroded += 1
        if eroded[e] == 2:
            n_deleted += 1
        code = ti.cast(reason[e], ti.i32)
        if code != 0:
            n_new += 1
            k = ti.atomic_add(slot[None], 1)
            if k < out.shape[0]:
                out[k] = ti.Vector([e, code, ti.cast(eroded[e], ti.i32)])
    return ti.Vector([n_new, n_eroded, n_deleted])


@ti.kernel
def new_orphan_nodes_kernel(
    new: ti.template(),
    n_new: ti.i32,
    gone_state: ti.i32,
    icon: ti.template(),
    orphan: ti.template(),
    slot: ti.template(),
    out: ti.template(),
) -> ti.i32:
    """Write the orphan nodes of the new elements whose latch is ``>= gone_state`` into ``out``.

    ``new`` holds ``n_new`` entries of ``compact_new_elements_kernel``. A node shared by two
    such elements is written twice. Returns how many were found (also those past ``out``'s
    capacity, which are dropped).
    """
    slot[None] = 0
    found = 0
    for k in range(n_new):
        entry = new[k]
        if entry[2] >= gone_state:
            for a in range(icon.shape[1]):
                node = icon[entry[0], a]
                if orphan[node] != 0:
                    found += 1
                    j = ti.atomic_add(slot[None], 1)
                    if j < out.shape[0]:
                        out[j] = node
    return found


@ti.kernel
def copy_scalar_kernel(src: ti.template(), dst: ti.template()):
    for i in dst:
        dst[i] = ti.cast(src[i], ti.f64)


@ti.kernel
def mark_touched_kernel(
    icon: ti.template(),
    reason: ti.template(),
    eroded: ti.template(),
    gone_state: ti.i32,
    touched: ti.template(),
):
    """``touched`` := the nodes of this step's new elements whose latch is ``>= gone_state``."""
    for i in touched:
        touched[i] = ti.cast(0, ti.i8)
    for e, a in icon:
        if reason[e] != 0 and eroded[e] >= gone_state:
            touched[icon[e, a]] = ti.cast(1, ti.i8)


@ti.kernel
def keep_untouched_mass_kernel(
    mass: ti.template(),
    mass_old: ti.template(),
    touched: ti.template(),
    orphan: ti.template(),
    rtol: ti.f64,
    write: ti.template(),
) -> ti.types.vector(2, ti.i32):
    """Check, and with ``write`` keep, the old mass on the live nodes no new element touches.

    The reassembly adds the same element shares to such a node, but with atomic adds whose
    order (on a parallel backend) can move its last bits; ``write`` keeps ``mass_old`` there
    exactly. Returns the number of nodes whose (kept) mass breaks the surviving support
    (nonfinite, not positive on a live node, or nonzero on an orphan; exponent test, see lesson
    L392) and the number of untouched live nodes whose rebuilt mass differs from ``mass_old`` by
    more than ``rtol`` of the larger: more than reordering noise, so an element was removed
    without being listed as new and ``touched`` is not the set of changed nodes.
    """
    count = 0
    drift = 0
    for i in mass:
        if touched[i] == 0 and orphan[i] == 0:
            rebuilt = ti.cast(mass[i], ti.f64)
            old = mass_old[i]
            if not ti.abs(rebuilt - old) <= rtol * ti.max(ti.abs(rebuilt), ti.abs(old)):
                drift += 1
            if ti.static(write):
                mass[i] = old
        m = ti.cast(mass[i], ti.f64)
        bad = not finite(m)
        if orphan[i] != 0:
            bad = bad or m != 0.0
        else:
            bad = bad or not m > 0.0
        if bad:
            count += 1
    return ti.Vector([count, drift])


@ti.func
def _restated(m_new, m_old, a):
    """``a m_old / m_new`` as numpy forms it (the ratio first); 0 where ``m_new`` is not positive."""
    out = ti.Vector.zero(ti.f64, 3)
    if m_new > 0.0:
        out = a * (m_old / m_new)
    return out


@ti.kernel
def erosion_energy_kernel(
    mass: ti.template(),
    m_old: ti.template(),
    vel: ti.template(),
    acc: ti.template(),
    orphan: ti.template(),
    touched: ti.template(),
    h: ti.f64,
) -> ti.types.vector(3, ti.f64):
    """Kinetic work of a mass rebuild, before any state is written.

    Over the touched nodes and the orphans (the only ones whose mass changes), with ``m_new`` =
    the rebuilt ``mass`` (0 on orphans) and ``a_new = a m_old / m_new``:
    ``sum m_old (v.v / 2 - h a.a) - m_new (v.v / 2 - h a_new.a_new)`` (booked as
    ``E_kin_eroded``), ``sum m_new a_new.a_new - m_old a.a`` (the change of ``C``'s last term)
    and the number of nodes with a nonfinite ``a_new``. The accumulators are f64 whatever
    ``default_fp`` is.
    """
    zero = ti.cast(0.0, ti.f64)
    one = ti.cast(1.0, ti.f64)
    work = zero
    dama = zero
    bad = zero
    for i in mass:
        if touched[i] != 0 or orphan[i] != 0:
            m_n = ti.cast(mass[i], ti.f64)
            if orphan[i] != 0:
                m_n = zero
            m_o = ti.cast(m_old[i], ti.f64)
            v = ti.cast(vel[i], ti.f64)
            a = ti.cast(acc[i], ti.f64)
            a_n = _restated(m_n, m_o, a)
            vv = 0.5 * v * v
            before = m_o * (vv - h * a * a)
            after = m_n * (vv - h * a_n * a_n)
            work += (before - after).sum()
            dama += (m_n * a_n * a_n - m_o * a * a).sum()
            nonfinite = False
            for c in ti.static(range(3)):
                nonfinite = nonfinite or not finite(a_n[c])
            bad += ti.select(nonfinite, one, zero)
    return ti.Vector([work, dama, bad], dt=ti.f64)


@ti.kernel
def erosion_restate_kernel(
    mass: ti.template(),
    m_kin: ti.template(),
    acc: ti.template(),
    orphan: ti.template(),
    touched: ti.template(),
    m_corr: ti.template(),
    frozen: ti.template(),
    mass_dev: ti.template(),
    write_mass_dev: ti.template(),
):
    """Restate the state at the rebuilt mass on the touched nodes and the orphans.

    ``a := a m_kin / m_new`` (0 on orphans), ``m_kin := m_new`` (0 on orphans), the corrector
    mass ``m_corr`` and ``mass`` := ``m_new`` with the placeholder 1 on orphans, ``frozen``
    (per dof) := the orphan flag, and the corrector's own nodal mass ``mass_dev`` when it is a
    separate field (``write_mass_dev``). Elementwise, no sums: the numpy arithmetic exactly.
    Any other node keeps every value: its mass is unchanged, and ``a * (m / m)`` need not be
    ``a`` where the backend compiles with unsafe floating-point math (CUDA).
    """
    for i in mass:
        is_orphan = orphan[i] != 0
        if touched[i] != 0 or is_orphan:
            m_n = ti.cast(mass[i], ti.f64)
            if is_orphan:
                m_n = ti.cast(0.0, ti.f64)
            a = ti.cast(acc[i], ti.f64)
            a_n = _restated(m_n, ti.cast(m_kin[i], ti.f64), a)
            for c in ti.static(range(3)):
                acc[i][c] = a_n[c]
            m_solve = ti.select(is_orphan, ti.cast(1.0, ti.f64), m_n)
            m_kin[i] = m_n
            m_corr[i] = m_solve
            mass[i] = m_solve
            if ti.static(write_mass_dev):
                mass_dev[i] = m_solve
            for c in ti.static(range(frozen.n)):
                frozen[i][c] = ti.cast(is_orphan, ti.i8)


@ti.kernel
def compact_touched_kernel(
    touched: ti.template(),
    m_corr: ti.template(),
    slot: ti.template(),
    ids: ti.template(),
    values: ti.template(),
) -> ti.i32:
    """Write the touched nodes and their corrector mass into ``ids`` / ``values``; return how many.

    The order is not defined; entries past the capacity are dropped (the count is still exact).
    """
    slot[None] = 0
    n = 0
    for i in touched:
        if touched[i] != 0:
            n += 1
            k = ti.atomic_add(slot[None], 1)
            if k < ids.shape[0]:
                ids[k] = i
                values[k] = m_corr[i]
    return n


@ti.kernel
def live_elements_kernel(
    icon: ti.template(), eroded: ti.template(), gone_state: ti.i32, live: ti.template()
):
    """``live[node]`` = number of this mesh piece's elements with ``eroded < gone_state`` at the node.

    ``gone_state`` 1 counts the elements with a phase field, and under ``delete`` those with mass;
    2 those with mass under ``compression_only``, whose pressure-only elements (latch 1) keep it.
    An f64 field, so that it is summed over the ranks on the schedule of the nodal scalars;
    counts are integers far below 2^53, so the atomic adds and the sums are exact in any order.
    """
    for i in live:
        live[i] = ti.f64(0.0)
    for e, a in icon:
        if eroded[e] < gone_state:
            ti.atomic_add(live[icon[e, a]], ti.f64(1.0))


@ti.kernel
def shared_orphans_kernel(
    live: ti.template(),
    live_before: ti.template(),
    referenced: ti.template(),
    orphan: ti.template(),
    touched: ti.template(),
) -> ti.i32:
    """Orphans and touched nodes from live-element counts summed over the ranks.

    ``orphan`` := referenced nodes without a live element on any rank, ``touched`` := nodes that
    lost one since ``live_before``, which becomes ``live``. Every rank that holds a node reaches
    the same answer, also one whose own elements did not change. Returns how many of the held
    nodes are orphans.
    """
    n = 0
    for i in live:
        gone = referenced[i] != 0 and live[i] == ti.f64(0.0)
        orphan[i] = ti.cast(gone, ti.i8)
        touched[i] = ti.cast(live[i] < live_before[i], ti.i8)
        live_before[i] = live[i]
        if gone:
            n += 1
    return n


@ti.kernel
def shared_phase_orphans_kernel(
    live: ti.template(), referenced: ti.template(), orphan: ti.template()
) -> ti.i32:
    """``orphan`` := referenced nodes whose summed count ``live`` is zero; returns how many are held."""
    n = 0
    for i in live:
        gone = referenced[i] != 0 and live[i] == ti.f64(0.0)
        orphan[i] = ti.cast(gone, ti.i8)
        if gone:
            n += 1
    return n


@ti.kernel
def owned_mass_kernel(mass: ti.template(), owned: ti.template(), out: ti.template()):
    """``out`` = ``mass`` on the nodes this rank owns, 0 on the others."""
    for i in out:
        out[i] = ti.select(owned[i] != 0, ti.cast(mass[i], ti.f64), ti.f64(0.0))


@ti.kernel
def owned_masks_kernel(
    orphan: ti.template(),
    touched: ti.template(),
    owned: ti.template(),
    orphan_owned: ti.template(),
    touched_owned: ti.template(),
):
    """The two node masks restricted to the nodes this rank owns."""
    for i in owned:
        orphan_owned[i] = ti.cast(orphan[i] != 0 and owned[i] != 0, ti.i8)
        touched_owned[i] = ti.cast(touched[i] != 0 and owned[i] != 0, ti.i8)
