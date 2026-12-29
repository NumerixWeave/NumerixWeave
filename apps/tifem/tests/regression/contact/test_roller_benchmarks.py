"""Roller benchmarks against closed-form references.

Hertz line contact on an elastic slab (Johnson, *Contact Mechanics*, ch. 4), three-point
bending of a Timoshenko beam on three seated rollers (first stroke from the unloaded state, and
a pin line moved to the top face), and one deck run under the quasi-static and the explicit
strategy. The 2 % and 5 % tolerances are provisional until a refinement study fixes them.
"""

import math

import numpy as np
import pytest
import taichi as ti
from _helpers.roller_decks import (
    build_manager,
    deck,
    elastic,
    every,
    fixed,
    graded_mesh,
    history_rows,
    mechanical,
    near,
    ramp,
    roller,
    rollers_of,
    sim_of,
    unprojected_residual,
)

E = 1000.0
NU = 0.3


def _graded(fine_half, h, outer, growth=1.25):
    """Symmetric coordinates on ``[-outer, outer]``: spacing ``h`` on ``|x| <= fine_half``, then
    growing by ``growth`` per element."""
    right = list(np.arange(0.0, fine_half + 0.5 * h, h))
    step = h
    while right[-1] < outer - 1e-12:
        step *= growth
        right.append(min(right[-1] + step, outer))
    if outer - right[-2] < 0.5 * step:  # merge a sliver at the edge
        right.pop(-2)
    right = np.asarray(right)
    return np.concatenate([-right[:0:-1], right])


def _one_sided(fine_depth, h, depth, growth=1.25):
    """Coordinates from ``0`` down to ``-depth``: spacing ``h`` to ``fine_depth``, then growing."""
    down = list(np.arange(0.0, fine_depth + 0.5 * h, h))
    step = h
    while down[-1] < depth - 1e-12:
        step *= growth
        down.append(min(down[-1] + step, depth))
    if depth - down[-2] < 0.5 * step:
        down.pop(-2)
    return -np.asarray(down[::-1])


# ----------------------------------------------------------------------------- Hertz


@pytest.mark.slow
def test_hertz_line_contact(fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch):
    from tifem.Sim_managers.factories.contact_factory import tributary_areas

    radius, a_target, thickness, h = 1.0, 0.04, 0.01, 0.005
    e_star = E / (1.0 - NU**2)
    xs = _graded(2.0 * a_target, h, 0.5)  # width 1.0 = 25 a
    zs = _one_sided(2.0 * a_target, h, 0.8)  # depth 0.8 = 20 a
    mesh = graded_mesh(
        xs,
        [0.0, thickness],
        zs,
        {"top": near(2, 0.0), "bottom": near(2, -0.8), "all": lambda p: np.ones(len(p), bool)},
    )
    nose = roller(
        "nose",
        "top",
        axis=(0.0, 1.0, 0.0),
        radius=radius,
        center=(0.0, 0.5 * thickness, 0.5),
        penalty=50.0 * e_star / a_target,
        travel=(0.0, 0.0, -1.0),
        amplitude=ramp(0.0, 3.0e-3),
    )
    raw = deck(
        tmp_path,
        rollers=[nose],
        dirichlet=[fixed("bottom"), fixed("all", ("y",))],
        materials=[elastic(0, [0], E, NU)],
        n_steps=4,
        dt=0.25,
        rtol=1.0e-11,
    )
    manager = build_manager(monkeypatch, mesh, raw)
    manager.run()

    rollers = rollers_of(manager)
    sim = sim_of(manager)
    work = ti.Vector.field(3, sim.Force.dtype, shape=sim.Force.shape)
    rollers.assemble_fext(None, work, add=False)
    force = work.to_numpy()
    top = mesh.point_sets["top"]
    conn = mesh.El_dict["hexahedron"]["connectivity"]
    pressure = force[top, 2] * -1.0 / tributary_areas(conn, mesh.XYZnp, top)
    x = mesh.XYZnp[top, 0]

    p_line = -force[:, 2].sum() / thickness  # P' per unit thickness
    base = unprojected_residual(manager)[mesh.point_sets["bottom"], 2].sum()
    assert base == pytest.approx(p_line * thickness, rel=1e-6)

    a_hertz = math.sqrt(4.0 * p_line * radius / (math.pi * e_star))
    p0_hertz = 2.0 * p_line / (math.pi * a_hertz)
    assert 0.025 <= a_hertz <= 0.075, "the stroke no longer puts the contact in the refined zone"
    assert a_hertz / radius <= 0.05

    active = pressure > 0.0
    a_measured = np.abs(x[active]).max()
    assert abs(a_measured - a_hertz) <= max(h, 0.05 * a_hertz)
    assert pressure.max() == pytest.approx(p0_hertz, rel=0.05)
    inside = np.abs(x) < a_hertz - h
    profile = p0_hertz * np.sqrt(1.0 - (x[inside] / a_hertz) ** 2)
    rms = math.sqrt(np.mean((pressure[inside] - profile) ** 2))
    assert rms <= 0.05 * p0_hertz


# ----------------------------------------------------------------------------- beams


def _beam(span, *, pin_height=0.0, he=0.125, depth=1.0, width=0.25):
    """Beam of the given span between support stations, overhang ``he * 4`` on each side."""
    half = 0.5 * span + 4 * he
    xs = np.linspace(-half, half, round(2 * half / he) + 1)
    ys = np.linspace(0.0, width, 3)
    zs = np.linspace(-0.5 * depth, 0.5 * depth, round(depth / he) + 1)
    return graded_mesh(
        xs,
        ys,
        zs,
        {
            "top": near(2, 0.5 * depth),
            "bottom": near(2, -0.5 * depth),
            "midwidth": near(1, 0.5 * width),
            "pin": every(near(0, 0.0), near(2, pin_height)),
            "midplane_mid": every(near(0, 0.0), near(2, 0.0)),
            "midplane_supports": every(
                lambda p: np.isclose(np.abs(p[:, 0]), 0.5 * span), near(2, 0.0)
            ),
        },
    )


def _beam_deck(tmp_path, span, stroke, *, explicit=False, n_steps=2, hold=None, penalty=4.0e5):
    width, depth, r = 0.25, 1.0, 0.5
    gap = 0.1
    amplitude = ramp(0.0, stroke) if hold is None else ramp(0.0, stroke, t_end=hold[0])
    rollers = [
        roller(
            "nose",
            "top",
            axis=(0.0, 1.0, 0.0),
            radius=r,
            center=(0.0, 0.5 * width, 0.5 * depth + r + gap),
            penalty=penalty,
            travel=(0.0, 0.0, -1.0),
            amplitude=amplitude,
        ),
        *(
            roller(
                name,
                "bottom",
                axis=(0.0, 1.0, 0.0),
                radius=r,
                center=(x, 0.5 * width, -0.5 * depth - r - gap),
                penalty=penalty,
            )
            for name, x in (("support_left", -0.5 * span), ("support_right", 0.5 * span))
        ),
    ]
    kwargs = {"n_steps": n_steps, "dt": 1.0 / n_steps}
    if hold is not None:
        kwargs = {"n_steps": None, "total": hold[1], "dt": 1.0}
    raw = deck(
        tmp_path,
        rollers=rollers,
        dirichlet=[fixed("midwidth", ("y",)), fixed("pin", ("x",))],
        materials=[elastic(0, [0], E, NU)],
        explicit=explicit,
        rtol=1.0e-11,
        **kwargs,
    )
    # The hold average needs every explicit step in the history.
    raw["contact"]["history_every"] = 1
    return raw


def _timoshenko(load, span, depth=1.0, width=0.25):
    inertia = width * depth**3 / 12.0
    shear = E / (2.0 * (1.0 + NU))
    return load * span**3 / (48.0 * E * inertia) + load * span / (
        4.0 * (5.0 / 6.0) * shear * width * depth
    )


def _deflection(manager, mesh):
    u = np.asarray(sim_of(manager).Displacement.to_numpy(), dtype=np.float64)
    mid = u[mesh.point_sets["midplane_mid"], 2].mean()
    supports = u[mesh.point_sets["midplane_supports"], 2].mean()
    return supports - mid  # positive downward


def _balance(row):
    fz = [float(row[f"{name}_Fz"]) for name in ("nose", "support_left", "support_right")]
    return abs(sum(fz)) / abs(fz[0])


@pytest.mark.slow
def test_timoshenko_three_point_bending(fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch):
    span = 8.0
    mesh = _beam(span)
    manager = build_manager(monkeypatch, mesh, _beam_deck(tmp_path, span, 4.0e-3))
    manager.run()
    last = history_rows(tmp_path / "out")[-1]
    load = float(last["P"])
    assert load > 0.0
    deflection = _deflection(manager, mesh)
    assert deflection / span <= 1.0e-3
    assert deflection == pytest.approx(_timoshenko(load, span), rel=0.02)
    assert _balance(last) <= 1.0e-6
    pin = unprojected_residual(manager)[mesh.point_sets["pin"], 0].sum()
    assert abs(pin) <= 1.0e-4 * load


@pytest.mark.slow
def test_first_stroke_from_the_seated_unloaded_state(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """One Newton step from zero preload converges (no cut-back is configured) with all three
    rollers active; moving the pin line to the top face changes neither the deflection nor the
    zero pin reaction."""
    span = 8.0
    results = {}
    for name, height in (("midplane", 0.0), ("top", 0.5)):
        mesh = _beam(span, pin_height=height)
        out = tmp_path / name
        manager = build_manager(monkeypatch, mesh, _beam_deck(out, span, 4.0e-3, n_steps=1))
        manager.run()
        (row,) = history_rows(out / "out")
        assert all(
            int(row[f"{r}_n_active"]) >= 1 for r in ("nose", "support_left", "support_right")
        )
        assert _balance(row) <= 1.0e-6
        load = float(row["P"])
        pin = unprojected_residual(manager)[mesh.point_sets["pin"], 0].sum()
        assert abs(pin) <= 1.0e-4 * load
        results[name] = (_deflection(manager, mesh), load)
    assert results["top"][0] == pytest.approx(results["midplane"][0], rel=1e-6)
    assert results["top"][1] == pytest.approx(results["midplane"][1], rel=1e-6)


def test_both_strategies_give_the_same_contact_forces(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """At one prescribed displacement field the quasi-static and the explicit operator assemble
    the same nodal contact forces."""
    span = 4.0
    forces = []
    rng = np.random.default_rng(5)
    u = None
    for explicit in (False, True):
        mesh = _beam(span)
        out = tmp_path / ("explicit" if explicit else "static")
        manager = build_manager(monkeypatch, mesh, _beam_deck(out, span, 2.0e-3, explicit=explicit))
        sim = sim_of(manager)
        if u is None:
            u = 1.0e-4 * rng.standard_normal((int(sim.Nnodes), 3))
        sim.Displacement.from_numpy(u)
        rollers_of(manager).amp.from_numpy(np.array([1.0e-3, 0.0, 0.0]))
        work = ti.Vector.field(3, sim.Force.dtype, shape=sim.Force.shape)
        mechanical(manager).assemble_external_loads(sim, work, add=False)
        forces.append(work.to_numpy())
    assert np.abs(forces[0]).max() > 0.0
    np.testing.assert_allclose(
        forces[1], forces[0], rtol=1e-12, atol=1e-12 * np.abs(forces[0]).max()
    )


@pytest.mark.slow
def test_explicit_hold_matches_the_quasi_static_load(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """Ramp to one stroke over three fundamental periods, hold, and average the explicit nose
    load over two periods of the hold against the quasi-static load at that stroke."""
    span, stroke = 4.0, 2.0e-3
    mesh = _beam(span)
    static = build_manager(
        monkeypatch, mesh, _beam_deck(tmp_path / "static", span, stroke, n_steps=1)
    )
    static.run()
    reference = float(history_rows(tmp_path / "static" / "out")[-1]["P"])

    # Fundamental period from the beam stiffness under a midspan load and about half the
    # beam mass (rho = 1); an estimate, so the window spans two such periods.
    stiffness = 1.0 / _timoshenko(1.0, span)
    mass = 0.5 * 1.0 * 0.25 * 1.0 * span
    period = 2.0 * math.pi * math.sqrt(mass / stiffness)
    ramp_end, end = 3.0 * period, 6.0 * period
    mesh = _beam(span)
    explicit = build_manager(
        monkeypatch,
        mesh,
        _beam_deck(tmp_path / "explicit", span, stroke, explicit=True, hold=(ramp_end, end)),
    )
    explicit.run()
    rows = history_rows(tmp_path / "explicit" / "out")
    times = np.array([float(row["time"]) for row in rows])
    loads = np.array([float(row["P"]) for row in rows])
    window = (times >= end - 2.0 * period) & (times <= end)
    assert window.sum() > 10
    assert float(np.mean(loads[window])) == pytest.approx(reference, rel=0.05)
