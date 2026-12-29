"""``tl_tangent='consistent'`` on the implicit classical GTN route.

``K(u) v`` from the production store / contraction kernels of the GTN integrator is compared
with central differences of its ``Calc_Inner_Force`` at a hand-set committed state: finite
rotation and stretch, a non-coaxial carried stress, plastic flow at every Gauss point, and a
porosity (0.02 to 0.10) and matrix strain that differ from point to point. The matrix is
rate dependent and strain nucleation is active; a second card adds stress nucleation, with
the threshold set by the start-of-step stress or out of reach (the increment cut). Elastic
and coalesced points are covered as well. With the local return converged to 1e-13
the error falls as h^2 to a round-off plateau below 1e-9. The default tangent of the same
integrator, which holds the rotations and the midpoint kinematics constant and symmetrizes
the algorithmic modulus, stops near 1e-2 on the same state. It is compared with element
matrices formed in NumPy from central differences of the law's stress update.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers import hw_tangent as hw

_SIZES = (1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10)  # [m] on 0.01 m elements
_HEX20_SIZES = (1e-7, 1e-8, 1e-9, 1e-10, 3e-11, 1e-11)  # [m] on a 0.5 mm column
_ACTIVE: dict = {}
# Stress-nucleation Gaussian in sigma_bar + p [Pa], wide enough to act at every point.
_STRESS_NUCLEATION = {"enabled": True, "f_N": 0.04, "s_N": 2.0e8, "sig_N": 9.0e8}
_CHI_FAR = 1.0e30  # [Pa] a committed running maximum no step reaches

# key -> (stress nucleation, element type, tl_tangent)
_BUILDS = {
    "gtn": (False, "hex8", "consistent"),
    "stress_nucleation": (True, "hex8", "consistent"),
    "hex20": (True, "hex20", "consistent"),
    "gtn_symmetric": (False, "hex8", "symmetric"),
    "stress_nucleation_symmetric": (True, "hex8", "symmetric"),
}


@pytest.fixture(scope="module", autouse=True)
def _release_taichi():
    yield
    _ACTIVE.clear()
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _frozen_step(key, tmp_path_factory):
    """One live manager at a time: the previous one is dropped before Taichi is reset."""
    if _ACTIVE.get("key") == key:
        return _ACTIVE["step"]
    _ACTIVE.clear()
    stress_nucleation, element_type, tl_tangent = _BUILDS[key]
    out = tmp_path_factory.mktemp(key)
    if element_type == "hex20":
        mesh = hw.write_hex20_column(out / "column.inp", 2)
    else:
        mesh = hw.write_hex8_cube(out / "cube.inp", 2)
    # The return also stops on a small Newton increment; 1e-16 leaves the residual in charge.
    card = hw.gtn_card(
        0,
        stress_nucleation=_STRESS_NUCLEATION if stress_nucleation else None,
        local_tol_res=1e-13,
        local_tol_inc=1e-16,
    )
    raw = hw.raw_config(
        mesh,
        out,
        tl_tangent=tl_tangent,
        element_type=element_type,
        linear_solver="gmres" if tl_tangent == "consistent" else "cg",
        materials=[card],
        gtn=True,
    )
    _ACTIVE["step"] = hw.build(raw)
    _ACTIVE["key"] = key
    return _ACTIVE["step"]


def _state(step, sign, *, elastic=False, running_maximum=None, coalesced_fraction=0.0, dt=1.0e-3):
    """Set the committed state and return ``(u, peeq0, f0)`` for a step in tension (+1) or compression (-1).

    The committed configuration is a rotated, strained body with nodal noise; the carried
    stress, the porosity and the matrix strain vary between Gauss points. The trial adds a
    rotation and a strain increment whose volumetric part has the sign asked for.
    ``running_maximum`` is the committed stress-nucleation maximum (stress-nucleation builds
    only); ``coalesced_fraction`` of the points start coalesced.
    """
    rng = np.random.default_rng(7)
    points = step.points
    # Nodal noise in proportion to the body, so its strain is the same on every mesh.
    noise = np.ptp(points, axis=0).min() / hw.SIDE
    F_n = hw.rotation([0.2, -0.1, 0.3]) @ (np.eye(3) + 0.02 * rng.standard_normal((3, 3)))
    u0 = hw.affine_displacement(points, F_n) + 2.0e-5 * noise * rng.standard_normal(points.shape)
    gp_shape = step.sim.Stress0.to_numpy().shape
    stress0 = np.array([0.0, 0.0, 0.0, 0.6e8, -0.4e8, 0.3e8]) + 1.5e7 * rng.standard_normal(
        gp_shape
    )
    stress0[..., :3] += np.array([1.0e8, -0.7e8, -0.3e8]) + sign * 2.5e8
    strain = 1.0e-4 if elastic else 4.0e-3
    increment = rng.standard_normal((3, 3))
    increment += (0.05 * sign - np.trace(increment) / 3.0) * np.eye(3)
    F = hw.rotation([0.05, -0.1, 0.075]) @ (F_n + strain * increment)
    u = (
        u0
        + hw.affine_displacement(points, F)
        - hw.affine_displacement(points, F_n)
        + 0.03 * strain * hw.SIDE * noise * rng.standard_normal(points.shape)
    )
    f0 = 0.02 + 0.08 * rng.random(gp_shape[:2])
    peeq0 = 0.002 + 0.01 * rng.random(gp_shape[:2])
    if elastic:
        # Harder matrix: the carried stress and the small increment stay inside the surface.
        peeq0 = peeq0 + 0.05
    if coalesced_fraction:
        # f = 0.24 is beyond coalescence (f* = 0.61 against 0.9 / q1 = 0.6).
        f0 = np.where(rng.random(gp_shape[:2]) < coalesced_fraction, 0.24, f0)
    step.set_start(u0, stress0, peeq0, dt)
    step.set_gtn_start(f0, running_maximum)
    return u, peeq0, f0


def _directions(step):
    rng = np.random.default_rng(21)
    centred = step.points - step.points.mean(axis=0)
    return {
        "random": rng.standard_normal(step.points.shape),
        "rotation": np.cross([0.3, -1.0, 0.5], centred),
    }


def _check_flow(step, u, peeq0, sign, plastic):
    """Every point is on the side of the mean stress asked for, with the expected flow."""
    step.internal_force(u)
    sim = step.sim
    mean = sim.Hydro.to_numpy()
    assert (sign * mean > 5.0e7).all(), (mean.min(), mean.max())
    flowing = sim.PEEQ.to_numpy() > peeq0
    np.testing.assert_array_equal(flowing, np.broadcast_to(plastic, flowing.shape))


def _stress_nucleation_margin(step, u, peeq0):
    """Per-point ``u - chi_eff`` [Pa] of the stress-nucleation cut after a step to ``u``.

    ``u = sigma_bar + p`` at the end of the step and ``chi_eff = max(chi_n, sigma_bar_n + p_n)``
    with the start-of-step ``sigma_bar_n`` at zero rate, from the power-law card's constants;
    negative where the increment is cut.
    """
    law = hw.power_law_card(0)["Plastic"]
    sim = step.sim

    def flow_stress(peeq, edot):
        return (
            law["sigma0"]
            * (1.0 + peeq / law["eps0"]) ** law["n"]
            * (1.0 + np.maximum(edot, 0.0) / law["edot0"]) ** law["m"]
            * (1.0 - (hw.T0 / law["T_melt"]) ** law["k"])
        )

    p_n = sim.Stress0.to_numpy()[..., :3].mean(axis=-1)
    chi_eff = np.maximum(sim.SNUMX0.to_numpy(), flow_stress(peeq0, 0.0) + p_n)
    step.internal_force(u)
    return flow_stress(sim.PEEQ.to_numpy(), sim.EPrate.to_numpy()) + sim.Hydro.to_numpy() - chi_eff


def _assert_derivative(step, u, *, second_order=True, sizes=_SIZES):
    worst = 0.0
    for name, direction in _directions(step).items():
        errors = hw.directional_errors(step, u, direction, sizes)
        # Round-off plateau of the central difference.
        assert errors.min() < 5e-9, (name, errors)
        if second_order:
            assert 50.0 < errors[0] / errors[1] < 200.0, (name, errors)
        worst = max(worst, errors.min())
    return worst


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["tension", "compression"])
def test_hex8_tangent_matches_central_differences(tmp_path_factory, sign):
    step = _frozen_step("gtn", tmp_path_factory)
    u, peeq0, f0 = _state(step, sign)
    _check_flow(step, u, peeq0, sign, True)
    # Non-uniform porosity that the step changes at every point.
    assert np.ptp(f0) > 0.05
    assert (np.abs(step.sim.VolFrc.to_numpy() - f0) > 1e-4).all()
    worst = _assert_derivative(step, u)
    assert not step.failed()
    print(f"gtn {'tension' if sign > 0 else 'compression'}: best relative error {worst:.1e}")


@pytest.mark.parametrize("threshold", ["start_of_step_stress", "out_of_reach"])
def test_stress_nucleation_tangent_matches_central_differences(tmp_path_factory, threshold):
    """The committed maximum is below every start-of-step value (0) or never reached (1e30).

    The stress update has a kink where ``u = sigma_bar + p`` crosses the threshold, and a
    central difference that spans it is first order. A 1 us step raises ``u`` above its
    start-of-step value by at least 2.6e7 Pa at every point (the rate factor adds about 18 %
    to sigma_bar); at 1 ms some points end within 1e6 Pa of the cut, inside the reach of the
    finite-difference perturbations. The largest perturbation, 1e-6 m on 0.01 m elements (a
    strain of 1e-4), moves ``u`` by at most 1.6e7 Pa, so the differences stay on the active
    side; the 1e-5 m size of the other tests moves it by 1.7e8 Pa and is left out.
    """
    step = _frozen_step("stress_nucleation", tmp_path_factory)
    active = threshold == "start_of_step_stress"
    dt = 1.0e-6  # [s]
    u, peeq0, f0 = _state(step, 1.0, running_maximum=0.0 if active else _CHI_FAR, dt=dt)
    sizes = _SIZES[1:]
    if active:
        margin = _stress_nucleation_margin(step, u, peeq0)
        assert margin.min() > 0.0, margin.min()
        for direction in _directions(step).values():
            direction = direction / np.abs(direction).max()
            for h in (sizes[0], -sizes[0]):
                moved = _stress_nucleation_margin(step, u + h * direction, peeq0) - margin
                assert (np.abs(moved) < margin).all(), (margin / np.abs(moved)).min()
    _check_flow(step, u, peeq0, 1.0, True)
    # The step raises sigma_bar + p above its start-of-step value at every point.
    nucleated = step.sim.IsNuc.to_numpy() == 1
    assert nucleated.all() if active else not nucleated.any()
    grown = step.sim.VolFrc.to_numpy() - f0
    worst = _assert_derivative(step, u, sizes=sizes)
    assert not step.failed()
    print(f"stress nucleation, {threshold}: {worst:.1e}, mean porosity growth {grown.mean():.2e}")
    _ACTIVE[threshold] = grown.mean()
    if "start_of_step_stress" in _ACTIVE and "out_of_reach" in _ACTIVE:
        # The stress law is a visible part of the porosity update when it acts.
        assert _ACTIVE["start_of_step_stress"] > 1.5 * _ACTIVE["out_of_reach"]


def test_elastic_step_matches_central_differences(tmp_path_factory):
    step = _frozen_step("gtn", tmp_path_factory)
    u, peeq0, _f0 = _state(step, 1.0, elastic=True)
    _check_flow(step, u, peeq0, 1.0, False)
    worst = _assert_derivative(step, u, second_order=False)
    assert not step.failed()
    print(f"gtn elastic: best relative error {worst:.1e}")


def test_coalesced_points_are_differentiated_on_the_limit_surface(tmp_path_factory):
    """A point that starts coalesced flows at its small rest strength and is no failed return."""
    step = _frozen_step("gtn", tmp_path_factory)
    u, peeq0, f0 = _state(step, 1.0, coalesced_fraction=0.4)
    coalesced = f0 == 0.24
    assert 0.2 < coalesced.mean() < 0.6
    step.internal_force(u)
    assert (step.sim.PEEQ.to_numpy() > peeq0).all()
    mean = step.sim.Hydro.to_numpy()
    assert mean[~coalesced].min() > 5.0e7
    assert mean[coalesced].min() > 0.0 and mean[coalesced].max() < 5.0e7
    np.testing.assert_array_equal(step.sim.VolFrc.to_numpy()[coalesced], 0.24)
    # The tangent of these points holds 1e-6 of the elastic stiffness that the stress lacks.
    for name, direction in _directions(step).items():
        errors = hw.directional_errors(step, u, direction, _SIZES)
        assert errors.min() < 5e-6, (name, errors)
    assert not step.failed()


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["tension", "compression"])
def test_hex20_tangent_matches_central_differences(tmp_path_factory, sign):
    """Stress-nucleation card on a 0.5 x 0.5 x 1 mm column, from a tensile or compressive start.

    The nodal noise is large against the mean increment on this column, and the porosity
    grows by 0.02 to 0.07 in the step; from the compressive start the mean stress relaxes to
    about zero and is not of one sign, which this law does not branch on.
    """
    step = _frozen_step("hex20", tmp_path_factory)
    u, peeq0, f0 = _state(step, sign, running_maximum=0.0)
    step.internal_force(u)
    assert (step.sim.PEEQ.to_numpy() > peeq0).all()
    assert (step.sim.VolFrc.to_numpy() - f0).min() > 0.01
    start_mean = step.sim.Stress0.to_numpy()[..., :3].mean(axis=-1)
    assert (sign * start_mean > 2.0e8).all()
    # The column is twenty times smaller than the cube, and so are the perturbations.
    errors = hw.directional_errors(step, u, _directions(step)["random"], _HEX20_SIZES)
    print(f"hex20 gtn {'tension' if sign > 0 else 'compression'}: {errors.min():.1e}")
    assert errors.min() < 5e-9, errors
    assert 50.0 < errors[0] / errors[1] < 200.0, errors
    assert not step.failed()


def test_tangent_assembly_reads_the_archive_and_writes_no_state(tmp_path_factory):
    step = _frozen_step("hex20", tmp_path_factory)
    u, _peeq0, _f0 = _state(step, 1.0, running_maximum=0.0)
    direction = _directions(step)["random"]
    names = ("Stress", "PEEQ", "VolFrc", "EPrate", "El_Temp", "Hydro", "SNUMX", "IsNuc")

    step.internal_force(u)
    archive = step.start_state()
    trial = {name: getattr(step.sim, name).to_numpy().copy() for name in names}
    step.assemble_tangent(u)
    action = step.tangent_action(direction)
    for name, value in {**archive, **trial}.items():
        np.testing.assert_array_equal(getattr(step.sim, name).to_numpy(), value)

    # A residual at another displacement leaves a different trial state behind; the tangent
    # at ``u`` must not depend on it.
    step.internal_force(u + 1.0e-4 * direction)
    assert np.abs(step.sim.VolFrc.to_numpy() - trial["VolFrc"]).max() > 1e-6
    step.assemble_tangent(u)
    np.testing.assert_array_equal(step.tangent_action(direction), action)

    # The committed porosity is an input: another field gives another tangent.
    step.set_gtn_start(0.5 * archive["VolFrc0"], 0.0)
    step.assemble_tangent(u)
    assert np.abs(step.tangent_action(direction) - action).max() > 1e-3 * np.abs(action).max()


@ti.data_oriented
class _LawPoints:
    """The law's stress update at every Gauss point of a HEX8 step, from its committed state.

    Also gives the reference shape-function gradients ``dN/dX`` [1/m] and weights [m^3].
    """

    def __init__(self, step):
        self.sim = step.sim
        (self.law,) = step.laws
        shape = step.sim.Stress0.shape
        self.rate = ti.Vector.field(6, ti.f64, shape=shape)
        self.carried = ti.Vector.field(6, ti.f64, shape=shape)
        self.stress = ti.Vector.field(6, ti.f64, shape=shape)
        self.converged = ti.field(ti.i32, shape=shape)
        self.grad = ti.Matrix.field(8, 3, ti.f64, shape=shape)
        self.weight = ti.field(ti.f64, shape=shape)

    @ti.kernel
    def read_geometry(self):
        for e, g in self.weight:
            _J, grad = self.sim.element.Jacobian_mat(g, self.sim.get_el_pos(e))
            self.grad[e, g] = grad
            self.weight[e, g] = self.sim.Vol0[e, g] * self.sim.element.GPs[g][3]

    @ti.kernel
    def _update(self, dt: ti.f64):
        for e, g in self.weight:
            inp = self.law._make_input(
                self.rate[e, g],
                self.carried[e, g],
                self.sim.PEEQ0[e, g],
                self.sim.VolFrc0[e, g],
                self.sim.El_Temp0[e, g],
                dt,
            )
            if ti.static(self.law.stress_nucleation):
                inp.chi_n = self.sim.SNUMX0[e, g]
                inp.isnuc = 1
            out = self.law.Stress_Update_elem(inp, e)
            self.stress[e, g] = out.stress
            self.converged[e, g] = out.converged

    def update(self, strain, dt):
        """Stress [Pa] (Voigt) for the strain increments ``strain`` on the carried stress."""
        self.rate.from_numpy(np.ascontiguousarray(strain / dt))
        self._update(dt)
        assert (self.converged.to_numpy() == 1).all()
        return self.stress.to_numpy()


def _to_voigt(tensor):
    return np.stack([tensor[..., i, j] for i, j in _VOIGT], axis=-1)


def _from_voigt(vector):
    tensor = np.zeros((*vector.shape[:-1], 3, 3))
    for k, (i, j) in enumerate(_VOIGT):
        tensor[..., i, j] = tensor[..., j, i] = vector[..., k]
    return tensor


_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _reference_default_tangent(step, u, dt):
    """Element matrices ``(NELM, 24, 24)`` [N/m] of the default tangent, formed in NumPy.

    The derivative of the law's mid-frame stress in the strain increment, by central differences,
    is symmetrized, rotated to the end frame, pulled back with ``F`` and contracted; the stress
    of the step gives the geometric term.
    """
    points = _LawPoints(step)
    points.read_geometry()
    grad, weight = points.grad.to_numpy(), points.weight.to_numpy()
    nodes = step.sim.ICON.to_numpy()
    identity = np.eye(3)
    u0 = step.sim.Displacement0.to_numpy().reshape(-1, 3)
    F, F0 = (
        identity + np.einsum("eai,egaj->egij", np.reshape(field, (-1, 3))[nodes], grad)
        for field in (u, u0)
    )
    H = (F - F0) @ np.linalg.inv(0.5 * (F + F0))
    H_t = np.swapaxes(H, -1, -2)
    strain, spin = _to_voigt(0.5 * (H + H_t)), 0.5 * (H - H_t)
    R = np.linalg.inv(identity - 0.25 * spin) @ (identity + 0.25 * spin)
    R_t = np.swapaxes(R, -1, -2)
    carried = R @ _from_voigt(step.sim.Stress0.to_numpy()) @ R_t
    points.carried.from_numpy(np.ascontiguousarray(_to_voigt(carried)))

    stress = R @ _from_voigt(points.update(strain, dt)) @ R_t
    modulus = np.zeros((*weight.shape, 6, 6))
    h = 1.0e-7
    for k in range(6):
        delta = h * np.eye(6)[k]
        plus, minus = points.update(strain + delta, dt), points.update(strain - delta, dt)
        modulus[..., k] = (plus - minus) / (2.0 * h)

    # An orthonormal basis of the symmetric tensors: there the symmetric part is that of the
    # matrix, and the fourth-order tensor is the sum over pairs of basis tensors.
    scale = np.sqrt([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    modulus = scale[:, None] * modulus / scale
    modulus = 0.5 * (modulus + np.swapaxes(modulus, -1, -2))
    basis = _from_voigt(np.eye(6) / scale)
    spatial = np.einsum("aij,egab,bkl->egijkl", basis, modulus, basis, optimize=True)
    det, inverse = np.linalg.det(F), np.linalg.inv(F)
    pull = inverse @ R
    material = np.einsum(
        "eg,egai,egbj,egck,egdl,egijkl->egabcd", det, pull, pull, pull, pull, spatial, optimize=True
    )
    second_piola = det[..., None, None] * (inverse @ stress @ np.swapaxes(inverse, -1, -2))
    tangent = np.einsum(
        "eg,egip,egaq,egpqrs,egkr,egbs->eaibk", weight, F, grad, material, F, grad, optimize=True
    )
    tangent += np.einsum(
        "eg,egap,egpq,egbq,ik->eaibk", weight, grad, second_piola, grad, identity, optimize=True
    )
    return tangent.reshape(len(nodes), 24, 24)


@pytest.mark.parametrize("key", ["gtn_symmetric", "stress_nucleation_symmetric"])
def test_default_tangent_is_the_pushed_law_derivative_not_that_of_the_step(tmp_path_factory, key):
    step = _frozen_step(key, tmp_path_factory)
    (integrator,) = step.integrators
    assert integrator._tl_tangent_consistent is False
    assert integrator._tl_Apk1 is None
    stress_nucleation = _BUILDS[key][0]
    # With stress nucleation the 1 us step keeps every point away from the cut of the increment,
    # where the law has a kink (see test_stress_nucleation_tangent_matches_central_differences).
    dt = 1.0e-6 if stress_nucleation else 1.0e-3  # [s]
    u, peeq0, _f0 = _state(step, 1.0, running_maximum=0.0 if stress_nucleation else None, dt=dt)
    _check_flow(step, u, peeq0, 1.0, True)
    direction = _directions(step)["random"]
    direction = direction / np.abs(direction).max()

    step.assemble_tangent(u)
    observed = step.sim.Ktangent.to_numpy()
    expected = _reference_default_tangent(step, u, dt)
    error = np.linalg.norm(observed - expected) / np.linalg.norm(expected)
    print(f"default tangent against the NumPy element matrices: {error:.1e}")
    # The error of the central differences of the law, not of the assembly.
    assert error < 1e-6
    dofs = (3 * step.sim.ICON.to_numpy()[:, :, None] + np.arange(3)).reshape(len(expected), 24)
    diagonal, action = np.zeros(direction.size), np.zeros(direction.size)
    np.add.at(diagonal, dofs, np.einsum("eii->ei", expected))
    np.add.at(action, dofs, np.einsum("eij,ej->ei", expected, direction.ravel()[dofs]))
    np.testing.assert_allclose(step.sim.GlobalDiag.to_numpy().ravel(), diagonal, rtol=1e-6)
    difference = step.tangent_action(direction).ravel() - action
    assert np.linalg.norm(difference) < 1e-6 * np.linalg.norm(action)

    errors = hw.directional_errors(step, u, direction, _SIZES)
    print(f"default tangent against central differences: {errors.min():.1e}")
    assert errors.min() > 1e-3, errors
