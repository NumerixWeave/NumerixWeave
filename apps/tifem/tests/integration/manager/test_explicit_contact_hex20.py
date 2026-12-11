"""``after_ramp='contact'`` on a HEX20 face: the corners stay on the wall under compression.

A 2 x 2 x 4 linear-elastic block (small strain, HRZ-lumped mass) moving at ``V0`` along -z
is braked to rest at its z = 0 face by a cosine velocity ramp; then the rigid wall takes
over. The compression wave runs to the free top face and comes back as an unloading wave
after about ``2 L / c``, which pulls the face off the wall.

On quad8 faces the consistent nodal force of a uniform contact pressure is negative at the
corners, so the internal force pulls the face corners outward while the wall is in
compression. A per-node sign test released every corner as soon as the wall took over
(fem/12 HEX20: 121 corners off at 5.03 us, midsides held to 58 us); the face-consistent
test keeps the whole face on the wall until the unloading wave arrives. The HEX8 block,
which has no quad8 faces, runs bitwise as with the per-node test.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from tifem.bc_loads import BCContext, RigidWallContact
from tifem.bc_loads.contact import hex20_contact_faces, quad8_face_quadrature
from tifem.Sim_managers.config.schema import DirichletBC
from tifem.Sim_managers.factories.bc_factory import _after_ramp_policy, _build_dirichlet
from tifem.Sim_managers.strategies.explicit_dynamic import ExplicitDynamicStrategy

E, NU, RHO = 210.0e9, 0.3, 7850.0  # [Pa], [-], [kg/m^3]
H = 1.0e-3  # [m] element size
NX, NY, NZ = 2, 2, 4
L = NZ * H  # [m] block height
C_BAR = np.sqrt(E / RHO)  # [m/s] bar wave speed, lower bound of the transit speed
V0 = -10.0  # [m/s] impact velocity along z
T_RAMP = 0.2e-6  # [s]
DT = 1.0e-8  # [s], below the HEX20 critical step (about 0.45 H / c_dil = 7.6e-8 s)
T_END = 3.0e-6  # [s], past the unloading-wave return at about T_RAMP + 2 L / c
Z = 2

# tifem / VTK hexahedron20 reference node coordinates.
_HEX20_REF = np.array(
    [
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        [0, -1, -1], [1, 0, -1], [0, 1, -1], [-1, 0, -1],
        [0, -1, 1], [1, 0, 1], [0, 1, 1], [-1, 0, 1],
        [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
    ],
    dtype=np.float64,
)  # fmt: skip
_HEX8_REF = _HEX20_REF[:8]


def _shape_hex8(xi):
    r = _HEX8_REF
    n = 0.125 * np.prod(1.0 + r * xi, axis=1)
    dn = 0.125 * np.stack(
        [
            r[:, 0] * (1 + r[:, 1] * xi[1]) * (1 + r[:, 2] * xi[2]),
            r[:, 1] * (1 + r[:, 0] * xi[0]) * (1 + r[:, 2] * xi[2]),
            r[:, 2] * (1 + r[:, 0] * xi[0]) * (1 + r[:, 1] * xi[1]),
        ],
        axis=1,
    )
    return n, dn


def _shape_hex20(xi):
    r = _HEX20_REF
    n = np.empty(20)
    dn = np.empty((20, 3))
    for a in range(20):
        ra = r[a]
        f = 1.0 + ra * xi  # (3,)
        if a < 8:
            s = ra @ xi - 2.0
            n[a] = 0.125 * f.prod() * s
            for k in range(3):
                others = np.prod(np.delete(f, k))
                dn[a, k] = 0.125 * ra[k] * others * (s + f[k])
        else:
            k0 = int(np.nonzero(ra == 0)[0][0])  # the edge direction
            g = 1.0 - xi[k0] ** 2
            rest = [k for k in range(3) if k != k0]
            p = f[rest[0]] * f[rest[1]]
            n[a] = 0.25 * g * p
            dn[a, k0] = -0.5 * xi[k0] * p
            dn[a, rest[0]] = 0.25 * g * ra[rest[0]] * f[rest[1]]
            dn[a, rest[1]] = 0.25 * g * ra[rest[1]] * f[rest[0]]
    return n, dn


def _block(kind):
    """Nodes, connectivity and impact-face node ids of the NX x NY x NZ block."""
    step = 2 if kind == "hex20" else 1
    grid = {}
    xyz = []
    for k, j, i in itertools.product(
        range(step * NZ + 1), range(step * NY + 1), range(step * NX + 1)
    ):
        if kind == "hex20" and sum(v % 2 for v in (i, j, k)) > 1:
            continue  # serendipity: no face or body centre nodes
        grid[(i, j, k)] = len(xyz)
        xyz.append([i * H / step, j * H / step, k * H / step])
    ref = _HEX20_REF if kind == "hex20" else _HEX8_REF
    conn = []
    for ez, ey, ex in itertools.product(range(NZ), range(NY), range(NX)):
        base = np.array([ex, ey, ez]) * step
        off = ((ref + 1.0) * 0.5 * step).astype(int)
        conn.append([grid[tuple(base + o)] for o in off])
    xyz = np.array(xyz)
    face = np.nonzero(np.isclose(xyz[:, Z], 0.0))[0]
    return xyz, np.array(conn, dtype=np.int64), face


def _elastic_system(kind, xyz, conn):
    """Small-strain stiffness [N/m] and HRZ-lumped nodal mass [kg] (3 x 3 x 3 Gauss)."""
    shape = _shape_hex20 if kind == "hex20" else _shape_hex8
    lam = E * NU / ((1 + NU) * (1 - 2 * NU))
    mu = E / (2 * (1 + NU))
    dmat = np.full((3, 3), lam) + 2 * mu * np.eye(3)
    dmat = np.block([[dmat, np.zeros((3, 3))], [np.zeros((3, 3)), mu * np.eye(3)]])
    pts, wts = np.polynomial.legendre.leggauss(3)
    ndof = 3 * xyz.shape[0]
    k_glob = np.zeros((ndof, ndof))
    mass = np.zeros(xyz.shape[0])
    for el in conn:
        x = xyz[el]
        nv = len(el)
        ke = np.zeros((3 * nv, 3 * nv))
        me_diag = np.zeros(nv)
        vol = 0.0
        for (a, wa), (b, wb), (c, wc) in itertools.product(zip(pts, wts), repeat=3):
            n, dn = shape(np.array([a, b, c]))
            jac = dn.T @ x
            w = wa * wb * wc * np.linalg.det(jac)
            dx = dn @ np.linalg.inv(jac).T  # (nv, 3)
            bm = np.zeros((6, 3 * nv))
            for q in range(nv):
                gx, gy, gz = dx[q]
                bm[:, 3 * q : 3 * q + 3] = [
                    [gx, 0, 0], [0, gy, 0], [0, 0, gz],
                    [gy, gx, 0], [gz, 0, gx], [0, gz, gy],
                ]  # fmt: skip
            ke += w * bm.T @ dmat @ bm
            me_diag += w * RHO * n * n
            vol += w
        me = me_diag * (RHO * vol / me_diag.sum())  # HRZ
        dofs = (3 * el[:, None] + np.arange(3)).ravel()
        k_glob[np.ix_(dofs, dofs)] += ke
        np.add.at(mass, el, me)
    return k_glob, mass


def _curved_quad8_patch(n):
    """``n x n`` quad8 faces on a distorted, gently curved sheet: ``(faces, xyz)``."""
    rng = np.random.default_rng(3)
    grid, xyz = {}, []
    for j, i in itertools.product(range(2 * n + 1), range(2 * n + 1)):
        if i % 2 and j % 2:
            continue
        grid[(i, j)] = len(xyz)
        xyz.append([i * H / 2, j * H / 2, 0.0])
    xyz = np.array(xyz)
    inner = (xyz[:, :2] > 0).all(axis=1) & (xyz[:, :2] < n * H).all(axis=1)
    xyz[inner, :2] += 0.075 * H * rng.uniform(-1.0, 1.0, (int(inner.sum()), 2))
    xyz[:, 2] = 0.1 * H * np.sin(xyz[:, 0] / H)
    faces = [
        [
            grid[(a + da, b + db)]
            for da, db in ((0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1))
        ]
        for b, a in itertools.product(range(0, 2 * n, 2), range(0, 2 * n, 2))
    ]
    return np.array(faces, dtype=np.int64), xyz


def _vector_field(values):
    import taichi as ti

    field = ti.Vector.field(3, ti.f64, shape=(values.shape[0],))
    field.from_numpy(values)
    return field


class _BlockSim:
    """Linear-elastic block: ``Force = K u`` (internal force), lumped ``Mass``."""

    def __init__(self, k_glob, mass):
        import taichi as ti

        n = mass.shape[0]
        self._k = k_glob
        zeros = np.zeros((n, 3))
        v = zeros.copy()
        v[:, Z] = V0
        self.Displacement = _vector_field(zeros)
        self.Displacement0 = _vector_field(zeros)
        self.Velocity = _vector_field(v)
        self.Velocity0 = _vector_field(v)
        self.Acceleration = _vector_field(zeros)
        self.Force = _vector_field(zeros)
        self.Mass = ti.field(ti.f64, shape=(n,))
        self.Mass.from_numpy(mass)

    def Update(self):
        pass

    def Force_update(self):
        u = self.Displacement.to_numpy().reshape(-1)
        self.Force.from_numpy((self._k @ u).reshape(-1, 3))

    def Swap(self):
        self.Displacement0.from_numpy(self.Displacement.to_numpy())
        self.Velocity0.from_numpy(self.Velocity.to_numpy())


class _Mesh:
    def __init__(self, kind, xyz, conn, face):
        self.XYZnp = xyz
        self.El_dict = {"hexahedron20" if kind == "hex20" else "hexahedron": {"connectivity": conn}}
        self._face = face

    def get_nodes_by_region(self, name):
        return self._face.astype(np.int32) if name == "impact_face" else None


def _velocity_bc():
    return DirichletBC(
        field="velocity",
        region="impact_face",
        components=["z"],
        value={"type": "cosine_ramp", "start": V0, "end": 0.0, "t_start": 0.0, "t_end": T_RAMP},
        after_ramp="contact",
    )


def _legacy_enforce_velocity(self, velocity_field, acceleration_field):
    """The per-node corrector test before the quad8 fix, verbatim."""
    if not np.any(self.touching):
        return
    v = velocity_field.to_numpy()
    inward = self.touching & (self.normal_sign * v[self.nodes, self.comp] < 0.0)
    if not np.any(inward):
        return
    held = self.nodes[inward]
    v[held, self.comp] = 0.0
    velocity_field.from_numpy(v)
    if acceleration_field is not None and hasattr(acceleration_field, "to_numpy"):
        a = acceleration_field.to_numpy()
        a[held, self.comp] = 0.0
        acceleration_field.from_numpy(a)


def _run(kind, legacy=False):
    """Step the block to ``T_END``; record ``t`` and every node's ``u_z`` after each step."""
    import taichi as ti

    xyz, conn, face = _block(kind)
    k_glob, mass = _elastic_system(kind, xyz, conn)
    dbc = _velocity_bc()
    mesh = _Mesh(kind, xyz, conn, face)
    constraint, field_constraints, time_bcs = _build_dirichlet([dbc], mesh, xyz.shape[0], 3, ti.f64)
    contact = time_bcs[0].contact
    if legacy:
        contact.enforce_velocity = _legacy_enforce_velocity.__get__(contact)
    sim = _BlockSim(k_glob, mass)
    strategy = ExplicitDynamicStrategy.__new__(ExplicitDynamicStrategy)
    strategy._config = SimpleNamespace(
        solver=SimpleNamespace(time=SimpleNamespace(total=1.0)),
        boundary_conditions=SimpleNamespace(dirichlet=[dbc]),
    )
    strategy._components = SimpleNamespace(
        time_bcs=time_bcs,
        bc_context=BCContext(constraints=constraint, field_constraints=field_constraints),
    )
    strategy._sim = sim
    strategy._mech_op = SimpleNamespace(integrator=None)
    strategy._gamma = 0.5
    strategy._lumped_mass = np.repeat(mass, 3)
    strategy._dt_base = DT
    strategy._time = 0.0
    strategy._step_count = 0
    strategy._dt = DT
    strategy._disp_bc_prev = strategy._disp_bc_curr = None
    strategy._vel_bc_prev = strategy._capture_constraint_state("velocity")
    strategy._vel_bc_curr = strategy._vel_bc_prev.copy()
    t, u, resultant = [], [], []
    while strategy._time < T_END - 1e-15:
        result = strategy._step()
        strategy._time = result.time
        strategy._step_count += 1
        t.append(result.time)
        u.append(sim.Displacement.to_numpy()[:, Z].copy())
        f = contact.face_resultant
        resultant.append(None if f is None else f.copy())
    corner = np.isin(face, np.unique(conn[:, :8]))
    return SimpleNamespace(
        t=np.array(t),
        u=np.array(u),
        resultant=resultant,
        face=face,
        corner=corner,
        contact=contact,
    )


def _wall_history(run):
    """Face ``u_z`` from the ramp end on, the wall position, and the times."""
    i_end = int(np.searchsorted(run.t, T_RAMP * (1 - 1e-9)))
    assert run.t[i_end] == pytest.approx(T_RAMP, rel=1e-9)
    uf = run.u[i_end:, run.face]
    return run.t[i_end:], uf, uf[0]


# ---------------------------------------------------------------------------
# Face geometry
# ---------------------------------------------------------------------------
class TestQuad8Faces:
    def test_faces_and_consistent_areas(self):
        xyz, conn, face = _block("hex20")
        faces = hex20_contact_faces(conn, xyz, face)
        assert faces.shape == (NX * NY, 8)
        nodes = np.unique(faces)
        np.testing.assert_array_equal(nodes, np.sort(face))
        local, _, _, area_f = quad8_face_quadrature(faces, xyz, nodes)
        area = np.zeros(nodes.shape[0])
        np.add.at(area, local.ravel(), area_f.ravel())
        assert area.sum() == pytest.approx(NX * NY * H * H, rel=1e-12)
        corner = np.isin(nodes, np.unique(conn[:, :8]))
        # int N_a dA of a quad8: corners -A/12 per face, mid-edges +A/3 per face.
        assert np.all(area[corner] < 0.0) and np.all(area[~corner] > 0.0)
        assert area[corner].min() == pytest.approx(-4 * H * H / 12, rel=1e-12)  # interior

    def test_uniform_pressure_is_recovered_exactly(self):
        xyz, conn, face = _block("hex20")
        faces = hex20_contact_faces(conn, xyz, face)
        contact = RigidWallContact(face, Z, 1.0, quad8_faces=faces, xyz=xyz)
        impulse = 3.5 * contact.face_area  # I_a = p int N_a dA, p = 3.5 N s / m^2
        np.testing.assert_allclose(contact._face_solve(impulse), 3.5, rtol=1e-12)

    def test_matrix_free_face_matrix_equals_the_scipy_solve(self):
        """``M_c x`` and the warm-started PCG solve equal the assembled SciPy ones.

        A distorted, curved 6 x 6 quad8 patch (SciPy only here, as the reference).
        """
        import scipy.sparse as sp
        from scipy.sparse.linalg import spsolve

        faces, xyz = _curved_quad8_patch(6)
        nodes = np.unique(faces)
        contact = RigidWallContact(nodes, Z, 1.0, quad8_faces=faces, xyz=xyz)
        local, da, shape, _ = quad8_face_quadrature(faces, xyz, nodes)
        me = np.einsum("fq,qa,qb->fab", da, shape, shape)
        rows, cols = np.repeat(local, 8, axis=1).ravel(), np.tile(local, (1, 8)).ravel()
        m_ref = sp.csc_matrix((me.ravel(), (rows, cols)), shape=(nodes.size, nodes.size))
        op = contact._face_op
        fields = (op.b, op.x, op.diag)

        rng = np.random.default_rng(7)
        x = rng.normal(size=nodes.size)
        op.b.from_numpy(x)
        op.apply(op.x, op.b)
        np.testing.assert_allclose(
            op.x.to_numpy(), m_ref @ x, rtol=0, atol=1e-13 * np.abs(m_ref @ x).max()
        )
        op.x.fill(0.0)

        b = rng.normal(size=nodes.size)
        iters = []
        for _ in range(4):  # slowly varying right-hand sides exercise the warm start
            b = b + 1e-3 * rng.normal(size=nodes.size)
            p = contact._face_solve(b)
            ref = spsolve(m_ref, b)
            assert np.abs(p - ref).max() <= 1e-10 * np.abs(ref).max()
            iters.append(op.last_info[1])
        assert iters[-1] < iters[0]  # warm-started from the previous solution
        assert contact._face_solve(b) is not None and op.last_info[1] <= 1  # same rhs
        np.testing.assert_array_equal(contact._face_solve(np.zeros(nodes.size)), 0.0)
        assert (op.b, op.x, op.diag) == fields  # refilled in place, never reallocated

    def test_hex8_mesh_gets_no_quad8_faces(self):
        xyz, conn, face = _block("hex8")
        mesh = _Mesh("hex8", xyz, conn, face)
        from tifem.Sim_managers.factories.bc_factory import TimeDependentBC

        dbc = _velocity_bc()
        tbc = TimeDependentBC.from_config(dbc.value)
        _, contact = _after_ramp_policy(dbc, tbc, face, [Z], mesh)
        assert contact.face_nodes is None and contact._face_solve is None

    def test_wrong_node_order_is_rejected(self):
        xyz, conn, _ = _block("hex20")
        swapped = conn.copy()
        swapped[:, [8, 16]] = swapped[:, [16, 8]]  # a z-edge node where an x-edge node belongs
        with pytest.raises(ValueError, match="hexahedron20"):
            hex20_contact_faces(swapped, xyz, np.arange(xyz.shape[0]))


# ---------------------------------------------------------------------------
# Block impact
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def hex20_runs():
    return {"fixed": _run("hex20"), "legacy": _run("hex20", legacy=True)}


class TestHex20FaceContact:
    def test_per_node_test_lifts_the_corners(self, hex20_runs):
        """The defect: under compression the corners leave the wall, the mid-sides stay."""
        run = hex20_runs["legacy"]
        t, uf, wall = _wall_history(run)
        early = (t > T_RAMP) & (t < T_RAMP + 0.5 * L / C_BAR)
        off = uf[early] > wall
        assert np.all(off[-1][run.corner])
        assert not np.any(off[:, ~run.corner])

    def test_whole_face_held_while_compressive_then_released(self, hex20_runs):
        run = hex20_runs["fixed"]
        t, uf, wall = _wall_history(run)
        assert np.all(uf >= wall)  # never penetrates

        pushed = t < T_RAMP + 1.5 * L / C_BAR  # the unloading wave is still out
        assert np.all(uf[pushed] == wall)

        # The returning unloading wave pulls the whole face off, corners included.
        off = uf > wall
        assert np.all(off[-1])
        t_first = t[np.argmax(off.any(axis=1))]
        assert T_RAMP + 1.5 * L / C_BAR < t_first < T_RAMP + 3.0 * L / C_BAR
        t_corner = t[np.argmax(off[:, run.corner].all(axis=1))]
        t_mid = t[np.argmax(off[:, ~run.corner].all(axis=1))]
        assert abs(t_corner - t_mid) < 0.5 * L / C_BAR
        assert np.all(run.u[-1, run.face] > wall + 1e-9)

    def test_face_resultants_compressive_until_release(self, hex20_runs):
        """Every face resultant ``int_f p dA`` stays compressive while the face is held.

        ``None`` marks a step whose face solve was skipped: no touching face node moved off
        the wall, so the per-node test already held them all.
        """
        run = hex20_runs["fixed"]
        i0 = int(np.searchsorted(run.t, T_RAMP * (1 - 1e-9))) + 1  # first contact step
        off = (run.u[:, run.face] > run.u[i0 - 1, run.face]).any(axis=1)
        i_off = int(np.argmax(off[i0:])) + i0  # first step with a node off the wall
        # The corrector of step i_off - 1 frees the face; its predictor at i_off moves it.
        window = run.resultant[i0 : i_off - 1]
        solved = [f for f in window if f is not None]
        assert solved and len(solved) < len(window)  # the solve runs on some steps only
        held = np.array(solved)
        assert held.shape == (len(solved), NX * NY)
        assert np.all(held > 0.0)
        assert np.min(run.resultant[i_off - 1]) <= 0.0


class TestHex8Unchanged:
    @pytest.mark.usefixtures("bit_identity_cpu")
    def test_hex8_block_is_bitwise_the_per_node_test(self):
        fixed, legacy = _run("hex8"), _run("hex8", legacy=True)
        assert fixed.contact.face_nodes is None
        np.testing.assert_array_equal(fixed.u, legacy.u)
        t, uf, wall = _wall_history(fixed)
        pushed = t < T_RAMP + 1.5 * L / C_BAR
        assert np.all(uf[pushed] == wall)
        assert np.all(uf[-1] > wall)
