"""Fixtures for the corotational (Hughes-Winget) TL tangent tests.

``build`` returns a ``FrozenStep``: a real manager on a small cube or column whose
start-of-step state (``Displacement0``, ``Stress0``, ``PEEQ0``, ``El_Temp0``, ``dt``) is set
directly, so the internal force and the assembled tangent can be evaluated at any trial
displacement without running a solve. With ``phase_field`` in ``raw_config`` the body runs
the implicit phase-field plastic route, whose start state also holds the carried effective
stress and the nodal phase field (``set_phase_field_start``). With ``gtn=True`` it runs the
implicit GTN route, whose start state also holds the committed porosity and, with stress
nucleation, the running maximum (``set_gtn_start``). ``oracle_pk1`` is an independent NumPy
model of the same Gauss-point step, used as a reference for the kinematic chain.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import taichi as ti

SIDE = 0.02  # [m] cube side / column cross-section
T0 = 293.15  # [K]
E_MOD = 200.0e9  # [Pa]
NU = 0.3
MU = E_MOD / (2.0 * (1.0 + NU))
BULK = E_MOD / (3.0 * (1.0 - 2.0 * NU))


def power_law_card(material_id: int, sigma0: float = 350.0e6, rate_exponent: float = 0.02) -> dict:
    """Rate- and temperature-dependent power-law steel card owning cell set ``material_id``."""
    return {
        "id": material_id,
        "regions": [material_id],
        "type": "PowerLawModel",
        "Elastic": {"E": E_MOD, "nu": NU, "rho": 7850.0},
        "Plastic": {
            "sigma0": sigma0,
            "eps0": 1.0e-3,
            "n": 0.30,
            "edot0": 1.0,
            "m": rate_exponent,
            "k": 1.0,
            "T_ref": 293.0,
            "T_melt": 1793.0,
        },
        "Thermal": {
            "thermal_expansion": 12.0e-6,
            "specific_heat": 460.0,
            "QT_factor": 0.9,
            "conductivity": 45.0,
        },
    }


def phase_field_card(
    material_id: int, pf_type: str, closure: str = "none", gc: float = 2.0e4
) -> dict:
    """``power_law_card`` with a phase-field model: ``pf_type`` in ``{"asb", "spall", "coupled"}``."""
    params = {"model": "canonical", "Gc": gc, "ell": 5.0e-3, "xi": 1.0, "a1": 1.0, "a2": 0.0}
    card = power_law_card(material_id)
    card["PF_model"] = {
        "pf_type": pf_type,
        "params": {"asb": dict(params), "spall": dict(params)} if pf_type == "coupled" else params,
        "deviatoric_spall_closure": closure,
    }
    return card


def gtn_card(
    material_id: int,
    *,
    rate_exponent: float = 0.02,
    initial_void_fraction: float = 0.02,
    nucleation_strain: float = 0.01,
    gaussian_width: float = 0.005,
    stress_nucleation: dict | None = None,
    local_tol_res: float | None = None,
    local_tol_inc: float | None = None,
) -> dict:
    """``power_law_card`` with a GTN block (strain nucleation on; ``stress_nucleation`` optional).

    The strain-nucleation Gaussian is centred at a matrix strain of 0.01, so it acts in the
    first percent of plastic strain, where the tests work. ``local_tol_res`` / ``local_tol_inc``
    set the GTN local return tolerances through the config; omitted keeps the law defaults.
    """
    card = power_law_card(material_id, rate_exponent=rate_exponent)
    card["GTN"] = {
        "q1": 1.5,
        "q2": 1.0,
        "fc": 0.15,
        "ff": 0.25,
        "f_N": 0.04,
        "nucleation_strain": nucleation_strain,
        "gaussian_width": gaussian_width,
        "initial_void_fraction": initial_void_fraction,
    }
    if stress_nucleation is not None:
        card["GTN"]["stress_nucleation"] = dict(stress_nucleation)
    for key, value in (("local_tol_res", local_tol_res), ("local_tol_inc", local_tol_inc)):
        if value is not None:
            card["GTN"][key] = value
    return card


def write_hex8_cube(path: Path, n_cells: int, material_ids: tuple[int, ...] = (0,)) -> Path:
    """``n_cells``^3 HEX8 cube; elements are dealt to ``material_ids`` in turn (interleaved sets)."""
    import meshio

    xs = np.linspace(0.0, SIDE, n_cells + 1)
    points = np.array([[x, y, z] for z in xs for y in xs for x in xs])

    def node(i, j, k):
        return k * (n_cells + 1) ** 2 + j * (n_cells + 1) + i

    cells = np.array(
        [
            [
                node(i, j, k),
                node(i + 1, j, k),
                node(i + 1, j + 1, k),
                node(i, j + 1, k),
                node(i, j, k + 1),
                node(i + 1, j, k + 1),
                node(i + 1, j + 1, k + 1),
                node(i, j + 1, k + 1),
            ]
            for k in range(n_cells)
            for j in range(n_cells)
            for i in range(n_cells)
        ],
        dtype=np.int64,
    )
    owner = np.arange(len(cells)) % len(material_ids)
    meshio.Mesh(
        points=points,
        cells=[meshio.CellBlock("hexahedron", cells)],
        point_sets={
            "bottom": np.flatnonzero(np.isclose(points[:, 2], 0.0)),
            "top": np.flatnonzero(np.isclose(points[:, 2], SIDE)),
        },
        cell_sets={
            str(mid): [np.flatnonzero(owner == slot)] for slot, mid in enumerate(material_ids)
        },
    ).write(str(path), file_format="abaqus")
    return path


def write_hex20_column(path: Path, n_cells: int = 2) -> Path:
    """1 x 1 x ``n_cells`` HEX20 column with ``bottom`` / ``top`` node sets and cell set ``0``."""
    import meshio

    from _helpers.erosion_bar import hex20_column

    mesh = meshio.read(hex20_column(path, n_cells))
    z = mesh.points[:, 2]
    mesh.point_sets["bottom"] = np.flatnonzero(np.isclose(z, z.min()))
    mesh.point_sets["top"] = np.flatnonzero(np.isclose(z, z.max()))
    meshio.write(str(path), mesh, file_format="abaqus")
    return path


def write_tet_cube(
    path: Path, n_cells: int = 1, quadratic: bool = False, material_ids: tuple[int, ...] = (0,)
) -> Path:
    """``n_cells``^3 cube cut into six Kuhn tetrahedra per cell: Tet4, or Tet10 when ``quadratic``.

    Every tetrahedron of a cell shares the cell's main diagonal, so neighbouring cells meet on
    matching faces. Corners are ordered for a positive volume; Tet10 midside nodes sit at the
    edge midpoints in the meshio / Abaqus edge order (01, 12, 20, 03, 13, 23). Elements are
    dealt to ``material_ids`` in turn (interleaved sets).
    """
    import itertools

    import meshio

    xs = np.linspace(0.0, SIDE, n_cells + 1)
    points = np.array([[x, y, z] for z in xs for y in xs for x in xs])

    def node(i, j, k):
        return k * (n_cells + 1) ** 2 + j * (n_cells + 1) + i

    cells = []
    for k, j, i in itertools.product(range(n_cells), repeat=3):
        for order in itertools.permutations(range(3)):
            corner = np.array([i, j, k])
            tet = [node(*corner)]
            for axis in order:
                corner[axis] += 1
                tet.append(node(*corner))
            a, b, c, d = points[tet]
            if np.linalg.det(np.array([b - a, c - a, d - a])) < 0.0:
                tet[2], tet[3] = tet[3], tet[2]
            cells.append(tet)
    cells = np.array(cells, dtype=np.int64)
    cell_type = "tetra"
    if quadratic:
        edges = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
        locations = list(points)
        midside: dict[tuple[int, int], int] = {}
        rows = []
        for tet in cells:
            row = list(tet)
            for a, b in edges:
                key = tuple(sorted((int(tet[a]), int(tet[b]))))
                if key not in midside:
                    midside[key] = len(locations)
                    locations.append(points[list(key)].mean(axis=0))
                row.append(midside[key])
            rows.append(row)
        points, cells, cell_type = np.asarray(locations), np.array(rows, np.int64), "tetra10"
    owner = np.arange(len(cells)) % len(material_ids)
    meshio.Mesh(
        points=points,
        cells=[meshio.CellBlock(cell_type, cells)],
        point_sets={
            "bottom": np.flatnonzero(np.isclose(points[:, 2], 0.0)),
            "top": np.flatnonzero(np.isclose(points[:, 2], SIDE)),
        },
        cell_sets={
            str(mid): [np.flatnonzero(owner == slot)] for slot, mid in enumerate(material_ids)
        },
    ).write(str(path), file_format="abaqus")
    return path


def raw_config(
    mesh_path: Path,
    out_dir: Path,
    *,
    tl_tangent: str,
    element_type: str = "hex8",
    materials: list[dict] | None = None,
    analysis_type: str = "quasi_static",
    linear_solver: str = "gmres",
    dirichlet: list[dict] | None = None,
    time: dict | None = None,
    mechanical: dict | None = None,
    phase_field: str | None = None,
    max_stagger: int = 1,
    gtn: bool = False,
) -> dict:
    """Raw ``SimConfig`` input for a clamped-bottom TL plastic body (no thermal solve).

    ``element_type`` is ``hex8`` (2x2x2 rule), ``hex20`` (``integration: full``), ``tet4`` or
    ``tet10`` (their standard one- and four-point rules).

    ``phase_field`` (``"asb"``, ``"spall"`` or ``"coupled"``, matching the cards' ``PF_model``)
    turns on the staggered phase-field solve with ``max_stagger`` passes per step. ``gtn``
    selects the GTN route for cards that carry a ``GTN`` block.
    """
    if dirichlet is None:
        dirichlet = [
            {
                "field": "displacement",
                "region": "bottom",
                "components": ["x", "y", "z"],
                "value": 0.0,
            }
        ]
    solver_mech = {
        "type": "newton_krylov",
        "linear_solver": linear_solver,
        "preconditioner": "diagonal",
        "rtol": 1.0e-10,
        "atol": 1.0e-10,
        "maxiter": 30,
        "line_search": "armijo",
        "nk_eta_choice": "constant",
        "nk_eta_constant": 1.0e-12,
        "nk_krylov_maxiter": 2000,
    }
    solver_mech.update(mechanical or {})
    raw = {
        "name": f"hw_tangent_{tl_tangent}",
        "mesh": {
            "file": str(mesh_path),
            "element_type": element_type,
            "dim": 3,
            "scale_factor": 1.0,
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": analysis_type,
                "tl_tangent": tl_tangent,
            },
            "thermal": {"enabled": False, "initial_temperature": T0},
        },
        "materials": materials or [power_law_card(0)],
        "boundary_conditions": {"dirichlet": dirichlet},
        "solver": {"time": time or {"total": 1.0e-3, "dt": 1.0e-3}, "mechanical": solver_mech},
        "output": {
            "directory": str(out_dir),
            "frequency": 100000,
            "format": "vtu",
            "fields": ["displacement"],
        },
        "optimization": {"ti_type": "f64", "enable_morton_sort": False},
    }
    if element_type == "hex20":
        raw["mesh"]["integration"] = "full"
    if phase_field is not None:
        raw["physics"]["damage"] = {
            "enabled": True,
            "model": "phase_field",
            "pf_type": phase_field,
            "solver_approach": "damage_solver",
        }
        raw["solver"]["damage"] = {
            "type": "staggered_iteration",
            "max_stagger": max_stagger,
            "phi_solver": {"type": "fista", "rtol": 1.0e-8, "maxiter": 200},
        }
        # phase_field_card's canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
        raw["allow_pfczm_nonconvex_onset"] = True
    if gtn:
        raw["physics"]["damage"] = {"enabled": True, "model": "gtn"}
    return raw


def rotation(vector) -> np.ndarray:
    """Rotation matrix exp(skew(vector)) (Rodrigues)."""
    w = np.asarray(vector, dtype=float)
    angle = np.linalg.norm(w)
    K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    if angle < 1e-14:
        return np.eye(3) + K
    return np.eye(3) + np.sin(angle) / angle * K + (1.0 - np.cos(angle)) / angle**2 * (K @ K)


def affine_displacement(points: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    """Nodal displacement ``(gradient - I) X`` of a homogeneous deformation gradient."""
    return points @ (np.asarray(gradient) - np.eye(3)).T


class FrozenStep:
    """A manager whose start-of-step state is set by hand; evaluates f_int(u) and K(u) v."""

    def __init__(self, raw: dict, *, local_tolerance: float | None = None):
        from tifem.Sim_managers.config.schema import SimConfig
        from tifem.Sim_managers.unified_manager import UnifiedSimManager

        self.manager = UnifiedSimManager(config=SimConfig(**raw))
        self.operator = self.manager.components.fe_operators["mechanical"]
        self.sim = self.operator.sim
        owners = getattr(self.operator, "group_operators", (self.operator,))
        self.integrators = [owner.integrator for owner in owners]
        # The phase-field integrator has no per-group law: it reads the mesh-wide ``Sim.Constit``.
        self.laws = [
            getattr(integrator, "_constit", None) or self.sim.Constit
            for integrator in self.integrators
        ]
        if local_tolerance is not None:
            # The J2 and phase-field laws have no config key for their local tolerance (GTN
            # cards take GTN.local_tol_res / local_tol_inc). Read when the constitutive
            # kernels compile, which happens on first assembly.
            for law in self.laws:
                law._tol_res_default = local_tolerance
        sim = self.sim
        self.points = sim.position.to_numpy().reshape(-1, 3)
        self.shape = sim.Displacement.to_numpy().shape
        self._v = ti.Vector.field(3, ti.f64, shape=sim.Nnodes)
        self._out = ti.Vector.field(3, ti.f64, shape=sim.Nnodes)

    def set_start(self, u0, stress0, peeq0, dt, temperature=T0):
        """Set the accepted state: nodal ``u0``, per-GP Cauchy ``stress0`` (Voigt), ``peeq0``, ``dt``."""
        sim = self.sim
        sim.Displacement0.from_numpy(np.ascontiguousarray(u0).reshape(self.shape))
        gp_shape = sim.Stress0.to_numpy().shape
        sim.Stress0.from_numpy(np.ascontiguousarray(np.broadcast_to(stress0, gp_shape)))
        for name, value in (("PEEQ0", peeq0), ("El_Temp0", temperature)):
            field = getattr(sim, name)
            field.from_numpy(np.ascontiguousarray(np.broadcast_to(value, field.shape), float))
        sim.dt = dt

    def set_eigenstrain_start(self, eig_temp0, eig_rot0=None):
        """Set the committed eigenstrain state: per-GP ``EigTemp0`` [K] and, when given, ``EigRot0``."""
        sim = self.sim
        field = sim.EigTemp0
        field.from_numpy(np.ascontiguousarray(np.broadcast_to(eig_temp0, field.shape), float))
        if eig_rot0 is not None:
            shape = sim.EigRot0.to_numpy().shape
            sim.EigRot0.from_numpy(np.ascontiguousarray(np.broadcast_to(eig_rot0, shape)))

    def set_phase_field_start(self, stress_eff0, phi):
        """Set the carried effective stress (per-GP Voigt) and the nodal phase field."""
        sim = self.sim
        gp_shape = sim.Stress_eff0.to_numpy().shape
        sim.Stress_eff0.from_numpy(np.ascontiguousarray(np.broadcast_to(stress_eff0, gp_shape)))
        sim.Phi.from_numpy(np.ascontiguousarray(phi, dtype=float).reshape(sim.Phi.shape))

    def set_gtn_start(self, void_fraction0, running_maximum0=None):
        """Set the committed porosity (per GP) and, when given, the stress-nucleation maximum [Pa]."""
        sim = self.sim
        values = {"VolFrc0": void_fraction0}
        if running_maximum0 is not None:
            values["SNUMX0"] = running_maximum0
        for name, value in values.items():
            field = getattr(sim, name)
            field.from_numpy(
                np.ascontiguousarray(np.broadcast_to(value, field.shape), field.to_numpy().dtype)
            )

    def start_state(self) -> dict[str, np.ndarray]:
        names = ["Displacement0", "Stress0", "PEEQ0", "El_Temp0"]
        names += [
            name for name in ("Stress_eff0", "Phi", "VolFrc0", "SNUMX0") if hasattr(self.sim, name)
        ]
        return {name: getattr(self.sim, name).to_numpy().copy() for name in names}

    def internal_force(self, u) -> np.ndarray:
        sim = self.sim
        sim.Displacement.from_numpy(np.ascontiguousarray(u).reshape(self.shape))
        sim.Force.fill(0.0)
        for integrator in self.integrators:
            integrator.Calc_Inner_Force()
        return sim.Force.to_numpy().reshape(-1, 3).copy()

    def assemble_tangent(self, u) -> None:
        sim = self.sim
        sim.Displacement.from_numpy(np.ascontiguousarray(u).reshape(self.shape))
        sim.GlobalDiag.fill(0.0)
        for integrator in self.integrators:
            integrator.Calc_Element_Stiffness()

    def tangent_action(self, v) -> np.ndarray:
        """``K v`` for the tangent last assembled."""
        self._v.from_numpy(np.ascontiguousarray(v).reshape(-1, 3))
        self._out.fill(0.0)
        for integrator in self.integrators:
            integrator.Mat_Vec_Ku(self._v, self._out)
        return self._out.to_numpy().copy()

    def failed(self) -> bool:
        return any(int(law.simulation_failed_flag[None]) for law in self.laws)


def build(raw: dict, *, local_tolerance: float | None = None) -> FrozenStep:
    """Reset Taichi (f64, CPU) and build a ``FrozenStep`` for ``raw``."""
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
    return FrozenStep(raw, local_tolerance=local_tolerance)


def directional_errors(step: FrozenStep, u, v, sizes) -> np.ndarray:
    """Relative error of ``K(u) v`` against central differences of f_int, one entry per size.

    ``v`` is scaled to unit maximum component, so ``sizes`` are perturbation amplitudes in metres.
    """
    v = np.asarray(v, dtype=float) / np.abs(v).max()
    step.internal_force(u)
    step.assemble_tangent(u)
    action = step.tangent_action(v)
    errors = []
    for h in sizes:
        difference = (step.internal_force(u + h * v) - step.internal_force(u - h * v)) / (2 * h)
        errors.append(np.linalg.norm(difference - action) / np.linalg.norm(action))
    return np.array(errors)


# ----------------------------------------------------------------------------- NumPy oracle


def _elastic(strain):
    return 2.0 * MU * strain + (BULK - 2.0 * MU / 3.0) * np.trace(strain) * np.eye(3)


def oracle_pk1(F, F_n, sigma_n, yield_stress=None, hardening=0.0, ablate=None, eig_inc_n=None):
    """PK1 stress of one corotational step and its directional derivative, in NumPy.

    Linear-hardening J2 (``yield_stress + hardening * dlambda``; ``None`` is elastic) through
    the same half-step rotations and midpoint kinematics as the integrator: the carried
    stress is rotated to the midpoint frame, the midpoint strain increment is used as it is.
    ``eig_inc_n`` is an eigenstrain increment held in the start frame; the step removes
    ``R eig_inc_n R^T`` from the strain increment. Returns
    ``(P, dP, local)``: ``dP(dF)`` is the exact derivative, or the derivative with one
    ingredient removed (``ablate`` in ``{"rotation", "midpoint", "carried_stress",
    "eigenstrain_frame"}``);
    ``local = (sigma_mid, d sigma_mid/d carried stress, d sigma_mid/d strain increment)``
    holds the mid-frame stress and its 6x6 tensorial-Voigt Jacobians.
    """
    I3 = np.eye(3)
    Fm_inv = np.linalg.inv(0.5 * (F + F_n))
    H = (F - F_n) @ Fm_inv
    E, Om = 0.5 * (H + H.T), 0.5 * (H - H.T)
    A_inv = np.linalg.inv(I3 - 0.25 * Om)
    R = A_inv @ (I3 + 0.25 * Om)
    X = np.zeros((3, 3)) if eig_inc_n is None else np.asarray(eig_inc_n, dtype=float)
    trial = R @ sigma_n @ R.T + _elastic(E - R @ X @ R.T)
    h = np.trace(trial) / 3.0
    s = trial - h * I3
    q = np.sqrt(1.5 * np.sum(s * s))
    plastic = yield_stress is not None and q > yield_stress
    dl = (q - yield_stress) / (3.0 * MU + hardening) if plastic else 0.0
    b = 1.0 - 3.0 * MU * dl / q
    sigma_mid = h * I3 + b * s
    sigma = R @ sigma_mid @ R.T
    J, F_inv = np.linalg.det(F), np.linalg.inv(F)
    P = J * sigma @ F_inv.T

    def d_local(d_trial):
        dh = np.trace(d_trial) / 3.0
        ds = d_trial - dh * I3
        db = 0.0
        if plastic:
            dq = 1.5 / q * np.sum(s * ds)
            db = -3.0 * MU / q * dq / (3.0 * MU + hardening) + 3.0 * MU * dl / q**2 * dq
        return dh * I3 + b * ds + db * s

    def dP(dF):
        dH = dF @ Fm_inv if ablate == "midpoint" else (I3 - 0.5 * H) @ dF @ Fm_inv
        dE = 0.5 * (dH + dH.T)
        dR = A_inv @ (0.125 * (dH - dH.T)) @ (I3 + R)
        if ablate == "rotation":
            dR = np.zeros((3, 3))
        d_carried = dR @ sigma_n @ R.T + R @ sigma_n @ dR.T
        if ablate == "carried_stress":
            d_carried = np.zeros((3, 3))
        d_eig = dR @ X @ R.T + R @ X @ dR.T
        if ablate == "eigenstrain_frame":
            d_eig = np.zeros((3, 3))
        d_trial = d_carried + _elastic(dE - d_eig)
        d_mid = d_local(d_trial)
        d_sigma = dR @ sigma_mid @ R.T + R @ d_mid @ R.T + R @ sigma_mid @ dR.T
        return J * (d_sigma + np.trace(F_inv @ dF) * sigma) @ F_inv.T - P @ dF.T @ F_inv.T

    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    jac_stress = np.zeros((6, 6))
    jac_strain = np.zeros((6, 6))
    for column, (i, j) in enumerate(pairs):
        basis = np.zeros((3, 3))
        basis[i, j] = basis[j, i] = 1.0
        for jac, image in ((jac_stress, d_local(basis)), (jac_strain, d_local(_elastic(basis)))):
            jac[:, column] = [image[a, c] for a, c in pairs]
    return P, dP, (sigma_mid, jac_stress, jac_strain)
