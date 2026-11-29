"""``ExplicitDynamicStrategy`` and its GTN subclass on mocked sims.

CFL dt from the sim, materials or mesh edges; velocity-ramp-aware dt; lumped-mass contract;
central-difference predictor/corrector; displacement/velocity BCs; state swap; exact total time;
output aliases; GTN element-failure delegation, call order and output fields.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from tifem.Sim_managers.strategies.base import StepResult
from tifem.Sim_managers.strategies.explicit_dynamic import (
    ExplicitDynamicStrategy,
)
from tifem.Sim_managers.strategies.explicit_dynamic_gtn import (
    ExplicitDynamicGTNStrategy,
)
from tifem.Sim_managers.strategies.explicit_dynamic_pff import (
    ExplicitDynamicPFFStrategy,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_config(
    *,
    total: float = 1.0,
    dt: float | str = "auto",
    n_steps: int | None = None,
    cfl_factor: float = 0.8,
    dirichlet: list[SimpleNamespace] | None = None,
    initial_velocity: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    """Build a minimal config namespace mimicking SimConfig."""
    return SimpleNamespace(
        solver=SimpleNamespace(
            time=SimpleNamespace(
                total=total,
                dt=dt,
                n_steps=n_steps,
                cfl_factor=cfl_factor,
                adaptive=False,
            ),
            mechanical=SimpleNamespace(
                type="explicit_central_diff",
            ),
        ),
        physics=SimpleNamespace(
            mechanics=SimpleNamespace(
                enabled=True,
                analysis_type="explicit_dynamic",
            ),
            damage=None,
            thermal=None,
        ),
        output=SimpleNamespace(
            directory="/tmp/test_explicit",
            frequency=100,
            fields=["displacement", "velocity"],
            format="npy",
        ),
        boundary_conditions=SimpleNamespace(
            dirichlet=list(dirichlet or []),
            initial_velocity=list(initial_velocity or []),
        ),
    )


def _make_sim(
    *,
    dim: int = 3,
    n_nodes: int = 8,
    h_min: float = 0.01,
) -> MagicMock:
    """Create mock sim with Taichi-like field interface."""
    sim = MagicMock()
    sim.h_min = h_min
    sim.debug = SimpleNamespace(step_diagnostics_csv=None)

    # Displacement fields
    for name in ["Displacement", "Displacement0"]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, dim))
        setattr(sim, name, field)

    # Velocity fields
    for name in ["Velocity", "Velocity0"]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, dim))
        setattr(sim, name, field)

    # Acceleration
    acc_field = MagicMock()
    acc_field.to_numpy.return_value = np.zeros((n_nodes, dim))
    sim.Acceleration = acc_field

    # Force
    force_field = MagicMock()
    force_field.to_numpy.return_value = np.zeros((n_nodes, dim))
    force_field.fill = MagicMock()
    sim.Force = force_field

    # Mass (scalar per node)
    mass_field = MagicMock()
    mass_field.to_numpy.return_value = np.ones(n_nodes) * 1.0
    sim.Mass = mass_field

    # Stress, Strain
    for name in ["Stress", "Strain"]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, dim))
        setattr(sim, name, field)

    # Swap kernel
    sim.Swap = MagicMock()

    return sim


def _make_components(
    sim: MagicMock,
    *,
    E: float = 210000.0,
    nu: float = 0.3,
    rho: float = 7850.0,
    bc_context: SimpleNamespace | None = None,
) -> SimpleNamespace:
    """Build mock components namespace."""
    mech_op = MagicMock()
    mech_op.sim = sim
    mech_op.integrator = MagicMock()
    mech_op.compute_lumped_mass.side_effect = lambda: np.ones(sim.Displacement.to_numpy().size)

    return SimpleNamespace(
        fe_operators={"mechanical": mech_op},
        time_bcs=[MagicMock()],
        mesh=SimpleNamespace(
            get_nodes_by_region=lambda name: (
                np.array([2], dtype=np.int32) if name == "impact_face" else None
            )
        ),
        materials={
            0: SimpleNamespace(E=E, nu=nu, rho=rho),
        },
        bc_context=bc_context,
    )


# ---------------------------------------------------------------------------
# CFL computation
# ---------------------------------------------------------------------------
class TestCFLComputation:
    def test_cfl_from_sim_method(self):
        """When sim has compute_dt_CFL, use it directly."""
        config = _make_config(cfl_factor=0.8)
        sim = _make_sim()
        sim.compute_dt_CFL.return_value = 1e-5
        comp = _make_components(sim)
        strategy = ExplicitDynamicStrategy(config, comp)
        strategy._mech_op = comp.fe_operators["mechanical"]
        strategy._sim = sim
        strategy._cfl_factor = 0.8

        dt_cfl = strategy._compute_cfl_dt()
        assert dt_cfl == pytest.approx(1e-5)

    def test_cfl_from_material_properties(self):
        """Fallback CFL from E, nu, rho, h_min."""
        config = _make_config(cfl_factor=0.8)
        sim = _make_sim(h_min=0.01)
        del sim.compute_dt_CFL  # force material fallback

        E, nu, rho = 210000.0, 0.3, 7850.0
        comp = _make_components(sim, E=E, nu=nu, rho=rho)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy._mech_op = comp.fe_operators["mechanical"]
        strategy._sim = sim
        strategy._cfl_factor = 0.8

        dt_cfl = strategy._compute_cfl_dt()

        # Expected: cfl_factor * h_min / c_p
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        mu = E / (2 * (1 + nu))
        c_p = math.sqrt((lam + 2 * mu) / rho)
        expected = 0.8 * 0.01 / c_p

        assert dt_cfl == pytest.approx(expected, rel=1e-10)

    def test_cfl_refuses_a_material_without_wave_speed(self):
        """A material with zero stiffness has no wave speed: a config error, not a fallback dt."""
        config = _make_config()
        sim = _make_sim()
        del sim.compute_dt_CFL

        comp = _make_components(sim, E=0.0, nu=0.0, rho=1.0)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy._mech_op = comp.fe_operators["mechanical"]
        strategy._sim = sim
        strategy._cfl_factor = 0.8

        with pytest.raises(ValueError, match=r"material card id=0 .*no finite positive P-wave"):
            strategy._compute_cfl_dt()

    def test_cfl_from_legacy_material_elastic_object(self):
        """Fallback CFL must understand ticonstit-style StressModel.elastic materials."""
        config = _make_config(cfl_factor=0.8)
        sim = _make_sim(h_min=0.01)
        del sim.compute_dt_CFL

        lame = 121153.84615384616
        mu = 80769.23076923077
        rho = 7.85e-9
        legacy_material = SimpleNamespace(
            StressModel=SimpleNamespace(elastic=SimpleNamespace(Lame=lame, mu=mu, rho=rho))
        )
        comp = _make_components(sim)
        comp.materials = {0: legacy_material}

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy._mech_op = comp.fe_operators["mechanical"]
        strategy._sim = sim
        strategy._cfl_factor = 0.8

        dt_cfl = strategy._compute_cfl_dt()

        expected = 0.8 * 0.01 / math.sqrt((lame + 2.0 * mu) / rho)
        assert dt_cfl == pytest.approx(expected, rel=1e-10)

    @staticmethod
    def _anisotropic_hex_sim() -> SimpleNamespace:
        """A single HEX8 with 1 mm x/y edges and a 0.5 mm z edge.

        Has reference geometry (``position`` + ``ICON``) but deliberately no
        ``h_min`` attribute, exercising the mesh-derived characteristic length.
        """
        X = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0e-3, 0.0, 0.0],
                [1.0e-3, 1.0e-3, 0.0],
                [0.0, 1.0e-3, 0.0],
                [0.0, 0.0, 5.0e-4],
                [1.0e-3, 0.0, 5.0e-4],
                [1.0e-3, 1.0e-3, 5.0e-4],
                [0.0, 1.0e-3, 5.0e-4],
            ],
            dtype=float,
        )
        conn = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64)
        return SimpleNamespace(
            position=SimpleNamespace(to_numpy=lambda: X),
            ICON=SimpleNamespace(to_numpy=lambda: conn),
        )

    def test_min_element_length_from_mesh(self):
        """Smallest intra-element node distance == smallest edge (0.5 mm)."""
        config = _make_config(cfl_factor=0.6)
        comp = _make_components(MagicMock())
        strategy = ExplicitDynamicStrategy(config, comp)

        h_min = strategy._estimate_min_element_length(self._anisotropic_hex_sim())
        assert h_min == pytest.approx(5.0e-4, rel=1e-12)

    def test_cfl_uses_min_element_edge_when_h_min_absent(self):
        """Without sim.h_min, dt uses the true min edge, not the 1 mm default."""
        config = _make_config(cfl_factor=0.6)
        sim = self._anisotropic_hex_sim()
        comp = _make_components(MagicMock())  # E/nu/rho defaults supply c_p

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy._mech_op = comp.fe_operators["mechanical"]
        strategy._sim = sim
        strategy._cfl_factor = 0.6

        dt_cfl = strategy._compute_cfl_dt()

        # c_p from the _make_components defaults (E=210000, nu=0.3, rho=7850).
        E, nu, rho = 210000.0, 0.3, 7850.0
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu = E / (2.0 * (1.0 + nu))
        c_p = math.sqrt((lam + 2.0 * mu) / rho)
        expected = 0.6 * 5.0e-4 / c_p  # true min edge, NOT 1 mm
        assert dt_cfl == pytest.approx(expected, rel=1e-9)
        # And it must be tighter than the buggy 1 mm-default result.
        assert dt_cfl < 0.6 * 1.0e-3 / c_p

    @staticmethod
    def _sheared_hex_geometry(shear: float = 3.0, height: float = 0.2) -> tuple:
        """A unit-square HEX8 whose top face is shifted by ``shear`` in x at ``height``.

        Shortest node distance 1 (the face edges), but the faces normal to ~x are only
        ``height / sqrt(shear^2 + height^2)`` apart: the element is thin across them.
        """
        base = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        X = np.zeros((8, 3))
        X[:4, :2] = base
        X[4:, :2] = base + np.array([shear, 0.0])
        X[4:, 2] = height
        return X, np.arange(8, dtype=np.int64)[None, :]

    @staticmethod
    def _element_critical_dt(X: np.ndarray, E: float, nu: float, rho: float) -> float:
        """``2 / omega_max`` of one fully integrated linear-elastic HEX8 with row-sum lumped mass."""
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu = E / (2.0 * (1.0 + nu))
        D = np.zeros((6, 6))
        D[:3, :3] = lam
        D[np.arange(3), np.arange(3)] += 2.0 * mu
        D[3:, 3:] = mu * np.eye(3)
        xi = np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ],
            dtype=float,
        )
        K = np.zeros((24, 24))
        vol = 0.0
        for p in xi / math.sqrt(3.0):
            t = 1.0 + xi * p
            dN = (
                np.stack(
                    [
                        xi[:, 0] * t[:, 1] * t[:, 2],
                        xi[:, 1] * t[:, 0] * t[:, 2],
                        xi[:, 2] * t[:, 0] * t[:, 1],
                    ],
                    axis=1,
                )
                / 8.0
            )
            J = dN.T @ X
            g = dN @ np.linalg.inv(J).T
            B = np.zeros((6, 24))
            for a in range(8):
                B[0, 3 * a], B[1, 3 * a + 1], B[2, 3 * a + 2] = g[a]
                B[3, 3 * a], B[3, 3 * a + 1] = g[a, 1], g[a, 0]
                B[4, 3 * a + 1], B[4, 3 * a + 2] = g[a, 2], g[a, 1]
                B[5, 3 * a], B[5, 3 * a + 2] = g[a, 2], g[a, 0]
            detJ = np.linalg.det(J)
            K += detJ * B.T @ D @ B
            vol += detJ
        omega_sq = np.linalg.eigvalsh(K / (rho * vol / 8.0)).max()
        return 2.0 / math.sqrt(omega_sq)

    def test_cfl_length_of_a_skewed_hex_is_its_thickness_not_its_edge(self):
        """A sheared HEX8: the CFL length is V / A_max, and the CFL dt stays below the element limit.

        The shortest edge (1) would put dt several times above the element's own stable step;
        demo 04's notch elements diverged that way.
        """
        shear, height = 3.0, 0.2
        X, conn = self._sheared_hex_geometry(shear, height)
        sim = SimpleNamespace(
            position=SimpleNamespace(to_numpy=lambda: X),
            ICON=SimpleNamespace(to_numpy=lambda: conn),
        )
        config = _make_config(cfl_factor=1.0)
        comp = _make_components(MagicMock())
        strategy = ExplicitDynamicStrategy(config, comp)
        strategy._mech_op = comp.fe_operators["mechanical"]
        strategy._sim = sim
        strategy._cfl_factor = 1.0

        h = strategy._estimate_min_element_length(sim)
        # V = height (shear keeps the volume); A_max is the side face spanned by y and (shear, 0, height).
        expected_h = height / math.hypot(shear, height)
        assert h == pytest.approx(expected_h, rel=1e-12)

        E, nu, rho = 210000.0, 0.3, 7850.0
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu = E / (2.0 * (1.0 + nu))
        c_p = math.sqrt((lam + 2.0 * mu) / rho)
        dt_cfl = strategy._compute_cfl_dt()
        dt_element = self._element_critical_dt(X, E, nu, rho)
        assert dt_cfl == pytest.approx(expected_h / c_p, rel=1e-12)
        # The free single-element limit is conservative (a unit cube sits at 0.73 h / c, a cube
        # patch at ~0.96 h / c), so judge the skewed element against the cube: its CFL dt must be
        # no closer to its own element limit than the cube's h / c is to the cube's.
        cube, _ = self._sheared_hex_geometry(0.0, 1.0)
        cube_ratio = (1.0 / c_p) / self._element_critical_dt(cube, E, nu, rho)
        assert dt_cfl / dt_element <= cube_ratio
        # The edge-based length overshot this element's limit by more than an order of magnitude.
        assert (1.0 / c_p) / dt_element > 10.0 * cube_ratio

    # HEX20 node order (tifem.Ref_elements.HEX20): 8 corners, then these edge midpoints.
    _HEX20_EDGES = (
        (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)
    )  # fmt: skip
    _HEX_SIGNS = np.array(
        [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
        dtype=float,
    )  # fmt: skip

    @classmethod
    def _hex20_from_corners(cls, corners: np.ndarray) -> np.ndarray:
        mids = [0.5 * (corners[i] + corners[j]) for i, j in cls._HEX20_EDGES]
        return np.vstack([corners, np.asarray(mids)])

    @classmethod
    def _hex20_N_dN(cls, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Serendipity HEX20 shape functions (20,) and reference gradients (20, 3) at ``p``."""
        ref = cls._hex20_from_corners(cls._HEX_SIGNS)
        N = np.empty(20)
        dN = np.empty((20, 3))
        for a, s in enumerate(ref):
            t = 1.0 + p * s
            if a < 8:
                S = float(p @ s) - 2.0
                N[a] = t.prod() * S / 8.0
                for i in range(3):
                    others = np.delete(t, i).prod()
                    dN[a, i] = s[i] * others * (S + t[i]) / 8.0
            else:
                k = int(np.flatnonzero(s == 0.0)[0])  # the coordinate along the edge
                q = 1.0 - p[k] ** 2
                t[k] = 1.0
                N[a] = q * t.prod() / 4.0
                for i in range(3):
                    if i == k:
                        dN[a, i] = -2.0 * p[k] * t.prod() / 4.0
                    else:
                        dN[a, i] = q * s[i] * np.delete(t, [i, k]).prod() / 4.0
        return N, dN

    @classmethod
    def _hex20_element_critical_dt(cls, X: np.ndarray, E: float, nu: float, rho: float) -> float:
        """``2 / omega_max`` of one HEX20 as tifem runs it: 2x2x2 stiffness, HRZ 27-point mass."""
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu = E / (2.0 * (1.0 + nu))
        D = np.zeros((6, 6))
        D[:3, :3] = lam
        D[np.arange(3), np.arange(3)] += 2.0 * mu
        D[3:, 3:] = mu * np.eye(3)
        K = np.zeros((60, 60))
        g2 = np.array([-1.0, 1.0]) / math.sqrt(3.0)
        for p in np.array(np.meshgrid(g2, g2, g2)).reshape(3, -1).T:
            _, dN = cls._hex20_N_dN(p)
            J = X.T @ dN
            g = dN @ np.linalg.inv(J)
            B = np.zeros((6, 60))
            for a in range(20):
                B[0, 3 * a], B[1, 3 * a + 1], B[2, 3 * a + 2] = g[a]
                B[3, 3 * a], B[3, 3 * a + 1] = g[a, 1], g[a, 0]
                B[4, 3 * a + 1], B[4, 3 * a + 2] = g[a, 2], g[a, 1]
                B[5, 3 * a], B[5, 3 * a + 2] = g[a, 2], g[a, 0]
            K += np.linalg.det(J) * B.T @ D @ B
        g3, w3 = np.array([-math.sqrt(0.6), 0.0, math.sqrt(0.6)]), np.array([5.0, 8.0, 5.0]) / 9.0
        diag = np.zeros(20)
        vol = 0.0
        for i, j, k in np.ndindex(3, 3, 3):
            N, dN = cls._hex20_N_dN(np.array([g3[i], g3[j], g3[k]]))
            dv = abs(np.linalg.det(X.T @ dN)) * w3[i] * w3[j] * w3[k]
            diag += N * N * dv
            vol += dv
        m = np.repeat(rho * vol * diag / diag.sum(), 3)
        omega_sq = np.linalg.eigvalsh(K / np.sqrt(np.outer(m, m))).max()
        return 2.0 / math.sqrt(omega_sq)

    @staticmethod
    def _mesh_sim(X: np.ndarray) -> SimpleNamespace:
        conn = np.arange(X.shape[0], dtype=np.int64)[None, :]
        return SimpleNamespace(
            position=SimpleNamespace(to_numpy=lambda: X),
            ICON=SimpleNamespace(to_numpy=lambda: conn),
        )

    def _cfl_dt(self, X: np.ndarray, cfl_factor: float) -> tuple[float, float]:
        """(CFL dt, geometric length) of the one-element mesh ``X`` at ``cfl_factor``."""
        config = _make_config(cfl_factor=cfl_factor)
        comp = _make_components(MagicMock())
        strategy = ExplicitDynamicStrategy(config, comp)
        strategy._mech_op = comp.fe_operators["mechanical"]
        strategy._sim = self._mesh_sim(X)
        strategy._cfl_factor = cfl_factor
        return strategy._compute_cfl_dt(), strategy._estimate_min_element_length(strategy._sim)

    @pytest.mark.parametrize("shape", ["fem12_brick", "sheared_thin"])
    def test_hex20_cfl_dt_is_below_the_element_critical_dt(self, shape):
        """At cfl_factor = 1 the HEX20 dt stays below the element's own 2 / omega_max.

        ``fem12_brick`` is the 0.5 x 0.5 x 1 mm element of the fem/12 impact bar, which blew up at
        cfl 0.6 with the bare corner-to-midside length (dt 2.50e-8 s > dt_crit 2.33e-8 s).
        ``sheared_thin`` (45 degree shear, 1:5 thickness) has the lowest dt_crit / (h / c) found
        in the calibration scan (0.47).
        """
        if shape == "fem12_brick":
            corners = (self._HEX_SIGNS + 1.0) / 2.0 * np.array([0.5e-3, 0.5e-3, 1.0e-3])
        else:
            corners = (self._HEX_SIGNS + 1.0) / 2.0 * np.array([1.0, 1.0, 0.2])
            corners[4:, 0] += 1.0
        X = self._hex20_from_corners(corners)
        E, nu, rho = 210000.0, 0.3, 7850.0  # the _make_components defaults
        dt_crit = self._hex20_element_critical_dt(X, E, nu, rho)

        dt_cfl, _h = self._cfl_dt(X, cfl_factor=1.0)
        assert dt_cfl <= dt_crit
        if shape == "fem12_brick":
            # Not wastefully small on a regular brick: 0.80 dt_crit at cfl 1.
            assert dt_cfl >= 0.75 * dt_crit

    def test_cfl_length_factor_applies_to_quadratic_elements(self):
        """HEX8 and Tet4 keep dt = cfl h / c_p; HEX20 and Tet10 take the 0.45 length factor."""
        from tifem.Sim_managers.strategies.explicit_dynamic import (
            _HEX20_CFL_LENGTH_FACTOR,
            _TET10_CFL_LENGTH_FACTOR,
        )

        E, nu, rho = 210000.0, 0.3, 7850.0
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu = E / (2.0 * (1.0 + nu))
        c_p = math.sqrt((lam + 2.0 * mu) / rho)

        hex8 = (self._HEX_SIGNS + 1.0) / 2.0 * np.array([1.0, 0.8, 0.5])
        tet4 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.9, 0.0], [0.0, 0.0, 0.7]])
        tet10 = np.vstack(
            [tet4]
            + [
                0.5 * (tet4[i] + tet4[j])
                for i, j in ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))
            ]
        )
        for X, factor in (
            (hex8, 1.0),
            (tet4, 1.0),
            (tet10, _TET10_CFL_LENGTH_FACTOR),
            (self._hex20_from_corners(hex8), _HEX20_CFL_LENGTH_FACTOR),
        ):
            dt_cfl, h = self._cfl_dt(X, cfl_factor=0.6)
            assert dt_cfl == pytest.approx(0.6 * factor * h / c_p, rel=1e-12), X.shape
        assert _HEX20_CFL_LENGTH_FACTOR == 0.45
        assert _TET10_CFL_LENGTH_FACTOR == 0.45


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------
class TestExplicitInit:
    def test_initialize_sets_dt(self):
        config = _make_config(dt="auto", cfl_factor=0.8)
        sim = _make_sim(h_min=0.01)
        sim.compute_dt_CFL.return_value = 1e-5
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        assert strategy.dt == pytest.approx(1e-5)

    def test_initialize_dt_min_of_config_and_cfl(self):
        config = _make_config(dt=1e-7, cfl_factor=0.8)
        sim = _make_sim()
        sim.compute_dt_CFL.return_value = 1e-5
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        # min(1e-7, 1e-5) = 1e-7
        assert strategy.dt == pytest.approx(1e-7)

    def test_initialize_computes_lumped_mass(self):
        config = _make_config()
        sim = _make_sim()
        sim.compute_dt_CFL.return_value = 1e-5
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        comp.fe_operators["mechanical"].compute_lumped_mass.assert_called_once()
        sim.lumped_mass_matrix.assert_not_called()

    def test_initialize_does_not_reach_through_operator_to_integrator(self):
        config = _make_config()
        sim = _make_sim()
        sim.compute_dt_CFL.return_value = 1e-5
        comp = _make_components(sim)
        comp.fe_operators["mechanical"].integrator.lumped_mass_matrix.side_effect = AssertionError(
            "strategy must use the operator mass contract"
        )

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        comp.fe_operators["mechanical"].compute_lumped_mass.assert_called_once()
        comp.fe_operators["mechanical"].integrator.lumped_mass_matrix.assert_not_called()

    def test_initialize_applies_initial_velocity(self):
        config = _make_config(
            initial_velocity=[SimpleNamespace(region="all", components=["z"], value=-10.0)]
        )
        sim = _make_sim(n_nodes=4, dim=3)
        sim.compute_dt_CFL.return_value = 1e-5
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        velocity = sim.Velocity.from_numpy.call_args_list[-1][0][0]
        velocity0 = sim.Velocity0.from_numpy.call_args_list[-1][0][0]
        np.testing.assert_allclose(velocity[:, 2], -10.0)
        np.testing.assert_allclose(velocity0[:, 2], -10.0)

    def test_initialize_caps_dt_for_velocity_transition(self):
        config = _make_config(
            dirichlet=[
                SimpleNamespace(
                    field="velocity",
                    region="impact_face",
                    components=["z"],
                    value=SimpleNamespace(
                        type="cosine_ramp",
                        start=-10.0,
                        end=0.0,
                        t_start=0.0,
                        t_end=6.0e-6,
                    ),
                )
            ]
        )
        sim = _make_sim()
        sim.compute_dt_CFL.return_value = 4.0e-6
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        assert strategy.dt == pytest.approx(2.0e-6)

    def test_explicit_dt_returns_to_base_after_ramp(self):
        config = _make_config(
            dirichlet=[
                SimpleNamespace(
                    field="velocity",
                    region="impact_face",
                    components=["z"],
                    value=SimpleNamespace(
                        type="cosine_ramp",
                        start=-10.0,
                        end=0.0,
                        t_start=0.0,
                        t_end=6.0e-6,
                    ),
                )
            ]
        )
        sim = _make_sim()
        sim.compute_dt_CFL.return_value = 4.0e-6
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        assert strategy.dt == pytest.approx(2.0e-6)
        assert strategy._resolve_explicit_dt(6.0e-6) == pytest.approx(4.0e-6)
        assert strategy._resolve_explicit_dt(8.0e-6) == pytest.approx(4.0e-6)

    def test_explicit_dt_lands_on_future_ramp_start(self):
        config = _make_config(
            dirichlet=[
                SimpleNamespace(
                    field="velocity",
                    region="impact_face",
                    components=["z"],
                    value=SimpleNamespace(
                        type="cosine_ramp",
                        start=-10.0,
                        end=0.0,
                        t_start=5.0e-6,
                        t_end=11.0e-6,
                    ),
                )
            ]
        )
        sim = _make_sim()
        sim.compute_dt_CFL.return_value = 8.0e-6
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        assert strategy.dt == pytest.approx(5.0e-6)
        assert strategy._resolve_explicit_dt(5.0e-6) == pytest.approx(2.0e-6)
        assert strategy._resolve_explicit_dt(11.0e-6) == pytest.approx(8.0e-6)

    def test_explicit_dt_clips_to_remaining_total_time(self):
        config = _make_config(total=1.0)
        sim = _make_sim()
        sim.compute_dt_CFL.return_value = 0.4
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        assert strategy._resolve_explicit_dt(0.85) == pytest.approx(0.15)


# ---------------------------------------------------------------------------
# Predictor: displacement update
# ---------------------------------------------------------------------------
class TestPredictorUpdate:
    def test_uses_taichi_kernel(self):
        """When sim has Update_Displacement, use it."""
        config = _make_config()
        sim = _make_sim()
        sim.Update_Displacement = MagicMock()
        sim.compute_dt_CFL.return_value = 1e-5
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()
        strategy._update_displacement()

        sim.Update_Displacement.assert_called_once()

    def test_numpy_fallback_predictor(self):
        """Numpy predictor: u = u0 + dt*v + 0.5*dt^2*a."""
        config = _make_config()
        sim = _make_sim(n_nodes=2, dim=1)
        del sim.Update_Displacement
        sim.compute_dt_CFL.return_value = 1e-5

        u0 = np.array([[1.0], [2.0]])
        v = np.array([[10.0], [20.0]])
        a = np.array([[100.0], [200.0]])

        sim.Displacement0.to_numpy.return_value = u0
        sim.Velocity.to_numpy.return_value = v
        sim.Acceleration.to_numpy.return_value = a

        comp = _make_components(sim)
        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        dt = strategy.dt
        strategy._update_displacement()

        expected = u0 + dt * v + 0.5 * dt**2 * a
        call_args = sim.Displacement.from_numpy.call_args[0][0]
        np.testing.assert_allclose(call_args, expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# Corrector: acceleration & velocity update
# ---------------------------------------------------------------------------
class TestCorrectorUpdate:
    def test_uses_taichi_kernel(self):
        config = _make_config()
        sim = _make_sim()
        sim.Update_Acc_Vel = MagicMock()
        sim.compute_dt_CFL.return_value = 1e-5
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()
        strategy._update_acceleration_velocity()

        sim.Update_Acc_Vel.assert_called_once()

    def test_numpy_fallback_corrector(self):
        """Numpy corrector: a_new=-F/M, v=v0+dt*(0.5*a_old+0.5*a_new)."""
        config = _make_config()
        sim = _make_sim(n_nodes=2, dim=1)
        del sim.Update_Acc_Vel
        sim.compute_dt_CFL.return_value = 0.001

        f = np.array([[10.0], [20.0]])
        operator_mass = np.array([2.0, 4.0])
        side_effect_mass = np.array([20.0, 30.0])
        v0 = np.array([[1.0], [2.0]])
        a_old = np.array([[0.0], [0.0]])

        sim.Force.to_numpy.return_value = f
        sim.Mass.to_numpy.return_value = side_effect_mass
        sim.Velocity0.to_numpy.return_value = v0
        sim.Acceleration.to_numpy.return_value = a_old

        comp = _make_components(sim)
        comp.fe_operators["mechanical"].compute_lumped_mass.side_effect = lambda: operator_mass
        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        dt = strategy.dt
        strategy._update_acceleration_velocity()

        # The corrector consumes the operator contract, not sim.Mass.
        a_new = -f / operator_mass[:, np.newaxis]
        # v_new = v0 + dt * (0.5 * a_old + 0.5 * a_new)
        v_new = v0 + dt * (0.5 * a_old + 0.5 * a_new)

        v_call = sim.Velocity.from_numpy.call_args[0][0]
        a_call = sim.Acceleration.from_numpy.call_args[0][0]

        np.testing.assert_allclose(v_call, v_new, rtol=1e-12)
        np.testing.assert_allclose(a_call, a_new, rtol=1e-12)

    def test_non_positive_mass_refuses_to_initialize(self):
        """A zero nodal mass is a contract failure, not a floored divisor."""
        config = _make_config()
        sim = _make_sim(n_nodes=2, dim=1)
        del sim.Update_Acc_Vel
        sim.compute_dt_CFL.return_value = 0.001

        sim.Force.to_numpy.return_value = np.array([[1.0], [1.0]])
        sim.Mass.to_numpy.return_value = np.array([0.0, 1.0])  # first node has zero mass
        sim.Velocity0.to_numpy.return_value = np.zeros((2, 1))
        sim.Acceleration.to_numpy.return_value = np.zeros((2, 1))

        comp = _make_components(sim)
        strategy = ExplicitDynamicStrategy(config, comp)
        with pytest.raises(RuntimeError, match="non-positive"):
            strategy.initialize()

    def test_side_effect_mass_after_initialize_is_not_consumed(self):
        """The corrector remains bound to the validated operator mass vector."""
        config = _make_config()
        sim = _make_sim(n_nodes=2, dim=1)
        del sim.Update_Acc_Vel
        sim.compute_dt_CFL.return_value = 0.001
        sim.Force.to_numpy.return_value = np.array([[1.0], [1.0]])
        sim.Velocity0.to_numpy.return_value = np.zeros((2, 1))
        sim.Acceleration.to_numpy.return_value = np.zeros((2, 1))

        comp = _make_components(sim)
        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        sim.Mass.to_numpy.return_value = np.array([0.0, 1.0])
        strategy._update_acceleration_velocity()

        np.testing.assert_allclose(
            sim.Acceleration.from_numpy.call_args[0][0],
            np.array([[-1.0], [-1.0]]),
        )


# ---------------------------------------------------------------------------
# Force assembly
# ---------------------------------------------------------------------------
class TestForceAssembly:
    def test_zeros_force_before_assembly(self):
        config = _make_config()
        sim = _make_sim()
        sim.Force_update = MagicMock()
        sim.compute_dt_CFL.return_value = 1e-5
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()
        strategy._assemble_internal_forces()

        sim.Force.fill.assert_called_with(0.0)
        sim.Force_update.assert_called_once()

    def test_integrator_fallback(self):
        config = _make_config()
        sim = _make_sim()
        del sim.Force_update
        sim.compute_dt_CFL.return_value = 1e-5
        comp = _make_components(sim)
        comp.fe_operators["mechanical"].integrator.Force_update = MagicMock()

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()
        strategy._assemble_internal_forces()

        comp.fe_operators["mechanical"].integrator.Force_update.assert_called_once()

    def test_operator_residual_fallback(self):
        config = _make_config()
        sim = _make_sim()
        del sim.Force_update
        sim.compute_dt_CFL.return_value = 1e-5
        comp = _make_components(sim)
        del comp.fe_operators["mechanical"].integrator.Force_update

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()
        strategy._assemble_internal_forces()

        comp.fe_operators["mechanical"].assemble_residual.assert_called()


# ---------------------------------------------------------------------------
# Boundary conditions
# ---------------------------------------------------------------------------
class TestBoundaryConditions:
    def test_displacement_bcs_applied(self):
        config = _make_config()
        sim = _make_sim()
        sim.Apply_Disp = MagicMock()
        sim.compute_dt_CFL.return_value = 1e-5
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()
        strategy._apply_displacement_bcs()

        sim.Apply_Disp.assert_called_once()

    def test_velocity_bcs_applied(self):
        config = _make_config()
        sim = _make_sim()
        sim.Apply_Vel = MagicMock()
        sim.compute_dt_CFL.return_value = 1e-5
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()
        strategy._apply_velocity_bcs()

        sim.Apply_Vel.assert_called_once()

    def test_bc_fallback_to_apply_bc(self):
        config = _make_config()
        sim = _make_sim()
        del sim.Apply_Disp
        del sim.Apply_Vel
        sim.Apply_BC = MagicMock()
        sim.compute_dt_CFL.return_value = 1e-5
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        strategy._apply_displacement_bcs()
        sim.Apply_BC.assert_called_with(0)

        sim.Apply_BC.reset_mock()
        strategy._apply_velocity_bcs()
        sim.Apply_BC.assert_called_with(1)

    def test_displacement_bcs_fallback_to_constraint_policy(self):
        config = _make_config()
        sim = _make_sim()
        del sim.Apply_Disp
        del sim.Apply_BC
        sim.compute_dt_CFL.return_value = 1e-5

        constraint = SimpleNamespace(
            apply_state=MagicMock(),
            mask=MagicMock(),
            xD=MagicMock(),
        )
        constraint.mask.to_numpy.return_value = np.zeros((8, 3), dtype=np.int32)
        constraint.xD.to_numpy.return_value = np.zeros((8, 3), dtype=float)
        bc_context = SimpleNamespace(
            constraints=constraint,
            get_constraints=lambda field: constraint if field == "displacement" else None,
        )
        comp = _make_components(sim, bc_context=bc_context)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()
        strategy._apply_displacement_bcs()

        constraint.apply_state.assert_called_once_with(sim.Displacement, sim)

    def test_velocity_bcs_derived_from_displacement_history(self):
        config = _make_config()
        sim = _make_sim()
        del sim.Apply_Vel
        del sim.Apply_BC
        sim.compute_dt_CFL.return_value = 1e-5

        mask = np.zeros((8, 3), dtype=np.int32)
        mask[2, 2] = 1
        x0 = np.zeros((8, 3), dtype=float)
        x1 = np.zeros((8, 3), dtype=float)
        x1[2, 2] = -5.0e-4

        constraint = SimpleNamespace(
            apply_state=MagicMock(),
            mask=MagicMock(),
            xD=MagicMock(),
        )
        constraint.mask.to_numpy.return_value = mask
        constraint.xD.to_numpy.return_value = x0.copy()
        bc_context = SimpleNamespace(
            constraints=constraint,
            get_constraints=lambda field: constraint if field == "displacement" else None,
        )
        comp = _make_components(sim, bc_context=bc_context)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()
        strategy._disp_bc_prev = x0.copy()
        strategy._disp_bc_curr = x1.copy()

        strategy._apply_velocity_bcs()

        velocity = sim.Velocity.from_numpy.call_args[0][0]
        assert velocity[2, 2] == pytest.approx(-50.0)
        acceleration = sim.Acceleration.from_numpy.call_args[0][0]
        assert acceleration[2, 2] == pytest.approx(-5.0e6)

    def test_velocity_bcs_use_velocity_constraint_policy(self):
        config = _make_config()
        sim = _make_sim()
        del sim.Apply_Vel
        del sim.Apply_BC
        sim.compute_dt_CFL.return_value = 1e-5

        disp_constraint = SimpleNamespace(
            apply_state=MagicMock(),
            mask=MagicMock(),
            xD=MagicMock(),
        )
        disp_constraint.mask.to_numpy.return_value = np.zeros((8, 3), dtype=np.int32)
        disp_constraint.xD.to_numpy.return_value = np.zeros((8, 3), dtype=float)

        vel_mask = np.zeros((8, 3), dtype=np.int32)
        vel_mask[2, 2] = 1
        vel_constraint = SimpleNamespace(
            apply_state=MagicMock(),
            mask=MagicMock(),
            xD=MagicMock(),
        )
        vel_constraint.mask.to_numpy.return_value = vel_mask
        vel_constraint.xD.to_numpy.return_value = np.zeros((8, 3), dtype=float)

        bc_context = SimpleNamespace(
            get_constraints=lambda field: {
                "displacement": disp_constraint,
                "velocity": vel_constraint,
            }.get(field)
        )
        comp = _make_components(sim, bc_context=bc_context)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        vel_constraint.apply_state.reset_mock()
        strategy._vel_bc_prev = np.zeros((8, 3), dtype=float)
        strategy._vel_bc_curr = np.zeros((8, 3), dtype=float)
        strategy._vel_bc_curr[2, 2] = -8.0

        strategy._apply_velocity_bcs()

        vel_constraint.apply_state.assert_called_once_with(sim.Velocity, sim)
        acceleration = sim.Acceleration.from_numpy.call_args[0][0]
        assert acceleration[2, 2] == pytest.approx(-8.0 / strategy.dt)


# ---------------------------------------------------------------------------
# State swap
# ---------------------------------------------------------------------------
class TestStateSwap:
    def test_uses_swap_kernel(self):
        config = _make_config()
        sim = _make_sim()
        sim.compute_dt_CFL.return_value = 1e-5
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()
        strategy._swap_state()

        sim.Swap.assert_called_once()

    def test_numpy_fallback_swaps_fields(self):
        config = _make_config()
        sim = _make_sim()
        del sim.Swap
        sim.compute_dt_CFL.return_value = 1e-5

        disp_data = np.ones((8, 3)) * 5.0
        vel_data = np.ones((8, 3)) * 2.0
        sim.Displacement.to_numpy.return_value = disp_data
        sim.Velocity.to_numpy.return_value = vel_data

        comp = _make_components(sim)
        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()
        strategy._swap_state()

        np.testing.assert_allclose(sim.Displacement0.from_numpy.call_args[0][0], 5.0)
        np.testing.assert_allclose(sim.Velocity0.from_numpy.call_args[0][0], 2.0)


# ---------------------------------------------------------------------------
# Full step
# ---------------------------------------------------------------------------
class TestExplicitStep:
    def test_step_returns_result(self):
        config = _make_config()
        sim = _make_sim()
        sim.compute_dt_CFL.return_value = 1e-5
        sim.Update_Displacement = MagicMock()
        sim.Update = MagicMock()
        sim.Force_update = MagicMock()
        sim.Update_Acc_Vel = MagicMock()
        sim.Apply_Disp = MagicMock()
        sim.Apply_Vel = MagicMock()
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        result = strategy._step()
        assert isinstance(result, StepResult)
        assert result.step == 1
        assert result.converged is True
        assert result.iterations == 1

    def test_step_calls_in_order(self):
        """Verify central difference call sequence."""
        config = _make_config()
        sim = _make_sim()
        sim.compute_dt_CFL.return_value = 1e-5

        # Track call order
        call_order = []
        sim.Update_Displacement = MagicMock(side_effect=lambda: call_order.append("predictor"))
        sim.Apply_Disp = MagicMock(side_effect=lambda: call_order.append("apply_disp"))
        sim.Update = MagicMock(side_effect=lambda: call_order.append("stress"))
        sim.Force_update = MagicMock(side_effect=lambda: call_order.append("force"))
        sim.Update_Acc_Vel = MagicMock(side_effect=lambda: call_order.append("corrector"))
        sim.Apply_Vel = MagicMock(side_effect=lambda: call_order.append("apply_vel"))
        sim.Swap = MagicMock(side_effect=lambda: call_order.append("swap"))

        comp = _make_components(sim)
        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()
        strategy._step()

        expected_order = [
            "predictor",
            "apply_disp",
            "stress",
            "force",
            "corrector",
            "apply_vel",
            "swap",
        ]
        assert call_order == expected_order

    def test_execute_reaches_exact_total_time_with_auto_dt(self, tmp_path):
        config = _make_config(total=1.0)
        config.output.directory = str(tmp_path / "explicit_out")
        config.output.format = "npy"
        sim = _make_sim()
        sim.compute_dt_CFL.return_value = 0.4
        sim.Update_Displacement = MagicMock()
        sim.Update = MagicMock()
        sim.Force_update = MagicMock()
        sim.Update_Acc_Vel = MagicMock()
        sim.Apply_Disp = MagicMock()
        sim.Apply_Vel = MagicMock()
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.execute()

        assert strategy.time == pytest.approx(1.0)

    def test_pff_execute_reaches_exact_total_time_with_auto_dt(self, tmp_path):
        config = _make_config(total=1.0)
        config.output.directory = str(tmp_path / "explicit_pff_out")
        config.output.format = "npy"
        config.solver.damage = SimpleNamespace(max_stagger=1, stagger_tol=1e-6)
        sim = _make_sim()
        sim.compute_dt_CFL.return_value = 0.4
        sim.Update_Displacement = MagicMock()
        sim.Update = MagicMock()
        sim.Force_update = MagicMock()
        sim.Update_Acc_Vel = MagicMock()
        sim.Apply_Disp = MagicMock()
        sim.Apply_Vel = MagicMock()
        comp = _make_components(sim)
        comp.solvers = SimpleNamespace(damage=MagicMock())

        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.execute()

        assert strategy.time == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Output fields
# ---------------------------------------------------------------------------
class TestOutputFields:
    def test_extracts_available_fields(self):
        config = _make_config()
        sim = _make_sim()
        sim.compute_dt_CFL.return_value = 1e-5
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        fields = strategy._get_output_fields()
        assert "displacement" in fields
        assert "velocity" in fields
        assert "acceleration" in fields
        assert "stress" in fields
        assert "strain" in fields

    def test_extracts_plasticity_and_temperature_aliases(self):
        config = _make_config()
        sim = _make_sim()
        sim.compute_dt_CFL.return_value = 1e-5
        sim.PEEQ = MagicMock()
        sim.PEEQ.to_numpy.return_value = np.array([[0.1], [0.2]])
        sim.El_Temp = MagicMock()
        sim.El_Temp.to_numpy.return_value = np.array([[300.0], [320.0]])
        comp = _make_components(sim)

        strategy = ExplicitDynamicStrategy(config, comp)
        strategy.initialize()

        fields = strategy._get_output_fields()
        assert "peeq" in fields
        assert "temperature" in fields
        assert "el_temp" in fields
        np.testing.assert_array_equal(fields["peeq"], np.array([[0.1], [0.2]]))
        np.testing.assert_array_equal(fields["temperature"], np.array([[300.0], [320.0]]))
        np.testing.assert_array_equal(fields["el_temp"], np.array([[300.0], [320.0]]))

    def test_pff_extracts_phase_field_alias(self):
        config = _make_config()
        config.solver.damage = SimpleNamespace(max_stagger=1, stagger_tol=1e-6)
        sim = _make_sim()
        sim.compute_dt_CFL.return_value = 1e-5
        sim.Phi = MagicMock()
        sim.Phi.to_numpy.return_value = np.array([0.0, 0.5, 1.0])
        sim.History = MagicMock()
        sim.History.to_numpy.return_value = np.array([1.0, 2.0, 3.0])
        comp = _make_components(sim)
        comp.solvers = SimpleNamespace(damage=MagicMock())

        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()

        fields = strategy._get_output_fields()
        assert "phi" in fields
        assert "phase_field" in fields
        assert "history" in fields
        np.testing.assert_array_equal(fields["phi"], np.array([0.0, 0.5, 1.0]))
        np.testing.assert_array_equal(fields["phase_field"], np.array([0.0, 0.5, 1.0]))
        np.testing.assert_array_equal(fields["history"], np.array([1.0, 2.0, 3.0]))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_config_gtn(
    *,
    cfl_factor: float = 0.8,
) -> SimpleNamespace:
    return SimpleNamespace(
        solver=SimpleNamespace(
            time=SimpleNamespace(
                total=1.0,
                dt="auto",
                n_steps=None,
                cfl_factor=cfl_factor,
                adaptive=False,
            ),
            mechanical=SimpleNamespace(type="explicit_central_diff"),
            # V-6 (#537) element-deletion knobs (honoured in operator_factory, not
            # the strategy — see ExplicitDynamicGTNStrategy / operator_factory).
            damage=SimpleNamespace(
                gp_failure_fraction=0.45,
                ramp_window=50,
            ),
        ),
        physics=SimpleNamespace(
            mechanics=SimpleNamespace(analysis_type="explicit_dynamic"),
            damage=SimpleNamespace(enabled=True, model="gtn"),
        ),
        output=SimpleNamespace(
            directory="/tmp/test_gtn",
            frequency=100,
            fields=["displacement", "volfrc"],
            format="npy",
        ),
    )


def _make_sim_gtn(*, n_nodes: int = 8, dim: int = 3) -> MagicMock:
    sim = MagicMock()
    sim.h_min = 0.01
    sim.compute_dt_CFL.return_value = 1e-5
    sim.lumped_mass_matrix = MagicMock()

    # Mechanical fields
    for name in [
        "Displacement",
        "Displacement0",
        "Velocity",
        "Velocity0",
        "Acceleration",
    ]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, dim))
        setattr(sim, name, field)

    # Stress / strain are Voigt-6 (xx, yy, zz, xy, xz, yz) per point; the GTN
    # triaxiality output reads components 3..5.
    for name in ("Stress", "Strain"):
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, 6))
        setattr(sim, name, field)

    # Force
    force = MagicMock()
    force.to_numpy.return_value = np.zeros((n_nodes, dim))
    force.fill = MagicMock()
    sim.Force = force

    # Mass
    mass = MagicMock()
    mass.to_numpy.return_value = np.ones(n_nodes)
    sim.Mass = mass

    # GTN-specific fields
    volfrc = MagicMock()
    volfrc.to_numpy.return_value = np.zeros(n_nodes)
    sim.VolFrc = volfrc

    frac = MagicMock()
    frac.to_numpy.return_value = np.zeros(n_nodes, dtype=np.int8)
    sim.Frac = frac

    # V-6 (#537) element-deletion output fields (replace the dead Force_degradation)
    for _name in ("Fstar", "is_vanished", "ramp_counter"):
        _f = MagicMock()
        _f.to_numpy.return_value = np.zeros(n_nodes)
        setattr(sim, _name, _f)

    hydro = MagicMock()
    hydro.to_numpy.return_value = np.zeros(n_nodes)
    sim.Hydro = hydro

    peeq = MagicMock()
    peeq.to_numpy.return_value = np.zeros(n_nodes)
    sim.PEEQ = peeq

    # Kernels
    sim.Update_Displacement = MagicMock()
    sim.Apply_Disp = MagicMock()
    sim.Update = MagicMock()
    sim.Force_update = MagicMock()
    sim.Update_Acc_Vel = MagicMock()
    sim.Apply_Vel = MagicMock()
    sim.Swap = MagicMock()

    return sim


def _make_components_gtn(sim: MagicMock) -> SimpleNamespace:
    mech_op = MagicMock()
    mech_op.sim = sim
    mech_op.integrator = MagicMock()
    mech_op.compute_lumped_mass.side_effect = lambda: np.ones(sim.Displacement.to_numpy().size)

    return SimpleNamespace(
        fe_operators={"mechanical": mech_op},
        time_bcs=[MagicMock()],
        solvers=SimpleNamespace(
            linear=MagicMock(),
            nonlinear=None,
            damage=MagicMock(),
        ),
        materials={0: SimpleNamespace(E=210000.0, nu=0.3, rho=7850.0)},
    )


# ---------------------------------------------------------------------------
# Element failure check
# ---------------------------------------------------------------------------
class TestGTNElementFailure:
    def test_uses_kernel(self):
        config = _make_config_gtn()
        sim = _make_sim_gtn()
        sim.Check_Element_Failure = MagicMock()
        comp = _make_components_gtn(sim)
        strategy = ExplicitDynamicGTNStrategy(config, comp)
        strategy.initialize()
        strategy._check_element_failure()
        sim.Check_Element_Failure.assert_called_once()

    def test_delegates_to_integrator_kernel(self):
        """With no sim-level kernel, ``_check_element_failure`` delegates to the GTN integrator's ``Check_Element_Failure`` (the wired app-owned pass)."""
        config = _make_config_gtn()
        sim = _make_sim_gtn()
        del sim.Check_Element_Failure
        comp = _make_components_gtn(sim)
        comp.fe_operators["mechanical"].integrator.Check_Element_Failure = MagicMock()
        strategy = ExplicitDynamicGTNStrategy(config, comp)
        strategy.initialize()
        strategy._check_element_failure()
        comp.fe_operators["mechanical"].integrator.Check_Element_Failure.assert_called_once()

    def test_fallback_to_force_degradation(self):
        config = _make_config_gtn()
        sim = _make_sim_gtn()
        del sim.Check_Element_Failure
        sim.Apply_Force_Degradation = MagicMock()
        comp = _make_components_gtn(sim)
        # P3-3 dispatch order: sim.Check_Element_Failure ->
        # integrator.Check_Element_Failure -> sim.Apply_Force_Degradation. Strip
        # the integrator branch so this test genuinely exercises the legacy
        # Apply_Force_Degradation fallback (a bare MagicMock would auto-provide
        # Check_Element_Failure and short-circuit).
        del comp.fe_operators["mechanical"].integrator.Check_Element_Failure
        strategy = ExplicitDynamicGTNStrategy(config, comp)
        strategy.initialize()
        strategy._check_element_failure()
        sim.Apply_Force_Degradation.assert_called_once()

    def test_no_kernel_no_error(self):
        config = _make_config_gtn()
        sim = _make_sim_gtn()
        del sim.Check_Element_Failure
        del sim.Apply_Force_Degradation
        comp = _make_components_gtn(sim)
        # No sim kernel, no integrator kernel, no force-degradation fallback.
        del comp.fe_operators["mechanical"].integrator.Check_Element_Failure
        strategy = ExplicitDynamicGTNStrategy(config, comp)
        strategy.initialize()
        # Should not raise
        strategy._check_element_failure()


# ---------------------------------------------------------------------------
# Step execution
# ---------------------------------------------------------------------------
class TestGTNStep:
    def test_step_returns_result(self):
        config = _make_config_gtn()
        sim = _make_sim_gtn()
        comp = _make_components_gtn(sim)
        strategy = ExplicitDynamicGTNStrategy(config, comp)
        strategy.initialize()

        result = strategy._step()
        assert isinstance(result, StepResult)
        assert result.step == 1
        assert result.converged is True

    def test_step_call_order(self):
        config = _make_config_gtn()
        sim = _make_sim_gtn()
        call_order = []
        sim.Update_Displacement = MagicMock(side_effect=lambda: call_order.append("predictor"))
        sim.Apply_Disp = MagicMock(side_effect=lambda: call_order.append("apply_disp"))
        sim.Update = MagicMock(side_effect=lambda: call_order.append("stress"))
        sim.Check_Element_Failure = MagicMock(
            side_effect=lambda: call_order.append("failure_check")
        )
        sim.Force_update = MagicMock(side_effect=lambda: call_order.append("force"))
        sim.Update_Acc_Vel = MagicMock(side_effect=lambda: call_order.append("corrector"))
        sim.Apply_Vel = MagicMock(side_effect=lambda: call_order.append("apply_vel"))
        sim.Swap = MagicMock(side_effect=lambda: call_order.append("swap"))

        comp = _make_components_gtn(sim)
        strategy = ExplicitDynamicGTNStrategy(config, comp)
        strategy.initialize()
        strategy._step()

        expected = [
            "predictor",
            "apply_disp",
            "stress",
            "failure_check",
            "force",
            "corrector",
            "apply_vel",
            "swap",
        ]
        assert call_order == expected


# ---------------------------------------------------------------------------
# Output fields
# ---------------------------------------------------------------------------
class TestGTNOutputFields:
    def test_includes_gtn_fields(self):
        config = _make_config_gtn()
        sim = _make_sim_gtn()
        comp = _make_components_gtn(sim)
        strategy = ExplicitDynamicGTNStrategy(config, comp)
        strategy.initialize()

        fields = strategy._get_output_fields()
        assert "displacement" in fields
        assert "volfrc" in fields
        assert "hydro" in fields
        assert "peeq" in fields
        assert "frac" in fields
        # V-6 (#537) element-deletion output fields (replace force_degradation)
        assert "fstar" in fields
        assert "is_vanished" in fields
        assert "ramp_counter" in fields


def test_device_corrector_refills_its_mass_and_frozen_fields_in_place():
    """A mass / frozen-mask change (each erosion) refills the device copies, never reallocates.

    Every Taichi field built after a kernel launch is a new SNode tree that is never freed, and
    the CPU backend segfaults past ~512 of them; fem/12 changes the mass on hundreds of steps.
    """
    import taichi as ti

    n = 4
    sim = SimpleNamespace(
        **{
            name: ti.Vector.field(3, ti.f64, shape=n)
            for name in ("Velocity", "Acceleration", "Force", "Velocity0")
        }
    )
    sim.Force.from_numpy(np.full((n, 3), -6.0))
    strategy = ExplicitDynamicStrategy.__new__(ExplicitDynamicStrategy)
    strategy._lumped_mass = np.full(3 * n, 2.0)
    strategy._frozen_dofs = None
    strategy._corrector_on_device(sim, 1.0, 0.5)
    mass_dev = strategy._mass_dev
    np.testing.assert_allclose(sim.Acceleration.to_numpy(), 3.0)

    strategy._lumped_mass = np.full(3 * n, 3.0)
    frozen = np.zeros(3 * n, dtype=bool)
    frozen[:3] = True
    strategy._frozen_dofs = frozen
    strategy._corrector_on_device(sim, 1.0, 0.5)
    frozen_dev = strategy._frozen_dev
    assert strategy._mass_dev is mass_dev
    a = sim.Acceleration.to_numpy()
    np.testing.assert_allclose(a[1:], 2.0)
    np.testing.assert_allclose(a[0], 0.0)

    frozen[3:6] = True
    strategy._frozen_dofs = frozen.copy()
    strategy._lumped_mass = np.full(3 * n, 1.0)
    strategy._corrector_on_device(sim, 1.0, 0.5)
    assert strategy._mass_dev is mass_dev and strategy._frozen_dev is frozen_dev
    a = sim.Acceleration.to_numpy()
    np.testing.assert_allclose(a[2:], 6.0)
    np.testing.assert_allclose(a[:2], 0.0)
