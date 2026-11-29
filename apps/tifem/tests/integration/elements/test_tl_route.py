"""Total-Lagrangian route: kinematic dispatch by formulation and the TL demos 16-18.

A rigid rotation gives zero internal force on the TL path and a spurious one on the small-strain
path for hex8/hex20/tet4/tet10; demos 16 and 18 parse with geometric stiffness and step, and
demo 17 steps explicitly with bounded damage.
"""

import gc
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
import yaml

NVERTS = 4
NDOF = NVERTS * 3  # 12

# Tet4 reference nodes (unit corner tetrahedron).
TET4_COORDS = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)

E_MOD = 210.0
NU = 0.3


@pytest.fixture(scope="module", autouse=True)
def _init_taichi():
    """Initialize Taichi once per module (f64 for rtol=1e-10 reference checks)."""
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, unrolling_limit=0)
    yield
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


def _rotation_general(a, b, g):
    cz, sz = np.cos(g), np.sin(g)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    cy, sy = np.cos(b), np.sin(b)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    cx, sx = np.cos(a), np.sin(a)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    return Rz @ Ry @ Rx


# ---------------------------------------------------------------------------
# Elastic integrator MockSim (Tet4) — drives the REAL MechanicalIntegrator so
# the TL vs small_strain dispatch is exercised, not reimplemented.


def _build_elastic_mock_sim(formulation):
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from tifem.Elements.Element_class_TL import Element
    from tifem.Ref_elements.Tet4 import Tet4

    @ti.data_oriented
    class MockSim:
        def __init__(self):
            self.dim = 3
            self.NELM = 1
            self.Nnodes = NVERTS
            self.nverts = NVERTS
            self.default_fp = ti.f64
            self.debug = SimpleNamespace(assemble_full_K=False)

            self.ref_element = Tet4()
            self.element = Element(self.ref_element)
            nGP = self.element.nGP

            self.ICON = ti.field(ti.i32, shape=(self.NELM, self.nverts))
            self.Ktangent = ti.field(ti.f64, shape=(self.NELM, NDOF, NDOF))
            self.GlobalDiag = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Vol0 = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.Stress = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Strain = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Force = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Displacement = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Nodes_xyz_global = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))

            self.Nodes_xyz_global.from_numpy(TET4_COORDS)
            self.ICON.from_numpy(
                np.arange(self.Nnodes, dtype=np.int32).reshape(self.NELM, self.nverts)
            )

            elastic = ElasticIsotropic({"E": E_MOD, "nu": NU, "rho": 1.0}, ti_type=ti.f64)

            @ti.data_oriented
            class Constit:
                def __init__(self):
                    self.is_eng = 2.0
                    self.float_ti = ti.f64
                    self.StressModel = SimpleNamespace(elastic=elastic)

                @ti.func
                def _voigt_metric(self):
                    G = ti.Matrix.zero(ti.f64, 6, 6)
                    for i in ti.static(range(3)):
                        G[i, i] = 1.0
                    for i in ti.static(range(3, 6)):
                        G[i, i] = 2.0
                    return G

            self.Constit = Constit()
            self._fill_vol0()

        @ti.func
        def get_el_pos(self, element):
            return ti.Matrix.rows(
                [self.Nodes_xyz_global[self.ICON[element, i]] for i in range(NVERTS)]
            )

        @ti.func
        def getU(self, element):
            return ti.Matrix.rows([self.Displacement[self.ICON[element, i]] for i in range(NVERTS)])

        @ti.kernel
        def _fill_vol0(self):
            for elm in range(self.NELM):
                xyz = self.get_el_pos(elm)
                for GPi in range(self.element.nGP):
                    J, _dN = self.element.Jacobian_mat(GPi, xyz)
                    self.Vol0[elm, GPi] = J.determinant()

        def set_displacement(self, U):
            self.Displacement.from_numpy(np.ascontiguousarray(U, dtype=np.float64))

    from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator

    sim = MockSim()
    it = MechanicalIntegrator(sim)
    it._formulation = formulation
    it._geometric_stiffness = formulation == "total_lagrangian"
    return sim, it


# ---------------------------------------------------------------------------
# Element-factory TL-path exercise across the four element types.


def _strain_from_element(elem, coords, U):
    """Run get_E (Green-Lagrange) and get_small_strain at GP0 via the REAL
    element kernels. Returns (E_voigt, small_strain_voigt)."""
    nv = elem.nverts
    out_E = np.zeros(6, dtype=np.float64)
    out_ss = np.zeros(6, dtype=np.float64)

    @ti.kernel
    def _k(
        N: ti.types.ndarray(dtype=ti.f64, ndim=2),
        Um: ti.types.ndarray(dtype=ti.f64, ndim=2),
        oE: ti.types.ndarray(dtype=ti.f64, ndim=1),
        oS: ti.types.ndarray(dtype=ti.f64, ndim=1),
    ):
        xyz = ti.Matrix.zero(ti.f64, nv, 3)
        umat = ti.Matrix.zero(ti.f64, nv, 3)
        for i, j in ti.static(ti.ndrange(nv, 3)):
            xyz[i, j] = N[i, j]
            umat[i, j] = Um[i, j]
        Ev, _F, _J = elem.get_E(0, xyz, umat)
        _B, ss = elem.get_small_strain(0, xyz, umat)
        for i in ti.static(range(6)):
            oE[i] = Ev[i]
            oS[i] = ss[i]

    _k(
        np.ascontiguousarray(coords),
        np.ascontiguousarray(U),
        out_E,
        out_ss,
    )
    return out_E, out_ss


class TestTlKinematicPathDispatch:
    """TL vs small-strain dispatch in the integrator, and the TL path over four element types."""

    def test_tl_path_uses_corotational_helpers_under_total_lagrangian(self):
        """Under total_lagrangian the integrator exercises the TL kinematic helpers (Green-Lagrange get_E + get_BNL/get_G) rather than the linear small-strain path."""
        R = _rotation_general(0.3, -0.4, 0.5)
        U = (TET4_COORDS @ R.T) - TET4_COORDS

        sim_tl, it_tl = _build_elastic_mock_sim("total_lagrangian")
        sim_tl.set_displacement(U)
        sim_tl.Force.fill(0.0)
        it_tl.Calc_Inner_Force()
        f_tl = sim_tl.Force.to_numpy().reshape(-1)
        sig_tl = sim_tl.Stress.to_numpy()[0, 0]

        # TL path: rigid rotation -> Green-Lagrange E = 0 -> S = 0 -> F_int = 0.
        np.testing.assert_allclose(sig_tl, 0.0, atol=1e-9)
        np.testing.assert_allclose(f_tl, 0.0, atol=1e-7)

        # Contrast: the small_strain integrator on the SAME rigid rotation
        # produces a spurious nonzero internal force (it is NOT frame
        # indifferent).
        sim_ss, it_ss = _build_elastic_mock_sim("small_strain")
        sim_ss.set_displacement(U)
        sim_ss.Force.fill(0.0)
        it_ss.Calc_Inner_Force()
        f_ss = sim_ss.Force.to_numpy().reshape(-1)
        assert np.linalg.norm(f_ss) > 1e-3, (
            "small_strain path must produce a spurious force under rigid "
            "rotation (proves the two formulations dispatch different kinematics)"
        )

    def test_small_strain_path_uses_get_small_strain_unchanged(self):
        """Under small_strain the integrator uses the linear get_B / get_small_strain path."""
        rng = np.random.default_rng(5)
        U = 1e-3 * rng.standard_normal((NVERTS, 3))  # small -> stays elastic

        sim, it = _build_elastic_mock_sim("small_strain")
        sim.set_displacement(U)
        sim.Force.fill(0.0)
        it.Calc_Inner_Force()
        f_full = sim.Force.to_numpy().reshape(-1)
        assert np.linalg.norm(f_full) > 0.0, "load must produce a nonzero force"

        sim.set_displacement(0.5 * U)
        sim.Force.fill(0.0)
        it.Calc_Inner_Force()
        f_half = sim.Force.to_numpy().reshape(-1)

        # Linear-B: F(U/2) == F(U)/2.
        np.testing.assert_allclose(f_half, 0.5 * f_full, rtol=1e-9, atol=1e-12)

    @pytest.mark.parametrize("element_type", ["hex8", "hex20", "tet4", "tet10"])
    def test_tl_path_across_hex8_hex20_tet4_tet10(self, element_type):
        """The TL kinematic path runs across all four element types via the unified ElementFactory, and is frame-indifferent where the small-strain path is not."""
        from tifem.Sim_managers.config.schema import (
            MechanicsConfig,
            MeshConfig,
            PhysicsConfig,
        )
        from tifem.Sim_managers.factories.element_factory import ElementFactory

        mesh = MeshConfig(file="mesh.inp", element_type=element_type)
        physics = PhysicsConfig(
            mechanics=MechanicsConfig(formulation="total_lagrangian"),
        )
        elem = ElementFactory.create(mesh, physics)
        coords = elem.verts.to_numpy().astype(np.float64)

        # Zero displacement -> Green-Lagrange strain is exactly zero (F = I).
        E0, _ = _strain_from_element(elem, coords, np.zeros_like(coords))
        np.testing.assert_allclose(E0, 0.0, atol=1e-12)

        # Rigid-body rotation: u = (R - I) X is affine, so F = R at every GP
        # and Green-Lagrange E = 0 for every element type (frame indifference).
        R = _rotation_general(0.2, 0.35, -0.45)
        U = coords @ R.T - coords
        E_rot, ss_rot = _strain_from_element(elem, coords, U)
        np.testing.assert_allclose(E_rot, 0.0, atol=1e-9)

        # The linear small-strain path is NOT frame indifferent under the same
        # finite rotation -> it reports a spurious nonzero strain.
        assert np.linalg.norm(ss_rot) > 1e-3, (
            f"{element_type}: small_strain must report spurious strain under "
            "rigid rotation (distinguishes it from the TL get_E path)"
        )


_REPO_ROOT = Path(__file__).resolve().parents[5]


_DEMOS = _REPO_ROOT / "examples" / "fem" / "demos"


_DEMO16 = _DEMOS / "16_qs_tl_powerlaw_volumetric_pff"


_DEMO17 = _DEMOS / "17_expdyn_jc_pff_seeded_penny"


_DEMO18 = _DEMOS / "18_qs_two_ring_cracks_shear_tension"


@pytest.mark.parametrize(
    ("demo_dir", "name", "output_dir"),
    [
        (_DEMO16, "sim16_qs_tl_powerlaw_volumetric_pff", None),
        (_DEMO18, "sim18_qs_two_ring_cracks_shear_tension", "results/sim18_two_ring_cracks"),
    ],
    ids=["demo16", "demo18"],
)
def test_quasi_static_tl_demo_config_enables_geometric_stiffness(demo_dir, name, output_dir):
    """The quasi-static TL demos parse with total_lagrangian and geometric_stiffness on."""
    from tifem.Sim_managers.config.schema import SimConfig

    cfg = SimConfig(**yaml.safe_load((demo_dir / "config.yaml").read_text(encoding="utf-8")))

    assert cfg.name == name
    assert cfg.physics.mechanics.formulation == "total_lagrangian"
    assert cfg.physics.mechanics.geometric_stiffness is True
    if output_dir is not None:
        assert str(cfg.output.directory) == output_dir


def test_explicit_tl_demo17_config_leaves_geometric_stiffness_unset():
    """Demo 17 parses as explicit-dynamic TL with no geometric_stiffness key in the YAML."""
    from tifem.Sim_managers.config.schema import SimConfig

    raw = yaml.safe_load((_DEMO17 / "config.yaml").read_text(encoding="utf-8"))
    assert "geometric_stiffness" not in raw["physics"]["mechanics"]

    cfg = SimConfig(**raw)
    assert cfg.name == "sim17_expdyn_jc_pff_seeded_penny"
    assert cfg.physics.mechanics.formulation == "total_lagrangian"
    assert cfg.physics.mechanics.analysis_type == "explicit_dynamic"
    assert str(cfg.output.directory) == "results/sim17_seeded_penny"
    assert raw["physics"]["damage"]["initial_damage"][0]["normal"] == [0.0, 0.0, 1.0]


@pytest.mark.slow
@pytest.mark.parametrize("demo_dir", [_DEMO16, _DEMO18], ids=["demo16", "demo18"])
def test_quasi_static_tl_demo_runs_one_step_on_cpu(demo_dir, monkeypatch, demo_meshes):
    """The manager initialises (including any crack seeds) and advances one step."""
    demo_meshes("fem13_notched_bar" if demo_dir == _DEMO16 else "fem15_cube_n32")
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    raw = yaml.safe_load((demo_dir / "config.yaml").read_text(encoding="utf-8"))
    raw["solver"]["time"]["n_steps"] = 1
    raw["solver"]["time"]["total"] = raw["solver"]["time"]["dt"]

    monkeypatch.chdir(demo_dir)
    monkeypatch.setenv("TI_BACKEND", "cpu")
    ti.set_logging_level("critical")

    manager = UnifiedSimManager(config=SimConfig(**raw))
    manager.run()


@pytest.mark.slow
def test_explicit_tl_demo17_steps_with_bounded_damage_on_cpu(monkeypatch, demo_meshes):
    """The explicit manager initialises the penny seed and takes five steps."""
    demo_meshes("fem14_impact_bar_n10")
    import numpy as np
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    raw = yaml.safe_load((_DEMO17 / "config.yaml").read_text(encoding="utf-8"))
    # The demo's impact_bar_n10 mesh is not committed; ensure_mesh resolves its path.
    spec = importlib.util.spec_from_file_location("demo17_run", _DEMO17 / "run.py")
    demo17_run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo17_run)
    demo17_run.ensure_mesh(raw, _DEMO17)

    monkeypatch.chdir(_DEMO17)
    monkeypatch.setenv("TI_BACKEND", "cpu")
    ti.set_logging_level("critical")

    manager = UnifiedSimManager(config=SimConfig(**raw))
    strategy = manager.strategy
    strategy.initialize()

    sim = strategy._sim
    assert np.isfinite(sim.Phi.to_numpy()).all()
    assert float(np.max(sim.Phi.to_numpy())) <= 1.0 + 1.0e-6

    for _ in range(5):
        strategy._step()

    phi = sim.Phi.to_numpy()
    assert np.isfinite(phi).all()
    assert float(np.max(phi)) <= 1.0 + 1.0e-6
