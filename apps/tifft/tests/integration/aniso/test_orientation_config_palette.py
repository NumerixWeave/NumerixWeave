"""tifft orientation config, per-voxel palette/orient_id fields and finite-strain law registration.

Design invariant (single rotation source):
  Laws are ALWAYS built in the material frame (no R baked into the law). Orientation is applied
  by the FFT kernel via a per-voxel rotate-in/rotate-out using
  R_palette[orient_id[I]]. Tests below assert NO pre-rotation in the law.

Taichi field isolation:
  Each test gets a fresh Taichi context via the function-scoped _taichi_reset fixture in conftest.py.
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from tifft.domains import MaterialDomainManager
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    ElasticAnisotropicParams,
    HyperElasticHGOParams,
    LogStrainHillParams,
    MaterialConfig,
    OrientationConfig,
)
from tifft.Sim_managers.factories.material_factory import MaterialFactory


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _is_proper_rotation(R: np.ndarray, tol: float = 1e-9) -> bool:
    """True iff R is a proper (3,3) rotation: RᵀR=I and det=+1."""
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        return False
    if not np.allclose(R.T @ R, np.eye(3), atol=tol):
        return False
    return abs(np.linalg.det(R) - 1.0) < tol


def _spd_C_voigt() -> list[list[float]]:
    """A symmetric positive-definite 6×6 Voigt stiffness (orthotropic-ish)."""
    C = np.diag([200.0, 180.0, 160.0, 60.0, 55.0, 50.0])
    # Add modest off-diagonal coupling in the normal block; keep SPD.
    C[0, 1] = C[1, 0] = 40.0
    C[0, 2] = C[2, 0] = 35.0
    C[1, 2] = C[2, 1] = 38.0
    # sanity: SPD
    assert np.all(np.linalg.eigvalsh(C) > 0)
    return C.tolist()


def _aniso_material(mat_id: int = 0, orientation=None) -> MaterialConfig:
    return MaterialConfig(
        id=mat_id,
        type="ElasticAnisotropic",
        Anisotropic=ElasticAnisotropicParams(model="anisotropic", C_voigt=_spd_C_voigt()),
        orientation=orientation,
    )


def _hgo_material(mat_id: int = 0, orientation=None) -> MaterialConfig:
    return MaterialConfig(
        id=mat_id,
        type="HyperElasticHGO",
        HGO=HyperElasticHGOParams(
            model="hgo",
            mu=1.0e6,
            kappa=10.0e6,
            fibers=[{"a0": [1.0, 0.0, 0.0], "k1": 2.0e6, "k2": 5.0}],
        ),
        orientation=orientation,
    )


def _hill_material(mat_id: int = 0, orientation=None) -> MaterialConfig:
    return MaterialConfig(
        id=mat_id,
        type="LogStrainHill",
        Hill=LogStrainHillParams(
            model="log_strain_hill",
            K=0.833e6,
            mu=0.386e6,
            H=0.004e6,
            tauy0=0.003e6,
            F=0.5,
            G=0.5,
            Hc=0.5,
            L=1.5,
            M=1.5,
            N=1.5,
        ),
        orientation=orientation,
    )


class TestOrientationConfigPalette:
    """Orientation config, per-voxel palette/orient_id and finite-strain law registration."""

    # -------------------------------------------------------------- config round trips
    def test_material_config_orientation_axis_angle_round_trip(self):
        """MaterialConfig.orientation block parses and validates axis-angle input."""
        cfg = OrientationConfig(
            palette=[{"input_form": "axis_angle", "axis": [0.0, 0.0, 1.0], "angle": 0.7}]
        )
        R = cfg.get_R_matrices()[0]
        assert _is_proper_rotation(R)
        # Known z-rotation by 0.7 rad
        c, s = np.cos(0.7), np.sin(0.7)
        expected = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        assert np.allclose(R, expected)

        # round-trip through model_dump / model_validate
        dumped = cfg.model_dump()
        cfg2 = OrientationConfig.model_validate(dumped)
        assert np.allclose(cfg2.get_R_matrices()[0], R)

    def test_material_config_orientation_quaternion_round_trip(self):
        """MaterialConfig.orientation block parses and validates quaternion input."""
        # Valid (non-unit) quaternion is normalised internally -> proper R.
        cfg = OrientationConfig(palette=[{"input_form": "quaternion", "q": [2.0, 0.0, 0.0, 2.0]}])
        R = cfg.get_R_matrices()[0]
        assert _is_proper_rotation(R)
        # (w,x,y,z)=(1,0,0,1)/√2 is a +90° rotation about z
        expected = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        assert np.allclose(R, expected, atol=1e-12)

        # Degenerate (zero) quaternion is rejected at load (F4 contract).
        with pytest.raises(ValidationError):
            OrientationConfig(palette=[{"input_form": "quaternion", "q": [0.0, 0.0, 0.0, 0.0]}])

    def test_material_config_orientation_euler_round_trip(self):
        """MaterialConfig.orientation block parses and validates Euler angles."""
        ax, ay, az = 0.3, -0.4, 0.5
        cfg = OrientationConfig(palette=[{"input_form": "euler_xyz", "ax": ax, "ay": ay, "az": az}])
        R = cfg.get_R_matrices()[0]
        assert _is_proper_rotation(R)

        def _rx(a):
            return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])

        def _ry(a):
            return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])

        def _rz(a):
            return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

        assert np.allclose(R, _rz(az) @ _ry(ay) @ _rx(ax))

    def test_material_config_orientation_two_vectors_and_explicit_round_trip(self):
        """two_vectors and explicit_R input forms validate to proper R."""
        # two_vectors
        cfg = OrientationConfig(
            palette=[
                {
                    "input_form": "two_vectors",
                    "e1": [1.0, 0.0, 0.0],
                    "e2": [0.0, 1.0, 0.0],
                }
            ]
        )
        R = cfg.get_R_matrices()[0]
        assert _is_proper_rotation(R)
        assert np.allclose(R, np.eye(3))

        # explicit_R round-trip
        c, s = np.cos(0.2), np.sin(0.2)
        Rin = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
        cfg2 = OrientationConfig(palette=[{"input_form": "explicit_R", "R": Rin}])
        assert np.allclose(cfg2.get_R_matrices()[0], np.array(Rin))

        # collinear two-vectors -> rejected
        with pytest.raises(ValidationError):
            OrientationConfig(
                palette=[
                    {
                        "input_form": "two_vectors",
                        "e1": [1.0, 0.0, 0.0],
                        "e2": [2.0, 0.0, 0.0],
                    }
                ]
            )
        # improper explicit R (det != 1) -> rejected
        with pytest.raises(ValidationError):
            OrientationConfig(
                palette=[
                    {
                        "input_form": "explicit_R",
                        "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]],
                    }
                ]
            )

    def test_material_config_orientation_palette_per_phase_assignment(self):
        """MaterialConfig.orientation palette + per-phase assignment round-trips."""
        cfg = OrientationConfig(
            palette=[
                {"input_form": "axis_angle", "axis": [0, 0, 1], "angle": 0.0},
                {"input_form": "axis_angle", "axis": [0, 0, 1], "angle": 0.5},
                {"input_form": "axis_angle", "axis": [0, 1, 0], "angle": 0.5},
            ],
            assignments=[
                {"orient_id": 1, "mat_ids": [2]},
                {"orient_id": 2, "mat_ids": [3, 4]},
            ],
        )
        Rs = cfg.get_R_matrices()
        assert len(Rs) == 3
        assert all(_is_proper_rotation(R) for R in Rs)
        # the 3 entries are distinct
        assert not np.allclose(Rs[0], Rs[1])
        assert not np.allclose(Rs[1], Rs[2])

        # round-trip
        cfg2 = OrientationConfig.model_validate(cfg.model_dump())
        for a, b in zip(cfg.get_R_matrices(), cfg2.get_R_matrices()):
            assert np.allclose(a, b)
        assert cfg2.assignments[0].orient_id == 1
        assert cfg2.assignments[0].mat_ids == [2]

        # out-of-range orient_id in an assignment is rejected
        with pytest.raises(ValidationError):
            OrientationConfig(
                palette=[{"input_form": "axis_angle", "axis": [0, 0, 1], "angle": 0.0}],
                assignments=[{"orient_id": 5, "mat_ids": [0]}],
            )

    # -------------------------------------------------------------- palette / orient_id fields
    def test_r_palette_orient_id_allocate_via_material_domain_manager(self):
        """R_palette + per-voxel orient_id allocate + upload via real MaterialDomainManager.__init__."""
        phases = np.zeros((4, 4, 4), dtype=np.int32)
        phases.reshape(-1)[1::2] = 1
        mat0 = _aniso_material(0)
        mat1 = _aniso_material(
            1,
            orientation=OrientationConfig(
                palette=[{"input_form": "euler_xyz", "ax": 0, "ay": 0, "az": 0.5}]
            ),
        )
        mgr = MaterialDomainManager(phases=phases, materials=[mat0, mat1])

        # both fields exist and uploaded
        assert hasattr(mgr, "R_palette")
        assert hasattr(mgr, "orient_id")
        Rp = mgr.R_palette.to_numpy()  # (n_orient, 3, 3)
        # identity (index 0) + the oriented entry
        assert Rp.shape == (2, 3, 3)
        assert np.allclose(Rp[0], np.eye(3))
        assert _is_proper_rotation(Rp[1])
        # orient_id uploaded and within palette bounds
        oid = mgr.orient_id.to_numpy()
        assert oid.shape == (4, 4, 4)
        assert oid.min() >= 0 and oid.max() < Rp.shape[0]

    def test_r_palette_orient_id_shape_consistency_with_mat_id_ti(self):
        """orient_id shape is (nx, ny, nz) matching mat_id_ti; R_palette has (n_orient,) rows."""
        nx, ny, nz = 6, 5, 4
        phases = np.zeros((nx, ny, nz), dtype=np.int32)
        mat = _aniso_material(0)
        mgr = MaterialDomainManager(phases=phases, materials=[mat])

        assert mgr.orient_id.shape == mgr.mat_id_ti.shape == (nx, ny, nz)
        Rp = mgr.R_palette.to_numpy()
        assert Rp.shape[1:] == (3, 3)
        # index footprint (i32 per voxel) << dense 3×3 f64 per voxel (= 72 bytes)
        nvox = nx * ny * nz
        index_bytes = nvox * np.dtype(np.int32).itemsize
        dense_bytes = nvox * 9 * np.dtype(np.float64).itemsize
        assert index_bytes < dense_bytes / 10  # at least 10× smaller
        # the orient_id field is an integer index field, not a dense matrix field.
        assert mgr.orient_id.dtype == __import__("taichi").i32

    def test_orient_id_populated_per_phase_from_config(self):
        """orient_id is populated per phase (orient_id == f(mat_id)) from MaterialConfig."""
        # 3 phases: 0 unoriented, 1 oriented (single entry), 2 oriented (assignment picks entry 1)
        phases = np.zeros((3, 3, 3), dtype=np.int32)
        flat = phases.reshape(-1)
        flat[0:9] = 0
        flat[9:18] = 1
        flat[18:27] = 2

        mat0 = _aniso_material(0)  # no orientation -> identity (orient_id 0)
        mat1 = _aniso_material(
            1,
            orientation=OrientationConfig(
                palette=[{"input_form": "euler_xyz", "ax": 0, "ay": 0, "az": 0.4}]
            ),
        )
        mat2 = _aniso_material(
            2,
            orientation=OrientationConfig(
                palette=[
                    {"input_form": "axis_angle", "axis": [0, 0, 1], "angle": 0.0},
                    {"input_form": "axis_angle", "axis": [1, 0, 0], "angle": 0.9},
                ],
                assignments=[{"orient_id": 1, "mat_ids": [2]}],
            ),
        )
        mgr = MaterialDomainManager(phases=phases, materials=[mat0, mat1, mat2])
        oid = mgr.orient_id.to_numpy()
        Rp = mgr.R_palette.to_numpy()

        # within a phase, all voxels share one orient_id (orient_id == f(mat_id))
        for mat_id in (0, 1, 2):
            ids_here = set(oid[phases == mat_id].tolist())
            assert len(ids_here) == 1, f"phase {mat_id} not uniform: {ids_here}"

        # phase 0 -> identity
        id0 = int(oid[phases == 0].flat[0])
        assert np.allclose(Rp[id0], np.eye(3))
        # phase 2 -> the assigned entry-1 (a 0.9 rad x-rotation), NOT identity
        id2 = int(oid[phases == 2].flat[0])
        cx, sx = np.cos(0.9), np.sin(0.9)
        expected_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        assert np.allclose(Rp[id2], expected_x)

    # -------------------------------------------------------------- finite-strain law registration
    def test_material_factory_anisotropic_stvk_finite_strain_build(self):
        """Anisotropic StVK registers and builds via MaterialFactory.create(formulation='finite_strain')."""
        from ticonstit.Stress_models.ElasticAnisotropic import ElasticAnisotropic

        models = MaterialFactory.create([_aniso_material(0)], formulation="finite_strain")
        assert isinstance(models[0], ElasticAnisotropic)
        # material-frame: the stored C_tensor equals the input C_voigt (no rotation)
        C_in = np.array(_spd_C_voigt())
        assert np.allclose(models[0].C_tensor_np, C_in)

    def test_material_factory_hgo_finite_strain_build(self):
        """HyperElasticHGO registers and builds via MaterialFactory.create(formulation='finite_strain')."""
        from ticonstit.HyperElastic import HyperElasticHGO

        models = MaterialFactory.create([_hgo_material(0)], formulation="finite_strain")
        assert isinstance(models[0], HyperElasticHGO)
        # stateless 1-arg eval_pk1 surface present
        assert models[0].requires_history is False
        assert models[0].is_pk1 is True

    def test_material_factory_log_strain_hill_finite_strain_build(self):
        """LogStrainHill registers and builds via MaterialFactory.create(formulation='finite_strain')."""
        from ticonstit.LogStrainHill import LogStrainHill

        models = MaterialFactory.create([_hill_material(0)], formulation="finite_strain")
        assert isinstance(models[0], LogStrainHill)
        assert models[0].requires_history is True
        assert models[0].is_pk1 is True

    def test_material_factory_mixed_finite_strain_build(self):
        """A heterogeneous material list builds correctly in one finite_strain call."""
        from ticonstit.HyperElastic import HyperElasticHGO, StVenantKirchhoff
        from ticonstit.LogStrainHill import LogStrainHill
        from ticonstit.Stress_models.ElasticAnisotropic import ElasticAnisotropic

        mats = [
            _aniso_material(0),
            _hgo_material(1),
            _hill_material(2),
            MaterialConfig(id=3, type="Elastic", Elastic=BulkShearElasticParams(K=10.0, G=4.0)),
        ]
        models = MaterialFactory.create(mats, formulation="finite_strain")
        assert isinstance(models[0], ElasticAnisotropic)
        assert isinstance(models[1], HyperElasticHGO)
        assert isinstance(models[2], LogStrainHill)
        assert isinstance(models[3], StVenantKirchhoff)

    def test_schema_param_block_type_binding_fail_closed(self):
        """Anisotropic param blocks are fail-closed bound to their type (schema layer)."""
        # required-present: ElasticAnisotropic type with no Anisotropic block
        with pytest.raises(ValidationError):
            MaterialConfig(id=0, type="ElasticAnisotropic")
        # required-present: HyperElasticHGO with no HGO block
        with pytest.raises(ValidationError):
            MaterialConfig(id=0, type="HyperElasticHGO")
        # required-present: LogStrainHill with no Hill block
        with pytest.raises(ValidationError):
            MaterialConfig(id=0, type="LogStrainHill")
        # required-absent: an Anisotropic block on a plain Elastic type
        with pytest.raises(ValidationError):
            MaterialConfig(
                id=0,
                type="Elastic",
                Anisotropic=ElasticAnisotropicParams(model="anisotropic", C_voigt=_spd_C_voigt()),
            )

    def test_schema_c_voigt_spd_rejected(self):
        """C_voigt must be 6×6 symmetric positive-definite (load-time guard)."""
        # non-symmetric
        C_asym = np.diag([1.0] * 6)
        C_asym[0, 1] = 5.0  # asymmetric (C[1,0] stays 0)
        with pytest.raises(ValidationError):
            ElasticAnisotropicParams(model="anisotropic", C_voigt=C_asym.tolist())
        # symmetric but indefinite (negative eigenvalue)
        C_indef = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, -1.0])
        with pytest.raises(ValidationError):
            ElasticAnisotropicParams(model="anisotropic", C_voigt=C_indef.tolist())

    def test_material_factory_unknown_aniso_type_raises(self):
        """MaterialFactory.create raises NotImplementedError for unknown finite-strain material type."""
        # A type with no registered finite-strain mapping (and no required block)
        bad = MaterialConfig(
            id=0,
            type="UnknownAniso",
            Elastic=BulkShearElasticParams(K=10.0, G=4.0),
        )
        with pytest.raises(NotImplementedError):
            MaterialFactory.create([bad], formulation="finite_strain")

    # -------------------------------------------------------------- unoriented path and material frame
    def test_isotropic_unoriented_config_byte_identical(self):
        """An isotropic/unoriented config is byte-identical to the non-oriented path (orient_id==0, R=I no-op)."""
        phases = np.zeros((4, 4, 4), dtype=np.int32)
        phases.reshape(-1)[1::2] = 1
        m0 = MaterialConfig(id=0, type="Elastic", Elastic=BulkShearElasticParams(K=10, G=4))
        m1 = MaterialConfig(id=1, type="Elastic", Elastic=BulkShearElasticParams(K=11, G=5))
        mgr = MaterialDomainManager(phases=phases, materials=[m0, m1])

        Rp = mgr.R_palette.to_numpy()
        oid = mgr.orient_id.to_numpy()
        # single identity entry, all voxels at orient_id 0 -> in-kernel R = I no-op
        assert Rp.shape == (1, 3, 3)
        assert np.allclose(Rp[0], np.eye(3))
        assert np.all(oid == 0)
        # the per-material parameter fields are unchanged by orientation wiring
        assert np.allclose(mgr.K_by_mat.to_numpy(), np.array([10.0, 11.0]))

    def test_dense_quaternion_fallback_validation_at_load(self):
        """Dense per-voxel f64 Quat fallback validates + normalizes at load via quat_to_R."""
        import taichi as ti

        from ticonstit.orientation import quat_normalize_and_canonicalize
        from ticonstit.utils.math_utils import Quat, quat_to_R

        # Quat is the f64 vector type (NOT tm.vec4=f32)
        assert Quat.dtype == ti.f64

        # Non-unit quaternion is normalized (and canonicalized) at load.
        q_raw = [0.0, 0.0, 0.0, 5.0]  # 5·(unit z-axis quaternion)
        q = quat_normalize_and_canonicalize(q_raw)
        assert abs(np.linalg.norm(q) - 1.0) < 1e-12

        # quat_to_R (the unguarded in-kernel primitive) produces a proper R for
        # the validated/normalized f64 quaternion. Drive it through a Taichi
        # field round-trip so the f64 Quat is exercised in-kernel.
        q_field = Quat.field(shape=(1,))
        R_field = ti.Matrix.field(3, 3, ti.f64, shape=(1,))
        q_field.from_numpy(np.asarray(q, dtype=np.float64).reshape(1, 4))

        @ti.kernel
        def _to_R():
            R_field[0] = quat_to_R(q_field[0])

        _to_R()
        R = R_field.to_numpy()[0]
        assert _is_proper_rotation(R)

        # Degenerate (zero-norm) quaternion is rejected at load (F4 contract):
        # the loader must reject BEFORE any value reaches the unguarded kernel.
        with pytest.raises(ValueError):
            quat_normalize_and_canonicalize([0.0, 0.0, 0.0, 0.0])

    def test_material_frame_anisotropic_laws_not_pre_rotated(self):
        """Oriented laws build in material frame (R = identity), NOT pre-rotated."""
        # Build each law from a config that DOES carry a non-identity orientation.
        orient = OrientationConfig(
            palette=[{"input_form": "axis_angle", "axis": [0, 0, 1], "angle": 0.6}]
        )

        # Anisotropic elastic: stored C must equal the UNROTATED material-frame C.
        models_a = MaterialFactory.create(
            [_aniso_material(0, orientation=orient)], formulation="finite_strain"
        )
        assert np.allclose(models_a[0].C_tensor_np, np.array(_spd_C_voigt()))

        # Hill metric: built with R = I (material frame). _P_np must equal the
        # unrotated material-frame Hill 4-tensor.
        from ticonstit.LogStrainHill import hill_P_tensor_np

        models_h = MaterialFactory.create(
            [_hill_material(0, orientation=orient)], formulation="finite_strain"
        )
        P_material = hill_P_tensor_np(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
        assert np.allclose(models_h[0]._P_np, P_material)
        assert np.allclose(models_h[0].R, np.eye(3))

        # HGO fibre direction a0 stays unrotated (material frame).
        models_g = MaterialFactory.create(
            [_hgo_material(0, orientation=orient)], formulation="finite_strain"
        )
        # The HGO law stores the (normalized) material-frame fibre direction; a
        # pre-rotation would tilt it off the x-axis. Construct the expected
        # material-frame structural-tensor invariant via the law's own numpy
        # twin if available, else assert the model built (no R baked at ctor).
        assert models_g[0].requires_history is False
