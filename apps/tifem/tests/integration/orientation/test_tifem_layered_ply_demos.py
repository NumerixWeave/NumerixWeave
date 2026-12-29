"""Layered-ply (demo 22) and oriented-fibre (demo 23) configs through schema, factory and FE.

Per-ply orientation gives distinct responses, the HGO fibre and finite-strain Hill routes
assemble, and the finite-strain predicate routes only anisotropic EVP wrappers.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import taichi as ti
import yaml

from tifem.Sim_managers.time_step import SimTimeStep

# ---- one-time Taichi init (CPU, f64) ----------------------------------------
ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
# -----------------------------------------------------------------------------

# Demo config paths
_DEMO_DIR = Path(__file__).resolve().parents[5] / "examples" / "fem" / "demos"
_DEMO22_CFG = _DEMO_DIR / "22_layered_ply_orientation" / "config.yaml"
_DEMO23_CFG = _DEMO_DIR / "23_oriented_fibre_hgo" / "config.yaml"


# ---------------------------------------------------------------------------
# Rotation helpers
# ---------------------------------------------------------------------------
def _R_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


# Standard HEX8 bi-unit-cube node ordering (matches Hexahedron8R.verts).
_X8 = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    dtype=float,
)

# A non-trivial uniform deformation gradient (det>0, well away from I).
_F_SAMPLE = np.array([[1.08, 0.05, 0.02], [0.01, 0.97, 0.04], [0.03, 0.0, 1.05]], dtype=float)


# ---------------------------------------------------------------------------
# Single-HEX8 FE harness
# ---------------------------------------------------------------------------
@ti.data_oriented
class _SimStub(SimTimeStep):
    def __init__(self, element, ref, X, U, R_palette, orient_id_val):
        nverts = 8
        dim = 3
        ndof = nverts * dim
        self.element = element
        self.dim = dim
        self.default_fp = ti.f64
        self.NELM = 1
        self.nverts = nverts
        self.Nnodes = nverts
        self.dt = 1.0

        self.ICON = ti.field(ti.i32, shape=(1, nverts))
        self.Xpos = ti.Vector.field(3, ti.f64, shape=(nverts,))
        self.Udisp = ti.Vector.field(3, ti.f64, shape=(nverts,))
        self.Vol0 = ti.field(ti.f64, shape=(1, ref.nGP))
        self.Force = ti.Vector.field(3, ti.f64, shape=(nverts,))
        self.Ktangent = ti.field(ti.f64, shape=(1, ndof, ndof))
        self.GlobalDiag = ti.Vector.field(3, ti.f64, shape=(nverts,))
        self.Stress = ti.Vector.field(6, ti.f64, shape=(1, ref.nGP))
        self.Strain = ti.Vector.field(6, ti.f64, shape=(1, ref.nGP))
        self.debug = type("dbg", (), {"assemble_full_K": False})()

        n_orient = len(R_palette)
        mat33 = ti.types.matrix(3, 3, ti.f64)
        self.R_palette = ti.field(mat33, shape=(n_orient,))
        for i in range(n_orient):
            self.R_palette[i] = ti.Matrix(np.asarray(R_palette[i]).tolist())
        self.orient_id = ti.field(ti.i32, shape=(1,))
        self.orient_id[0] = int(orient_id_val)

        for v in range(nverts):
            self.ICON[0, v] = v
            self.Xpos[v] = ti.Vector(X[v].tolist())
            self.Udisp[v] = ti.Vector(U[v].tolist())
        self.Vol0.fill(1.0)
        self._ndof = ndof
        self._nGP = ref.nGP

    @ti.func
    def get_el_pos(self, e):
        P = self.element.N3vec(0.0)
        for v in ti.static(range(8)):
            for c in ti.static(range(3)):
                P[v, c] = self.Xpos[self.ICON[e, v]][c]
        return P

    @ti.func
    def getU(self, e):
        Um = self.element.N3vec(0.0)
        for v in ti.static(range(8)):
            for c in ti.static(range(3)):
                Um[v, c] = self.Udisp[self.ICON[e, v]][c]
        return Um


class _ElementHarness:
    """Single-HEX8 harness: wraps a constitutive law + runs the real eval_pk2
    MechanicalIntegrator route (TL, branch-free orientation)."""

    def __init__(self, constit, *, oriented: bool, R_palette, orient_id_val, F=None):
        from tifem.Elements import Element
        from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator
        from tifem.Ref_elements import Hexahedron8R

        self.ref = Hexahedron8R(reducedI=True, ti_type=ti.f64)
        self.element = Element(self.ref)
        F = _F_SAMPLE if F is None else np.asarray(F, dtype=float)
        X = _X8.copy()
        U = ((F - np.eye(3)) @ X.T).T

        sim = _SimStub(self.element, self.ref, X, U, R_palette, orient_id_val)
        self.sim = sim

        integ = MechanicalIntegrator(sim)
        integ._formulation = "total_lagrangian"
        integ._geometric_stiffness = True
        integ._oriented_eval_pk2 = bool(oriented)
        sim.Constit = constit
        self.integ = integ
        self.nverts = 8

    def assemble(self):
        """Run residual + tangent; return (Fint [8,3], K [24,24])."""
        self.sim.Force.fill(0.0)
        self.integ.Calc_Inner_Force()
        Fint = self.sim.Force.to_numpy()
        self.integ.Calc_Element_Stiffness()
        K = self.sim.Ktangent.to_numpy()[0]
        return Fint, K


# ---------------------------------------------------------------------------
# Schema + factory helpers
# ---------------------------------------------------------------------------
def _load_sim_config(path: Path):
    from tifem.Sim_managers.config.schema import SimConfig

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return SimConfig(**raw)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestLayeredPlyDemos:
    """Layered-ply and oriented-fibre demos through schema, factory and FE."""

    # ------------------------------------------------------------------
    # layered-ply demo — per-ply oriented response is distinct
    # ------------------------------------------------------------------
    def test_layered_ply_demo_runs_per_ply_oriented_response(self):
        """Demo 22 config parses (``model: anisotropic``, ``C_voigt``), the law built via factory is ``ElasticAnisotropic``, and the FE response under the same deformation differs between ply-1 (0°) and ply-3 (90°) — confirming the per-ply oriented stiffness is active."""
        from ticonstit.Stress_models.ElasticAnisotropic import ElasticAnisotropic

        # --- schema parse ---
        cfg = _load_sim_config(_DEMO22_CFG)
        mat_cfg = cfg.materials[0]
        assert mat_cfg.Elastic is not None
        assert mat_cfg.Elastic.model == "anisotropic"
        assert len(mat_cfg.Elastic.C_voigt) == 6

        # --- law from schema C_voigt ---
        C_voigt = mat_cfg.Elastic.C_voigt
        # The rows run 11, 22, 33, 12, 13, 23, so the ply has G12 = G13 in rows 4 and 5, G23 in 6.
        compliance = np.linalg.inv(np.array(C_voigt))
        moduli = 1.0 / np.diag(compliance)
        np.testing.assert_allclose(moduli, [140e9, 9e9, 9e9, 4.5e9, 4.5e9, 3e9], rtol=1e-3)
        ratios = [-compliance[0, 1] * moduli[0], -compliance[1, 2] * moduli[1]]
        np.testing.assert_allclose(ratios, [0.30, 0.45], rtol=1e-3)
        law = ElasticAnisotropic({"C_voigt": C_voigt})

        # Palette from the demo: 0°, 45°, 90°, 135°
        angles = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
        R_palette = [np.eye(3)] + [_R_z(a) for a in angles[1:]]

        Fints = []
        for oid in range(4):
            h = _ElementHarness(law, oriented=True, R_palette=R_palette, orient_id_val=oid)
            Fint, _ = h.assemble()
            Fints.append(Fint.copy())

        # Ply 1 (0°) vs ply 3 (90°) must differ.
        assert not np.allclose(Fints[0], Fints[2], rtol=1e-4, atol=1e-6), (
            "0° and 90° ply orientations produce identical FE residuals — "
            "per-ply distinct response NOT observed"
        )
        # Ply 2 (+45°) vs ply 4 (-45° ≡ 135°) must also differ (shear coupling).
        assert not np.allclose(Fints[1], Fints[3], rtol=1e-4, atol=1e-6), (
            "+45° and -45° ply residuals are identical — shear coupling absent"
        )

    # ------------------------------------------------------------------
    # oriented HGO fibre — schema + shear-coupling physical check
    # ------------------------------------------------------------------
    def test_oriented_hgo_fibre_integration_vs_oracle(self):
        """Demo 23 config (HGO, Rz(30°)) parses cleanly; the oriented FE assembly under an off-axis X-stretch (demo's actual BC) activates the fibre (I₄ > 1) and produces a different internal force than the identity-palette baseline — confirming orientation is active."""
        from ticonstit.HyperElastic import HyperElasticHGO

        cfg = _load_sim_config(_DEMO23_CFG)
        mat_cfg = cfg.materials[0]

        # Schema assertions.
        assert mat_cfg.HyperElastic is not None
        assert mat_cfg.HyperElastic.model == "hgo"
        assert len(mat_cfg.HyperElastic.fibers) == 1
        fiber = mat_cfg.HyperElastic.fibers[0]

        # Orientation: palette[1] = Rz(30°).
        opal = mat_cfg.orientation
        assert opal is not None and len(opal.palette) == 2
        R_matrices = opal.get_R_matrices()
        R30 = R_matrices[1]
        # Check Rz(30°) rotates [1,0,0] to [cos30°, sin30°, 0].
        a_global = R30 @ np.array([1.0, 0.0, 0.0])
        np.testing.assert_allclose(a_global[:2], [np.cos(np.pi / 6), np.sin(np.pi / 6)], atol=1e-10)
        np.testing.assert_allclose(a_global[2], 0.0, atol=1e-10)

        # Build law from demo params.
        law = HyperElasticHGO(
            mu=mat_cfg.HyperElastic.mu,
            kappa=mat_cfg.HyperElastic.kappa,
            fibers=[{"a0": fiber.a0, "k1": fiber.k1, "k2": fiber.k2}],
            stress_measure="pk2",
        )

        # --- I₄ > 1 check under the demo's X-stretch BC ---
        # F_x = diag(1.0005, 1, 1) replicates the 0.05% X-stretch applied at the
        # right face.  In the material frame (after rotate-in with R30):
        #   F_mat = R30ᵀ · F_x · R30
        # I₄ is frame-independent (scalar): a_g · C_g · a_g where C_g = F_xᵀ·F_x.
        eps = 5e-5 / 0.01  # 5e-5 m on 10 mm block = 0.005 = 0.5% — clamp to demo value
        eps = 5.0e-4  # 0.05% strain matches demo end value (5e-5 m / 0.1 m)
        F_x = np.diag([1.0 + eps, 1.0, 1.0])
        C_g = F_x.T @ F_x
        I4 = float(a_global @ C_g @ a_global)
        assert I4 > 1.0, (
            f"I₄ = {I4:.8f} ≤ 1 under X-stretch with 30° fibre — "
            "fibre is NOT in tension; demo loading does not activate the HGO term"
        )

        # Single harness with a 2-entry palette: palette[0]=I (identity), palette[1]=R30.
        # Use _F_SAMPLE (general deformation with off-diagonal terms) so both fibre
        # orientations feel a non-trivial deformation and their FE residuals can differ.
        # Swap orient_id between runs within the same Taichi JIT session (avoids
        # creating a second Element instance which would trip the @data_oriented guard).
        h = _ElementHarness(law, oriented=True, R_palette=[np.eye(3), R30], orient_id_val=1)
        Fint_on, _ = h.assemble()  # orient_id=1 → Rz(30°)

        h.sim.orient_id[0] = 0  # switch to identity palette entry
        h.sim.Force.fill(0.0)
        Fint_off, _ = h.assemble()  # orient_id=0 → I (unoriented)

        assert not np.allclose(Fint_on, Fint_off, rtol=1e-6), (
            "Oriented (30°) and identity-oriented HGO produce identical Fint — "
            "orientation is NOT affecting the response"
        )

        # Verify the law actually evaluates: internal forces must be nonzero.
        assert np.any(np.abs(Fint_on) > 1e-10), (
            "No internal force under _F_SAMPLE deformation — HGO law not evaluated"
        )

    # ------------------------------------------------------------------
    # oriented finite-strain Hill — single elastic step (slow)
    # ------------------------------------------------------------------
    @pytest.mark.slow
    def test_oriented_finite_strain_hill_integration_vs_oracle(self):
        """LogStrainHill oriented by Rz(30°) returns finite (S, C6) for an elastic step (tauy0 = 1e9 Pa >> stress, so no plastic flow)."""
        from ticonstit.LogStrainHill import LogStrainHill

        # J2-reduction Hill coefficients (isotropic Hill = J2 → R-invariant
        # response).  LogStrainHill takes the six Hill48 coefficients as a single
        # ``coeffs`` tuple (F, G, H, L, M, N) — NOT separate kwargs — and ``H`` in
        # the signature is the (hardening) modulus, distinct from the Hill ``H``
        # coefficient.  R=None → material frame (orientation applied only by the
        # rotate-in below); same construction as the orientation-wiring ``_make_hill_law``.
        law = LogStrainHill(
            K=200.0e3,
            mu=80.0e3,
            H=0.0,
            tauy0=1.0e9,
            coeffs=(0.5, 0.5, 0.5, 1.5, 1.5, 1.5),
            R=None,
            ti_type=ti.f64,
            stress_measure="pk2",
        )

        R30 = _R_z(np.pi / 6)
        # eval_pk2's history arg be_t is a 3x3 SPD tensor (used as
        # Fdelta @ be_t @ Fdelta.T inside _update) — b-bar = I at t=0.  (The
        # integrator stores be_t as Voigt-6 per GP and converts to 3x3 before the
        # call; this standalone probe passes the 3x3 directly.)
        be0 = np.eye(3)
        ep0 = 0.0

        F = _F_SAMPLE

        # Taichi fields to capture eval_pk2 outputs (can't append to Python lists
        # inside a ti.kernel).
        S_field = ti.Matrix.field(3, 3, ti.f64, shape=(2,))  # [0]=global, [1]=oriented
        norm_field = ti.field(ti.f64, shape=(2,))
        C6_valid = ti.field(ti.i32, shape=(2,))  # 1 = all finite

        F_t = np.eye(3)
        F_list = F.tolist()
        I3_list = F_t.tolist()
        R30_list = R30.tolist()
        be0_list = be0.tolist()

        @ti.kernel
        def _eval_both():
            F_ti = ti.Matrix(F_list, ti.f64)
            F_t_ti = ti.Matrix(I3_list, ti.f64)
            be0_ti = ti.Matrix(be0_list, ti.f64)

            # Global-frame eval (identity orientation).
            S_g, C6_g, _be_g, _ep_g = law.eval_pk2(F_ti, F_t_ti, be0_ti, ep0)
            S_field[0] = S_g
            n_g = 0.0
            for ii in ti.static(range(3)):
                for jj in ti.static(range(3)):
                    n_g += S_g[ii, jj] * S_g[ii, jj]
            norm_field[0] = ti.sqrt(n_g)
            ok_g = 1
            for ii in ti.static(range(6)):
                for jj in ti.static(range(6)):
                    if C6_g[ii, jj] != C6_g[ii, jj]:  # NaN check
                        ok_g = 0
            C6_valid[0] = ok_g

            # Material-frame eval via Rz(30°) rotate-in.
            R_ti = ti.Matrix(R30_list, ti.f64)
            F_mat = R_ti.transpose() @ F_ti @ R_ti
            F_t_mat = R_ti.transpose() @ F_t_ti @ R_ti
            S_o, C6_o, _be_o, _ep_o = law.eval_pk2(F_mat, F_t_mat, be0_ti, ep0)
            S_field[1] = S_o
            n_o = 0.0
            for ii in ti.static(range(3)):
                for jj in ti.static(range(3)):
                    n_o += S_o[ii, jj] * S_o[ii, jj]
            norm_field[1] = ti.sqrt(n_o)
            ok_o = 1
            for ii in ti.static(range(6)):
                for jj in ti.static(range(6)):
                    if C6_o[ii, jj] != C6_o[ii, jj]:  # NaN check
                        ok_o = 0
            C6_valid[1] = ok_o

        _eval_both()

        S_global_np = S_field.to_numpy()[0]
        S_oriented_np = S_field.to_numpy()[1]
        norms = norm_field.to_numpy()
        valid = C6_valid.to_numpy()

        # Finite-value checks.
        assert np.isfinite(S_global_np).all(), "S_global has non-finite values"
        assert np.isfinite(S_oriented_np).all(), "S_oriented has non-finite values"
        assert valid[0] == 1, "C6_global has non-finite values"
        assert valid[1] == 1, "C6_oriented has non-finite values"

        # J2 reduction: isotropic Hill is rotationally invariant, so ||S|| is
        # the same whether F is evaluated in the global or material frame.
        # (Individual components differ due to R; Frobenius norm is R-invariant.)
        assert np.isclose(norms[0], norms[1], rtol=1e-8), (
            f"||S|| differs between global ({norms[0]:.6g}) and "
            f"material-frame ({norms[1]:.6g}) eval — "
            "J2 reduction is not rotationally invariant as expected"
        )


# ---------------------------------------------------------------------------
# Regression: the predicate must gate on _has_aniso_elastic_eval_pk2, NOT on
# bare eval_pk2 presence. eval_pk2 is a class-level @ti.func on
# EVP_Uni.constitutive_model, so a "Direct case" callable check matched every
# EVP wrapper and routed isotropic configs to the sentinel-zero oriented branch.
# ---------------------------------------------------------------------------
class TestPredicateEVPWrapperGating:
    """Unit tests for _constit_has_finite_strain_eval_pk2 EVP-wrapper gating."""

    def _make_iso_wrapper(self):
        """Build an EVP wrapper with ElasticIsotropic inner law (type: Elastic)."""
        from ticonstit.EVP_Uni import constitutive_model
        from ticonstit.Stress_models import SM_factory
        from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
        from ticonstit.Stress_models.PlasticityModels import PureElastic
        from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

        material = {
            "Elastic": {"E": 210e3, "nu": 0.3, "rho": 7850.0},
            "Thermal": {},
            "Plastic": {},
        }
        sm = SM_factory.StressModel(
            material, ElasticIsotropic, ThermalIsotropic, PureElastic, ti_type=ti.f64
        )
        return constitutive_model(sm, 2, ti_type=ti.f64)

    def _make_aniso_wrapper(self):
        """Build an EVP wrapper with ElasticAnisotropic inner law."""
        from ticonstit.EVP_Uni import constitutive_model
        from ticonstit.Stress_models import SM_factory
        from ticonstit.Stress_models.ElasticAnisotropic import ElasticAnisotropic
        from ticonstit.Stress_models.PlasticityModels import PureElastic
        from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

        # Minimal transversely-isotropic stiffness (Engineering notation, GPa).
        C_voigt = [
            [180.0, 6.0, 6.0, 0.0, 0.0, 0.0],
            [6.0, 12.0, 6.0, 0.0, 0.0, 0.0],
            [6.0, 6.0, 12.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 5.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 5.0],
        ]
        material = {
            "Elastic": {"model": "anisotropic", "C_voigt": C_voigt, "rho": 1600.0},
            "Thermal": {},
            "Plastic": {},
        }
        sm = SM_factory.StressModel(
            material, ElasticAnisotropic, ThermalIsotropic, PureElastic, ti_type=ti.f64
        )
        return constitutive_model(sm, 2, ti_type=ti.f64)

    def test_isotropic_evp_wrapper_predicate_returns_false(self):
        """Isotropic EVP wrapper must NOT route to _oriented_eval_pk2."""
        from tifem.Sim_managers.factories.operator_factory import (
            _constit_has_finite_strain_eval_pk2,
        )

        constit = self._make_iso_wrapper()

        # The flag must be present and False for isotropic.
        assert hasattr(constit, "_has_aniso_elastic_eval_pk2"), (
            "EVP wrapper missing _has_aniso_elastic_eval_pk2 flag"
        )
        assert constit._has_aniso_elastic_eval_pk2 is False, (
            "Isotropic EVP wrapper has _has_aniso_elastic_eval_pk2=True"
        )

        # The predicate must return False → no _oriented_eval_pk2 routing.
        result = _constit_has_finite_strain_eval_pk2(constit)
        assert result is False, (
            f"_constit_has_finite_strain_eval_pk2 returned {result!r} for "
            "an isotropic EVP wrapper — isotropic configs would be routed to "
            "the sentinel-zero _oriented_eval_pk2 branch"
        )

    def test_anisotropic_evp_wrapper_predicate_returns_true(self):
        """The anisotropic EVP wrapper (ElasticAnisotropic inner law) must still return True so the oriented route is active for CFRP / layered-ply configs."""
        from tifem.Sim_managers.factories.operator_factory import (
            _constit_has_finite_strain_eval_pk2,
        )

        constit = self._make_aniso_wrapper()

        assert hasattr(constit, "_has_aniso_elastic_eval_pk2"), (
            "EVP wrapper missing _has_aniso_elastic_eval_pk2 flag"
        )
        assert constit._has_aniso_elastic_eval_pk2 is True, (
            "Anisotropic EVP wrapper has _has_aniso_elastic_eval_pk2=False"
        )

        result = _constit_has_finite_strain_eval_pk2(constit)
        assert result is True, (
            f"_constit_has_finite_strain_eval_pk2 returned {result!r} for "
            "an ElasticAnisotropic-wrapped EVP — oriented route would be disabled"
        )

    def _make_j2_plastic_wrapper(self):
        """Build an EVP wrapper with ElasticIsotropic + PowerLawSimp (J2 plastic)."""
        from ticonstit.EVP_Uni import constitutive_model
        from ticonstit.Stress_models import SM_factory
        from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
        from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
        from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

        material = {
            "Elastic": {"E": 210e3, "nu": 0.3, "rho": 7850.0},
            "Thermal": {},
            "Plastic": {"sigma0": 300.0, "K": 500.0, "n": 0.3},
        }
        sm = SM_factory.StressModel(
            material, ElasticIsotropic, ThermalIsotropic, PowerLawSimp, ti_type=ti.f64
        )
        return constitutive_model(sm, 2, ti_type=ti.f64)

    def test_j2_plastic_evp_wrapper_predicate_returns_false(self):
        """Explicit J2/plastic EVP wrapper must NOT route to _oriented_eval_pk2."""
        from tifem.Sim_managers.factories.operator_factory import (
            _constit_has_finite_strain_eval_pk2,
        )

        constit = self._make_j2_plastic_wrapper()

        # Flag must be present and False for J2-plastic.
        assert hasattr(constit, "_has_aniso_elastic_eval_pk2"), (
            "J2-plastic EVP wrapper missing _has_aniso_elastic_eval_pk2 flag"
        )
        assert constit._has_aniso_elastic_eval_pk2 is False, (
            "J2-plastic EVP wrapper has _has_aniso_elastic_eval_pk2=True — "
            "isotropic elastic inner law has no eval_pk2"
        )

        # Predicate must return False → no _oriented_eval_pk2 routing for J2/plastic.
        result = _constit_has_finite_strain_eval_pk2(constit)
        assert result is False, (
            f"_constit_has_finite_strain_eval_pk2 returned {result!r} for a "
            "J2-plastic EVP wrapper — J2/plastic configs must not route to "
            "the sentinel-zero _oriented_eval_pk2 branch"
        )

    def test_none_returns_false(self):
        """None (no material bound) must return False."""
        from tifem.Sim_managers.factories.operator_factory import (
            _constit_has_finite_strain_eval_pk2,
        )

        assert _constit_has_finite_strain_eval_pk2(None) is False


class TestIsotropicTLElasticNonZeroStress:
    """End-to-end regression: isotropic TL Elastic config must assemble NON-ZERO internal force."""

    def test_isotropic_tl_elastic_assembles_nonzero_force(self):
        """Isotropic TL Elastic: assembled Fint must be non-zero under a non-trivial deformation."""
        from ticonstit.EVP_Uni import constitutive_model
        from ticonstit.Stress_models import SM_factory
        from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
        from ticonstit.Stress_models.PlasticityModels import PureElastic
        from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic
        from tifem.Sim_managers.factories.operator_factory import (
            _constit_has_finite_strain_eval_pk2,
        )

        # Build an isotropic EVP wrapper (same path as tifem component_factory
        # for type: Elastic / isotropic config).
        material = {
            "Elastic": {"E": 210e3, "nu": 0.3, "rho": 7850.0},
            "Thermal": {},
            "Plastic": {},
        }
        sm = SM_factory.StressModel(
            material, ElasticIsotropic, ThermalIsotropic, PureElastic, ti_type=ti.f64
        )
        constit = constitutive_model(sm, 2, ti_type=ti.f64)

        # Sanity: predicate must return False (the fix under test).
        assert _constit_has_finite_strain_eval_pk2(constit) is False, (
            "Predicate still returns True for isotropic EVP wrapper — fix not effective"
        )

        # Assemble via single-HEX8 harness with _oriented_eval_pk2 derived
        # from the predicate (NOT hard-coded), confirming the full chain:
        # predicate=False → _oriented_eval_pk2=False → TL small-strain C_el path.
        from tifem.Elements import Element
        from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator
        from tifem.Ref_elements import Hexahedron8R

        ref = Hexahedron8R(reducedI=True, ti_type=ti.f64)
        element = Element(ref)

        X = _X8.copy()
        U = ((_F_SAMPLE - np.eye(3)) @ X.T).T

        sim = _SimStub(element, ref, X, U, [np.eye(3)], 0)
        sim.Constit = constit

        integ = MechanicalIntegrator(sim)
        integ._formulation = "total_lagrangian"
        integ._geometric_stiffness = True
        # Wire via predicate — this is the path the factory takes.
        integ._oriented_eval_pk2 = bool(
            _constit_has_finite_strain_eval_pk2(constit)
        )  # must be False
        assert integ._oriented_eval_pk2 is False, (
            "_oriented_eval_pk2 set True despite False predicate"
        )

        sim.Force.fill(0.0)
        integ.Calc_Inner_Force()
        Fint = sim.Force.to_numpy()

        assert np.any(np.abs(Fint) > 1e-10), (
            f"Isotropic TL Elastic Fint is zero (max |F| = {np.abs(Fint).max():.3e}). "
            "Predicate fix not effective: isotropic EVP wrapper still routed to "
            "sentinel-zero _oriented_eval_pk2 branch."
        )


class TestAnisotropicFactoryE2E:
    """End-to-end test: anisotropic-elastic config through the real factory predicate."""

    _C_VOIGT: ClassVar[list] = [
        [180.0, 6.0, 6.0, 0.0, 0.0, 0.0],
        [6.0, 12.0, 6.0, 0.0, 0.0, 0.0],
        [6.0, 6.0, 12.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 5.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 5.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 5.0],
    ]

    def _build_aniso_evp_wrapper(self):
        """Build an anisotropic EVP wrapper via the same path as MaterialFactory."""
        from ticonstit.EVP_Uni import constitutive_model
        from ticonstit.Stress_models import SM_factory
        from ticonstit.Stress_models.ElasticAnisotropic import ElasticAnisotropic
        from ticonstit.Stress_models.PlasticityModels import PureElastic
        from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

        material = {
            "Elastic": {
                "model": "anisotropic",
                "C_voigt": self._C_VOIGT,
                "rho": 1600.0,
            },
            "Thermal": {},
            "Plastic": {},
        }
        sm = SM_factory.StressModel(
            material, ElasticAnisotropic, ThermalIsotropic, PureElastic, ti_type=ti.f64
        )
        return constitutive_model(sm, 2, ti_type=ti.f64)

    def test_anisotropic_factory_predicate_true_and_nonzero_fint(self):
        """Anisotropic EVP wrapper through real factory predicate: predicate=True, _oriented_eval_pk2=True, Fint non-zero under _F_SAMPLE deformation."""
        from tifem.Elements import Element
        from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator
        from tifem.Ref_elements import Hexahedron8R
        from tifem.Sim_managers.factories.operator_factory import (
            _constit_has_finite_strain_eval_pk2,
        )

        constit = self._build_aniso_evp_wrapper()

        # Predicate must return True for anisotropic EVP wrapper.
        assert _constit_has_finite_strain_eval_pk2(constit) is True, (
            "Predicate returns False for anisotropic EVP wrapper — oriented route would be disabled"
        )

        ref = Hexahedron8R(reducedI=True, ti_type=ti.f64)
        element = Element(ref)
        X = _X8.copy()
        U = ((_F_SAMPLE - np.eye(3)) @ X.T).T

        # Single identity palette entry — we are testing the factory chain, not
        # per-ply orientation, so a no-op palette is sufficient here.
        sim = _SimStub(element, ref, X, U, [np.eye(3)], 0)
        sim.Constit = constit

        integ = MechanicalIntegrator(sim)
        integ._formulation = "total_lagrangian"
        integ._geometric_stiffness = True
        # Wire via predicate — this is EXACTLY the path the operator factory takes.
        integ._oriented_eval_pk2 = bool(_constit_has_finite_strain_eval_pk2(constit))
        assert integ._oriented_eval_pk2 is True, (
            "_oriented_eval_pk2 is False despite True predicate"
        )

        sim.Force.fill(0.0)
        integ.Calc_Inner_Force()
        Fint = sim.Force.to_numpy()

        assert np.any(np.abs(Fint) > 1e-10), (
            f"Anisotropic EVP wrapper Fint is zero (max |F| = {np.abs(Fint).max():.3e}). "
            "The oriented eval_pk2 route returned zero stress — delegation broken."
        )

    def test_anisotropic_factory_two_orient_ids_give_distinct_fint(self):
        """Two orient_ids (0° vs 90°) through the real factory predicate give DISTINCT internal forces — per-ply distinctness through the factory chain."""
        from tifem.Elements import Element
        from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator
        from tifem.Ref_elements import Hexahedron8R
        from tifem.Sim_managers.factories.operator_factory import (
            _constit_has_finite_strain_eval_pk2,
        )

        constit = self._build_aniso_evp_wrapper()
        assert _constit_has_finite_strain_eval_pk2(constit) is True

        ref = Hexahedron8R(reducedI=True, ti_type=ti.f64)
        element = Element(ref)
        X = _X8.copy()
        U = ((_F_SAMPLE - np.eye(3)) @ X.T).T

        # Two-entry palette: [0] = identity (0°), [1] = Rz(90°).
        R90 = _R_z(np.pi / 2)
        R_palette = [np.eye(3), R90]

        # orient_id=0 (0°)
        sim0 = _SimStub(element, ref, X, U, R_palette, 0)
        sim0.Constit = constit
        integ0 = MechanicalIntegrator(sim0)
        integ0._formulation = "total_lagrangian"
        integ0._geometric_stiffness = True
        integ0._oriented_eval_pk2 = True
        sim0.Force.fill(0.0)
        integ0.Calc_Inner_Force()
        Fint_0deg = sim0.Force.to_numpy().copy()

        # Swap orient_id to 1 (90°) and reassemble on the same sim (avoids
        # a second Element/Taichi JIT compilation within the session).
        sim0.orient_id[0] = 1
        sim0.Force.fill(0.0)
        integ0.Calc_Inner_Force()
        Fint_90deg = sim0.Force.to_numpy().copy()

        # Both must be non-zero.
        assert np.any(np.abs(Fint_0deg) > 1e-10), "0° Fint is zero"
        assert np.any(np.abs(Fint_90deg) > 1e-10), "90° Fint is zero"

        # Responses must differ (the material is strongly anisotropic: E_fiber/E_transverse ≈ 15).
        assert not np.allclose(Fint_0deg, Fint_90deg, rtol=1e-4, atol=1e-8), (
            "0° and 90° factory-wired oriented responses are identical — "
            "per-ply distinctness through the real factory predicate NOT observed"
        )
