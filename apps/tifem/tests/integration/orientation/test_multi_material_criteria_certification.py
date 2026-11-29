"""Low-level J2 / Hill48 / Yld2004 / Nixon grouped assembly and criterion checks.

Multiple parameter rows and independent orientations partition correctly, PF/EOS composition
and failure propagation hold, and the criteria are pairwise distinct (Nixon against an
independent NumPy oracle).
"""

import gc
import importlib.util
import os
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import patch

import meshio
import numpy as np
import pytest
import taichi as ti
import yaml

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

# --------------------------------------------------------------------------- #
# Manifest + independent NumPy Nixon oracle (loaded once, host-side).
# --------------------------------------------------------------------------- #
_HERE = Path(__file__).resolve()
_CASES_YAML = _HERE.parent / "multi_material_cases.yaml"
# repo root = apps/tifem/tests/integration/orientation -> parents[5]
_REPO_ROOT = _HERE.parents[5]
_NIXON_ORACLE_PATH = (
    _REPO_ROOT / "libs" / "ticonstit" / "tests" / "_helpers" / "oracles" / "nixon_reference.py"
)
_YLD2004_GOLDENS = _REPO_ROOT / "tests" / "oracles" / "data" / "yld2004_goldens.npz"


def _load_nixon_oracle():
    """Load the NumPy-only, synthetic test-owned Nixon VUMAT oracle module."""
    spec = importlib.util.spec_from_file_location("_nixon_oracle", _NIXON_ORACLE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_NIXON = _load_nixon_oracle()

with open(_CASES_YAML, encoding="utf-8") as _fh:
    _CASES = yaml.safe_load(_fh)


def _nixon_params():
    """Build a production ``NixonParams`` from the SAME synthetic test-owned
    card the NumPy oracle uses — guaranteeing the golden is independent of
    the production path yet exercises an identical card."""
    from ticonstit.criteria import NixonParams

    card = _NIXON.MATERIAL
    return NixonParams(
        tuple(float(v) for v in card["peeq_knots"]),
        *[tuple(float(v) for v in row) for row in card["coefficient_values"]],
        *tuple(float(v) for v in card["a1_a5_a6"]),
    )


# --------------------------------------------------------------------------- #
# Taichi lifecycle — one fresh f64 CPU runtime per test.
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def _fresh_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


# --------------------------------------------------------------------------- #
# FE material constants + closed-form Hooke oracle + 2-hex mesh.
# --------------------------------------------------------------------------- #
E_A = 200.0e9
E_B = 120.0e9  # deliberately != E_A so sigma(E_A) != sigma(E_B) at one strain
NU = 0.29
RHO = 7850.0
SIGMA0 = 250.0e6
K_HARD = 500.0e6
N_HARD = 0.25
L = 0.025
EPS_ELASTIC = 1.0e-4


def _lame(E: float, nu: float) -> tuple[float, float]:
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


def _hooke_voigt(eps_voigt: np.ndarray, E: float, nu: float) -> np.ndarray:
    """Closed-form linear-isotropic Cauchy stress, raw tensorial Voigt
    (xx, yy, zz, xy, xz, yz); engineering shear so sigma_ij = mu*gamma_ij.
    Independent of the grouping machinery — the gold oracle."""
    lam, mu = _lame(E, nu)
    tr = eps_voigt[0] + eps_voigt[1] + eps_voigt[2]
    sig = np.zeros(6)
    sig[0] = lam * tr + 2.0 * mu * eps_voigt[0]
    sig[1] = lam * tr + 2.0 * mu * eps_voigt[1]
    sig[2] = lam * tr + 2.0 * mu * eps_voigt[2]
    sig[3] = mu * eps_voigt[3]
    sig[4] = mu * eps_voigt[4]
    sig[5] = mu * eps_voigt[5]
    return sig


HEX2_NODES = np.array(
    [
        [0.0, 0.0, 0.0],
        [L, 0.0, 0.0],
        [2 * L, 0.0, 0.0],
        [0.0, L, 0.0],
        [L, L, 0.0],
        [2 * L, L, 0.0],
        [0.0, 0.0, L],
        [L, 0.0, L],
        [2 * L, 0.0, L],
        [0.0, L, L],
        [L, L, L],
        [2 * L, L, L],
    ],
    dtype=np.float64,
)
HEX2_CONN = np.array(
    [
        [0, 1, 4, 3, 6, 7, 10, 9],  # element 0 : x in [0, L]
        [1, 2, 5, 4, 7, 8, 11, 10],  # element 1 : x in [L, 2L]
    ],
    dtype=np.int32,
)
POINT_SETS = {
    "sym_x": np.array([0, 3, 6, 9], dtype=np.int32),
    "sym_y": np.array([0, 1, 2, 6, 7, 8], dtype=np.int32),
    "bottom": np.array([0, 1, 2, 3, 4, 5], dtype=np.int32),
}


def _write_two_hex_mesh(path: Path) -> Path:
    if path.suffix != ".inp":
        path = path.with_suffix(".inp")
    cells = [meshio.CellBlock("hexahedron", HEX2_CONN.copy())]
    cell_sets = {"0": [np.array([0, 1], dtype=np.int32)]}
    mesh = meshio.Mesh(
        points=HEX2_NODES.copy(),
        cells=cells,
        point_sets={k: v.copy() for k, v in POINT_SETS.items()},
        cell_sets=cell_sets,
    )
    mesh.write(str(path))
    return path


def _powerlaw_simp_material(mid: int, region: int, E: float) -> dict[str, Any]:
    return {
        "id": mid,
        "regions": [region],
        "type": "PowerLawSimp",
        "Elastic": {"E": E, "nu": NU, "rho": RHO},
        "Plastic": {"sigma0": SIGMA0, "K": K_HARD, "n": N_HARD},
        "Thermal": {
            "thermal_expansion": 12.0e-6,
            "specific_heat": 460.0,
            "QT_factor": 0.0,
            "conductivity": 45.0,
        },
    }


def _powerlaw_model_material(mid: int, region: int, E: float) -> dict[str, Any]:
    return {
        "id": mid,
        "regions": [region],
        "type": "PowerLawModel",
        "Elastic": {"E": E, "nu": NU, "rho": RHO},
        "Plastic": {
            "sigma0": SIGMA0,
            "eps0": SIGMA0 / E,
            "n": N_HARD,
            "edot0": 1.0,
            "m": 0.0,
            "k": 0.0,
            "T_melt": 1700.0,
        },
        "Thermal": {
            "thermal_expansion": 12.0e-6,
            "specific_heat": 460.0,
            "QT_factor": 0.0,
            "conductivity": 45.0,
        },
    }


def _build_config(mesh_path: Path, material: dict[str, Any], results_dir: Path) -> Any:
    from tifem.Sim_managers.config.schema import SimConfig

    raw = {
        "name": "multi_material_two_hex",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "dim": 3, "scale_factor": 1.0},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            }
        },
        "materials": [material],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "sym_x", "components": ["x"], "value": 0.0},
                {"field": "displacement", "region": "sym_y", "components": ["y"], "value": 0.0},
                {"field": "displacement", "region": "bottom", "components": ["z"], "value": 0.0},
            ],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-8,
                "atol": 1.0e-10,
                "maxiter": 50,
            },
        },
        "output": {
            "directory": str(results_dir),
            "frequency": 1,
            "format": "vtu",
            "fields": ["displacement", "stress", "strain", "peeq"],
        },
        "optimization": {"ti_type": "f64"},
    }
    return SimConfig(**raw)


@pytest.fixture
def two_hex_sim(tmp_path):
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh_path = _write_two_hex_mesh(tmp_path / "two_hex.inp")

    def _build(material: dict[str, Any]):
        results = tmp_path / "results"
        results.mkdir(exist_ok=True)
        cfg = _build_config(mesh_path, material, results)
        mgr = UnifiedSimManager(config=cfg)
        sim = mgr.components.fe_operators["mechanical"].sim
        return mgr, sim

    yield _build
    shutil.rmtree(tmp_path / "results", ignore_errors=True)


def _eps_to_grad(eps_voigt: np.ndarray) -> np.ndarray:
    e = eps_voigt
    return np.array(
        [
            [e[0], 0.5 * e[3], 0.5 * e[4]],
            [0.5 * e[3], e[1], 0.5 * e[5]],
            [0.5 * e[4], 0.5 * e[5], e[2]],
        ],
        dtype=np.float64,
    )


def _set_uniform_strain(sim, eps_voigt: np.ndarray) -> None:
    H = _eps_to_grad(eps_voigt)
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    sim.Displacement.from_numpy((X @ H.T).astype(np.float64))
    sim.dU.fill(0.0)


def _reset_state(sim) -> None:
    for name in (
        "Stress",
        "Stress0",
        "Strain",
        "Strain0",
        "PEEQ",
        "PEEQ0",
        "EPrate",
        "El_Temp",
        "El_Temp0",
    ):
        if hasattr(sim, name):
            getattr(sim, name).fill(0.0)
    sim.Force.fill(0.0)
    sim.dU.fill(0.0)


def _build_block(material: dict[str, Any]):
    from tifem.Sim_managers.config.schema import MaterialConfig
    from tifem.Sim_managers.factories.material_factory import MaterialFactory

    cfg = MaterialConfig(**material)
    return MaterialFactory.create([cfg], ti_type=ti.f64)[material["id"]]


def _drive(op, sim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sim.dt = 1.0
    op.update_operator(state=None)
    op.assemble_residual(x=None, state=None, out_r=None)
    stress = sim.Stress.to_numpy().copy()
    f_int = sim.Force.to_numpy().copy()
    sim.dU.fill(0.0)
    op.apply_A(sim.Displacement, None, sim.dU)
    K_U = sim.dU.to_numpy().copy()
    sim.dU.fill(0.0)
    return stress, f_int, K_U


# --------------------------------------------------------------------------- #
# Config-dict material helpers for host-side grouping (mixed criteria).
# --------------------------------------------------------------------------- #
def _elastic_cfg(mid: int, region: int, E: float = 210.0e9, criterion=None, orientation=None):
    from tifem.Sim_managers.config.schema import ElasticParams, MaterialConfig

    kw = {
        "id": mid,
        "regions": [region],
        "type": "Elastic",
        "Elastic": ElasticParams(E=E, nu=0.3, rho=7800.0),
    }
    if criterion is not None:
        kw["Criterion"] = {"model": criterion}
    if orientation is not None:
        kw["orientation"] = orientation
    return MaterialConfig(**kw)


def _axis_angle_orientation(angle: float, region: int):
    return {
        "palette": [{"input_form": "axis_angle", "axis": [0.0, 0.0, 1.0], "angle": angle}],
        "assignments": [{"orient_id": 0, "regions": [region]}],
    }


# --------------------------------------------------------------------------- #
# Criterion q-value evaluation helper (fresh kernel per call, closes over
# the criterion objects built after ti.init).
# --------------------------------------------------------------------------- #
def _criterion_q(criterion, sigma6: np.ndarray, peeq: float) -> float:
    from ticonstit.criteria import make_criterion_param_field

    out = ti.field(ti.f64, shape=())
    row = make_criterion_param_field(criterion, ti.f64)

    @ti.kernel
    def run(s0: ti.f64, s1: ti.f64, s2: ti.f64, s3: ti.f64, s4: ti.f64, s5: ti.f64, pq: ti.f64):
        sig = ti.Vector([s0, s1, s2, s3, s4, s5])
        out[None] = criterion.value(sig, pq, row[None])

    run(*[float(v) for v in sigma6], float(peeq))
    return float(out[None])


def _build_manual_operator(sim, groups):
    """Build explicit test groups without replacing authoritative manager ownership.

    These fixtures deliberately supply new constitutive objects. The manager
    bindings are restored before execution; see lesson L20261112-1rph.
    """
    from tifem.Sim_managers.factories.operator_factory import build_grouped_mechanical_operator

    with patch.object(sim, "domain_bindings", None):
        return build_grouped_mechanical_operator(sim, groups, formulation="small_strain")


class TestMultiMaterialCriteriaCertification:
    """Multi-material integration certification on the grouped small-strain paths."""

    # ------------------------------------------------------------------ #
    # Success: multi-material grouped FE dispatch + mixed
    # criterion host partition + multi-parameter + independent orientation.
    # ------------------------------------------------------------------ #
    def test_mixed_j2_yld_nixon_multi_material_certification_success(self, two_hex_sim):
        """Capstone success path (application_grouped_dispatch + host_partition)."""
        from tifem.Sim_managers.config.schema import MaterialConfig
        from tifem.Sim_managers.factories.material_factory import build_constitutive_groups
        from tifem.Sim_managers.factories.operator_factory import (
            build_grouped_mechanical_operator,
        )

        # ---- Part A: wired grouped multi-material FE dispatch -------------
        mat_a = _powerlaw_simp_material(0, region=0, E=E_A)
        mat_b = _powerlaw_model_material(1, region=1, E=E_B)
        _mgr, sim = two_hex_sim(mat_a)
        block_a = _build_block(mat_a)
        block_b = _build_block(mat_b)

        groups, _cpid = build_constitutive_groups(
            [MaterialConfig(**mat_a), MaterialConfig(**mat_b)],
            np.array([0, 1], dtype=np.int64),
            strain_formulation="small_strain",
            prebuilt={0: block_a, 1: block_b},
        )
        assert len(groups) == 2, "PowerLawSimp vs PowerLawModel must form two groups"
        groups = sorted(groups, key=lambda g: int(np.min(g.element_ids)))
        np.testing.assert_array_equal(groups[0].element_ids, [0])
        np.testing.assert_array_equal(groups[1].element_ids, [1])

        with pytest.raises(ValueError, match="constitutive object differs from the binding"):
            build_grouped_mechanical_operator(sim, groups, formulation="small_strain")
        op = _build_manual_operator(sim, groups)
        eps = np.array([0.0, 0.0, EPS_ELASTIC, 0.0, 0.0, 0.0])
        _reset_state(sim)
        _set_uniform_strain(sim, eps)
        stress, f_int, K_U = _drive(op, sim)

        sig_a = _hooke_voigt(eps, E_A, NU)
        sig_b = _hooke_voigt(eps, E_B, NU)
        s0 = stress[0].mean(axis=0)
        s1 = stress[1].mean(axis=0)
        scale = max(np.max(np.abs(sig_a)), np.max(np.abs(sig_b)))
        worst_stress = max(np.max(np.abs(s0 - sig_a)) / scale, np.max(np.abs(s1 - sig_b)) / scale)
        assert worst_stress < 1e-6, f"per-group Hooke stress off by {worst_stress:.2e}"
        assert np.max(np.abs(s0 - s1)) / scale > 1e-2, "assembly is not genuinely mixed"
        assert sim.PEEQ.to_numpy().max() == 0.0  # elastic -> no plastic flow
        f_norm = float(np.linalg.norm(f_int))
        assert f_norm > 1e-12
        assert float(np.linalg.norm(K_U - f_int)) / f_norm < 1e-8

        # ---- Part B: mixed J2/Hill48/Yld2004/Nixon host partition --------
        # constit_param_id (parameter rows) is varied INDEPENDENTLY of the
        # criterion class; two J2 materials with different E => two rows.
        mats = [
            _elastic_cfg(0, 1, E=210.0e9),  # j2 row 0
            _elastic_cfg(1, 2, E=200.0e9),  # j2 row 1
            _elastic_cfg(2, 3, criterion="hill48"),
            _elastic_cfg(3, 4, criterion="yld2004_18p"),
            _elastic_cfg(4, 5, criterion="nixon_j2j3"),
        ]
        mat_id = np.array([0, 0, 1, 2, 3, 4], dtype=np.int64)
        mgroups, cpid = build_constitutive_groups(
            mats,
            mat_id,
            strain_formulation="small_strain",
            prebuilt={i: object() for i in range(5)},
        )
        by_class = {g.signature.criterion_class: g for g in mgroups}
        assert set(by_class) == {"j2", "hill48", "yld2004_18p", "nixon_j2j3"}, (
            "mixed criteria must partition into four distinct signature groups; "
            "a wrong impl grouping by material.type alone would merge them"
        )
        # J2 group owns elements {0,1,2} across TWO parameter rows.
        np.testing.assert_array_equal(np.sort(by_class["j2"].element_ids), [0, 1, 2])
        assert len(by_class["j2"].param_rows) == 2, "two distinct E => two J2 param rows"
        for name in ("hill48", "yld2004_18p", "nixon_j2j3"):
            assert len(by_class[name].element_ids) == 1
        # Per-element parameter-row gather (independent of criterion/element idx).
        np.testing.assert_array_equal(cpid, [0, 0, 1, 0, 0, 0])
        # Groups are disjoint and cover the mesh.
        union = np.concatenate([g.element_ids for g in mgroups])
        np.testing.assert_array_equal(np.sort(union), np.arange(6))

        # ---- Part C: constit_param_id is INDEPENDENT of orient_id --------
        # Same params, DIFFERENT orientation => identical constit_param_id.
        o1 = _elastic_cfg(0, 1, E=210.0e9, orientation=_axis_angle_orientation(0.3, 1))
        o2 = _elastic_cfg(1, 2, E=210.0e9, orientation=_axis_angle_orientation(1.1, 2))
        _g, cp_ori = build_constitutive_groups(
            [o1, o2],
            np.array([0, 1], dtype=np.int64),
            strain_formulation="small_strain",
            prebuilt={0: object(), 1: object()},
        )
        np.testing.assert_array_equal(cp_ori, [0, 0])  # orientation must NOT leak
        # Same orientation, DIFFERENT params => distinct rows.
        p1 = _elastic_cfg(0, 1, E=210.0e9, orientation=_axis_angle_orientation(0.3, 1))
        p2 = _elastic_cfg(1, 2, E=190.0e9, orientation=_axis_angle_orientation(0.3, 2))
        _g2, cp_par = build_constitutive_groups(
            [p1, p2],
            np.array([0, 1], dtype=np.int64),
            strain_formulation="small_strain",
            prebuilt={0: object(), 1: object()},
        )
        np.testing.assert_array_equal(cp_par, [0, 1])

    # ------------------------------------------------------------------ #
    # PF/EOS composition + fail-loud propagation.
    # ------------------------------------------------------------------ #
    def test_pf_eos_composition_and_fail_loud_propagation_detectable(self):
        """PF/EOS composition (brick level, wired) + fail-loud propagation."""
        from ticonstit.bricks.damage_coupling import degrade_stress_voigt
        from ticonstit.bricks.eos_coupling import compose_stress_voigt

        intact = np.array([120.0e6, 40.0e6, 20.0e6, 15.0e6, -8.0e6, 11.0e6])  # tr>0

        def _pf_oracle(stress, ws, wt):
            h = (stress[0] + stress[1] + stress[2]) / 3.0
            Ht = 1.0 if h >= 0.0 else 0.0
            Hp = 1.0 - Ht
            dev = stress.copy()
            dev[:3] -= h
            out = ws * dev
            out[:3] += (wt * Ht + Hp) * h
            return out

        def _pf_split(stress, ws, wt):
            out = ti.Vector.field(6, ti.f64, shape=())

            @ti.kernel
            def run(
                s0: ti.f64,
                s1: ti.f64,
                s2: ti.f64,
                s3: ti.f64,
                s4: ti.f64,
                s5: ti.f64,
                w_s: ti.f64,
                w_t: ti.f64,
            ):
                out[None] = degrade_stress_voigt(ti.Vector([s0, s1, s2, s3, s4, s5]), w_s, w_t)

            run(*[float(v) for v in stress], float(ws), float(wt))
            return out[None].to_numpy()

        def _eos_compose(stress, p_eos):
            out = ti.Vector.field(6, ti.f64, shape=())

            @ti.kernel
            def run(
                s0: ti.f64, s1: ti.f64, s2: ti.f64, s3: ti.f64, s4: ti.f64, s5: ti.f64, p: ti.f64
            ):
                out[None] = compose_stress_voigt(ti.Vector([s0, s1, s2, s3, s4, s5]), p)

            run(*[float(v) for v in stress], float(p_eos))
            return out[None].to_numpy()

        # (1) PF degradation vs oracle; shears scale by ws (CP55=xz, CP66=yz).
        ws, wt = 0.55, 0.30
        pf = _pf_split(intact, ws, wt)
        np.testing.assert_allclose(pf, _pf_oracle(intact, ws, wt), rtol=1e-12, atol=1e-3)
        for k in (3, 4, 5):  # xy, xz(CP55), yz(CP66)
            assert abs(pf[k] - ws * intact[k]) <= 1e-9 * abs(intact[k])
            assert abs(pf[k] - wt * intact[k]) > 1e-3 * abs(intact[k])  # wt is wrong
        wrong_swap = _pf_oracle(intact, wt, ws)  # swapped ws/wt
        assert np.max(np.abs(wrong_swap - pf)) > 1e-3 * np.max(np.abs(pf))

        # (2) EOS composition vs oracle; deviator untouched, hydro = -p_eos.
        p_eos = 3.5e9
        eos = _eos_compose(intact, p_eos)
        h = (intact[0] + intact[1] + intact[2]) / 3.0
        dev = intact.copy()
        dev[:3] -= h
        eos_oracle = dev.copy()
        eos_oracle[:3] += -p_eos
        np.testing.assert_allclose(eos, eos_oracle, rtol=1e-10, atol=1e-6)
        np.testing.assert_allclose(eos[3:], intact[3:], rtol=1e-12, atol=1e-6)
        assert float(np.mean(eos[:3])) == pytest.approx(-p_eos, rel=1e-10, abs=1e-6)
        wrong_leak = intact.copy()
        wrong_leak[:3] -= p_eos  # did NOT remove the intact hydrostat first
        assert not np.allclose(wrong_leak, eos, rtol=1e-6, atol=1e-6)

        # (3) Orthogonal PF (wt=1) then EOS => ws*dev + (-p_eos)*I.
        combo = _eos_compose(_pf_split(intact, ws, 1.0), p_eos)
        combo_oracle = ws * dev
        combo_oracle[:3] += -p_eos
        np.testing.assert_allclose(combo, combo_oracle, rtol=1e-10, atol=1e-3)
        # deviator carries PF's ws; hydrostat carries EOS exclusively.
        np.testing.assert_allclose(combo[3:], ws * intact[3:], rtol=1e-10, atol=1e-6)
        assert float(np.mean(combo[:3])) == pytest.approx(-p_eos, rel=1e-10, abs=1e-6)

        # (4) fail-loud propagation through the grouped composite.
        from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

        class _RaisingOp:
            def ndof(self):
                return 3

            def update_operator(self, state, policy=None):
                pass

            def assemble_residual(self, x, state, out_r):
                raise RuntimeError("ticonstit constitutive failure (propagate me)")

            def apply_A(self, v, state, out_y):
                pass

            def apply_precond(self, r, state, out_z):
                pass

        composite = GroupedMechanicalOperator([_RaisingOp()])  # no sim => pure fan
        with pytest.raises(RuntimeError, match="constitutive failure"):
            composite.assemble_residual(object(), object(), object())

        # signature must reject leaked parameter values / orientation.
        from ticonstit.constitutive_palette import ConstitutiveSignature

        base = {
            "strain_formulation": "small_strain",
            "criterion_class": "nixon_j2j3",
            "hardening_class": "JohnsonCook",
            "elastic_class": "isotropic",
            "phase_field_mode": "off",
            "eos_mode": "off",
            "integration_algorithm": "closest_point_projection",
            "dtype": ti.f64,
        }
        ConstitutiveSignature.from_mapping(base)  # valid
        with pytest.raises(ValueError, match="orient"):
            ConstitutiveSignature.from_mapping({**base, "orient_id": 2})
        with pytest.raises(ValueError, match=r"[Pp]aram"):
            ConstitutiveSignature.from_mapping({**base, "params": [1.0]})

        # empty grouped composite is rejected loudly.
        with pytest.raises(ValueError, match="at least one"):
            GroupedMechanicalOperator([])

    # ------------------------------------------------------------------ #
    # Regression of affected builder/application paths.
    # ------------------------------------------------------------------ #
    def test_multi_material_regression_builder_and_application_paths(self, two_hex_sim):
        """The certification adds no drift and no app-level constitutive logic."""
        from tifem.Sim_managers.factories.material_factory import ConstitutiveGroup
        from tifem.Sim_managers.factories.operator_factory import (
            FEOperatorFactory,
            GroupedMechanicalOperator,
            MechanicalOperatorPartial,
            _select_integrator_class,
        )

        mat_a = _powerlaw_simp_material(0, region=0, E=E_A)
        _mgr, sim = two_hex_sim(mat_a)
        block_a = sim.Constit
        eps = np.array([0.0, 0.0, EPS_ELASTIC, 0.0, 0.0, 0.0])

        groups = [
            ConstitutiveGroup(None, block_a, np.array([0], dtype=np.int64), (), np.array([0])),
            ConstitutiveGroup(None, block_a, np.array([1], dtype=np.int64), (), np.array([0])),
        ]
        op_grouped = _build_manual_operator(sim, groups)
        _reset_state(sim)
        _set_uniform_strain(sim, eps)
        stress_g, f_g, ku_g = _drive(op_grouped, sim)

        from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
            MechanicalIntegrator as PlasticMechanicalIntegrator,
        )

        ref_integ = PlasticMechanicalIntegrator(sim)
        ref_integ._formulation = "small_strain"
        ref_integ._geometric_stiffness = False
        op_ungrouped = MechanicalOperatorPartial(sim, ref_integ, formulation="small_strain")
        _reset_state(sim)
        _set_uniform_strain(sim, eps)
        sim.dt = 1.0
        op_ungrouped.update_operator(state=None)
        op_ungrouped.assemble_residual(x=None, state=None, out_r=None)
        stress_u = sim.Stress.to_numpy().copy()
        f_u = sim.Force.to_numpy().copy()
        sim.dU.fill(0.0)
        op_ungrouped.apply_A(sim.Displacement, None, sim.dU)
        ku_u = sim.dU.to_numpy().copy()
        sim.dU.fill(0.0)

        np.testing.assert_allclose(stress_g, stress_u, rtol=1e-12, atol=1e-6)
        np.testing.assert_allclose(f_g, f_u, rtol=1e-12, atol=1e-6)
        np.testing.assert_allclose(ku_g, ku_u, rtol=1e-12, atol=1e-6)

        assert _select_integrator_class(_mgr.config) == "disp"
        ops = FEOperatorFactory.create(_mgr.config, sim)
        assert isinstance(ops["mechanical"], MechanicalOperatorPartial)
        assert not isinstance(ops["mechanical"], GroupedMechanicalOperator)

    # ------------------------------------------------------------------ #
    # Extra certification (fast, criterion-level): mixed J2/Yld/Nixon are
    # genuinely distinct, and Nixon matches an INDEPENDENT NumPy oracle in
    # the test-owned MPa convention.
    # ------------------------------------------------------------------ #
    def test_nixon_matches_independent_numpy_oracle_mpa_test_owned(self):
        """The production ``NixonCriterion`` (built from the synthetic test-owned MPa card) reproduces the INDEPENDENT NumPy dual-number oracle bitwise, is pressure-insensitive (owns no hydrostatic dependence), and keeps the two source shears distinct (CP55=xz at index 4, CP66=yz at index 5 — a5 != a6 on the card)."""
        from ticonstit.criteria import NixonCriterion

        assert _NIXON.MATERIAL["label"] == "synthetic_test_owned_nixon_card"
        crit = NixonCriterion(_nixon_params(), ti.f64)

        probe = np.array(_CASES["probe_stress_mpa"], dtype=np.float64)
        peeq = float(_CASES["probe_peeq"])

        q_prod = _criterion_q(crit, probe, peeq)
        q_oracle = float(_NIXON.equivalent_stress(probe, peeq))
        rel = abs(q_prod - q_oracle) / abs(q_oracle)
        assert rel < 1e-12, f"Nixon vs independent oracle rel={rel:.2e}"

        # Independent uniaxial-compression anchor, peeq=0.
        anchor = _CASES["criterion_cards"][3]["compression_anchor"]
        q_anchor = _criterion_q(crit, np.array(anchor["stress_mpa"], dtype=np.float64), 0.0)
        assert q_anchor == pytest.approx(anchor["q_mpa"], rel=1e-12)

        # Pressure insensitivity: q(sigma) == q(sigma + c*I).
        shifted = probe + np.array([50.0, 50.0, 50.0, 0.0, 0.0, 0.0])
        assert _criterion_q(crit, shifted, peeq) == pytest.approx(q_prod, rel=1e-12)

        # CP55 (xz, idx 4) and CP66 (yz, idx 5) are NOT conflated: a xz-only
        # and a yz-only probe give different q because a5 != a6 on the card.
        q_xz = _criterion_q(crit, np.array([0, 0, 0, 0, 100.0, 0.0]), peeq)
        q_yz = _criterion_q(crit, np.array([0, 0, 0, 0, 0.0, 100.0]), peeq)
        assert abs(q_xz - q_yz) / abs(q_xz) > 1e-2, "CP55/CP66 must not be swapped/merged"

    def test_mixed_criteria_are_genuinely_distinct(self):
        """J2 / Hill48 / Yld2004 / Nixon give genuinely different equivalent stresses at the same raw-tensorial-Voigt state."""
        from ticonstit.criteria import (
            Hill48Criterion,
            J2Criterion,
            NixonCriterion,
            Yld2004Criterion,
            Yld2004Params,
        )

        with np.load(_YLD2004_GOLDENS) as g:
            y4_exp = float(g["parameters"][0])
            y4_coef = tuple(float(v) for v in g["source_coefficients"].flat)

        j2 = J2Criterion()
        hill = Hill48Criterion(tuple(_CASES["criterion_cards"][1]["coeffs"]))
        yld = Yld2004Criterion(Yld2004Params(y4_exp, y4_coef), ti.f64)
        nixon = NixonCriterion(_nixon_params(), ti.f64)

        probe = np.array(_CASES["probe_stress_mpa"], dtype=np.float64)
        q = {
            "j2": _criterion_q(j2, probe, 0.0),
            "hill48": _criterion_q(hill, probe, 0.0),
            "yld2004": _criterion_q(yld, probe, 0.0),
            "nixon": _criterion_q(nixon, probe, float(_CASES["probe_peeq"])),
        }
        names = list(q)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = q[names[i]], q[names[j]]
                rel = abs(a - b) / max(abs(a), abs(b))
                assert rel > 5e-3, (
                    f"{names[i]} and {names[j]} must be genuinely distinct "
                    f"(rel={rel:.2e}); mixed materials are not truly mixed"
                )
        # Every anisotropic criterion differs from J2 (the build_material gap).
        for name in ("hill48", "yld2004", "nixon"):
            rel = abs(q[name] - q["j2"]) / abs(q["j2"])
            assert rel > 1e-2, f"{name} vs J2 rel={rel:.2e} (gap not detectable)"
