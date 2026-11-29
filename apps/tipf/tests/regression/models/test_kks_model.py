"""``KKSModel``: protocol reference values, 2-D Neumann goldens, and conservative transport.

- free energy / driving force / partitioned concentrations vs NumPy references;
- shrunk 01a / 02a 2-D Neumann trajectories vs the committed goldens at rtol=1e-10 and a 1e-11 absolute floor;
- the 3-D and 2-D species-transport operators converge at order >= 1.9;
- every species' domain sum is conserved to rtol=1e-11 under periodic and
  Neumann concentration policies with a nonzero antitrapping current (a
  non-conservative Neumann face leaks ~1e-6).

Golden runs build the model in a subprocess so each gets a fresh ``ti.init``.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from snode_reclaim import reclaim_snode_trees

from tipf.stencils.divergence import (
    antitrapping_face_divergence_2d_row,
    antitrapping_face_divergence_3d_row,
)
from tipf.stencils.iso_divergence import iso_divergence_on_gradient_19pt_3d

_HERE = Path(__file__).resolve()
FIXTURE_DIR = _HERE.parents[1] / "fixtures"
GOLDEN_01A = FIXTURE_DIR / "kks_2d_neumann_golden_01a.npz"
GOLDEN_02A = FIXTURE_DIR / "kks_2d_neumann_golden_02a.npz"
CAPTURE_SCRIPT = FIXTURE_DIR / "_capture_kks_2d_neumann_goldens.py"

_REPO_ROOT = _HERE.parents[5]
_SRC_PATHS = [
    str(_REPO_ROOT / "apps" / "tipf" / "src"),
    str(_REPO_ROOT / "libs" / "ticonstit" / "src"),
    str(_REPO_ROOT / "libs" / "tisolvers" / "src"),
    str(_REPO_ROOT / "libs" / "tiprpo" / "src"),
]

# Golden-capture step count (kept in lock-step with the capture script).
N_STEPS = 8

# Absolute floor for the golden trajectories, next to ``rtol=1e-10``. Both fields
# are fractions bounded by 1, so rounding error is measured in ulps of 1.0. A
# different but valid code generation of the same 8 steps moves entries by up to
# ~3e3 ulps of 1.0 (2.4e-13 between ``fast_math`` on and off on one arm64 CPU;
# 7.3e-13 between CUDA and the arm64 CPU, the worker's ``arch=ti.cpu`` being
# overridden by ``TI_ARCH``), and ``rtol`` alone cannot absorb that on
# interface-tail entries of order 1e-8. 1e-11 (~4.5e4 ulps of 1.0) keeps
# more than 10x headroom over the largest of those, while a 1-ulp perturbation of
# the initial state stays at 1 ulp after the 8 steps (the trajectory does not
# amplify rounding), so a drift above the floor is not rounding.
GOLDEN_ATOL = 1.0e-11


@pytest.fixture(autouse=True)
def _reclaim_snode_trees():
    """Return each test's SNode trees at its teardown.

    see lesson L078
    """
    with reclaim_snode_trees():
        yield


# --------------------------------------------------------------------------- #
# Full-KKS model construction + driving helpers.
# --------------------------------------------------------------------------- #


def _kks_config(
    *,
    dims: int,
    init_case: str,
    domain: tuple[float, ...],
    n_steps: int,
    bc: str,
    ie12: float = 1.0,
    antitrapping: int = 1,
) -> dict:
    """A minimal legacy-shape KKS config (3-phase / 1-species, stencil-3)."""
    return {
        "time_step": 1.0e-9,
        "number_of_steps": n_steps,
        "showFrameFrequency": n_steps + 1,
        "space_step": 1.0e-9,
        "number_of_cells_in_the_interface": 4,
        "dimensions": dims,
        "time_factor": 1.0e-5,
        "length_factor": 1.0e-9,
        "energy_factor": 1.0e9,
        "interface_energy_12": ie12,
        "interface_energy_13": 1.0,
        "interface_energy_23": 1.0,
        "mobility_12": 1.0e-14,
        "mobility_13": 1.0e-12,
        "mobility_23": 1.0e-12,
        "gas_constant": 8.31446,
        "molar_volume": 1.0e-5,
        "diffusion_phase_1_species_11": 1.0e-12,
        "diffusion_phase_2_species_11": 1.0e-12,
        "diffusion_phase_3_species_11": 1.0e-10,
        "solvent_melting_temp": 1000.0,
        "number_of_phases": 3,
        "number_of_species": 1,
        "slope_phase_1_specie_1": -10000.0,
        "slope_phase_2_specie_1": -10000.0,
        "slope_phase_3_specie_1": -105.0,
        "Newton_solve_iterations": 100,
        "Newton_norm_tolarence": 1.0e-6,
        "Newton_res_tolarence": 1.0e-6,
        "stencil": 3,
        "Antitrapping_correction_phases_12": 0,
        "Antitrapping_correction_phases_13": antitrapping,
        "Antitrapping_correction_phases_23": antitrapping,
        "Mobility_correction_phases_12": 0,
        "Mobility_correction_phases_13": 1,
        "Mobility_correction_phases_23": 1,
        "Boundary_conditions": bc,
        "folder_path": "kks_model_test",
        "Initialization_case": init_case,
        "physical_domain": domain,
    }


def _uniform_plan(grid, dims: int, phis_kind: str, c_kind: str):
    from tipf.bcs.runtime import BoundaryPlan
    from tipf.bcs.schema import BCConfig, FieldBCConfig
    from tipf.Models.registry import BoundaryFieldSpec

    return BoundaryPlan.compile(
        BCConfig(
            fields={
                "phis": FieldBCConfig.uniform(phis_kind, dims),
                "c": FieldBCConfig.uniform(c_kind, dims),
            }
        ),
        (BoundaryFieldSpec("phis", 3), BoundaryFieldSpec("c", 1)),
        grid,
        ti.f64,
    )


def _build_model(cfg: dict, tmp_path: Path, tag: str, *, plan_kinds=None):
    """Construct a KKSModel with an injected uniform per-field plan.

    ``plan_kinds=(phis_kind, c_kind)`` selects the policies explicitly; when
    omitted both fields take ``cfg["Boundary_conditions"]`` (the topology the
    retired ``boundary_plan=None`` fallback used to synthesize)."""
    from tipf.grid import grid_2D, grid_3D
    from tipf.Models.kks import KKSModel

    dims = int(cfg["dimensions"])
    grid = (grid_2D if dims == 2 else grid_3D)(cfg)
    kinds = plan_kinds if plan_kinds is not None else (cfg["Boundary_conditions"],) * 2
    plan = _uniform_plan(grid, dims, *kinds)
    return KKSModel(cfg, grid, str(tmp_path / tag) + "/", dtype=ti.f64, boundary_plan=plan)


def _species_sums(model) -> np.ndarray:
    """Per-species global domain sum ``Σ_grid c`` as a length-n_species vector."""
    c = model.c.to_numpy()
    axes = tuple(range(c.ndim - 1))
    return c.sum(axis=axes)


def _drive_and_audit(model, n_steps: int):
    """Advance ``n_steps`` explicit steps; return (per-step species sums array
    of shape (n_steps+1, n_species), max|J_at| seen, final simplex residual)."""
    sums = [_species_sums(model)]
    max_jat = 0.0
    for _ in range(n_steps):
        model.compute_primary_terms()
        ti.sync()
        model.compute_phi_rate()
        ti.sync()
        model.advance_phi()
        ti.sync()
        max_jat = max(max_jat, float(np.max(np.abs(model.antitrapping_current.to_numpy()))))
        model.compute_c()
        ti.sync()
        sums.append(_species_sums(model))
    simplex_res = float(np.max(np.abs(model.phis.to_numpy().sum(axis=-1) - 1.0)))
    return np.asarray(sums), max_jat, simplex_res


def _max_rel_drift(sums: np.ndarray) -> float:
    """Largest relative departure of any species sum from its step-0 value."""
    s0 = sums[0]
    return float(np.max(np.abs(sums - s0) / (np.abs(s0) + 1e-300)))


# f64 conservation tolerance: conservative paths close to ~1e-16·|S0|; a
# non-conservative Neumann face leaks ~1e-6.
_CONS_RTOL = 1.0e-11


# --------------------------------------------------------------------------- #
# Manufactured-convergence drivers for the 3-D KKS transport operators.
# Single phase / single species (alpha = i = k = 0); periodic neighbor map so
# the interior-2nd-order accuracy of the operators is what is fitted.
# --------------------------------------------------------------------------- #
_NMAP_T = {
    "x": ti.types.vector(3, ti.i32),
    "y": ti.types.vector(3, ti.i32),
    "z": ti.types.vector(3, ti.i32),
}


def _periodic_indices(n: int) -> np.ndarray:
    idx = np.arange(n)
    return np.stack([(idx - 1) % n, idx, (idx + 1) % n], axis=1).astype(np.int32)


def _order(errs: list[float]) -> list[float]:
    return [float(np.log2(errs[k] / errs[k + 1])) for k in range(len(errs) - 1)]


class _PeriodicMapMixin:
    def set_periodic(self):
        nx, ny, nz = self.shape
        xi, yi, zi = _periodic_indices(nx), _periodic_indices(ny), _periodic_indices(nz)
        self.nmap.x.from_numpy(np.broadcast_to(xi[:, None, None, :], (*self.shape, 3)).copy())
        self.nmap.y.from_numpy(np.broadcast_to(yi[None, :, None, :], (*self.shape, 3)).copy())
        self.nmap.z.from_numpy(np.broadcast_to(zi[None, None, :, :], (*self.shape, 3)).copy())


@ti.data_oriented
class _TotalFluxDriver(_PeriodicMapMixin):
    """Mirrors ``KKSModel.compute_c`` 3-D branch: the single conservative species
    flux ``div(D grad c) + div(J_at)`` with alpha = i = k = 0."""

    def __init__(self, shape):
        self.shape = shape
        self.D = ti.Matrix.field(1, 1, dtype=ti.f64, shape=(*shape, 1))
        self.c_i = ti.Matrix.field(1, 1, dtype=ti.f64, shape=shape)
        self.J = ti.Matrix.field(1, 3, dtype=ti.f64, shape=shape)
        self.diff = ti.field(dtype=ti.f64, shape=shape)
        self.anti = ti.field(dtype=ti.f64, shape=shape)
        self.nmap = ti.Struct.field(_NMAP_T, shape=shape)

        @ti.kernel
        def _compute(dx: ti.f64):
            for I in ti.grouped(self.diff):
                self.diff[I] = iso_divergence_on_gradient_19pt_3d(
                    self.D, self.c_i, I, self.nmap, dx, 0, 0, 0
                )
                self.anti[I] = antitrapping_face_divergence_3d_row(self.J, I, self.nmap, dx, 0)

        self._compute = _compute

    def run(self, D_np, c_np, J_np, dx):
        self.D.from_numpy(D_np.reshape(*self.shape, 1, 1, 1).astype(np.float64, copy=False))
        self.c_i.from_numpy(c_np.reshape(*self.shape, 1, 1).astype(np.float64, copy=False))
        self.J.from_numpy(J_np.reshape(*self.shape, 1, 3).astype(np.float64, copy=False))
        self._compute(float(dx))
        return self.diff.to_numpy(), self.anti.to_numpy()


def _manufactured_3d(shape):
    """Smooth triple-periodic D, c, J on [0, 2*pi)^3 with analytic divergences.

    D = 2 + cos x cos y cos z  (positive);  c = sin x sin y sin z.
    div(D grad c) = grad D . grad c + D lap c, with lap c = -3 c.
    J = (sin x cos y cos z, cos x sin 2y cos z, cos x cos y sin 2z) — distinct
    per-axis frequencies (max wavenumber 2), so each axis' face reconstruction is
    exercised while the coarsest grid still resolves the field.
    """
    ax = [np.arange(n) * (2.0 * np.pi / n) for n in shape]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    sx, cx = np.sin(X), np.cos(X)
    sy, cy = np.sin(Y), np.cos(Y)
    sz, cz = np.sin(Z), np.cos(Z)

    D = 2.0 + cx * cy * cz
    c = sx * sy * sz
    lap_c = -3.0 * c
    gradD = np.stack([-sx * cy * cz, -cx * sy * cz, -cx * cy * sz], axis=-1)
    gradc = np.stack([cx * sy * sz, sx * cy * sz, sx * sy * cz], axis=-1)
    div_diff = np.sum(gradD * gradc, axis=-1) + D * lap_c

    J = np.stack([sx * cy * cz, cx * np.sin(2 * Y) * cz, cx * cy * np.sin(2 * Z)], axis=-1)
    div_J = cx * cy * cz + 2.0 * cx * np.cos(2 * Y) * cz + 2.0 * cx * cy * np.cos(2 * Z)
    return D, c, J, div_diff, div_J


# --------------------------------------------------------------------------- #
# Manufactured-convergence driver for the 2-D antitrapping face divergence.
# The 2-D sibling of _TotalFluxDriver / _manufactured_3d (z dropped): drives
# ``antitrapping_face_divergence_2d_row`` (row i = 0) on a periodic map so the
# operator's interior 2nd-order accuracy is what is fitted.
# --------------------------------------------------------------------------- #
_NMAP_T_2D = {
    "x": ti.types.vector(3, ti.i32),
    "y": ti.types.vector(3, ti.i32),
}


@ti.data_oriented
class _AntitrapFlux2DDriver:
    """Mirrors ``KKSModel.compute_c`` 2-D antitrapping term: the conservative
    face divergence ``div(J_at)`` with row i = 0, on a periodic neighbor map."""

    def __init__(self, shape):
        self.shape = shape
        self.J = ti.Matrix.field(1, 2, dtype=ti.f64, shape=shape)
        self.anti = ti.field(dtype=ti.f64, shape=shape)
        self.nmap = ti.Struct.field(_NMAP_T_2D, shape=shape)

        @ti.kernel
        def _compute(dx: ti.f64):
            for I in ti.grouped(self.anti):
                self.anti[I] = antitrapping_face_divergence_2d_row(self.J, I, self.nmap, dx, 0)

        self._compute = _compute

    def set_periodic(self):
        nx, ny = self.shape
        xi, yi = _periodic_indices(nx), _periodic_indices(ny)
        self.nmap.x.from_numpy(np.broadcast_to(xi[:, None, :], (*self.shape, 3)).copy())
        self.nmap.y.from_numpy(np.broadcast_to(yi[None, :, :], (*self.shape, 3)).copy())

    def run(self, J_np, dx):
        self.J.from_numpy(J_np.reshape(*self.shape, 1, 2).astype(np.float64, copy=False))
        self._compute(float(dx))
        return self.anti.to_numpy()


def _manufactured_2d(shape):
    """Smooth double-periodic 2-D current J on [0, 2*pi)^2 with analytic divergence.

    J = (sin x cos y, cos x sin 2y) — distinct per-axis frequencies (max
    wavenumber 2), so each axis' face reconstruction is exercised while the
    coarsest grid still resolves the field.
    div J = cos x cos y + 2 cos x cos 2y.
    """
    ax = [np.arange(n) * (2.0 * np.pi / n) for n in shape]
    X, Y = np.meshgrid(*ax, indexing="ij")
    sx, cx = np.sin(X), np.cos(X)
    cy = np.cos(Y)
    J = np.stack([sx * cy, cx * np.sin(2 * Y)], axis=-1)
    div_J = cx * cy + 2.0 * cx * np.cos(2 * Y)
    return J, div_J


class TestKKSConservation:
    """Operator convergence and per-species conservation of KKS transport."""

    _RES = (16, 32, 64)

    @pytest.mark.regression
    @pytest.mark.taichi
    def test_3d_manufactured_convergence(self, skip_if_no_taichi) -> None:
        """Diffusion and antitrapping face divergences, and their sum, converge at order >= 1.9."""
        errs_diff: list[float] = []
        errs_anti: list[float] = []
        errs_total: list[float] = []
        for n in self._RES:
            shape = (n, n, n)
            dx = 2.0 * np.pi / n
            D, c, J, div_diff_ref, div_J_ref = _manufactured_3d(shape)
            drv = _TotalFluxDriver(shape)
            drv.set_periodic()
            diff, anti = drv.run(D, c, J, dx)
            errs_diff.append(float(np.max(np.abs(diff - div_diff_ref))))
            errs_anti.append(float(np.max(np.abs(anti - div_J_ref))))
            errs_total.append(float(np.max(np.abs((diff + anti) - (div_diff_ref + div_J_ref)))))

        for name, errs in (
            ("diffusion div(D grad c)", errs_diff),
            ("antitrapping div(J)", errs_anti),
            ("total flux", errs_total),
        ):
            orders = _order(errs)
            assert min(orders) >= 1.9, f"{name} orders {orders} (errs {errs})"

        # Non-vacuity: the antitrapping current genuinely contributes (its
        # reference is far from zero), so the convergence above is a real test.
        assert float(np.max(np.abs(_manufactured_3d((16, 16, 16))[4]))) > 0.5

    @pytest.mark.regression
    @pytest.mark.taichi
    def test_2d_manufactured_convergence(self, skip_if_no_taichi) -> None:
        """``antitrapping_face_divergence_2d_row`` converges at order >= 1.9 on a smooth current."""
        errs_anti: list[float] = []
        for n in self._RES:
            shape = (n, n)
            dx = 2.0 * np.pi / n
            J, div_J_ref = _manufactured_2d(shape)
            drv = _AntitrapFlux2DDriver(shape)
            drv.set_periodic()
            anti = drv.run(J, dx)
            errs_anti.append(float(np.max(np.abs(anti - div_J_ref))))

        orders = _order(errs_anti)
        assert min(orders) >= 1.9, f"2-D antitrapping div(J) orders {orders} (errs {errs_anti})"

        # Non-vacuity: the manufactured 2-D current genuinely contributes (its
        # reference divergence is far from zero), so the convergence is a real test.
        assert float(np.max(np.abs(_manufactured_2d((16, 16))[1]))) > 0.5

    @pytest.mark.regression
    @pytest.mark.taichi
    @pytest.mark.parametrize(
        "dims,init_case,domain,n_steps",
        [
            (2, "CASE_5", (29.0e-9, 11.0e-9), 8),
            (3, "CASE_2", (6.0e-9, 6.0e-9, 6.0e-9), 4),
        ],
    )
    def test_per_species_periodic_conservation(
        self, dims, init_case, domain, n_steps, tmp_path, skip_if_no_taichi
    ) -> None:
        """Periodic transport conserves every species sum to roundoff and keeps φ on the simplex."""
        cfg = _kks_config(
            dims=dims,
            init_case=init_case,
            domain=domain,
            n_steps=n_steps,
            bc="periodic",
            ie12=3.0 if dims == 2 else 1.0,
        )
        model = _build_model(cfg, tmp_path, f"per{dims}", plan_kinds=("periodic", "periodic"))
        sums, max_jat, simplex_res = _drive_and_audit(model, n_steps)

        assert max_jat > 0.0, "antitrapping current must be nonzero for a real test"
        assert simplex_res < 1e-9, f"phis left the simplex (res {simplex_res})"
        drift = _max_rel_drift(sums)
        assert drift < _CONS_RTOL, (
            f"{dims}-D periodic species sum drifted {drift:.3e} (> {_CONS_RTOL:.0e}); "
            "periodic transport must telescope to roundoff"
        )

    @pytest.mark.regression
    @pytest.mark.taichi
    def test_per_species_neumann_total_flux_conservation(self, tmp_path, skip_if_no_taichi) -> None:
        """3-D Neumann (antitrapping on) and 2-D diffusion-only Neumann conserve every species."""
        # 3-D full model, Neumann c, nonzero antitrapping -> conserves.
        cfg3 = _kks_config(
            dims=3,
            init_case="CASE_2",
            domain=(6.0e-9, 6.0e-9, 6.0e-9),
            n_steps=4,
            bc="neumann",
        )
        m3 = _build_model(cfg3, tmp_path, "neu3", plan_kinds=("periodic", "neumann"))
        sums3, jat3, simplex3 = _drive_and_audit(m3, 4)
        assert jat3 > 0.0
        assert simplex3 < 1e-9
        drift3 = _max_rel_drift(sums3)
        assert drift3 < _CONS_RTOL, (
            f"3-D Neumann total-flux species sum drifted {drift3:.3e} (> {_CONS_RTOL:.0e}); "
            "the conservative antitrapping face reconstruction must zero the exterior "
            "normal flux"
        )

        # 2-D Neumann, antitrapping OFF (diffusion only) -> conserves.
        cfg2 = _kks_config(
            dims=2,
            init_case="CASE_5",
            domain=(29.0e-9, 11.0e-9),
            n_steps=8,
            bc="neumann",
            ie12=3.0,
            antitrapping=0,
        )
        m2 = _build_model(cfg2, tmp_path, "neu2diff", plan_kinds=("periodic", "neumann"))
        sums2, jat2, _ = _drive_and_audit(m2, 8)
        assert jat2 == 0.0
        drift2 = _max_rel_drift(sums2)
        assert drift2 < _CONS_RTOL, (
            f"2-D Neumann diffusion-only species sum drifted {drift2:.3e}; the clamped-map "
            "diffusion divergence must carry zero exterior flux"
        )

    @pytest.mark.regression
    @pytest.mark.taichi
    def test_2d_neumann_antitrapping_conservation(self, tmp_path, skip_if_no_taichi) -> None:
        """2-D Neumann with a nonzero antitrapping current conserves every species sum.

        The conservative face form zeroes the total exterior normal flux; see
        ``tests/regression/evidence/kks_2d_neumann_species_balance.md``.
        """
        cfg = _kks_config(
            dims=2,
            init_case="CASE_5",
            domain=(29.0e-9, 11.0e-9),
            n_steps=8,
            bc="neumann",
            ie12=3.0,
            antitrapping=1,
        )
        model = _build_model(cfg, tmp_path, "neu2at", plan_kinds=("periodic", "neumann"))
        sums, max_jat, _ = _drive_and_audit(model, 8)
        assert max_jat > 0.0  # the antitrapping current is genuinely nonzero
        drift = _max_rel_drift(sums)
        assert drift < _CONS_RTOL, (
            f"2-D Neumann antitrapping species sum drifted {drift:.3e} (> {_CONS_RTOL:.0e}); "
            "the conservative 2-D antitrapping face reconstruction must zero the exterior "
            "normal flux"
        )


def _config_01a() -> dict:
    """Shrunk demo 01a: CASE_2, 24 x 12, Neumann."""
    return _kks_config(
        dims=2, init_case="CASE_2", domain=(23.0e-9, 11.0e-9), n_steps=N_STEPS, bc="neumann"
    )


def _config_02a() -> dict:
    """Shrunk demo 02a: CASE_5, gamma_12 = 3, 30 x 12, Neumann."""
    return _kks_config(
        dims=2,
        init_case="CASE_5",
        domain=(29.0e-9, 11.0e-9),
        n_steps=N_STEPS,
        bc="neumann",
        ie12=3.0,
    )


# --------------------------------------------------------------------------- #
# Subprocess plumbing.
# --------------------------------------------------------------------------- #
_PREAMBLE = textwrap.dedent(
    """
    import json
    import os
    import sys
    from pathlib import Path

    import numpy as np
    import taichi as ti
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    for _p in json.loads(os.environ["GP_SRCS"]):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    from tipf.grid import grid_2D

    cfg = json.loads(os.environ["GP_CFG"])
    cfg["physical_domain"] = tuple(cfg["physical_domain"])

    def _new_model():
        from tipf.bcs.runtime import BoundaryPlan
        from tipf.bcs.schema import BCConfig, FieldBCConfig
        from tipf.Models.kks import KKSModel
        from tipf.Models.registry import BoundaryFieldSpec
        folder = os.environ["GP_OUTDIR"]
        os.makedirs(folder, exist_ok=True)
        if not folder.endswith(os.sep):
            folder = folder + os.sep
        grid = grid_2D(cfg)
        specs = (BoundaryFieldSpec("phis", 3), BoundaryFieldSpec("c", 1))
        plan = BoundaryPlan.compile(
            BCConfig(fields={s.name: FieldBCConfig.uniform("neumann", 2) for s in specs}),
            specs, grid, ti.f64,
        )
        return KKSModel(cfg, grid, folder, dtype=ti.f64, boundary_plan=plan)

    def _step(sim):
        sim.compute_primary_terms(); ti.sync()
        sim.compute_phi_rate();      ti.sync()
        sim.advance_phi();           ti.sync()
        sim.compute_c();             ti.sync()
    """
)


def _base_env(cfg: dict, outdir: Path) -> dict[str, str]:
    return {
        **os.environ,
        "GP_CFG": json.dumps(cfg),
        "GP_SRCS": json.dumps(_SRC_PATHS),
        "GP_OUTDIR": str(outdir),
    }


def _run(worker_body: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        [sys.executable, "-c", _PREAMBLE + textwrap.dedent(worker_body)],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(f"worker failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc


def _parse_result(proc: subprocess.CompletedProcess) -> dict:
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT:"):
            return json.loads(line[len("RESULT:") :])
    raise AssertionError(f"no RESULT line in worker stdout:\n{proc.stdout}")


# --------------------------------------------------------------------------- #
# Module-scoped probe: build the model ONCE, evaluate every protocol method,
# and return the numbers for the reference-value tests to assert on.
# --------------------------------------------------------------------------- #
_UNIT_WORKER = """
    from tipf.Models.contracts import MultiphaseNonConservedPF, ConcentrationCouplingMixin
    m = _new_model()
    T = 900.0

    is_pf = bool(isinstance(m, MultiphaseNonConservedPF))
    is_ccm = bool(isinstance(m, ConcentrationCouplingMixin))

    c_eq = np.asarray(m.equilibrium_concentration(T)).reshape(3, 1)
    R = float(m.R); Vm = float(m.Vm)
    omega = np.asarray(m.multiphase_fun.omega_ij.to_numpy()).reshape(3, 3)

    # free_energy inputs: valid simplex phis, positive c_i in (0, 1).
    phis = np.array([0.2, 0.3, 0.5])
    c_i = c_eq.copy()
    c_i[0, 0] -= 0.001
    c_i[1, 0] -= 0.001
    c_i[2, 0] += 0.002
    fe = float(m.free_energy(phis, c_i, T))

    # driving_force matrix (antisymmetry / finiteness / zero diagonal).
    df = np.asarray(m.driving_force(phis, c_i, T)).reshape(3, 3)

    # partition_concentrations on an equilibrium-consistent mixture c.
    seed_solid = float(c_eq[0, 0]) - 0.001
    seed_liq = float(c_eq[2, 0]) + 0.002
    p_part = np.array([0.25, 0.25, 0.5])
    c_avg = (seed_liq - seed_solid) * p_part[2] + seed_solid
    part = np.asarray(m.partition_concentrations(p_part, np.array([c_avg]), T)).reshape(3, 1)

    print("RESULT:" + json.dumps({
        "is_pf": is_pf, "is_ccm": is_ccm,
        "R": R, "Vm": Vm, "omega": omega.tolist(),
        "c_eq": c_eq.ravel().tolist(),
        "phis": phis.tolist(), "c_i": c_i.ravel().tolist(), "fe": fe,
        "df": df.tolist(),
        "p_part": p_part.tolist(), "c_avg": float(c_avg), "part": part.ravel().tolist(),
        "tol_res": float(cfg["Newton_res_tolarence"]),
    }))
"""


@pytest.fixture(scope="module")
def unit_probe(tmp_path_factory) -> dict:
    outdir = tmp_path_factory.mktemp("kks_decomposition_probe")
    proc = _run(_UNIT_WORKER, _base_env(_config_01a(), outdir))
    return _parse_result(proc)


class TestKKSModelReferences:
    """Protocol reference values and the 2-D Neumann golden trajectories."""

    def test_protocol_free_energy_reference_value(self, unit_probe):
        """KKSModel satisfies both protocols at runtime and its per-cell
        free energy matches an independent numpy re-derivation of the KKS
        chemical + multi-obstacle density (zero gradient) built from the
        model's own dimensionless constants."""
        assert unit_probe["is_pf"], "KKSModel must satisfy MultiphaseNonConservedPF"
        assert unit_probe["is_ccm"], "KKSModel must satisfy ConcentrationCouplingMixin"

        R = unit_probe["R"]
        Vm = unit_probe["Vm"]
        omega = np.array(unit_probe["omega"])
        c_eq = np.array(unit_probe["c_eq"])
        phis = np.array(unit_probe["phis"])
        c_i = np.array(unit_probe["c_i"])
        T = 900.0
        lg = np.log

        # Independent reference: F_alpha (dilute-solution chemical energy) plus
        # the pairwise multi-obstacle barrier; gradient term is zero.
        F = np.empty(3)
        for a in (0, 1):
            F[a] = (
                R
                * T
                * (
                    c_i[a] * lg(c_i[a])
                    + c_i[a] * lg(c_eq[2] / c_eq[a])
                    + (1 - c_i[a]) * lg((1 - c_eq[2]) / (1 - c_eq[a]))
                    + (1 - c_i[a]) * lg(1 - c_i[a])
                )
                / Vm
            )
        F[2] = R * T * (c_i[2] * lg(c_i[2]) + (1 - c_i[2]) * lg(1 - c_i[2])) / Vm
        f_chem = float((phis * F).sum())
        f_ob = (
            omega[0, 1] * phis[0] * phis[1]
            + omega[0, 2] * phis[0] * phis[2]
            + omega[1, 2] * phis[1] * phis[2]
        )
        ref = f_chem + f_ob

        assert np.isfinite(unit_probe["fe"])
        np.testing.assert_allclose(
            unit_probe["fe"],
            ref,
            rtol=1e-10,
            atol=0,
            err_msg="free_energy wrapper disagrees with independent KKS reference",
        )

    def test_protocol_driving_force_reference_value(self, unit_probe):
        """The driving-force matrix is finite, has a zero diagonal, and is
        exactly antisymmetric ``F(a, b) = -F(b, a)`` on realistic c_i."""
        df = np.array(unit_probe["df"])
        assert df.shape == (3, 3)
        assert np.isfinite(df).all(), "driving_force must be finite on realistic c_i"
        np.testing.assert_allclose(
            np.diag(df), 0.0, atol=1e-12, err_msg="driving_force diagonal must be zero"
        )
        np.testing.assert_allclose(
            df,
            -df.T,
            rtol=0,
            atol=1e-12,
            err_msg="driving_force must be antisymmetric F(a,b) = -F(b,a)",
        )
        # Non-trivial: at least one off-diagonal pair is meaningfully nonzero.
        assert np.abs(df).max() > 0.0

    def test_protocol_partition_concentrations_reference_value(self, unit_probe):
        """Partitioned concentrations satisfy the KKS mixture rule
        ``sum(phi*c_i) ~ c_avg`` (residual below tol_res), stay physical in
        (0, 1), and the phase-field simplex constraint holds."""
        phis = np.array(unit_probe["p_part"])
        part = np.array(unit_probe["part"])
        c_avg = unit_probe["c_avg"]
        tol_res = unit_probe["tol_res"]

        assert np.isfinite(part).all(), "partition Newton must converge (no NaN/Inf)"
        assert ((part > 0.0) & (part < 1.0)).all(), "partitioned c_i must stay in (0, 1)"
        np.testing.assert_allclose(phis.sum(), 1.0, atol=1e-12)
        mixture = float((phis * part.ravel()).sum())
        assert abs(mixture - c_avg) < tol_res, (
            f"mixture-rule residual {abs(mixture - c_avg):.3e} exceeds tol_res {tol_res:.1e}"
        )

    def test_regression_shrunk_01a_golden_trajectory(self, tmp_path):
        """The shrunk-01a (CASE_2, 24x12, Neumann) 8-step trajectory matches
        the committed golden: phis and c within rtol=1e-10 plus GOLDEN_ATOL."""
        self._assert_golden(_config_01a(), GOLDEN_01A, tmp_path, "01a")

    def test_regression_shrunk_02a_golden_trajectory(self, tmp_path):
        """The shrunk-02a (CASE_5, gamma_12=3, 30x12, Neumann) 8-step
        trajectory matches the committed golden: phis and c within rtol=1e-10
        plus GOLDEN_ATOL."""
        self._assert_golden(_config_02a(), GOLDEN_02A, tmp_path, "02a")

    # ------------------------------------------------------------------ #
    # Helpers.
    # ------------------------------------------------------------------ #
    def _assert_golden(self, cfg: dict, golden: Path, tmp_path: Path, tag: str) -> None:
        assert golden.exists(), (
            f"golden {golden.name} missing -- regenerate via `python {CAPTURE_SCRIPT}`"
        )
        out_npz = tmp_path / f"kks_{tag}_run.npz"
        env = _base_env(cfg, tmp_path / f"run_{tag}")
        env["GP_OUT_NPZ"] = str(out_npz)
        worker = """
            sim = _new_model()
            for _ in range(int(os.environ["GP_NSTEPS"])):
                _step(sim)
            np.savez(os.environ["GP_OUT_NPZ"], phis=sim.phis.to_numpy(), c=sim.c.to_numpy())
            print("RESULT:" + json.dumps({"ok": True}))
        """
        env["GP_NSTEPS"] = str(N_STEPS)
        _run(worker, env)
        base = np.load(golden)
        result = np.load(out_npz)
        np.testing.assert_allclose(
            result["phis"],
            base["phis"],
            rtol=1e-10,
            atol=GOLDEN_ATOL,
            err_msg=f"phis drift vs {tag} golden",
        )
        np.testing.assert_allclose(
            result["c"],
            base["c"],
            rtol=1e-10,
            atol=GOLDEN_ATOL,
            err_msg=f"c drift vs {tag} golden",
        )


@pytest.mark.regression
@pytest.mark.taichi
def test_negative_ulp_phase_fraction_step_is_finite(tmp_path, skip_if_no_taichi) -> None:
    """A -1e-17 phase fraction (the CUDA CASE_5 closure residue) gives a finite step.

    The KKS pair weights ``sqrt(phi_a * phi_b)`` in ``prefactor`` and ``Antitrapping``
    returned NaN for a negative product; they clamp it at 0. The initializer clamp is
    bypassed here by writing the residue after construction.
    """
    model = _build_model(_config_02a(), tmp_path, "neg_ulp")
    phis = model.phis.to_numpy()
    saturated = phis[..., 2] < 1.0e-12
    assert saturated.any(), "CASE_5 must have cells with no phase-2 fraction"
    phis[..., 2] = np.where(saturated, -1.0e-17, phis[..., 2])
    model.phis.from_numpy(phis)

    _, max_jat, _ = _drive_and_audit(model, 1)
    assert np.isfinite(max_jat)
    assert np.all(np.isfinite(model.phis.to_numpy()))
    assert np.all(np.isfinite(model.c.to_numpy()))
