"""Demo 24 standalone cohesive interface: schema, traction-separation response and harvest.

The demo validates as a cohesive-only material, its mode-I law peaks at
sigma_n, softens to zero and dissipates G_Ic, bulk blocks on a cohesive
material are rejected, the demo config runs end to end through
UnifiedSimManager, and the demo harvester classifies it.
"""

from __future__ import annotations

import gc
import os

import numpy as np
import pytest
import taichi as ti
import yaml
from pydantic import ValidationError

from ticonstit.Cohesive import CohesiveLaw
from tifem.capabilities.authoring_data.demo_harvest import HarvestedDemo, harvest_demos
from tifem.capabilities.authoring_data.source_inventory import find_repo_root
from tifem.Elements.CohesiveInterface import CohesiveInterface
from tifem.Ref_elements.face_elements import FaceQuad4
from tifem.Sim_managers.config.schema import MaterialConfig, SimConfig

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

DEMO_DIR = "24_cohesive_interface"

# Valid bilinear triangle (delta_nf > delta_n0); used only for the schema-rejection cases.
_COHESIVE_PARAMS = {
    "sigma_n": 30.0e6,
    "sigma_s": 60.0e6,
    "G_Ic": 280.0,
    "G_IIc": 800.0,
    "K_n": 1.0e14,
    "K_s": 1.0e14,
}


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def ti_scope():
    """Fresh f64 CPU runtime; teardown re-inits so later tests find a live one."""
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)


def _load_demo_config() -> SimConfig:
    """Load + validate the demo ``config.yaml`` against ``SimConfig``."""
    cfg_path = find_repo_root() / "examples" / "fem" / "demos" / DEMO_DIR / "config.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return SimConfig(**raw)


def _standalone_cohesive_material(cfg: SimConfig):
    """Return the single material that carries a STANDALONE ``Cohesive`` block."""
    cohesive_mats = [m for m in cfg.materials if m.Cohesive is not None]
    assert len(cohesive_mats) == 1, (
        f"demo must carry exactly one Cohesive material; got {len(cohesive_mats)}"
    )
    return cohesive_mats[0]


def _cohesive_patch_area(coh: CohesiveInterface, position) -> float:
    """Reference area of the cohesive patch (sum of GP tributary areas at U=0)."""
    X = position.to_numpy()
    conn = coh.connectivity.to_numpy()
    dN = coh.dN_qp.to_numpy()  # (nGP, nface, 2)
    w = coh.gp_w.to_numpy()  # (nGP,)
    nface = coh.nface
    area = 0.0
    for e in range(conn.shape[0]):
        for gp in range(coh.nGP):
            g1 = np.zeros(3)
            g2 = np.zeros(3)
            for k in range(nface):
                nb = conn[e, k]
                nt = conn[e, nface + k]
                xm = 0.5 * (X[nb] + X[nt])  # reference midsurface (U = 0 here)
                g1 += dN[gp, k, 0] * xm
                g2 += dN[gp, k, 1] * xm
            area += w[gp] * np.linalg.norm(np.cross(g1, g2))
    return float(area)


def _drive_mode_i(cohesive_cfg, quadrature: str, n_steps: int = 600):
    """Open one unit-area cohesive quad4 in mode I past delta_nf on the demo's law.

    Returns the openings, the normal reaction per step, the patch area and the
    dissipated energy per unit area.
    """
    p = {
        "sigma_n": cohesive_cfg.sigma_n,
        "sigma_s": cohesive_cfg.sigma_s,
        "G_Ic": cohesive_cfg.G_Ic,
        "G_IIc": cohesive_cfg.G_IIc,
        "K_n": cohesive_cfg.K_n,
        "K_s": cohesive_cfg.K_s,
        "bk_eta": cohesive_cfg.bk_eta,
        "eta_visc": cohesive_cfg.eta_visc,
    }
    law = CohesiveLaw(params=p, law_kind=cohesive_cfg.law)
    face = FaceQuad4(rule=quadrature)
    coh = CohesiveInterface(n_elements=1, face=face, law=law)

    # Single quad4 interface element: bottom face (nodes 0-3) and a coincident
    # top face (nodes 4-7) over the unit square, paired so delta = x_top - x_bot.
    unit_square = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    X = np.vstack([unit_square, unit_square]).astype(np.float64)
    conn = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)
    coh.set_connectivity(conn)

    position = ti.Vector.field(3, dtype=ti.f64, shape=8)
    disp = ti.Vector.field(3, dtype=ti.f64, shape=8)
    force = ti.Vector.field(3, dtype=ti.f64, shape=8)
    position.from_numpy(X)

    area = _cohesive_patch_area(coh, position)
    top = np.array([4, 5, 6, 7])

    # Fresh irreversible history; a monotone displacement-controlled ramp treats
    # every evaluation as an accepted state (commit=True default), so the
    # committed max-opening grows with the ramp — the "direct driver" contract.
    coh.max_delta.fill(0.0)
    coh.damage.fill(0.0)

    delta_nf = 2.0 * p["G_Ic"] / p["sigma_n"]
    d_end = 1.5 * delta_nf  # past delta_nf: interface fully fails (T_n -> 0)

    openings = np.linspace(0.0, d_end, n_steps + 1)
    fn_hist = np.zeros(n_steps + 1)
    work = 0.0
    u_prev = np.zeros((8, 3))
    f_prev = np.zeros((8, 3))
    for i, dn in enumerate(openings):
        u = np.zeros((8, 3))
        u[top, 2] = dn
        disp.from_numpy(u)
        force.fill(0.0)
        coh.Calc_Inner_Force_Cohesive(position, disp, force, 0.0)
        f_now = force.to_numpy()
        assert np.all(np.isfinite(f_now)), f"cohesive force not finite at step {i}"
        fn_hist[i] = abs(float(f_now[top, 2].sum()))
        du = u - u_prev
        # Trapezoidal traction-separation work ∫ f·dδ over the opened face nodes.
        work += 0.5 * abs(float(((f_now + f_prev)[top] * du[top]).sum()))
        u_prev, f_prev = u, f_now

    return openings, fn_hist, area, work / area


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestDemoCohesiveInterface:
    def test_cohesive_demo_validates_as_standalone_cohesive_material(self):
        cfg = _load_demo_config()

        mat = _standalone_cohesive_material(cfg)
        # Standalone: the cohesive material carries NO bulk constitutive block.
        assert mat.Elastic is None
        assert mat.Plastic is None
        assert mat.EOS is None
        assert mat.HyperElastic is None
        assert mat.GTN is None

        # And the cohesive-law parameters are physical: strengths / energies /
        # penalties strictly positive, and a VALID bilinear triangle — the final
        # separation delta_nf = 2 G_Ic/sigma_n must exceed the onset
        # delta_n0 = sigma_n/K_n (equivalently K_n > sigma_n^2/(2 G_Ic)), else the
        # triangle inverts and the traction is identically zero.
        c = mat.Cohesive
        assert c.law in ("bilinear", "bk")
        for v in (c.sigma_n, c.sigma_s, c.G_Ic, c.G_IIc, c.K_n, c.K_s):
            assert v > 0.0
        delta_n0 = c.sigma_n / c.K_n
        delta_nf = 2.0 * c.G_Ic / c.sigma_n
        assert delta_nf > delta_n0, (
            f"invalid cohesive triangle: delta_nf={delta_nf:.3e} <= "
            f"delta_n0={delta_n0:.3e} (K_n too soft)"
        )

        # The mesh wires a cohesive block (the interface is a real face block).
        assert cfg.mesh.cohesive_block is not None

    def test_traction_separation_activates_and_stays_physical(self):
        cfg = _load_demo_config()
        c = _standalone_cohesive_material(cfg).Cohesive
        quadrature = cfg.mesh.cohesive_quadrature or "newton_cotes"

        _openings, fn_hist, area, dissipation = _drive_mode_i(c, quadrature)

        # Stays physical: every reaction is finite (NaN/Inf guard) and the unit
        # patch really is unit area (so reaction/area is a traction in Pa).
        assert np.all(np.isfinite(fn_hist))
        assert area == pytest.approx(1.0, rel=1e-10)

        traction = fn_hist / area  # nodal normal reaction magnitude per unit area
        peak = float(traction.max())

        # Activates: the traction rises from ~0 at zero opening and reaches the
        # mode-I interface strength sigma_n (within a discrete-sampling band).
        assert fn_hist[0] == pytest.approx(0.0, abs=1e-6 * c.sigma_n)
        assert 0.85 * c.sigma_n <= peak <= 1.10 * c.sigma_n, (
            f"peak traction {peak:.3e} did not reach sigma_n={c.sigma_n:.3e}"
        )

        # Softens: past the final separation the interface has fully failed, so
        # the traction collapses back toward zero (a clear post-peak drop).
        assert traction[-1] < 0.02 * c.sigma_n
        assert traction[-1] < 0.1 * peak

        # Dissipates the mode-I fracture energy G_Ic (the softening-triangle area
        # 0.5 sigma_n delta_nf), integrated genuinely through the law.
        assert dissipation == pytest.approx(c.G_Ic, rel=1.5e-2)

    def test_incompatible_bulk_blocks_rejected_by_schema(self):
        # Positive control: a standalone cohesive material validates.
        MaterialConfig.model_validate(
            {"id": 1, "regions": [1], "type": "Cohesive", "Cohesive": _COHESIVE_PARAMS}
        )

        # Incompatible bulk Elastic block on the same material -> rejected.
        with pytest.raises(ValidationError, match="standalone"):
            MaterialConfig.model_validate(
                {
                    "id": 1,
                    "regions": [1],
                    "type": "Cohesive",
                    "Cohesive": _COHESIVE_PARAMS,
                    "Elastic": {"E": 200.0e9, "nu": 0.3, "rho": 7850.0},
                }
            )

    def test_demo_runs_end_to_end_through_unified_manager(self, tmp_path):
        """The demo config builds a UnifiedSimManager and its pre-onset ramp completes.

        The law-level tests above never construct the manager; the cohesive block sits in
        ``mesh.El_dict`` with ``global_offset=None`` and once crashed ``_populate_mesh_fields``.
        """
        from tifem.Sim_managers.factories.mesh_factory import MeshFactory
        from tifem.Sim_managers.unified_manager import UnifiedSimManager

        demo = find_repo_root() / "examples" / "fem" / "demos" / DEMO_DIR
        raw = yaml.safe_load((demo / "config.yaml").read_text(encoding="utf-8"))
        raw["mesh"]["file"] = str(demo / raw["mesh"]["file"])
        out_dir = tmp_path / "out"
        raw["output"]["directory"] = str(out_dir)
        cfg = SimConfig(**raw)

        mesh = MeshFactory.create(cfg)
        assert mesh.El_dict[cfg.mesh.cohesive_block]["global_offset"] is None

        manager = UnifiedSimManager(config=cfg)
        # ICON carries only the bulk HEX8 connectivity, never the cohesive pairing.
        np.testing.assert_array_equal(
            manager.ICON.to_numpy(), mesh.El_dict["hexahedron"]["connectivity"]
        )
        manager.run()

        n_steps = cfg.solver.time.n_steps
        last = out_dir / f"step_{n_steps - 1:06d}" / "displacement.bin"
        assert last.exists(), (
            f"final step output missing: {sorted(p.name for p in out_dir.iterdir())}"
        )
        u = np.fromfile(last, dtype="<f4").reshape(-1, 3)
        x0 = np.fromfile(out_dir / "X0.bin", dtype="<f4").reshape(-1, 3)
        assert np.all(np.isfinite(u))
        uz_top = u[np.isclose(x0[:, 2], x0[:, 2].max()), 2]
        assert uz_top == pytest.approx(1.0e-4, rel=1e-5)
        # Pre-onset: the interface opening (coincident z=0 node pairs) is positive and below
        # delta_n0 = sigma_n / K_n.
        c = _standalone_cohesive_material(cfg).Cohesive
        mid = np.isclose(x0[:, 2], 0.0)
        opening = u[mid, 2].max() - u[mid, 2].min()
        assert 0.0 < opening < c.sigma_n / c.K_n

    def test_harvester_discovers_and_classifies_demo(self):
        result = harvest_demos(find_repo_root())

        # Discovered (never silently dropped) and harvested cleanly (validates).
        assert DEMO_DIR in result.demo_names()
        assert not any(f.demo == DEMO_DIR for f in result.failures), (
            "cohesive demo failed to harvest: "
            f"{[f.reason for f in result.failures if f.demo == DEMO_DIR]}"
        )

        records = result.for_demo(DEMO_DIR)
        assert records, "no harvested record for the cohesive demo"
        top = next((h for h in records if h.config_path.name == "config.yaml"), records[0])
        assert isinstance(top, HarvestedDemo)
        assert top.evidence.slug == "demo_backed"

        # Traits classify the STANDALONE cohesive material: exactly one material's
        # block set is ("Cohesive",) — carrying no bulk constitutive block.
        assert ("Cohesive",) in top.traits.material_blocks
        assert "Cohesive" in top.traits.material_types
