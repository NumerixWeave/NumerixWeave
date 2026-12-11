"""Mechanics-only SimDataBridge and its UnifiedSimManager wiring.

Constructor + FieldsBuilder lifecycle ordering, mech_step, field_provider and
the damage_full scatter; UnifiedSimManager building a bridge unless an
override callable is supplied; the frozen-damage linear mechanics fast path;
and one frozen-history Newton re-equilibration on the composite route.
"""

from __future__ import annotations

import hashlib

import combo_builders
import numpy as np
import pytest
import taichi as ti

from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    CompositeBoxelInterfaceConfig,
    MaterialConfig,
    MechanicalSolverConfig,
    SimConfig,
)
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import (
    MaterialFactory,
    generate_composite_boxel_runtime_configs,
)
from tifft.Sim_managers.factories.solver_factory import SolverBundle, SolverFactory
from tifft.Sim_managers.unified_manager import (
    UnifiedSimManager,
    _has_override_callables,
)
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tifft.SimManager.SimData import _compact_field_size
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    assemble_composite_boxel_bundle,
)
from tisolvers.utils.layout import Layout

# The lifecycle-assertion test bypasses ``SimDataBridge.__init__`` via
# ``object.__new__`` and seeds internal state by hand, so it needs the raw
# inputs; every other test routes through the shared bridge builders.
_DIMS = (4, 4, 4)
_DX = 1.0 / _DIMS[0]


def _make_grid() -> GridMetadata:
    return GridMetadata(
        dims=_DIMS,
        spacing=(_DX, _DX, _DX),
        periodic=True,
    )


def _make_single_elastic_inputs(*, nonlinear_mode: str = "auto") -> tuple:
    """Return (grid, materials_dict, material_configs, phases, gops, bundle, cfg)."""
    grid = _make_grid()
    cfg_K = 17.3e3
    cfg_G = 8.0e3
    material_configs = [
        MaterialConfig(
            id=0,
            type="Elastic",
            Elastic=BulkShearElasticParams(K=cfg_K, G=cfg_G),
        )
    ]
    materials = MaterialFactory.create(material_configs, ti_type=ti.f64)
    phases = np.zeros(_DIMS, dtype=np.int32)
    gops = GOps(_DIMS, 1, _DX, freq="Standard", ndim=3, default_fp=ti.f64)
    mech_cfg = MechanicalSolverConfig(
        type="implicit_stag",
        nonlinear_mode=nonlinear_mode,
        linear_solver="cg",
        preconditioner="none",
        rtol=1e-6,
        maxiter=200,
    )
    layout = Layout(ndim=3, dims=_DIMS, kind="matrix", mat_dim=3)
    bundle: SolverBundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    return grid, materials, material_configs, phases, gops, bundle, mech_cfg


def _make_bridge(
    *,
    damage_enabled: bool = False,
    output_field_names: list[str] | None = None,
    nonlinear_mode: str = "auto",
) -> SimDataBridge:
    """Build a 4³ single-elastic SimDataBridge."""
    grid, materials, mat_cfgs, phases, gops, bundle, mech_cfg = _make_single_elastic_inputs(
        nonlinear_mode=nonlinear_mode
    )
    return SimDataBridge(
        grid=grid,
        materials=materials,
        material_configs=mat_cfgs,
        microstructure_phases=phases,
        gops=gops,
        mech_solver_bundle=bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=damage_enabled,
        sim_name="bridge_mech",
        output_folder="/tmp/tifft_test_output_bridge_mech",
        loading_fn=lambda step_idx: np.eye(3) * 0.0,
        output_field_names=output_field_names,
    )


class TestSimDataBridgeMechanics:
    """
    Mechanics-only SimDataBridge:

      - constructor enforces FieldsBuilder lifecycle steps 1→4 in order
      - mech_step on a 4³ × 1 step single-elastic config converges
      - field_provider returns live ti.fields (identity stable across calls)
      - damage_full scatter populates correctly (compact → full lattice)
      - PFF builders refuse a bridge without PFF domains
    """

    def test_bridge_lifecycle_assertion_out_of_order(self):
        """
        SimDataBridge raises RuntimeError when any of the four
        lifecycle steps is reached out of order.

        The bridge's constructor walks the steps in order; we exercise
        the out-of-order path by instantiating a partially-initialised
        bridge via ``object.__new__`` and calling the private step
        helpers in the wrong sequence (step 3 before step 2). The
        defensive assertion at the head of each helper raises
        RuntimeError naming the predecessor step.
        """
        # Build ALL inputs (so step 1 / 2 are buildable, just not in the
        # bridge instance under test) — this isolates the bridge-internal
        # ordering check from any input-validation noise.
        grid, materials, mat_cfgs, phases, gops, bundle, mech_cfg = _make_single_elastic_inputs()
        # Bypass __init__ and set the minimal internal state the step
        # helpers need to inspect; do NOT flip _step1_done / _step2_done.
        bridge = object.__new__(SimDataBridge)
        bridge._grid = grid
        bridge._materials = dict(materials)
        bridge._material_configs = list(mat_cfgs)
        bridge._microstructure_phases = phases
        bridge._gops = gops
        bridge._mech_solver_bundle = bundle
        bridge._fft_backend = None
        bridge._ti_type = ti.f64
        bridge._mech_solver_cfg = mech_cfg
        bridge._damage_enabled = False
        bridge._formulation = "small_strain"
        bridge._composite_bundle = None
        bridge._composite_pf_cfg = None
        bridge._composite_pf_model = None
        bridge._composite_interface = None
        bridge._local_czm_geometry = None
        # Mirrors the SimDataBridge.__init__ defaults: step 1's unconditional
        # attach_yarn_cohesive_fields call reads them even on a deck with no
        # composite bundle. Any new bridge field read by a _build_step_* helper
        # has to be added here too.
        bridge._a1_latch = "live"
        bridge._snapback_fence = "reject"
        bridge._cohesive_phase_mass = "reduced"
        bridge._sim_name = "bridge_lifecycle"
        bridge._output_folder = "/tmp/tifft_test_output_bridge_mech"
        bridge._loading_fn = None
        bridge._output_field_names = ["stress"]
        bridge._step1_done = False
        bridge._step2_done = False
        bridge._step3_done = False
        bridge._step4_done = False
        bridge._dm = None
        bridge._sim_data = None
        bridge._sim_manager = None
        bridge._damage_full = None
        bridge._damage_prev = None
        bridge._bridge_snode = None

        # Step 2 before step 1 → RuntimeError with predecessor reference.
        with pytest.raises(RuntimeError, match=r"step 2.*step 1"):
            bridge._build_step_2_dof_maps()

        # Step 3 before step 2 → RuntimeError with predecessor reference.
        # Run step 1 first so the failure isolates step 2 → step 3.
        bridge._build_step_1_domain_manager()
        assert bridge._step1_done is True
        with pytest.raises(RuntimeError, match=r"step 3.*step 2"):
            bridge._build_step_3_sim_data()

        # Step 4 before step 3 → RuntimeError. Step 2 is now allowed.
        bridge._build_step_2_dof_maps()
        assert bridge._step2_done is True
        with pytest.raises(RuntimeError, match=r"step 4.*step 3"):
            bridge._build_step_4_sim_manager()

        # Bridge-fields stage before step 4 → RuntimeError.
        with pytest.raises(RuntimeError, match=r"bridge-fields.*step 4"):
            bridge._build_bridge_fields()

    def test_bridge_mech_step_single_elastic_4cubed(self):
        """
        bridge.mech_step on a 4³ × 1 step single-elastic config
        auto-selects the one-solve linear route and reports a true residual
        below its normalized tolerance.

        Exercises the **production CG path** end-to-end: the bridge's
        post-step-4 ``_install_mech_lhs_adapter`` replaces
        ``sd.Mech_LHS`` with the two-arg ``(y, x)`` adapter so that
        SimManager's per-step ``set_operator(sd.Mech_LHS)`` registers a
        callable matching the tisolvers contract. Single-material
        homogeneous elastic with a uniform applied strain converges in
        one Newton iteration because the Green operator is a projector
        on the affine field and the inner CG returns the exact
        correction in finite arithmetic.
        """
        bridge = _make_bridge(damage_enabled=False)
        # Do NOT clobber the solver: the bridge's adapter makes the
        # production CG path safe.
        assert bridge.sim_manager.solver is not None, (
            "Test contract: the bridge must register a real CG solver for this test."
        )

        eps = np.zeros((3, 3), dtype=np.float64)
        eps[0, 0] = 0.001
        result = bridge.mech_step(0, eps, 1.0)

        assert result["converged"] is True, (
            f"mech_step did not converge on a homogeneous 4³ elastic smoke config. result={result}"
        )
        assert result["mechanical_mode"] == "linear"
        assert result["newton_iterations"] == 0
        assert result["operator_applications"] >= 1
        assert result["final_true_residual"] <= result["residual_threshold"]
        assert result["residual_reference_scale"] > 0.0
        assert result["residual_reference_source"] == "stress_l2"
        assert result["residual_threshold"] >= (
            bridge._mech_solver_cfg.rtol * result["residual_reference_scale"]
        )
        # Residual must be below the Newton tolerance band. On a
        # homogeneous elastic problem CG returns the exact correction in
        # one iter so the reported residual is the second-iter ‖δε‖,
        # which should be at most tol_newton * ‖ε‖ scaled by the
        # number of voxels (the kernel sums squared corrections over
        # the full lattice).
        eps_norm = float(np.linalg.norm(eps))
        assert result["residual"] < 1e-3 * eps_norm + 1e-6, (
            f"residual {result['residual']:.3e} exceeds tol band for eps of norm {eps_norm:.3e}."
        )
        assert result["applied_strain_norm"] == pytest.approx(eps_norm)

    def test_mech_lhs_adapter_registered_post_construction(self):
        """
        The bridge installs its two-arg ``_A_apply``-shaped
        adapter on ``sd.Mech_LHS`` immediately after step 4, and that
        the legacy one-arg implementation is preserved as
        ``sd._legacy_mech_lhs`` for diagnostics / PF reuse.

        The adapter must NOT be the same object as the original method,
        and a single ``(y, x)`` invocation must populate ``y`` with the
        result of the legacy ``Mech_LHS(x) → sd.res1`` pipeline. We
        check the populated ``y`` against the torch ``sd.res1`` to
        confirm the copy kernel reproduced the workspace exactly.
        """
        bridge = _make_bridge(damage_enabled=False)
        sd = bridge.sim_data

        # Adapter installed; legacy preserved.
        assert hasattr(sd, "_legacy_mech_lhs"), (
            "Bridge should preserve the legacy Mech_LHS as sd._legacy_mech_lhs for diagnostics."
        )
        assert sd.Mech_LHS is not sd._legacy_mech_lhs, (
            "Bridge should replace sd.Mech_LHS with the two-arg adapter."
        )

        # Build solver-shaped (y, x) fields via a private FieldsBuilder.
        builder = ti.FieldsBuilder()
        x_field = ti.Matrix.field(3, 3, ti.f64)
        y_field = ti.Matrix.field(3, 3, ti.f64)
        builder.dense(ti.ijk, _DIMS).place(x_field, y_field)
        snode = builder.finalize()
        try:
            # Seed x[I][0, 0] = 1e-3 via from_numpy to avoid defining a
            # @ti.kernel inside the test (pytest's assertion rewriter
            # can hide nested-function source from Taichi's
            # extract_arguments and trip the same template-annotation
            # error that bit the bridge-side adapter).
            x_np = np.zeros((*_DIMS, 3, 3), dtype=np.float64)
            x_np[..., 0, 0] = 1.0e-3
            x_field.from_numpy(x_np)
            y_field.fill(0.0)
            ti.sync()

            # Run the adapter directly through the patched attribute.
            sd.Mech_LHS(y_field, x_field)
            ti.sync()

            y_np = y_field.to_numpy()
            res1_np = sd.res1.detach().cpu().numpy()
            assert np.allclose(y_np, res1_np, atol=1e-12), (
                "Adapter copy kernel did not reproduce sd.res1 exactly: "
                f"max|diff|={np.max(np.abs(y_np - res1_np)):.3e}"
            )
        finally:
            snode.destroy()

    def test_mech_step_zero_strain_short_circuit(self, make_single_material_bridge):
        """
        bridge.mech_step with an exactly-zero strain increment
        hits the SimManager.step short-circuit
        (``strain_inc_norm < 1e-30``) and returns converged=True with
        Newton iteration count 0 and residual 0.0 — the diagnostics
        path the bridge guards with ``getattr(..., 0)`` defaults.

        The applied_strain_norm reported by mech_step should also be
        exactly 0.0 (no rounding tolerance — np.linalg.norm of a zero
        matrix is exact).

        Driven through the canonical ``make_single_material_bridge``
        conftest factory.
        """
        bridge = make_single_material_bridge()
        result = bridge.mech_step(0, np.zeros((3, 3), dtype=np.float64), 1.0)

        assert result["converged"] is True, "Zero-strain short-circuit must report converged=True."
        assert result["newton_iterations"] == 0, (
            f"Zero-strain short-circuit must report newton_iterations=0; "
            f"got {result['newton_iterations']}."
        )
        assert result["residual"] == 0.0, (
            f"Zero-strain short-circuit must report residual=0.0; got {result['residual']!r}."
        )
        assert result["applied_strain_norm"] == 0.0, (
            f"Applied strain norm must be exactly 0.0; got {result['applied_strain_norm']!r}."
        )

    def test_bridge_field_provider_identity(self):
        """
        bridge.field_provider returns a dict whose values are
        live ti.fields, and consecutive calls return the same field
        objects (identity, not just equality).
        """
        bridge = _make_bridge(
            damage_enabled=False,
            output_field_names=["stress", "strain", "damage_full"],
        )
        snap_a = bridge.field_provider(0)
        snap_b = bridge.field_provider(0)
        assert set(snap_a.keys()) == {"stress", "strain", "damage_full"}
        for name in snap_a:
            assert snap_a[name] is snap_b[name], (
                f"field_provider returned a different object for {name!r} "
                "across two calls — identity must be stable."
            )
            # Live Taichi field — provides .to_numpy().
            assert hasattr(snap_a[name], "to_numpy"), (
                f"field_provider value for {name!r} is not a Taichi field "
                f"(no .to_numpy method): {type(snap_a[name]).__name__}."
            )

    def test_damage_full_scatter_matches_compact_dof(self):
        """
        damage_full[I] == damage[pff_dof_map.voxel_to_dof[I]]
        when dof >= 0, else 0.0.

        Build a mixed elastic/PFF config so the PFF dof map has both
        sentinel voxels and a non-trivial compact-DOF block. Inject a
        known damage pattern into the compact storage, run the scatter
        kernel, and assert per-voxel correctness.
        """
        # Custom inputs: alternating phases (mat 0 elastic, mat 1 PFF/spall)
        # so half the voxels carry compact DOFs and half are sentinels.
        from tifft.Sim_managers.config.schema import PFModelParams, PFParams

        grid = _make_grid()
        mat_cfgs = [
            MaterialConfig(
                id=0,
                type="Elastic",
                Elastic=BulkShearElasticParams(K=10.0, G=4.0),
            ),
            MaterialConfig(
                id=1,
                type="Elastic",
                Elastic=BulkShearElasticParams(K=11.0, G=5.0),
                PF_model=PFModelParams(
                    pf_type="spall", params=PFParams(Gc=1.0, ell=0.5, xi=1.0, a1=1.0, a2=0.0)
                ),
            ),
        ]
        materials = MaterialFactory.create(mat_cfgs, ti_type=ti.f64)
        phases = np.zeros(_DIMS, dtype=np.int32)
        phases.reshape(-1)[1::2] = 1  # 32 PFF voxels of 64 total
        gops = GOps(_DIMS, 2, _DX, freq="Standard", ndim=3, default_fp=ti.f64)
        mech_cfg = MechanicalSolverConfig(
            type="implicit_stag", linear_solver="cg", rtol=1e-6, maxiter=100
        )
        layout = Layout(ndim=3, dims=_DIMS, kind="matrix", mat_dim=3)
        bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)

        bridge = SimDataBridge(
            grid=grid,
            materials=materials,
            material_configs=mat_cfgs,
            microstructure_phases=phases,
            gops=gops,
            mech_solver_bundle=bundle,
            fft_backend=None,
            ti_type=ti.f64,
            mech_solver_cfg=mech_cfg,
            damage_enabled=False,
            output_field_names=["damage_full"],
        )

        # Compact-DOF damage values: pick something deterministic.
        sd = bridge.sim_data
        dm = bridge.domain_manager
        assert dm.pff_dof_map.ndof == int((phases == 1).sum())
        damage_np = np.linspace(0.1, 0.9, dm.pff_dof_map.ndof, dtype=np.float64)
        sd.damage.from_numpy(damage_np)

        # Run the scatter via field_provider (the production trigger
        # path) — this exercises the bridge's documented contract: the
        # field_provider call refreshes the scatter view before
        # returning the field reference.
        snap = bridge.field_provider(0)
        damage_full_np = snap["damage_full"].to_numpy()

        # Per-voxel reference: read voxel_to_dof.to_numpy and compare.
        dof_np = dm.pff_dof_map.voxel_to_dof.to_numpy()
        for i in range(_DIMS[0]):
            for j in range(_DIMS[1]):
                for k in range(_DIMS[2]):
                    dof = int(dof_np[i, j, k])
                    if dof >= 0:
                        assert damage_full_np[i, j, k] == pytest.approx(damage_np[dof]), (
                            f"damage_full[{i},{j},{k}] = {damage_full_np[i, j, k]} "
                            f"!= damage[dof={dof}] = {damage_np[dof]}"
                        )
                    else:
                        assert damage_full_np[i, j, k] == 0.0, (
                            f"damage_full[{i},{j},{k}] should be 0 for "
                            f"sentinel voxel; got {damage_full_np[i, j, k]}"
                        )

        # Sanity — sentinel-floor sanity for full-elastic rebuild path.
        # damage_prev shape mirrors the compact pff dof allocation
        # (with the _compact_field_size floor).
        assert bridge.damage_prev.shape == (_compact_field_size(dm.pff_dof_map.ndof),)

    def test_pff_builders_reject_non_pff_bridge(self, make_single_material_bridge):
        """
        ``pff_operator_builder`` on a bridge with zero PFF-flagged domains
        raises a clear ``RuntimeError`` rather than silently returning a
        no-op closure, and ``pff_rhs_builder`` returns the zeroed
        ``b_pf``. ``make_single_material_bridge`` builds a
        pure-elastic configuration (no PF_model), so it satisfies the
        precondition for both checks.
        """
        bridge = make_single_material_bridge()
        with pytest.raises(RuntimeError, match=r"no PFF-flagged domains"):
            bridge.pff_operator_builder(None, None, None)
        # ``pff_rhs_builder`` does not raise on a non-PFF bridge — it
        # zeros ``b_pf`` and walks the (empty) PFF domain list. The
        # returned field is the live ``sd.b_pf`` (full-lattice scalar)
        # at zero. Verify both: no exception, and the returned field
        # is the SimData ``b_pf`` reference.
        rhs = bridge.pff_rhs_builder(None, None, None)
        assert rhs is bridge.sim_data.b_pf, (
            "pff_rhs_builder must return SimData.b_pf even on a non-PFF "
            "bridge; got a different field reference."
        )
        import numpy as np

        assert np.all(rhs.to_numpy() == 0.0), (
            "Non-PFF bridge: b_pf must be all zeros after pff_rhs_builder."
        )


def _make_sim_config(out_dir: str, *, damage_enabled: bool = False) -> SimConfig:
    """Build a minimal 4³ SimConfig for the manager-wiring tests.

    Uses ``damage.model='none'`` for the damage_active=False arm and
    ``damage.model='phase_field'`` for the damage_active=True arm so the
    match block in UnifiedSimManager routes correctly.
    """
    if damage_enabled:
        damage_block = {
            "enabled": True,
            "model": "phase_field",
            "coupling": "staggered",
        }
        damage_solver_block = {
            "type": "staggered_iteration",
            "stagger_tol": 1e-6,
            "max_stagger": 5,
            "phi_solver": {"type": "fista", "rtol": 1e-6, "maxiter": 100},
        }
    else:
        damage_block = {"enabled": False, "model": "none"}
        damage_solver_block = None

    solver_block: dict = {
        "time": {"total": 0.5, "n_steps": 1, "dt": 0.5},
        "fft": {"backend": "pytorch"},
        "mechanical": {"linear_solver": "cg", "rtol": 1e-6, "maxiter": 50},
    }
    if damage_solver_block is not None:
        solver_block["damage"] = damage_solver_block

    return SimConfig.model_validate(
        {
            "version": "1.0",
            "name": "bridge_wiring_test",
            "grid": {"dims": (4, 4, 4), "spacing": 0.25, "periodic": True},
            "physics": {
                "mechanics": {"enabled": True, "analysis_type": "quasi_static"},
                "damage": damage_block,
            },
            "materials": [
                {
                    "id": 0,
                    "type": "Elastic",
                    "Elastic": {"K": 17.3e3, "G": 8.0e3},
                },
                {
                    # random_spheres requires nphases >= 2, so material 1 must
                    # be defined to match the phase ids the generator emits.
                    "id": 1,
                    "type": "Elastic",
                    "Elastic": {"K": 20.0e3, "G": 10.0e3},
                },
            ],
            "microstructure": {
                "type": "random_spheres",
                "params": {
                    "nphases": 2,
                    "volume_fraction": 0.10,
                    "r_min": 1.0,
                    "r_max": 2.0,
                    "seed": 42,
                },
            },
            "loading": {
                "control": "strain",
                "components": [
                    {"field": "eps_xx", "value": 0.001},
                    {"field": "eps_yy", "value": 0.0},
                    {"field": "eps_zz", "value": 0.0},
                    {"field": "eps_xy", "value": 0.0},
                    {"field": "eps_yz", "value": 0.0},
                    {"field": "eps_zx", "value": 0.0},
                ],
            },
            "solver": solver_block,
            "output": {
                "directory": out_dir,
                "format": "npz",
                "fields": ["stress", "strain"],
                "frequency": 1,
                "mode": "step_count",
            },
        }
    )


class TestUnifiedManagerBridgeWiring:
    """
    UnifiedSimManager bridge wiring:

      - no override kwargs ⇒ self._bridge is a SimDataBridge (both damage arms)
      - any override callable (e.g. mech_step) ⇒ self._bridge is None
      - _has_override_callables identifies all eleven override hooks
    """

    def test_unified_manager_uses_bridge_when_no_overrides(self, tmp_path):
        """
        UnifiedSimManager(config=cfg, damage.enabled=False) without override
        kwargs constructs a SimDataBridge instance.
        """
        cfg = _make_sim_config(str(tmp_path / "out"), damage_enabled=False)
        mgr = UnifiedSimManager(config=cfg)
        assert isinstance(mgr._bridge, SimDataBridge), (
            "UnifiedSimManager with damage_active=False and no override kwargs "
            f"should set _bridge to a SimDataBridge; got {type(mgr._bridge).__name__}"
        )

    def test_unified_manager_skips_bridge_when_mech_step_overridden(self, tmp_path):
        """
        Passing mech_step=lambda i, e: {...} to UnifiedSimManager
        short-circuits bridge construction (override-via-kwargs always wins),
        so ``mgr._bridge is None``.
        """
        cfg = _make_sim_config(str(tmp_path / "out"), damage_enabled=False)

        def override_mech(step_idx, applied_strain, dt):
            return {
                "converged": True,
                "applied_strain_norm": float(np.linalg.norm(applied_strain)),
                "newton_iterations": 0,
            }

        mgr = UnifiedSimManager(config=cfg, mech_step=override_mech)
        assert mgr._bridge is None, (
            "UnifiedSimManager with mech_step override should skip bridge "
            f"construction; got _bridge={mgr._bridge!r}"
        )

    def test_damage_active_true_path_uses_bridge(self, tmp_path):
        """
        The damage_active=True arm constructs SimDataBridge(damage_enabled=True).
        """
        from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge

        cfg = _make_sim_config(str(tmp_path / "out"), damage_enabled=True)
        mgr = UnifiedSimManager(config=cfg)
        assert mgr._bridge is not None, (
            "damage_active=True without overrides must construct a bridge."
        )
        assert isinstance(mgr._bridge, SimDataBridge), (
            "manager._bridge must be a SimDataBridge instance."
        )
        assert mgr._bridge._damage_enabled is True, (
            "SimDataBridge must have damage_enabled=True when damage.enabled=True in config."
        )

    def test_has_override_callables_recognises_all_eleven_hooks(self):
        """
        `_has_override_callables` returns True when any of
        {mech_step, mech_reequilibrate, field_provider, loading_fn,
        pff_state_provider, pff_operator_builder, pff_rhs_builder,
        pff_lipschitz_provider,
        begin_load_step_fn, rollback_load_step_fn, commit_load_step_fn}
        is supplied in isolation, and False when all are None.
        """
        _all_eleven = [
            "mech_step",
            "mech_reequilibrate",
            "field_provider",
            "loading_fn",
            "pff_state_provider",
            "pff_operator_builder",
            "pff_rhs_builder",
            "pff_lipschitz_provider",
            "begin_load_step_fn",
            "rollback_load_step_fn",
            "commit_load_step_fn",
        ]

        def dummy(*_):
            return None

        # All-None → False (no overrides present).
        assert _has_override_callables() is False, (
            "_has_override_callables() with no arguments should return False."
        )

        # Each hook in isolation → True.
        for hook_name in _all_eleven:
            result = _has_override_callables(**{hook_name: dummy})
            assert result is True, (
                f"_has_override_callables({hook_name}=<callable>) should "
                f"return True; got {result!r}."
            )

    @pytest.mark.parametrize(
        "hook_name,hook_value",
        [
            ("loading_fn", lambda step_idx: np.zeros((3, 3))),
            ("field_provider", lambda step_idx: {}),
            ("pff_state_provider", lambda step_idx: {}),
            (
                "pff_operator_builder",
                lambda solver, state, params: lambda y, x: None,
            ),
            ("pff_rhs_builder", lambda solver, state, params: None),
            ("pff_lipschitz_provider", lambda solver, state, params: 1.0),
            ("mech_reequilibrate", lambda step_idx, dt: {"converged": True}),
            ("begin_load_step_fn", lambda: None),
            ("rollback_load_step_fn", lambda: None),
            ("commit_load_step_fn", lambda: None),
        ],
    )
    def test_unified_manager_skips_bridge_for_any_override_hook(
        self, tmp_path, hook_name, hook_value
    ):
        """End-to-end coverage of the override-via-kwargs contract.

        ``test_unified_manager_skips_bridge_when_mech_step_overridden`` only
        exercises the ``mech_step`` hook. This test parametrises over the
        OTHER TEN hooks individually, asserting each one routes through
        ``_has_override_callables`` correctly inside ``UnifiedSimManager.__init__``.

        Without this test, a constructor-wiring bug (e.g. accidentally dropping
        ``field_provider=field_provider`` from the helper call) would not surface
        because the unit-level helper test still passes.

        Note: the hook callables here are smoke-only stand-ins; the constructor
        only checks identity, never invokes them.
        """
        cfg = _make_sim_config(str(tmp_path / "out"), damage_enabled=False)
        mgr = UnifiedSimManager(config=cfg, **{hook_name: hook_value})
        assert mgr._bridge is None, (
            f"UnifiedSimManager with {hook_name} override should skip bridge "
            f"construction; got _bridge={mgr._bridge!r}"
        )


class TestLinearMechanicsFastPath:
    """The frozen-damage linear mechanics fast path."""

    def test_auto_linear_calls_one_krylov_solve(self, monkeypatch):
        bridge = _make_bridge(nonlinear_mode="auto")
        solver = bridge.sim_manager.solver
        original_solve = solver.solve
        calls = 0

        def counted_solve(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original_solve(*args, **kwargs)

        monkeypatch.setattr(solver, "solve", counted_solve)
        increment = np.zeros((3, 3), dtype=np.float64)
        increment[0, 0] = 1.0e-3
        result = bridge.mech_step(0, increment, 1.0)

        assert result["converged"] is True
        assert result["mechanical_mode"] == "linear"
        assert result["newton_iterations"] == 0
        assert calls == 1
        assert bridge.sim_manager._nk is None
        assert result["final_true_residual"] <= result["residual_threshold"]

    def test_linear_and_newton_match_at_frozen_nonuniform_damage(self, make_single_pff_bridge):
        bridge = make_single_pff_bridge(
            damage_enabled=True,
            rtol=1.0e-8,
            maxiter=400,
        )
        sd = bridge.sim_data
        damage = np.linspace(0.0, 0.45, sd.damage.shape[0], dtype=np.float64)
        sd.damage.from_numpy(damage)
        increment = np.zeros((3, 3), dtype=np.float64)
        increment[0, 0] = 2.0e-3
        increment[0, 1] = increment[1, 0] = 4.0e-4

        linear = bridge.mech_step(0, increment, 1.0)
        linear_strain = sd.strain.to_numpy().copy()
        linear_stress = sd.stress.to_numpy().copy()
        assert linear["mechanical_mode"] == "linear"
        assert linear["converged"] is True

        # Re-run from the identical mechanical state on the same bridge. Damage
        # and material coefficients remain frozen; History is irrelevant to the
        # mechanical residual/operator and is intentionally not rewound.
        sd.strain.fill(0.0)
        sd.strain_nr.fill(0.0)
        sd.stress.fill(0.0)
        bridge.sim_manager.mechanical_mode = "newton"
        newton = bridge.mech_step(0, increment, 1.0)
        newton_strain = sd.strain.to_numpy()
        newton_stress = sd.stress.to_numpy()

        assert newton["mechanical_mode"] == "newton"
        assert newton["converged"] is True
        assert newton["newton_iterations"] >= 1
        assert np.allclose(linear_strain, newton_strain, rtol=2.0e-7, atol=2.0e-10)
        assert np.allclose(linear_stress, newton_stress, rtol=2.0e-7, atol=2.0e-8)

    def test_failed_linear_solve_restores_step_iterate(self, monkeypatch):
        bridge = _make_bridge(nonlinear_mode="linear", damage_enabled=True)
        sd = bridge.sim_data
        strain_before = sd.strain.to_numpy().copy()
        strain_nr_before = sd.strain_nr.to_numpy().copy()
        stress_before = sd.stress.to_numpy().copy()
        history_before = sd.History.to_numpy().copy()

        def fail_solve(_rhs, correction, **_kwargs):
            # stops at its cap with a non-uniform correction, so the true residual fails the
            # gate (a uniform correction stays in equilibrium and would be accepted)
            noise = np.random.default_rng(0).standard_normal((*correction.shape, 3, 3))
            correction.from_numpy(7.0e-4 * noise)
            return 1, 0, 1.0

        monkeypatch.setattr(bridge.sim_manager.solver, "solve", fail_solve)
        increment = np.eye(3, dtype=np.float64) * 1.0e-3
        with pytest.warns(RuntimeWarning, match="linear solve did not converge"):
            result = bridge.mech_step(0, increment, 1.0)

        assert result["converged"] is False
        assert np.array_equal(sd.strain.to_numpy(), strain_before)
        assert np.array_equal(sd.strain_nr.to_numpy(), strain_nr_before)
        assert np.array_equal(sd.stress.to_numpy(), stress_before)
        assert np.array_equal(sd.History.to_numpy(), history_before)

    def test_auto_eligibility_forces_nonlinear_families_to_newton(self):
        from types import SimpleNamespace

        from tifft.domains import PHYS_PLASTIC

        def resolve(*, formulation, domain, model=None, requested="auto"):
            bridge = object.__new__(SimDataBridge)
            bridge._formulation = formulation
            bridge._mech_solver_cfg = SimpleNamespace(nonlinear_mode=requested)
            bridge._material_configs = [SimpleNamespace(id=0, type="Elastic")]
            bridge._materials = {} if model is None else {0: model}
            bridge._dm = SimpleNamespace(domains=[domain])
            return bridge._resolve_mechanical_mode()

        standard = SimpleNamespace(mat_id=0, phys_flags=0, constitutive_kind="standard")
        elastic = SimpleNamespace(requires_history=False)
        stress_model = SimpleNamespace(elastic=elastic)
        linear_model = SimpleNamespace(requires_history=False, StressModel=stress_model)

        assert resolve(formulation="finite_strain", domain=standard, model=linear_model) == "newton"
        plastic = SimpleNamespace(
            mat_id=0,
            phys_flags=PHYS_PLASTIC,
            constitutive_kind="standard",
        )
        assert resolve(formulation="small_strain", domain=plastic) == "newton"

        spectral_model = SimpleNamespace(
            requires_history=False,
            StressModel=SimpleNamespace(
                elastic=elastic,
                mechanical_split="full_miehe",
            ),
        )
        assert (
            resolve(formulation="small_strain", domain=standard, model=spectral_model) == "newton"
        )
        nonlinear_combo = SimpleNamespace(
            mat_id=0,
            phys_flags=0,
            constitutive_kind="composite_pair",
            composite_data=SimpleNamespace(C_eff_p2=None),
        )
        assert resolve(formulation="small_strain", domain=nonlinear_combo) == "newton"

        with pytest.raises(ValueError, match="nonlinear_mode='linear' is ineligible"):
            resolve(
                formulation="small_strain",
                domain=plastic,
                requested="linear",
            )

    def test_composite_jacobian_policy_eligibility_fails_closed(self):
        """Combo scalar-g stays linear under exact; floor/undamaged force Newton."""
        from types import SimpleNamespace

        def resolve(*, requested="auto", jacobian_policy="exact", c_eff=True):
            bridge = object.__new__(SimDataBridge)
            bridge._formulation = "small_strain"
            bridge._mech_solver_cfg = SimpleNamespace(
                nonlinear_mode=requested,
                composite_jacobian_policy=jacobian_policy,
            )
            bridge._material_configs = [SimpleNamespace(id=0, type="Elastic")]
            bridge._materials = {}
            bridge._dm = SimpleNamespace(
                domains=[
                    SimpleNamespace(
                        mat_id=0,
                        phys_flags=0,
                        constitutive_kind="composite_pair",
                        composite_data=SimpleNamespace(C_eff_p2=object() if c_eff else None),
                        composite_pf=None,
                    )
                ]
            )
            return bridge._resolve_mechanical_mode()

        assert resolve(requested="auto", jacobian_policy="exact") == "linear"
        assert resolve(requested="linear", jacobian_policy="exact") == "linear"
        assert resolve(requested="auto", jacobian_policy="floor") == "newton"
        assert resolve(requested="auto", jacobian_policy="undamaged") == "newton"
        assert resolve(requested="newton", jacobian_policy="floor") == "newton"
        with pytest.raises(
            ValueError,
            match="composite_jacobian_policy='floor' is a solver-only",
        ):
            resolve(requested="linear", jacobian_policy="floor")
        with pytest.raises(
            ValueError,
            match="composite_jacobian_policy='undamaged' is a solver-only",
        ):
            resolve(requested="linear", jacobian_policy="undamaged")

    def test_scalar_pure_operator_equals_tangent_under_all_policies(self, make_single_pff_bridge):
        """Damaged pure scalar-g voxels stay exact in the operator for every policy."""
        import torch

        bridge = make_single_pff_bridge(damage_enabled=True, rtol=1.0e-8, maxiter=400)
        sd = bridge.sim_data
        damage = np.linspace(0.0, 0.8, sd.damage.shape[0], dtype=np.float64)
        sd.damage.from_numpy(damage)
        x = torch.zeros_like(sd.res1)
        x[..., 0, 0] = 1.0e-3

        sd.Apply_C_deps(x, sd.res1, sd.res2)
        exact = np.asarray(sd.res1.cpu().numpy() if hasattr(sd.res1, "cpu") else sd.res1).copy()
        for policy, floor in (("exact", None), ("floor", 0.1), ("undamaged", None)):
            sd.composite_jacobian_policy = policy
            sd.composite_jacobian_floor = floor
            sd.Apply_mechanical_operator(x, sd.res1, sd.res2)
            operator = np.asarray(sd.res1.cpu().numpy() if hasattr(sd.res1, "cpu") else sd.res1)
            np.testing.assert_allclose(operator, exact, rtol=1e-12, atol=0.0)


# ---------------------------------------------------------------------------
# Frozen-history nonlinear re-equilibration on the composite route
# ---------------------------------------------------------------------------
_FH_FIXTURE = "multiphase_junction"
_FH_CARRIER_PF = {"Gc": 1.0e-2, "ell": 2.5, "xi": 1.0, "a1": 1.0, "a2": 0.0}
# A SOFT interface on purpose: the current interface state has to move while
# its accepted anchor does not, which needs an interface that opens under load.
_FH_INTERFACE = {
    "t0n": 0.02,
    "t0t": 0.02,
    "GIc": 0.05,
    "GIIc": 0.05,
    "eta_shape": 0.99,
    "residual": "nonlinear",
}
#: Uniaxial tension with a Poisson-like lateral contraction: opens the
#: interface, stays in the small-strain regime.
_FH_EPS = np.diag([5.0e-2, -1.5e-2, -1.5e-2])
#: Accepted bulk damage of the parent state, and the perturbed damage the
#: frozen-history solve re-equilibrates against (``x(d +- h v)`` at one
#: fixed accepted history).
_FH_D_PARENT, _FH_D_PERTURBED = 0.10, 0.30

_FH_FROZEN_EXACT = ("sim.History", "bridge.history_prev", "bridge.damage_prev")
_FH_FROZEN_SUFFIXES = (".z_accepted",)
_FH_MUST_MOVE_EXACT = ("sim.strain", "sim.strain_nr", "sim.stress")
_FH_MUST_MOVE_SUFFIXES = (
    ".s",
    ".q_cache",
    ".traction",
    ".stress_cache",
    ".C_alg_p2",
    ".trace_yarn",
    ".trace_matrix",
    ".psi_plus_yarn",
    ".psi_plus_matrix",
)
#: The current interface variable must move on AT LEAST ONE record: an
#: unloaded or compressed plane legitimately re-solves to its anchor exactly.
_FH_MUST_MOVE_SOMEWHERE_SUFFIXES = (".z",)
#: Every other accepted irreversible carrier the transaction pins; promoted
#: only by ``commit_load_step_transaction``.
_FH_OTHER_ACCEPTED_SUFFIXES = (
    ".B_hist",
    ".H_env",
    ".contact_state_accepted",
    ".a1_accepted",
    ".a1_locked_accepted",
)


def _fh_build_bridge():
    pytest.importorskip("yaml")
    params = combo_builders.params_for_fixture(_FH_FIXTURE)
    bundle = assemble_composite_boxel_bundle(params)
    physical = combo_builders.four_elastic()
    models = MaterialFactory.create(
        physical,
        composite_materials=generate_composite_boxel_runtime_configs(params.pair_results),
    )
    dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
    grid = GridMetadata(dims=dims, spacing=(1.0, 1.0, 1.0), periodic=True)
    gops = GOps(dims, max(models.keys()) + 1, 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    mech_cfg = MechanicalSolverConfig(
        type="implicit_stag", linear_solver="cg", preconditioner="none", rtol=1e-10, maxiter=50
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    solver_bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    interface = CompositeBoxelInterfaceConfig(
        **_FH_INTERFACE, bulk_coupling="constituent_degradation"
    )
    bridge = SimDataBridge(
        grid=grid,
        materials=models,
        material_configs=physical,
        microstructure_phases=bundle.runtime_material_id,
        gops=gops,
        mech_solver_bundle=solver_bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=True,
        sim_name="frozen_history_reequilibration",
        output_folder="/tmp/tifft_frozen_history_reequilibration",
        loading_fn=lambda _step: np.zeros((3, 3), dtype=np.float64),
        composite_bundle=bundle,
        composite_interface=interface,
        composite_pf=_FH_CARRIER_PF,
        output_field_names=["stress", "strain", "damage_full"],
    )
    return bridge, dims


def _fh_degradation(bridge, phi: float) -> float:
    # no kernel argument: this module has postponed annotations, which Taichi rejects
    out = ti.field(ti.f64, shape=())
    inp = ti.field(ti.f64, shape=())
    inp[None] = float(phi)
    degr = bridge._composite_pf_model.PF_Spall.degradation

    @ti.kernel
    def _run():
        out[None] = degr(inp[None])

    _run()
    return float(out[None])


def _fh_install_damage(bridge, dims, phi: float) -> None:
    """Uniform bulk damage on the lattice AND on every pair record."""
    bridge._sim_data.damage.fill(float(phi))
    g = _fh_degradation(bridge, phi)
    bridge.apply_bulk_degradation_by_phase_to_local_czm(
        {phase: np.full(dims, g) for phase in range(4)}
    )


def _fh_digests(bridge) -> dict[str, str]:
    """One sha256 per transactional field; ``.copy()`` so no view aliases the live buffer."""
    out = {}
    for name, field in bridge._load_step_state_fields():
        arr = np.ascontiguousarray(np.asarray(field.to_numpy()).copy())
        out[name] = hashlib.sha256(arr.tobytes()).hexdigest()
    return out


def _fh_select(names, exact, suffixes):
    return sorted(n for n in names if n in exact or any(n.endswith(suffix) for suffix in suffixes))


def _fh_run_cycle():
    """One accepted load step, then ONE frozen-history re-equilibration, then rollback."""
    bridge, dims = _fh_build_bridge()

    # the accepted parent state S_n
    _fh_install_damage(bridge, dims, _FH_D_PARENT)
    bridge.begin_load_step_transaction()
    bridge.snapshot_damage_prev_for_load_step()
    accepted = bridge.mech_step(0, _FH_EPS, 1.0)
    bridge.commit_load_step_transaction()
    parent = _fh_digests(bridge)

    # the candidate: same accepted history, perturbed damage
    bridge.begin_load_step_transaction()
    bridge.snapshot_damage_prev_for_load_step()
    _fh_install_damage(bridge, dims, _FH_D_PERTURBED)
    capability = bridge.can_reequilibrate_with_frozen_history()
    before = _fh_digests(bridge)

    diagnostics = bridge.mech_reequilibrate(0, 1.0, refresh_history=False)
    after = _fh_digests(bridge)
    certificate = bridge.mechanical_certificate()

    bridge.rollback_load_step_transaction()
    restored = _fh_digests(bridge)

    return {
        "bridge": bridge,
        "accepted": accepted,
        "capability": capability,
        "diagnostics": diagnostics,
        "certificate": certificate,
        "parent": parent,
        "before": before,
        "after": after,
        "restored": restored,
    }


class TestFrozenHistoryReequilibration:
    """``mech_reequilibrate(refresh_history=False)`` on a Chen21 composite bridge whose
    local CZM is nonlinear (so the mechanics resolve to Newton): the accepted
    irreversible anchors stay frozen bit for bit, the trial state and the derived
    local caches move, the PRODUCTION mechanical certificate holds, and rollback
    restores the accepted parent exactly (sha256 over the whole transactional
    field inventory, not a hand-picked list).
    """

    def test_one_frozen_history_nonlinear_reequilibration(self):
        cycle = _fh_run_cycle()
        bridge = cycle["bridge"]
        before, after = cycle["before"], cycle["after"]

        # the seam is the Newton one the linear-only guard used to refuse
        assert bridge._sim_manager.mechanical_mode == "newton"
        assert any(
            "local CZM" in reason for reason in bridge._linear_mechanics_ineligibility_reasons
        ), bridge._linear_mechanics_ineligibility_reasons
        capability = cycle["capability"]
        assert capability["permitted"], capability["reasons"]
        assert capability["mechanical_mode"] == "newton"
        assert capability["active_load_step_transaction"] is True
        assert cycle["accepted"]["converged"] and cycle["accepted"]["mechanical_mode"] == "newton"

        # what must stay frozen
        frozen = _fh_select(before, _FH_FROZEN_EXACT, _FH_FROZEN_SUFFIXES)
        assert len(frozen) >= len(_FH_FROZEN_EXACT) + 1, (
            f"the frozen list matched almost nothing ({frozen}); an empty list "
            "passes this assertion for free"
        )
        assert [n for n in frozen if before[n] != after[n]] == []
        for name in ("sim.damage", "bridge.damage_prev_full", "bridge.damage_full"):
            assert before[name] == after[name], f"mechanics moved {name}"
        other_accepted = _fh_select(before, (), _FH_OTHER_ACCEPTED_SUFFIXES)
        assert [n for n in other_accepted if before[n] != after[n]] == []

        # what must move
        for name in _FH_MUST_MOVE_EXACT:
            assert before[name] != after[name], f"{name} did not move"
        derived = _fh_select(before, (), _FH_MUST_MOVE_SUFFIXES)
        assert derived, "no local-CZM record fields were enumerated"
        assert [n for n in derived if before[n] == after[n]] == [], (
            "a derived local cache did not move, so the local Chen21 solve never "
            "re-equilibrated at the new mechanical state"
        )
        current_z = _fh_select(before, (), _FH_MUST_MOVE_SOMEWHERE_SUFFIXES)
        assert current_z, "no current interface variable was enumerated"
        assert any(before[n] != after[n] for n in current_z), (
            "the CURRENT interface variable z did not move on a single record "
            "while its accepted anchor z_accepted is pinned"
        )

        # the production mechanical gate
        diagnostics = cycle["diagnostics"]
        assert diagnostics["converged"]
        assert diagnostics["mechanical_mode"] == "newton"
        assert diagnostics["newton_iterations"] >= 1
        certificate = cycle["certificate"]
        assert certificate["evaluated"] and certificate["converged"]
        assert certificate["final_true_residual"] <= certificate["residual_threshold"]

        # rollback restores the accepted parent EXACTLY
        parent, restored = cycle["parent"], cycle["restored"]
        assert set(parent) == set(restored)
        assert [n for n in parent if parent[n] != restored[n]] == []
