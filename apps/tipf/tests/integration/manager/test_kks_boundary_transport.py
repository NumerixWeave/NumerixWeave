"""KKS with an injected per-field plan: phases ride the phis map, species the c map.

Explicit and phase-implicit strategies advance in 2-D and 3-D, keeping the Gibbs
simplex and exact Dirichlet values after every model-owned stage.
"""

import numpy as np
import pytest
import taichi as ti
from snode_reclaim import reclaim_snode_trees

pytestmark = [pytest.mark.integration, pytest.mark.taichi]


@pytest.fixture(scope="module", autouse=True)
def _reclaim_snode_trees():
    # see lesson L078
    with reclaim_snode_trees():
        yield


def _face_names(ndim: int) -> list[str]:
    base = ["x_min", "x_max", "y_min", "y_max"]
    return base + (["z_min", "z_max"] if ndim == 3 else [])


def _uniform(ndim: int, kind: str):
    from tipf.bcs.schema import FieldBCConfig

    return FieldBCConfig.uniform(kind, ndim)


def _dirichlet_on(ndim: int, value: list[float], face: str, rest: str = "neumann"):
    """One Dirichlet face; every other face is ``rest`` (default Neumann)."""
    from tipf.bcs.schema import FieldBCConfig

    return FieldBCConfig.model_validate(
        {
            name: ({"kind": "dirichlet", "value": value} if name == face else {"kind": rest})
            for name in _face_names(ndim)
        }
    )


def _compile_plan(grid, ndim: int, phis_policy, c_policy, dtype=None):
    from tipf.bcs.runtime import BoundaryPlan
    from tipf.bcs.schema import BCConfig
    from tipf.Models.registry import BoundaryFieldSpec

    dtype = dtype if dtype is not None else ti.f64
    return BoundaryPlan.compile(
        BCConfig(fields={"phis": phis_policy, "c": c_policy}),
        (BoundaryFieldSpec("phis", 3), BoundaryFieldSpec("c", 1)),
        grid,
        dtype,
    )


def _make_model(config_dict, tmp_path, tag, phis_policy, c_policy):
    from tipf.grid import grid_2D, grid_3D
    from tipf.Models.kks import KKSModel

    ndim = int(config_dict["dimensions"])
    grid_cls = grid_2D if ndim == 2 else grid_3D
    grid = grid_cls(config_dict)
    plan = _compile_plan(grid, ndim, phis_policy, c_policy)
    model = KKSModel(
        config_dict,
        grid,
        str(tmp_path / tag) + "/",
        dtype=ti.f64,
        boundary_plan=plan,
    )
    return model


def _drive_explicit(model, applicator=None):
    """One explicit step's stages with the strategy's writeback cadence."""
    plan = model.explicit_fd_step_plan()
    for stage in plan.pre_advance:
        stage()
        ti.sync()
    plan.advance()
    ti.sync()
    if applicator is not None:
        applicator.apply()
    for stage in plan.post_advance:
        stage()
        ti.sync()
        if applicator is not None:
            applicator.apply()


class TestKKSBoundaryTransport:
    """Per-field KKS boundary transport."""

    def test_3d_kks_construction(
        self, minimal_3d_config_dict, tmp_path, skip_if_no_taichi, taichi_initialized
    ) -> None:
        """A 3-D KKS model takes a finite, on-simplex explicit and implicit step."""
        from tipf.Sim_managers.strategies import ImplicitFDStrategy

        ndim = 3
        # Explicit path.
        exp = _make_model(
            minimal_3d_config_dict,
            tmp_path,
            "explicit3d",
            _uniform(ndim, "periodic"),
            _uniform(ndim, "neumann"),
        )
        _drive_explicit(exp)
        phis_e = exp.phis.to_numpy()
        assert np.all(np.isfinite(phis_e))
        assert np.all(np.isfinite(exp.c.to_numpy()))
        np.testing.assert_allclose(phis_e.sum(axis=-1), 1.0, atol=1e-9)

        # Phase-implicit / concentration-explicit path.
        imp = _make_model(
            minimal_3d_config_dict,
            tmp_path,
            "implicit3d",
            _uniform(ndim, "periodic"),
            _uniform(ndim, "neumann"),
        )
        strategy = ImplicitFDStrategy(
            imp, newton_max_iter=40, newton_tol=1e-8, boundary_plan=imp.boundary
        )
        result = strategy.step(0)
        assert result.linear_converged
        phis_i = imp.phis.to_numpy()
        assert np.all(np.isfinite(phis_i))
        np.testing.assert_allclose(phis_i.sum(axis=-1), 1.0, atol=1e-9)

    @pytest.mark.parametrize("ndim", [2, 3])
    def test_independent_field_policies(
        self, minimal_config_dict, minimal_3d_config_dict, tmp_path, ndim, skip_if_no_taichi
    ) -> None:
        """Swapping only the c policy changes c but leaves the phase evolution bit-identical."""
        cfg = minimal_config_dict if ndim == 2 else minimal_3d_config_dict

        # Distinct compiled maps + distinct projectors under mixed policies.
        mixed = _make_model(
            cfg,
            tmp_path,
            f"mixed{ndim}",
            _dirichlet_on(ndim, [0.0, 0.0, 1.0], "x_min"),
            _dirichlet_on(ndim, [0.01], "y_max"),
        )
        assert mixed._phis_map is not mixed._c_map
        assert mixed.boundary.neighbor_map("phis") is not mixed.boundary.neighbor_map("c")
        phis_mask = mixed.boundary.free_mask("phis").to_numpy()
        c_mask = mixed.boundary.free_mask("c").to_numpy()
        assert not np.array_equal(phis_mask, c_mask)
        assert mixed.boundary.prescribed_field("phis") is not None
        assert mixed.boundary.prescribed_field("c") is not None

        # Behavioural discriminator: c-map choice changes c, not phis.
        m_neu = _make_model(
            cfg, tmp_path, f"disc_neu{ndim}", _uniform(ndim, "periodic"), _uniform(ndim, "neumann")
        )
        m_per = _make_model(
            cfg, tmp_path, f"disc_per{ndim}", _uniform(ndim, "periodic"), _uniform(ndim, "periodic")
        )
        for model in (m_neu, m_per):
            _drive_explicit(model)
        # phis map identical for both -> phase evolution bit-identical.
        np.testing.assert_array_equal(m_neu.phis.to_numpy(), m_per.phis.to_numpy())
        # c map differs -> species transport differs (a strict discriminator that
        # the c divergence rides c's own topology, not the shared phis map).
        assert not np.allclose(m_neu.c.to_numpy(), m_per.c.to_numpy(), atol=1e-14)

    def test_explicit_and_implicit_update_order(
        self, minimal_config_dict, tmp_path, skip_if_no_taichi, taichi_initialized
    ) -> None:
        """Phase stages run before species transport; the c writeback runs last."""
        from tipf.Sim_managers.strategies import ImplicitFDStrategy

        ndim = 2
        # Plan ordering: phase stages precede the concentration transport stage.
        model = _make_model(
            minimal_config_dict,
            tmp_path,
            "order_plan",
            _uniform(ndim, "periodic"),
            _uniform(ndim, "neumann"),
        )
        plan = model.explicit_fd_step_plan()
        # Two phase stages (primary terms, phi rate), one advance, and exactly
        # one post-advance stage (the concentration transport). ``@ti.kernel``
        # bound methods are fresh wrapper objects per attribute access, so the
        # ordering is proved behaviourally below rather than by identity.
        assert len(plan.pre_advance) == 2
        assert callable(plan.advance)
        assert len(plan.post_advance) == 1

        # Concentration stays fixed through the phase stages; only compute_c moves it.
        c_before = model.c.to_numpy().copy()
        for stage in plan.pre_advance:
            stage()
            ti.sync()
        plan.advance()
        ti.sync()
        np.testing.assert_array_equal(model.c.to_numpy(), c_before)
        model.compute_c()
        ti.sync()
        assert not np.allclose(model.c.to_numpy(), c_before, atol=1e-14)

        # Implicit strategy: same post-stage ordering, exact c-writeback wins over
        # the explicit concentration update on the c-Dirichlet slab.
        imp = _make_model(
            minimal_config_dict,
            tmp_path,
            "order_impl",
            _uniform(ndim, "periodic"),
            _dirichlet_on(ndim, [0.01], "y_max"),
        )
        c_mask = imp.boundary.free_mask("c").to_numpy()
        c_prescribed = imp.boundary.prescribed_field("c").to_numpy().reshape(c_mask.shape)
        strategy = ImplicitFDStrategy(
            imp, newton_max_iter=40, newton_tol=1e-8, boundary_plan=imp.boundary
        )
        result = strategy.step(0)
        assert result.linear_converged
        c_after = imp.c.to_numpy().reshape(c_mask.shape)
        np.testing.assert_array_equal(c_after[c_mask == 0], c_prescribed[c_mask == 0])
        np.testing.assert_allclose(imp.phis.to_numpy().sum(axis=-1), 1.0, atol=1e-9)

    @pytest.mark.parametrize("ndim", [2, 3])
    def test_simplex_plus_exact_dirichlet_post_stage(
        self, minimal_config_dict, minimal_3d_config_dict, tmp_path, ndim, skip_if_no_taichi
    ) -> None:
        """Simplex and exact Dirichlet values hold after every explicit stage.

        A three-phase phis-Dirichlet vector would drive the KKS partition Newton
        to NaN, so phis uses a pure-vertex value and c a benign species value.
        """
        from tipf.Sim_managers.factories.strategy_factory import _FinalWritebackApplicator

        cfg = minimal_config_dict if ndim == 2 else minimal_3d_config_dict

        # ---- Config B: pure-vertex phis-Dirichlet keeps phis on the simplex ----
        model_b = _make_model(
            cfg,
            tmp_path,
            f"simplex_phisdir{ndim}",
            _dirichlet_on(ndim, [0.0, 0.0, 1.0], "x_min"),
            _uniform(ndim, "neumann"),
        )
        app_b = _FinalWritebackApplicator(model_b.boundary)
        phis_mask = model_b.boundary.free_mask("phis").to_numpy()
        phis_prescribed = model_b.boundary.prescribed_field("phis").to_numpy()
        plan_b = model_b.explicit_fd_step_plan()
        for stage in plan_b.pre_advance:
            stage()
            ti.sync()
        plan_b.advance()
        ti.sync()
        app_b.apply()
        phis_after_advance = model_b.phis.to_numpy()
        np.testing.assert_allclose(phis_after_advance.sum(axis=-1), 1.0, atol=1e-9)
        np.testing.assert_array_equal(
            phis_after_advance[phis_mask == 0], phis_prescribed[phis_mask == 0]
        )
        for stage in plan_b.post_advance:
            stage()
            ti.sync()
            app_b.apply()
        phis_after_c = model_b.phis.to_numpy()
        np.testing.assert_allclose(phis_after_c.sum(axis=-1), 1.0, atol=1e-9)
        np.testing.assert_array_equal(phis_after_c[phis_mask == 0], phis_prescribed[phis_mask == 0])

        # ---- Config A: benign species-Dirichlet keeps c finite; simplex holds ----
        model_a = _make_model(
            cfg,
            tmp_path,
            f"simplex_cdir{ndim}",
            _uniform(ndim, "periodic"),
            _dirichlet_on(ndim, [0.01], "y_max"),
        )
        app_a = _FinalWritebackApplicator(model_a.boundary)
        c_mask = model_a.boundary.free_mask("c").to_numpy()
        c_prescribed = model_a.boundary.prescribed_field("c").to_numpy().reshape(c_mask.shape)
        plan_a = model_a.explicit_fd_step_plan()
        for stage in plan_a.pre_advance:
            stage()
            ti.sync()
        plan_a.advance()
        ti.sync()
        app_a.apply()
        np.testing.assert_allclose(model_a.phis.to_numpy().sum(axis=-1), 1.0, atol=1e-9)
        for stage in plan_a.post_advance:
            stage()
            ti.sync()
            app_a.apply()
        c_after = model_a.c.to_numpy().reshape(c_mask.shape)
        assert np.all(np.isfinite(c_after))
        np.testing.assert_allclose(model_a.phis.to_numpy().sum(axis=-1), 1.0, atol=1e-9)
        np.testing.assert_array_equal(c_after[c_mask == 0], c_prescribed[c_mask == 0])

    def test_missing_c_boundary_map_fails_loud(
        self, minimal_config_dict, tmp_path, monkeypatch, skip_if_no_taichi, taichi_initialized
    ) -> None:
        """A plan without a compiled ``c`` map is rejected before any allocation."""
        from tipf.bcs.runtime import BoundaryPlan
        from tipf.bcs.schema import BCConfig
        from tipf.grid import grid_2D
        from tipf.Models.kks import KKSModel
        from tipf.Models.registry import BoundaryFieldSpec

        grid = grid_2D(minimal_config_dict)
        plan_without_c = BoundaryPlan.compile(
            BCConfig(fields={"phis": _uniform(2, "periodic")}),
            (BoundaryFieldSpec("phis", 3),),
            grid,
            ti.f64,
        )
        monkeypatch.setattr(
            ti,
            "field",
            lambda *args, **kwargs: pytest.fail("physical state allocated before c-map rejection"),
        )
        with pytest.raises(ValueError, match=r"compiled 'c' boundary"):
            KKSModel(
                minimal_config_dict,
                grid,
                str(tmp_path / "missing_c") + "/",
                dtype=ti.f64,
                boundary_plan=plan_without_c,
            )
