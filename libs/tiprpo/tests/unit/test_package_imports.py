"""tiprpo's import surface: curated names, deprecation aliases, Taichi-free and optional-dependency imports.

The Taichi-free checks run in a fresh interpreter so ``sys.modules`` starts clean.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
import textwrap

import numpy as np
import pytest


def _run_isolated(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        check=False,
        capture_output=True,
        text=True,
    )


def _block_optional_imports(monkeypatch: pytest.MonkeyPatch, *roots: str) -> None:
    """Make imports of optional package roots fail even in a full dev install."""

    class BlockOptionalImports:
        def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
            if any(fullname == root or fullname.startswith(f"{root}.") for root in roots):
                raise ModuleNotFoundError(f"No module named {fullname!r}")
            return None

    for module_name in tuple(sys.modules):
        if any(module_name == root or module_name.startswith(f"{root}.") for root in roots):
            monkeypatch.delitem(sys.modules, module_name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [BlockOptionalImports(), *sys.meta_path])


def test_curated_public_names_are_exported() -> None:
    import tiprpo.post as post
    import tiprpo.pre as pre

    expected_pre = {
        "DamageSeeder",
        "PFCZMSeederFFT",
        "MicrostructureConfig",
        "RandomSpheresParams",
        "VoxelFileParams",
        "order_parameter_voxel",
        "random_spheres",
        "voxel_file",
        "voxel_file_spacing",
    }
    expected_post = {
        "ManifestEntry",
        "MeshManifest",
        "VoxelManifest",
        "NPZWriter",
        "VTIAssembler",
        "VTIWriter",
        "VTUAssembler",
        "VTUWriter",
    }
    assert expected_pre <= set(pre.__all__)
    assert expected_post <= set(post.__all__)
    for module, names in ((pre, expected_pre), (post, expected_post)):
        for name in names:
            assert getattr(module, name) is not None, name


def test_deprecated_aliases_warn_once_and_preserve_identity() -> None:
    import tiprpo
    from tiprpo.pre import order_parameter_voxel
    from tiprpo.pre.damage_seeding.quality import PFCZMSeedingResult

    with pytest.warns(DeprecationWarning, match="tiprpo.pre.order_parameter_voxel") as caught:
        legacy = tiprpo.order_parameter_voxel
    assert len(caught) == 1
    assert legacy is order_parameter_voxel

    pf_czm = importlib.import_module("tiprpo.pre.damage_seeding.pf_czm")
    with pytest.warns(
        DeprecationWarning, match="tiprpo.pre.damage_seeding.quality.PFCZMSeedingResult"
    ) as caught:
        legacy_result = pf_czm.PFCZMSeedingResult
    assert len(caught) == 1
    assert legacy_result is PFCZMSeedingResult


def test_pf_czm_star_import_exports_the_seeder_and_the_legacy_result() -> None:
    namespace: dict[str, object] = {}
    with pytest.warns(
        DeprecationWarning, match="tiprpo.pre.damage_seeding.quality.PFCZMSeedingResult"
    ):
        exec("from tiprpo.pre.damage_seeding.pf_czm import *", namespace)

    assert {name for name in namespace if not name.startswith("__")} == {
        "PFCZMSeederFFT",
        "PFCZMSeedingResult",
    }


def test_pre_surface_and_numpy_only_seeding_modules_import_without_taichi() -> None:
    """``tipf``'s config schema re-exports these and must stay Taichi-free at import."""
    script = """
        import sys

        import tiprpo.pre
        from tiprpo.pre import MicrostructureConfig
        import tiprpo.pre.damage_seeding
        from tiprpo.pre.damage_seeding import DamageSeedingConfig, SeederFactory
        from tiprpo.pre.damage_seeding.relaxation import GridSpec
        from tiprpo.pre.microstructure.interface_area import interface_area_density

        loaded = sorted(name for name in sys.modules if name.split(".")[0] == "taichi")
        assert "taichi" not in sys.modules, loaded[:5]
        """
    completed = _run_isolated(script)
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_gaussian_seeding_entry_points_resolve_lazily_and_still_run() -> None:
    """The Taichi-backed Gaussian-blob names load on first access and seed a CPU field."""
    script = """
        import sys

        import numpy as np

        import tiprpo.pre.damage_seeding as damage_seeding

        assert "taichi" not in sys.modules
        assert set(damage_seeding.__all__) <= set(dir(damage_seeding))

        from tiprpo.pre import DamageSeeder as curated_seeder
        from tiprpo.pre.damage_seeding import (
            DamageSeeder,
            UniformNodeGrid,
            draw_gaussians_with_poisson,
            poisson_disk_3d,
            seed_damage_with_gaussians,
        )

        assert "taichi" in sys.modules
        gaussian = damage_seeding.gaussian
        assert gaussian is sys.modules["tiprpo.pre.damage_seeding.gaussian"]
        assert curated_seeder is DamageSeeder is gaussian.DamageSeeder
        assert UniformNodeGrid is gaussian.UniformNodeGrid
        assert draw_gaussians_with_poisson is gaussian.draw_gaussians_with_poisson
        assert poisson_disk_3d is gaussian.poisson_disk_3d
        assert seed_damage_with_gaussians is gaussian.seed_damage_with_gaussians
        for name in damage_seeding.__all__:
            assert getattr(damage_seeding, name) is not None, name

        import taichi as ti

        ti.init(arch=ti.cpu)
        n, h = 8, 1.0
        axis = np.arange(n, dtype=np.float32) * h
        coords = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
        coords = coords.reshape(n**3, 3)
        position = ti.Vector.field(3, dtype=ti.f32, shape=n**3)
        damage = ti.field(dtype=ti.f32, shape=n**3)
        position.from_numpy(coords)

        params = draw_gaussians_with_poisson(
            K=3,
            min_corner=np.full(3, 2.0 * h, dtype=np.float32),
            max_corner=np.full(3, (n - 3) * h, dtype=np.float32),
            min_distance=2.0 * h,
            ranges={
                "cx": (1.0 * h, 2.0 * h),
                "cy": (1.0 * h, 2.0 * h),
                "cz": (1.0 * h, 2.0 * h),
                "dx": (1.0 * h, 2.0 * h),
                "dy": (1.0 * h, 2.0 * h),
                "dz": (1.0 * h, 2.0 * h),
                "steepness": (12.0, 18.0),
            },
            seed=7,
        )
        assert params.shape == (params.shape[0], 10) and params.shape[0] >= 1

        seed_damage_with_gaussians(
            position=position,
            damage=damage,
            params_np=params,
            grid_cell_size=2.0 * h,
            pad=h,
        )
        d = damage.to_numpy()
        assert d.shape == (n**3,)
        assert np.all(np.isfinite(d)) and np.all(d >= 0.0) and d.max() > 0.0
        """
    completed = _run_isolated(script)
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_base_package_imports_without_plotly_or_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_optional_imports(monkeypatch, "plotly", "torch")
    for module_name in tuple(sys.modules):
        if module_name == "tiprpo" or module_name.startswith("tiprpo."):
            monkeypatch.delitem(sys.modules, module_name, raising=False)
    assert importlib.import_module("tiprpo") is not None


def test_optional_import_failures_name_the_required_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_optional_imports(monkeypatch, "plotly", "torch")
    viz = importlib.import_module("tiprpo.pre.damage_seeding.viz")
    combo = importlib.import_module("tiprpo.pre.microstructure.combo_normal_torch")

    with pytest.raises(ImportError, match=r"tiprpo\[viz\]"):
        viz.plot_damage_slices_pre_post(
            d_pre=np.zeros((2, 2, 2)), d_post=np.zeros((2, 2, 2)), origin=np.zeros(3), h=1.0
        )
    with pytest.raises(ImportError, match=r"tiprpo\[ml\]"):
        combo.supervoxelize_image_torch(None)


def test_seeder_diagnostics_delegate_to_the_viz_module(monkeypatch: pytest.MonkeyPatch) -> None:
    from tiprpo.pre.damage_seeding import viz
    from tiprpo.pre.damage_seeding.pf_czm import PFCZMSeederFFT

    sentinel_3d = object()
    sentinel_slices = object()
    monkeypatch.setattr(viz, "visualize_damage_pre_post", lambda **kwargs: sentinel_3d)
    monkeypatch.setattr(viz, "plot_damage_slices_pre_post", lambda **kwargs: sentinel_slices)
    seeder = PFCZMSeederFFT(ell0=1.0, Gf=1.0, ft=1.0, E0=1.0)
    kwargs = {
        "d_pre": np.zeros((2, 2, 2)),
        "d_post": np.ones((2, 2, 2)),
        "origin": np.zeros(3),
        "h": 1.0,
    }
    assert seeder.visualize_damage_pre_post(**kwargs) is sentinel_3d
    assert seeder.plot_damage_slices_pre_post(**kwargs) is sentinel_slices
