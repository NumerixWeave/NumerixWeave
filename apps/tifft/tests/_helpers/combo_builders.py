"""Shared tifft-aware combo builders (live attach / MaterialDomainManager).

L4/L5/L6/L7 import these instead of ``exec_module``-ing each other.
``combo_fixtures`` stays bundle-level / pure-numpy — no live attach here.
"""

from __future__ import annotations

from types import SimpleNamespace

import combo_fixtures
import numpy as np
import pytest
import taichi as ti

from tifft.domains import MaterialDomainManager
from tifft.domains.composite_boxel_fields import (
    attach_composite_compact_fields,
    descriptors_from_models,
    pad_material_configs_for_composite,
    physical_c4s_from_models,
)
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import MaterialConfig, MechanicalSolverConfig
from tifft.Sim_managers.factories import MaterialFactory
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import (
    generate_composite_boxel_runtime_configs,
)
from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    assemble_composite_boxel_bundle,
)
from tiprpo.pre.microstructure.schema import CompositeBoxelBundleParams
from tisolvers.utils.layout import Layout

yaml = pytest.importorskip("yaml")

FIXTURE_ROOT = combo_fixtures.FIXTURE_ROOT
RTOL = 1e-10
ATOL = 1e-12


def elastic_config(material_id: int, E: float, nu: float) -> MaterialConfig:
    return MaterialConfig.model_validate(
        {
            "id": material_id,
            "type": "Elastic",
            "Elastic": {"E": E, "nu": nu, "rho": 1.0},
        }
    )


def four_elastic() -> list[MaterialConfig]:
    return [
        elastic_config(0, 100.0, 0.25),
        elastic_config(1, 200.0, 0.30),
        elastic_config(2, 50.0, 0.20),
        elastic_config(3, 150.0, 0.28),
    ]


def spectral_elastic_config(
    material_id: int,
    E: float,
    nu: float,
    *,
    Gc: float = 1.0,
    ell: float = 1.0,
    kappa: float = 1e-6,
) -> MaterialConfig:
    """Same isotropic Elastic block as :func:`elastic_config`, plus a
    spectral (Miehe) ``PF_model`` — mirrors the ``dispatch_env`` fixture in
    ``test_spectral_mechanical_dispatch.py`` (``pf_type="spectral"``,
    ``mechanical_degradation="spectral"``, ``model="at2_miehe"``) so a pure
    voxel of this phase dispatches through ``eval_spectral_pf`` /
    ``apply_spectral_pf_tangent`` exactly as it does off a ComBo deck.
    """
    return MaterialConfig.model_validate(
        {
            "id": material_id,
            "type": "Elastic",
            "Elastic": {"E": E, "nu": nu, "rho": 1.0},
            "PF_model": {
                "pf_type": "spectral",
                "mechanical_degradation": "spectral",
                "params": {"model": "at2_miehe", "Gc": Gc, "ell": ell, "kappa": kappa},
            },
        }
    )


def four_spectral() -> list[MaterialConfig]:
    """Spectral mirror of :func:`four_elastic` — identical E/nu per id, only
    the PF capability differs.

    Used to pin the mixed-deck hybrid tangent split: a physical material set where every pure phase
    is spectral-capable, combined with the same ComBo composite boxels
    ``four_elastic`` composes into. ``MaterialFactory`` and
    ``SimDataBridge`` only read ``model.StressModel.elastic`` (K, mu) off
    each physical model to condense the composite ``C_eff``
    (:func:`tifft.domains.composite_boxel_fields.physical_c4s_from_models`)
    — spectral capability on a physical phase is additive, not exclusive
    with that phase also being a laminate constituent (see the
    ``PFModelParams`` docstring in ``tifft.Sim_managers.config.schema``).
    """
    return [
        spectral_elastic_config(0, 100.0, 0.25),
        spectral_elastic_config(1, 200.0, 0.30),
        spectral_elastic_config(2, 50.0, 0.20),
        spectral_elastic_config(3, 150.0, 0.28),
    ]


def params_for_fixture(name: str) -> CompositeBoxelBundleParams:
    directory = FIXTURE_ROOT / name
    manifest = yaml.safe_load((directory / "manifest.yaml").read_text(encoding="utf-8"))
    meta = yaml.safe_load((directory / "meta.yaml").read_text(encoding="utf-8"))
    return CompositeBoxelBundleParams.model_validate(
        {
            "phase_ids": [0, 1, 2, 3],
            "fine_phase_labels": {
                "path": directory / "labels.npz",
                "dataset": "phases",
                "axis_order": "xyz",
            },
            "block_shape": list(meta["block_shape_xyz"]),
            "pair_results": [
                {
                    "plus_phase": entry["plus_phase"],
                    "minus_phase": entry["minus_phase"],
                    "path": directory / entry["path"],
                }
                for entry in manifest["pairs"]
            ],
        }
    )


def build_combo(name: str, *, route: str = "A"):
    params = params_for_fixture(name)
    bundle = assemble_composite_boxel_bundle(params)
    physical = four_elastic()
    models = MaterialFactory.create(
        physical,
        composite_materials=generate_composite_boxel_runtime_configs(params.pair_results),
    )
    padded = pad_material_configs_for_composite(physical, bundle.runtime_material_id)
    manager = MaterialDomainManager(
        phases=bundle.runtime_material_id, materials=padded, ti_type=ti.f64
    )
    manager.build_domains()
    pairs, mixture = descriptors_from_models(models)
    attach_kwargs = {}
    if route != "A":
        attach_kwargs["route"] = route
    attach_composite_compact_fields(
        manager,
        bundle,
        physical_c4s_from_models(models),
        pairs,
        ti.f64,
        mixture_descriptor=mixture,
        **attach_kwargs,
    )
    return manager, bundle, models


def synthetic_pair_lattice():
    """Hand-built compact pair domain: unique c_plus, two distinct normals."""
    combo_fixtures.requires("synthetic_pair_lattice", "gather_order")
    data = combo_fixtures.synthetic_pair_arrays()
    phases = data.phases
    c_plus = data.c_plus
    normals = data.normal_xyz
    physical = four_elastic()
    models = MaterialFactory.create(
        physical, composite_materials=generate_composite_boxel_runtime_configs()
    )
    padded = pad_material_configs_for_composite(physical, phases)
    manager = MaterialDomainManager(phases=phases, materials=padded, ti_type=ti.f64)
    manager.build_domains()
    pairs, mixture = descriptors_from_models(models)
    bundle = SimpleNamespace(c_plus=c_plus, normal_xyz=normals)
    return manager, bundle, models, pairs, mixture


def domain(manager: MaterialDomainManager, mat_id: int):
    matches = [d for d in manager.domains if d.mat_id == mat_id]
    assert len(matches) == 1, f"expected one domain for mat_id={mat_id}"
    return matches[0]


def voigt6(tensor: np.ndarray) -> np.ndarray:
    return np.array(
        [
            tensor[0, 0],
            tensor[1, 1],
            tensor[2, 2],
            tensor[0, 1],
            tensor[0, 2],
            tensor[1, 2],
        ],
        dtype=np.float64,
    )


def combo_output_bridge(
    name: str,
    fields: list[str] | None = None,
    *,
    rtol: float = 1e-10,
    maxiter: int = 200,
    sim_name: str | None = None,
) -> SimDataBridge:
    """Live ComBo ``SimDataBridge`` on an L2 fixture (Route A attach)."""
    params = params_for_fixture(name)
    bundle = assemble_composite_boxel_bundle(params)
    physical = four_elastic()
    models = MaterialFactory.create(
        physical,
        composite_materials=generate_composite_boxel_runtime_configs(params.pair_results),
    )
    dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
    grid = GridMetadata(dims=dims, spacing=(1.0, 1.0, 1.0), periodic=True)
    gops = GOps(dims, max(models.keys()) + 1, 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    mech_cfg = MechanicalSolverConfig(
        type="implicit_stag",
        linear_solver="cg",
        preconditioner="none",
        rtol=rtol,
        maxiter=maxiter,
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    solver_bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    return SimDataBridge(
        grid=grid,
        materials=models,
        material_configs=physical,
        microstructure_phases=bundle.runtime_material_id,
        gops=gops,
        mech_solver_bundle=solver_bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=False,
        sim_name=sim_name or f"combo_{name}",
        output_folder="/tmp/tifft_combo_campaign",
        loading_fn=lambda _step: np.zeros((3, 3), dtype=np.float64),
        composite_bundle=bundle,
        output_field_names=list(fields or ["stress", "strain"]),
    )
