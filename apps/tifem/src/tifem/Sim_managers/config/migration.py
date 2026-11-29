"""``config_from_legacy``: translate a legacy manager's constructor kwargs into a ``SimConfig``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tifem.Sim_managers.config.schema import (
    BCConfig,
    DamageConfig,
    DamageSolverConfig,
    ElasticParams,
    MaterialConfig,
    MechanicalSolverConfig,
    MechanicsConfig,
    MeshConfig,
    OptimizationConfig,
    OutputConfig,
    PhysicsConfig,
    SimConfig,
    SolverConfig,
    ThermalConfig,
    ThermalSolverConfig,
    TimeConfig,
)


def _infer_element_type(element_type_cls: Any) -> str:
    """Map legacy Element_Type class to config element_type string."""
    name = getattr(element_type_cls, "__name__", str(element_type_cls)).lower()
    if "hex20" in name:
        return "hex20"
    if "hex" in name or "hexahedron" in name:
        return "hex8"
    if "tet10" in name:
        return "tet10"
    if "tet" in name:
        return "tet4"
    raise ValueError(f"Cannot infer element type from '{name}'")


def _extract_material_from_law(
    law: Any,
    material_id: int = 0,
) -> MaterialConfig:
    """Build a ``MaterialConfig`` from a law's attributes (E, nu, rho, ...), defaulting to elastic."""
    E = getattr(law, "E", None) or getattr(law, "youngs_modulus", 210000.0)
    nu = getattr(law, "nu", None) or getattr(law, "poisson_ratio", 0.3)
    rho = getattr(law, "rho", None) or getattr(law, "density", 7850.0)

    elastic = ElasticParams(E=float(E), nu=float(nu), rho=float(rho))

    mat_type = type(law).__name__ if not isinstance(law, type) else law.__name__
    if mat_type in ("type", "NoneType"):
        mat_type = "Elastic"

    return MaterialConfig(
        id=material_id,
        regions=[1],
        type=mat_type,
        Elastic=elastic,
    )


def _extract_materials(kwargs: dict[str, Any]) -> list[MaterialConfig]:
    """Extract material configs from legacy kwargs."""
    law = kwargs.get("Constitutive_Law")
    if law is not None:
        return [_extract_material_from_law(law, material_id=0)]

    laws = kwargs.get("Constitutive_Laws", [])
    if laws:
        return [_extract_material_from_law(law, material_id=i) for i, law in enumerate(laws)]

    return [
        MaterialConfig(
            id=0,
            regions=[1],
            type="Elastic",
            Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
        )
    ]


def _infer_ti_type(kwargs: dict[str, Any]) -> str:
    """Map legacy ti_type to config string."""
    import taichi as ti

    ti_type = kwargs.get("ti_type", ti.f64)
    return "f32" if ti_type == ti.f32 else "f64"


def _convert_qs_mech(kwargs: dict[str, Any]) -> SimConfig:
    """Convert Sim_QS_Mech constructor kwargs to SimConfig."""
    mesh_file = kwargs.get("mesh_file", "mesh.inp")
    element_type = _infer_element_type(kwargs.get("Element_Type", "hex8"))
    steps = kwargs.get("steps", 100)

    formulation = kwargs.get("formulation", "total_lagrangian")
    return SimConfig(
        name=kwargs.get("sim_name", "quasi_static"),
        mesh=MeshConfig(file=Path(mesh_file), element_type=element_type),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(
                enabled=True,
                analysis_type="quasi_static",
                formulation=formulation,
            ),
            coupling_mode="single_physics",
        ),
        materials=_extract_materials(kwargs),
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(
                total=1.0,
                dt=1.0 / max(steps, 1),
                n_steps=steps,
            ),
            mechanical=MechanicalSolverConfig(type="newton_krylov"),
        ),
        output=OutputConfig(
            directory=Path(kwargs.get("output_folder", "results/")),
        ),
        optimization=OptimizationConfig(ti_type=_infer_ti_type(kwargs)),
    )


def _convert_evp_pff(kwargs: dict[str, Any]) -> SimConfig:
    """Convert Sim_EVP_PFF constructor kwargs to SimConfig."""
    mesh_file = kwargs.get("mesh_file", "mesh.inp")
    element_type = _infer_element_type(kwargs.get("Element_Type", "hex8"))
    steps = kwargs.get("steps", 1000)

    formulation = kwargs.get("formulation", "total_lagrangian")
    return SimConfig(
        name=kwargs.get("sim_name", "evp_pff"),
        mesh=MeshConfig(file=Path(mesh_file), element_type=element_type),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(
                enabled=True,
                analysis_type="explicit_dynamic",
                formulation=formulation,
            ),
            damage=DamageConfig(
                enabled=True,
                model="phase_field",
                coupling="staggered",
                solver_approach="history",
            ),
            coupling_mode="staggered",
        ),
        materials=_extract_materials(kwargs),
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(
                total=float(steps),
                dt="auto",
                n_steps=steps,
            ),
            mechanical=MechanicalSolverConfig(type="explicit_central_diff"),
            damage=DamageSolverConfig(),
        ),
        output=OutputConfig(
            directory=Path(kwargs.get("output_folder", "results/")),
        ),
        optimization=OptimizationConfig(ti_type=_infer_ti_type(kwargs)),
    )


def _convert_dyn_gtn(kwargs: dict[str, Any]) -> SimConfig:
    """Refuse ``Sim_Dyn_GTN``: its legacy arguments cannot describe a GTN law.

    ``damage.model='gtn'`` needs a material card with a ``GTN`` block and the ``Plastic``
    hardening it acts on (``validate_domain_material_routes`` refuses the run otherwise).
    The legacy class read those constants from ``params_file`` through its own
    ``Constitutive_Law`` class; there is no reader for that file, and the law attributes
    ``_extract_materials`` maps (E, nu, rho) only build an elastic card.
    """
    raise ValueError(
        "Sim_Dyn_GTN cannot be converted: its legacy arguments (Constitutive_Law, "
        "params_file) carry no GTN law that maps to a material card, and "
        "damage.model='gtn' requires one. Write a config.yaml whose material has "
        "Plastic and GTN blocks (see examples/fem/demos/04_gtn_round_bar/config.yaml) "
        "and run UnifiedSimManager('config.yaml').run()."
    )


def _convert_viscoplastic(kwargs: dict[str, Any]) -> SimConfig:
    """Convert Sim_ViscoPlastic constructor kwargs to SimConfig."""
    mesh_file = kwargs.get("mesh_file", "mesh.inp")
    element_type = _infer_element_type(kwargs.get("Element_Type", "hex8"))
    target_time = kwargs.get("target_time", 1.0)
    formulation = kwargs.get("formulation", "total_lagrangian")

    return SimConfig(
        name=kwargs.get("sim_name", "viscoplastic"),
        mesh=MeshConfig(file=Path(mesh_file), element_type=element_type),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(
                enabled=True,
                analysis_type="explicit_dynamic",
                formulation=formulation,
            ),
            coupling_mode="single_physics",
        ),
        materials=_extract_materials(kwargs),
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(
                total=float(target_time),
                dt="auto",
            ),
            mechanical=MechanicalSolverConfig(type="explicit_central_diff"),
        ),
        output=OutputConfig(),
        optimization=OptimizationConfig(ti_type=_infer_ti_type(kwargs)),
    )


def _convert_heat_implicit(kwargs: dict[str, Any]) -> SimConfig:
    """Convert SimHeatImplicit constructor kwargs to SimConfig."""
    return SimConfig(
        name="heat_implicit",
        mesh=MeshConfig(file=Path("mesh.inp"), element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(enabled=False),
            thermal=ThermalConfig(enabled=True),
            coupling_mode="single_physics",
        ),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(total=1.0, dt=0.01),
            thermal=ThermalSolverConfig(type="implicit"),
        ),
        optimization=OptimizationConfig(
            ti_type=_infer_ti_type(kwargs),
        ),
    )


def _convert_heat_explicit(kwargs: dict[str, Any]) -> SimConfig:
    """Convert SimHeatExplicit constructor kwargs to SimConfig."""
    return SimConfig(
        name="heat_explicit",
        mesh=MeshConfig(file=Path("mesh.inp"), element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(enabled=False),
            thermal=ThermalConfig(enabled=True),
            coupling_mode="single_physics",
        ),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(total=1.0, dt="auto"),
            thermal=ThermalSolverConfig(type="explicit"),
        ),
        optimization=OptimizationConfig(
            ti_type=_infer_ti_type(kwargs),
        ),
    )


def _convert_unified(kwargs: dict[str, Any]) -> SimConfig:
    """Convert Sim_Unified (orchestrator) kwargs to SimConfig."""
    solver_config = kwargs.get("solver_config", {})

    return SimConfig(
        name="unified",
        mesh=MeshConfig(file=Path("mesh.inp"), element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(enabled=True),
            thermal=ThermalConfig(
                enabled=True,
                coupling=solver_config.get("coupling", "staggered"),
            ),
            coupling_mode="staggered",
        ),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(
                total=1.0,
                dt=solver_config.get("dt_base", 0.01),
                adaptive=solver_config.get("enable_adaptive", False),
            ),
            thermal=ThermalSolverConfig(type="implicit"),
        ),
        optimization=OptimizationConfig(),
    )


_CONVERTER_MAP: dict[str, Any] = {
    "Sim_QS_Mech": _convert_qs_mech,
    "Sim_QS_Mech_optimized": _convert_qs_mech,  # same config as QS_Mech
    "Sim_EVP_PFF": _convert_evp_pff,
    "Sim_Dyn_GTN": _convert_dyn_gtn,
    "Sim_ViscoPlastic": _convert_viscoplastic,
    "SimHeatImplicit": _convert_heat_implicit,
    "SimHeatExplicit": _convert_heat_explicit,
    "Sim_Unified": _convert_unified,
}


def config_from_legacy(
    manager_name: str,
    **kwargs: Any,
) -> SimConfig:
    """Convert a legacy manager's constructor kwargs to a ``SimConfig``; ``ValueError`` if unknown."""
    converter = _CONVERTER_MAP.get(manager_name)
    if converter is None:
        raise ValueError(f"Unknown manager '{manager_name}'. Supported: {sorted(_CONVERTER_MAP)}")
    return converter(kwargs)


def supported_managers() -> list[str]:
    """Return list of supported legacy manager names."""
    return sorted(_CONVERTER_MAP)
