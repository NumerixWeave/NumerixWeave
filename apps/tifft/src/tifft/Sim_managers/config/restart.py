"""Which configurations can write and continue checkpoints, and where the files go.

Pure functions of the config, without Taichi, so that the schema can call them and every rank gets
the same answer. :mod:`tifft.Sim_managers.restart` saves the strain, the stress, the damage with its
history and the plastic history. A route that keeps more state than that, or whose restart has no
test, is refused by name before the run starts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tifft.parallel.admission import ADMITTED_CRITERIA, ADMITTED_FORMATS, solves_by_newton

_MATERIAL_TYPES = ("Elastic", "ElasticAnisotropic", "PowerLawSimp", "J2FiniteStrain")
_OTHER_LAWS = ("HGO", "Hill", "NeoHookeanLogJ", "Behaviour")


def restart_in_use(config: Any) -> bool:
    """Whether a run of ``config`` writes checkpoints or continues one."""
    return config.restart.checkpoint_frequency > 0 or config.restart.restart_from is not None


def checkpoint_folder(config: Any) -> Path:
    """The folder of the checkpoints this run writes.

    The default lies beside ``output.directory`` and not inside: a serial run empties that one.
    """
    if config.restart.checkpoint_directory is not None:
        return Path(config.restart.checkpoint_directory)
    output = Path(config.output.directory).resolve()
    return output.with_name(f"{output.name}_checkpoints")


def restart_refusals(config: Any) -> tuple[str, ...]:
    """One message per reason ``config`` cannot be checkpointed; empty when it can."""
    if not restart_in_use(config):
        return ()
    reasons: list[str] = []

    def only(path: str, value: Any, *admitted: Any) -> None:
        if value not in admitted:
            wanted = " or ".join(repr(v) for v in admitted)
            reasons.append(f"{path}={value!r}: checkpoints work with {wanted} only")

    if config.composite_boxel is not None or (
        config.microstructure.type == "composite_boxel_bundle"
    ):
        reasons.append("composite_boxel: the state of composite voxels is not in a checkpoint")
    mechanical = config.solver.mechanical
    only("solver.route", config.solver.route, "residual")
    only("solver.mechanical.formulation", mechanical.formulation, "strain_galerkin")
    only("solver.mechanical.nonlinear_mode", mechanical.nonlinear_mode, "auto", "linear", "newton")
    only("loading.control", config.loading.control, "strain", "deformation_gradient")
    only("output.format", config.output.format, *ADMITTED_FORMATS)
    for material in config.materials:
        where = f"materials id {material.id}"
        only(f"{where}: type", material.type, *_MATERIAL_TYPES)
        reasons.extend(
            f"{where}: {name}: the state of this law is not in a checkpoint"
            for name in _OTHER_LAWS
            if getattr(material, name) is not None
        )
        if material.Criterion is not None:
            only(f"{where}: Criterion.model", material.Criterion.model, *ADMITTED_CRITERIA)
    if config.physics.damage.enabled:
        _damage_refusals(config, only, reasons)
    return tuple(reasons)


def _damage_refusals(config: Any, only: Any, reasons: list[str]) -> None:
    if solves_by_newton(config):
        reasons.append(
            "physics.damage.enabled=True: checkpoints of a damaged run work without plasticity, "
            "finite strain or Newton steps only"
        )
    damage = config.physics.damage
    only("physics.damage.frozen", damage.frozen, False)
    only("physics.damage.a1_latch", damage.a1_latch, "live")
    # A seed only sets the damage and its history before the first step; a checkpoint holds both.
    if any(seed.type != "pattern" or seed.family != "at2" for seed in damage.initial_damage or ()):
        reasons.append(
            "physics.damage.initial_damage: checkpoints work with seeds of type 'pattern' and "
            "family 'at2' only"
        )
    for material in config.materials:
        model = material.PF_model
        if model is not None:
            where = f"materials id {material.id}: PF_model"
            only(f"{where}.pf_type", model.pf_type, "spall")
            only(f"{where}.mechanical_degradation", model.mechanical_degradation, "isotropic")
    solver = config.solver.damage
    if solver is None:
        return
    only("solver.damage.phi_solver.type", solver.phi_solver.type, "cg")
    if solver.phi_solver.type == "cg":  # the bounded solvers resolve to "bounds"
        only("solver.damage.irreversibility", solver.resolved_irreversibility, "history")
    only("solver.damage.relinearise_coefficients", solver.relinearise_coefficients, False)
    only("solver.damage.enable_energy_diagnostics", solver.enable_energy_diagnostics, False)
    for name in ("viscosity", "tangent_floor_over_a0", "coupled_correction"):
        if getattr(solver, name) is not None:
            reasons.append(f"solver.damage.{name}: its state is not in a checkpoint")
    if solver.anderson is not None and solver.anderson.enabled:
        reasons.append("solver.damage.anderson: its state is not in a checkpoint")


__all__ = ["checkpoint_folder", "restart_in_use", "restart_refusals"]
