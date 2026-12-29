"""Which configurations the x-slab decomposition accepts.

Taichi-free: the config schema calls :func:`x_slab_refusals` while validating, and the
manager calls it again, together with every rank, before it allocates anything (see
:func:`tipf.parallel.slab.admit_x_slab`).

Admitted, all without mechanical forcing:

- ``binary_allen_cahn`` and ``multiphase_kks`` with ``solver.kind: explicit_fd``, the latter
  also with cubic anisotropy on a 2-D grid;
- ``binary_allen_cahn`` with ``imex_fd`` and any of its linear solvers (MINRES, GMRES, FGMRES);
- both models with ``implicit_fd`` in f64 and an inner GMRES or FGMRES; ``multiphase_kks``
  isotropic, with the frozen phi gate, the lagged prefactor and any of its concentration updates.

``output.format`` ``npz`` and ``vti`` are both sharded (:mod:`tipf.parallel.output`).
Everything else has no distributed implementation yet and is refused by name: ``imex_fd`` for
KKS, ``implicit_fd`` in f32 or with CG or BiCGSTAB, the KKS implicit step with the live gate or
the live prefactor, a mechanical driving force and any other use of cubic anisotropy. A refusal
never depends on the number of ranks.
"""

from __future__ import annotations

from typing import Any

ADMITTED_MODELS = ("binary_allen_cahn", "multiphase_kks")
ADMITTED_SOLVER = "explicit_fd"
IMEX_SOLVER = "imex_fd"
IMEX_MODELS = ("binary_allen_cahn",)
IMEX_LINEAR = ("minres", "gmres", "fgmres")
IMPLICIT_SOLVER = "implicit_fd"
IMPLICIT_MODELS = ("binary_allen_cahn", "multiphase_kks")
#: Inner Krylov methods of implicit_fd that tisolvers' Newton-Krylov runs on several ranks.
IMPLICIT_KRYLOV = ("gmres", "fgmres")
#: Folder of the output shards in the run directory; a run clears it, so the config schema
#: admits no checkpoint folder in it.
SHARD_DIR = "shards"


def x_slab_refusals(config: Any, *, mechanical_provider: bool = False) -> tuple[str, ...]:
    """Return one message per reason ``config`` cannot run as ``x_slab``; empty when it can.

    ``config`` is a ``SimConfig`` or anything with the same attributes. A config whose
    ``parallel.decomposition`` is not ``x_slab`` gives no refusal. ``mechanical_provider``
    says whether a mechanical driving-force object was injected programmatically.
    """
    parallel = getattr(config, "parallel", None)
    if getattr(parallel, "decomposition", "none") != "x_slab":
        return ()
    reasons: list[str] = []
    model = config.physics.model
    if model not in ADMITTED_MODELS:
        reasons.append(
            f"physics.model={model!r}: x_slab supports only "
            f"{' and '.join(repr(m) for m in ADMITTED_MODELS)}"
        )
    kind = config.solver.kind
    if kind == IMEX_SOLVER:
        if model in ADMITTED_MODELS and model not in IMEX_MODELS:
            reasons.append(
                f"solver.kind={kind!r} with physics.model={model!r}: x_slab runs imex_fd "
                f"for {' and '.join(repr(m) for m in IMEX_MODELS)} only"
            )
        imex = getattr(config.solver, "imex", None)
        linear = getattr(imex, "linear", "minres") if imex is not None else "minres"
        if linear not in IMEX_LINEAR:
            reasons.append(
                f"solver.imex.linear={linear!r}: x_slab runs imex_fd with "
                f"{', '.join(repr(s) for s in IMEX_LINEAR)} only"
            )
    elif kind == IMPLICIT_SOLVER:
        if model in ADMITTED_MODELS and model not in IMPLICIT_MODELS:
            reasons.append(
                f"solver.kind={kind!r} with physics.model={model!r}: x_slab runs implicit_fd "
                f"for {' and '.join(repr(m) for m in IMPLICIT_MODELS)} only"
            )
        implicit = getattr(config.solver, "implicit", None)
        if model == "multiphase_kks" and implicit is not None:
            reasons.extend(_kks_implicit_refusals(implicit))
        krylov = getattr(implicit, "krylov", "gmres") if implicit is not None else "gmres"
        if krylov not in IMPLICIT_KRYLOV:
            reasons.append(
                f"solver.implicit.krylov={krylov!r}: x_slab runs implicit_fd with "
                f"{' and '.join(repr(k) for k in IMPLICIT_KRYLOV)} only"
            )
        ti_type = config.optimization.ti_type
        if ti_type != "f64":
            reasons.append(
                f"optimization.ti_type={ti_type!r} with solver.kind={kind!r}: x_slab runs "
                "implicit_fd in f64 only"
            )
    elif kind != ADMITTED_SOLVER:
        reasons.append(
            f"solver.kind={kind!r}: x_slab supports only {ADMITTED_SOLVER!r}, "
            f"{IMPLICIT_SOLVER!r} and, for binary_allen_cahn, {IMEX_SOLVER!r}"
        )
    if config.physics.mechanical_coupling.enabled or mechanical_provider:
        reasons.append("a mechanical driving force cannot be decomposed yet")
    anisotropy = config.physics.anisotropy.kind
    if anisotropy != "isotropic" and (
        (anisotropy, model, config.solver.kind, config.grid.dims)
        != ("cubic", "multiphase_kks", "explicit_fd", 2)
    ):
        reasons.append(
            f"physics.anisotropy.kind={anisotropy!r}: x_slab runs cubic anisotropy only for "
            "'multiphase_kks' with 'explicit_fd' on a 2-D grid"
        )
    return tuple(reasons)


def _kks_implicit_refusals(implicit: Any) -> list[str]:
    """The refused options of the KKS implicit step.

    The live gate and the live prefactor make the serial Newton solve stall, so a slab run
    would have no converged trajectory to be compared with.
    """
    reasons = []
    gate = getattr(implicit, "phi_gate", "frozen")
    if gate != "frozen":
        reasons.append(
            f"solver.implicit.phi_gate={gate!r}: x_slab runs the KKS implicit step with the "
            "'frozen' gate only"
        )
    if not getattr(implicit, "lagged_prefactor", True):
        reasons.append(
            "solver.implicit.lagged_prefactor=False: x_slab runs the KKS implicit step with the "
            "lagged prefactor only"
        )
    return reasons


def refusal_message(reasons: tuple[str, ...]) -> str:
    """The error message for a refused x_slab configuration."""
    return "parallel.decomposition='x_slab' cannot run this configuration: " + "; ".join(reasons)


__all__ = [
    "ADMITTED_MODELS",
    "ADMITTED_SOLVER",
    "IMEX_LINEAR",
    "IMEX_MODELS",
    "IMEX_SOLVER",
    "IMPLICIT_KRYLOV",
    "IMPLICIT_MODELS",
    "IMPLICIT_SOLVER",
    "SHARD_DIR",
    "refusal_message",
    "x_slab_refusals",
]
