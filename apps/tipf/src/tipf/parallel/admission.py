"""Which configurations the x-slab decomposition accepts.

Taichi-free: the config schema calls :func:`x_slab_refusals` while validating, and the
manager calls it again, together with every rank, before it allocates anything (see
:func:`tipf.parallel.slab.admit_x_slab`).

Admitted: ``binary_allen_cahn`` and isotropic ``multiphase_kks`` with ``solver.kind:
explicit_fd``, and ``binary_allen_cahn`` with ``solver.kind: imex_fd`` and the MINRES linear
solver (``solver.imex.linear: minres``, the default), all without mechanical forcing;
``output.format`` ``npz`` and ``vti`` are both sharded (:mod:`tipf.parallel.output`).
Everything else has no distributed implementation yet and is refused by name: ``imex_fd``
for KKS or with GMRES/FGMRES, ``implicit_fd``, a mechanical driving force and cubic
anisotropy.
"""

from __future__ import annotations

from typing import Any

ADMITTED_MODELS = ("binary_allen_cahn", "multiphase_kks")
ADMITTED_SOLVER = "explicit_fd"
IMEX_SOLVER = "imex_fd"
IMEX_MODELS = ("binary_allen_cahn",)
IMEX_LINEAR = ("minres",)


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
                f"{' and '.join(repr(s) for s in IMEX_LINEAR)} only (GMRES and FGMRES have "
                "no distributed reductions yet)"
            )
    elif kind != ADMITTED_SOLVER:
        reasons.append(
            f"solver.kind={kind!r}: x_slab supports only {ADMITTED_SOLVER!r} and, for "
            f"binary_allen_cahn, {IMEX_SOLVER!r} (implicit_fd has no distributed "
            "implementation yet)"
        )
    if config.physics.mechanical_coupling.enabled or mechanical_provider:
        reasons.append("a mechanical driving force cannot be decomposed yet")
    if config.physics.anisotropy.kind != "isotropic":
        reasons.append(
            f"physics.anisotropy.kind={config.physics.anisotropy.kind!r}: x_slab is isotropic only"
        )
    return tuple(reasons)


def refusal_message(reasons: tuple[str, ...]) -> str:
    """The error message for a refused x_slab configuration."""
    return "parallel.decomposition='x_slab' cannot run this configuration: " + "; ".join(reasons)


__all__ = [
    "ADMITTED_MODELS",
    "ADMITTED_SOLVER",
    "IMEX_LINEAR",
    "IMEX_MODELS",
    "IMEX_SOLVER",
    "refusal_message",
    "x_slab_refusals",
]
