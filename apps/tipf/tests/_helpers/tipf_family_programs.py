"""Rank programs for x-slab family members that the scenario tables of the KKS and IMEX
programs do not hold.

The extra scenarios are added to those tables inside the rank (and in the test process by
:func:`precision`), never at import, so the tests that run every scenario of a table keep
their own set.
"""

from __future__ import annotations

from typing import Any

#: KKS scenarios, in the format of ``tipf_kks_slab_programs.SCENARIOS``.
KKS_EXTRA: dict[str, tuple] = {
    # The mirror of mixed_policies_2d: phis bounded (Neumann) along the cut axis and c
    # periodic, so the slab partition is bounded while the c-topology fields wrap.
    "phis_bounded_c_periodic_2d": (
        (22, 12),
        "CASE_2",
        1.0,
        {"x": "neumann", "y": "periodic"},
        {"x": "periodic", "y": "neumann"},
        "f64",
    ),
    # KKS in 2-D single precision.
    "case5_2d_f32": ((23, 13), "CASE_5", 3.0, {}, {}, "f32"),
    # phis Dirichlet on x_max, whose rank owns one plane at R = 3 (4 planes: 2, 1, 1), so the
    # face's inward neighbour is a ghost plane; Neumann elsewhere.
    "phis_dirichlet_width1_2d": ((4, 12), "CASE_2", 1.0, {}, {}, "f64"),
    # phis Dirichlet on x_min and x_max with different values, wider slabs.
    "phis_dirichlet_x_2d": ((22, 12), "CASE_2", 1.0, {"y": "periodic"}, {"y": "periodic"}, "f64"),
}

#: Dirichlet faces of ``phis`` (three-component values) set on top of the scenario's faces.
#: CASE_2 holds nearly pure phase 2 on both x faces, so these values keep the first steps
#: inside the explicit concentration limit (a pure phase 3 face drives c out of [0, 1] in
#: the first step, serially as well).
PHIS_DIRICHLET: dict[str, dict[str, list[float]]] = {
    "phis_dirichlet_width1_2d": {"x_max": [0.0, 1.0, 0.0]},
    "phis_dirichlet_x_2d": {"x_min": [0.0, 1.0, 0.0], "x_max": [0.01, 0.98, 0.01]},
}

#: IMEX scenarios, in the format of ``tipf_imex_slab_programs.IMEX_SCENARIOS``.
IMEX_EXTRA: dict[str, tuple] = {
    # 3-D single precision with Dirichlet faces on the cut axis.
    "imex_3d_dirichlet_x_f32": (
        (8, 5, 4),
        {
            "x_min": ("dirichlet", 0.8),
            "x_max": ("dirichlet", 0.2),
            "y": "periodic",
            "z": "neumann",
        },
        "f32",
    ),
}


def precision(name: str) -> str:
    """The working precision of an extra scenario."""
    table = KKS_EXTRA if name in KKS_EXTRA else IMEX_EXTRA
    return table[name][-1]


def _install() -> None:
    import tipf_imex_slab_programs
    import tipf_kks_slab_programs

    tipf_kks_slab_programs.SCENARIOS.update(KKS_EXTRA)
    tipf_imex_slab_programs.IMEX_SCENARIOS.update(IMEX_EXTRA)
    config = tipf_kks_slab_programs.scenario_config
    if getattr(config, "_with_phis_dirichlet", False):
        return

    def with_phis_dirichlet(name: str, directory: Any, **kwargs: Any) -> dict[str, Any]:
        raw = config(name, directory, **kwargs)
        for face, value in PHIS_DIRICHLET.get(name, {}).items():
            raw["bc"]["fields"]["phis"][face] = {"kind": "dirichlet", "value": list(value)}
        return raw

    with_phis_dirichlet._with_phis_dirichlet = True
    tipf_kks_slab_programs.scenario_config = with_phis_dirichlet


def rank_kks_compare(ctx: Any, names: list[str], root: str) -> dict[str, Any]:
    """``tipf_kks_slab_programs.rank_compare`` on extra KKS scenarios."""
    from tipf_kks_slab_programs import rank_compare

    _install()
    return rank_compare(ctx, names, root)


def rank_kks_faulty_exchange(
    ctx: Any, name: str, root: str, skipped: tuple[str, ...]
) -> dict[str, Any]:
    """``tipf_kks_slab_programs.rank_faulty_exchange`` on an extra KKS scenario."""
    from tipf_kks_slab_programs import rank_faulty_exchange

    _install()
    return rank_faulty_exchange(ctx, name, root, skipped)


def rank_kks_without_wrap(ctx: Any, name: str, root: str) -> dict[str, Any]:
    """An extra KKS scenario whose exchanges are all bound bounded along x (the periodic wrap
    of the c-topology fields dropped, everything else intact); serial on rank 0."""
    from pathlib import Path

    from tipf_kks_slab_programs import build, trajectory

    import tipf.parallel.slab as slab

    _install()
    original = slab.x_periodic
    slab.x_periodic = lambda face_codes: False
    try:
        manager = build(name, Path(root) / "no_wrap", context=ctx, check_halos=False)
    finally:
        slab.x_periodic = original
    result = {"slab": trajectory(manager), "start": manager._grid.owned_start}
    if ctx.rank == 0:
        result["serial"] = trajectory(build(name, Path(root) / "s", decomposition="none"))
    return result


def rank_imex_compare(ctx: Any, names: list[str], root: str) -> dict[str, Any]:
    """``tipf_imex_slab_programs.rank_imex_compare`` on extra IMEX scenarios."""
    from tipf_imex_slab_programs import rank_imex_compare as compare

    _install()
    return compare(ctx, names, root)


__all__ = [
    "IMEX_EXTRA",
    "KKS_EXTRA",
    "PHIS_DIRICHLET",
    "precision",
    "rank_imex_compare",
    "rank_kks_compare",
    "rank_kks_faulty_exchange",
    "rank_kks_without_wrap",
]
