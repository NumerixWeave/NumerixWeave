"""How much too stiff an even grid makes a stack of layers; NumPy only, no Taichi.

With ``solver.fft.nyquist`` ``component`` or ``plane`` the strain that alternates from voxel to
voxel along an even axis is left out. Layers with an odd number of voxels need it. For one modulus
``M_j`` per plane the stiffness in series is then too high by ``1 / (1 - (s1/s0)^2) - 1`` with
``s0 = sum 1/M_j`` and ``s1 = sum (-1)^j / M_j``.

Only layers that fill the cell are checked. Other cells, for example with layers in only a part of
the cell, give no estimate, although their result can be affected too.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    ElasticAnisotropicParams,
    J2PlasticParams,
    MaterialConfig,
    SimConfig,
)

#: Estimates below this are not reported.
THRESHOLD = 0.01
#: An axis has layers when one phase holds at least this share of every plane normal to it.
LAYER_SHARE = 0.9
_AXES = "xyz"
#: Place of the component ``ij`` in ``C_voigt``, whose order is 11, 22, 33, 12, 13, 23.
_VOIGT = np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])
#: Types in lower case with a parameter block of their own; small strain has no such laws.
_FINITE_STRAIN_TYPES = frozenset(
    {
        "elasticanisotropic",
        "hgo",
        "hyperelastichgo",
        "hyperelasticneohookeanlogj",
        "j2finitestrain",
        "logstrainhill",
    }
)


@dataclass(frozen=True)
class LayerError:
    """The layers normal to ``axis`` come out too stiff by the relative ``error``."""

    axis: str
    voxels: int
    error: float


def _isotropic(K: float, G: float) -> np.ndarray:
    one = np.eye(3)
    shear = np.einsum("ik,jl->ijkl", one, one) + np.einsum("il,jk->ijkl", one, one)
    return (K - 2.0 * G / 3.0) * np.einsum("ij,kl->ijkl", one, one) + G * shear


def _from_e_nu(E: float, nu: float) -> np.ndarray:
    return _isotropic(E / (3.0 * (1.0 - 2.0 * nu)), E / (2.0 * (1.0 + nu)))


def _anisotropic(params: ElasticAnisotropicParams) -> np.ndarray:
    return np.asarray(params.C_voigt, dtype=np.float64)[_VOIGT][:, :, _VOIGT]


def _own_stiffness(material: MaterialConfig, formulation: str) -> np.ndarray | None:
    """Elastic start stiffness in the material frame, from the block that ``MaterialFactory`` reads.

    A card may carry a second block that its law ignores. ``None`` for HGO phases, and for cards
    that the factory refuses.
    """
    kind = material.type.strip().lower()
    elastic = material.Elastic
    if formulation == "small_strain":
        if kind in _FINITE_STRAIN_TYPES:
            return None
    elif kind == "logstrainhill":
        hill = material.Hill
        return None if hill is None else _isotropic(hill.K, hill.mu)
    elif kind == "j2finitestrain":
        plastic = material.Plastic
        return _isotropic(plastic.K, plastic.mu) if isinstance(plastic, J2PlasticParams) else None
    elif kind == "elasticanisotropic":
        return None if material.Anisotropic is None else _anisotropic(material.Anisotropic)
    elif kind in ("hyperelastichgo", "hgo"):
        return None
    elif kind == "hyperelasticneohookeanlogj":
        rubber = material.NeoHookeanLogJ
        if rubber is None:
            return None
        if rubber.parameterization == "lame":
            return _isotropic(rubber.lam + 2.0 * rubber.mu / 3.0, rubber.mu)
        return _from_e_nu(rubber.E, rubber.nu)
    if elastic is None:
        return None
    if isinstance(elastic, BulkShearElasticParams):
        return _isotropic(elastic.K, elastic.G)
    if isinstance(elastic, ElasticAnisotropicParams):
        return _anisotropic(elastic)
    return _from_e_nu(elastic.E, elastic.nu)


def elastic_stiffness(
    material: MaterialConfig, formulation: str = "small_strain"
) -> np.ndarray | None:
    """``C_ijkl`` of the undamaged, unloaded phase in the frame of the cell, or ``None``."""
    own = _own_stiffness(material, formulation)
    orientation = material.orientation
    if own is None or orientation is None:
        return own
    # The entry that MaterialDomainManager takes: the first assignment of this id, else entry 0.
    entry = next((a.orient_id for a in orientation.assignments if material.id in a.mat_ids), 0)
    turn = orientation.get_R_matrices()[entry]
    return np.einsum("ai,bj,ck,dl,ijkl->abcd", turn, turn, turn, turn, own, optimize=True)


def _plane_counts(phases: np.ndarray, ids: np.ndarray) -> list[np.ndarray] | None:
    """Voxels of each phase in every plane normal to x, y and z; ``None`` for an unknown phase."""
    n = len(ids)
    counts = [np.zeros((size, n), dtype=np.int64) for size in phases.shape]
    rows = n * np.arange(phases.shape[1])[:, None]
    columns = n * np.arange(phases.shape[2])
    # Plane by plane, so that a large cell needs no second array of its size.
    for x, plane in enumerate(phases):
        slot = np.minimum(np.searchsorted(ids, plane), n - 1)
        if np.any(ids[slot] != plane):
            return None
        by_row = np.bincount((slot + rows).ravel(), minlength=counts[1].size).reshape(-1, n)
        counts[0][x] = by_row.sum(axis=0)
        counts[1] += by_row
        counts[2] += np.bincount((slot + columns).ravel(), minlength=counts[2].size).reshape(-1, n)
    return counts


def _error_across(
    axis: int, counts: np.ndarray, cards: Sequence[MaterialConfig], formulation: str
) -> float:
    """The closed form of the module text with 3x3 matrices, for one normal and two shears at once.

    ``counts`` holds the voxels of each card in every plane. The matrix of a phase is ``C_iaka``
    for the axis ``a``. The largest relative error over all directions of the traction is that of
    the largest eigenvalue of ``s0^-1 s1``. 0 without layers or without a stiffness of a layer.
    """
    if np.any(counts.max(axis=1) / counts.sum(axis=1) < LAYER_SHARE):
        return 0.0
    held, layer = np.unique(counts.argmax(axis=1), return_inverse=True)
    if len(held) < 2:
        return 0.0
    known = []
    for slot in held:
        stiffness = elastic_stiffness(cards[slot], formulation)
        if stiffness is None:
            return 0.0
        known.append(stiffness[:, axis, :, axis])
    soft = np.linalg.inv(np.stack(known))[layer]
    s0 = soft.sum(axis=0)
    s1 = soft[0::2].sum(axis=0) - soft[1::2].sum(axis=0)
    lower = np.linalg.cholesky(s0)
    ratio = np.linalg.eigvalsh(np.linalg.solve(lower, np.linalg.solve(lower, s1).T))
    return float(1.0 / (1.0 - np.abs(ratio).max() ** 2) - 1.0)


def layer_errors(
    phases: np.ndarray,
    materials: Sequence[MaterialConfig],
    formulation: str = "small_strain",
) -> tuple[float, float, float]:
    """Relative error of the stiffness across layers normal to x, y and z.

    It is the error of the elastic start stiffness, the largest over tension and shear across the
    layers. An axis has layers when one phase holds at least :data:`LAYER_SHARE` of every plane
    normal to it; each plane then counts as this phase. The value is exact for linear elasticity
    when the planes are pure. It is 0 for an axis without layers, which is not checked, and where
    the stiffness of a layer is not known.
    """
    none = (0.0, 0.0, 0.0)
    if phases.ndim != 3 or 0 in phases.shape or all(size % 2 for size in phases.shape):
        return none
    cards = sorted(materials, key=lambda material: material.id)
    counts = _plane_counts(phases, np.array([material.id for material in cards]))
    if counts is None:
        return none
    x, y, z = (
        0.0 if size % 2 else _error_across(axis, counts[axis], cards, formulation)
        for axis, size in enumerate(phases.shape)
    )
    return x, y, z


def can_miss_layers(config: SimConfig) -> bool:
    """Whether the solver of this case leaves the alternating strain out; reads no phase map.

    ``displacement_jfft`` keeps it whatever ``nyquist`` says. The stiffness of composite boxels is
    computed inside the solver, so there is nothing to estimate from.
    """
    return (
        config.physics.mechanics.enabled
        and config.solver.fft.nyquist != "native"
        and config.solver.mechanical.formulation != "displacement_jfft"
        and config.microstructure.type != "composite_boxel_bundle"
        and len(config.materials) > 1
        and any(size % 2 == 0 for size in config.grid.dims)
    )


def unresolved_layers(config: SimConfig, phases: np.ndarray) -> tuple[LayerError, ...]:
    """The axes whose layers come out too stiff by more than :data:`THRESHOLD`."""
    if not can_miss_layers(config):
        return ()
    errors = layer_errors(phases, config.materials, config.physics.mechanics.formulation)
    return tuple(
        LayerError(axis, int(size), error)
        for axis, size, error in zip(_AXES, phases.shape, errors, strict=True)
        if error > THRESHOLD
    )


def describe(found: Sequence[LayerError], nyquist: str) -> str:
    """One message for all axes in ``found``."""
    axes = " and ".join(item.axis for item in found)
    sizes = " and ".join(
        f"about {100.0 * item.error:.1f} % too high across layers normal to {item.axis} "
        f"({item.voxels} voxels)"
        for item in found
    )
    return (
        f"Some layers normal to {axes} have an odd number of voxels. An even number of voxels "
        f"along {axes} cannot resolve them when solver.fft.nyquist is {nyquist}. Estimated elastic "
        f"stiffness at the start, the largest error over tension and shear: {sizes}. What helps: "
        f"an even number of voxels in each layer, an odd number of voxels along {axes}, or "
        "solver.fft.nyquist: native with mechanical_scheme rotated or fd. This check covers only "
        "layers that fill the cell."
    )


__all__ = [
    "LAYER_SHARE",
    "THRESHOLD",
    "LayerError",
    "can_miss_layers",
    "describe",
    "elastic_stiffness",
    "layer_errors",
    "unresolved_layers",
]
