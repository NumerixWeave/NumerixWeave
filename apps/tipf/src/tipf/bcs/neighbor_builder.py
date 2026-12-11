"""Compile field-specific boundary policies into uniform-grid neighbor maps.

Each unique face-kind signature gets one map and one fill kernel. Exterior links: periodic
wraps to the opposite face, homogeneous Neumann clamps to the boundary cell, Dirichlet
reflects inward; exact Dirichlet values are written by :mod:`tipf.bcs.apply`.

On a :class:`~tipf.grid.slab_grid.SlabGrid` the *global* policy is compiled into storage
indices of the rank's slab. Along the cut axis x an owned cell's neighbor is resolved in
global indices first and then shifted by the same offset in storage, so:

- a link across an internal cut indexes the neighbouring rank's ghost plane;
- a periodic link across the domain edge indexes the ghost plane too, which the halo
  exchange fills with the wrapped plane (from the peer rank, or locally at R = 1);
- a Neumann link clamps to the cell itself, keeping the centre/neighbor index equality the
  antitrapping face flux uses to detect a zero-flux face;
- a Dirichlet link reflects inward; on a one-plane slab the reflected point is a ghost.

Ghost and padding planes map to themselves; no stage reads them. y and z are not cut and
resolve as on the serial grid.
"""

from collections.abc import Mapping

import taichi as ti

from tipf.bcs.schema import BCConfig, FieldBCConfig
from tipf.grid.neighbor_map import NeighborMap2D, NeighborMap3D
from tipf.grid.slab_grid import is_slab_grid

_BC_PERIODIC: int = 0
_BC_NEUMANN: int = 1
_BC_DIRICHLET: int = 2

_FACE_NAMES_2D = ("x_min", "x_max", "y_min", "y_max")
_FACE_NAMES_3D = (*_FACE_NAMES_2D, "z_min", "z_max")


@ti.func
def _resolve_face_neighbor(index, size, last, min_kind: ti.template(), max_kind: ti.template()):
    """Resolve a one-cell exterior index without a per-lane control-flow fork."""
    lower = -index
    if ti.static(min_kind == _BC_PERIODIC):
        lower = size + index
    elif ti.static(min_kind == _BC_NEUMANN):
        lower = 0

    upper = 2 * last - index
    if ti.static(max_kind == _BC_PERIODIC):
        upper = index - size
    elif ti.static(max_kind == _BC_NEUMANN):
        upper = last

    return ti.select(index < 0, lower, ti.select(index >= size, upper, index))


@ti.func
def _resolve_cut_neighbor(index, size, last, min_kind: ti.template(), max_kind: ti.template()):
    """Resolve a global neighbor along the cut axis, leaving periodic links unwrapped.

    The ghost plane past a periodic edge holds the wrapped plane, so the unwrapped index,
    shifted into storage, already addresses the right value.
    """
    lower = -index
    if ti.static(min_kind == _BC_PERIODIC):
        lower = index
    elif ti.static(min_kind == _BC_NEUMANN):
        lower = 0

    upper = 2 * last - index
    if ti.static(max_kind == _BC_PERIODIC):
        upper = index
    elif ti.static(max_kind == _BC_NEUMANN):
        upper = last

    return ti.select(index < 0, lower, ti.select(index >= size, upper, index))


def _bc_code(kind: str) -> int:
    """Encode one validated face kind for a compile-time kernel argument."""
    if kind == "periodic":
        return _BC_PERIODIC
    if kind == "neumann":
        return _BC_NEUMANN
    if kind == "dirichlet":
        return _BC_DIRICHLET
    raise ValueError(f"Unsupported boundary kind {kind!r}.")


def _field_policy(bc_cfg: FieldBCConfig | BCConfig, ndim: int) -> FieldBCConfig:
    """Resolve the one field policy accepted by the low-level map builder."""
    if isinstance(bc_cfg, FieldBCConfig):
        return bc_cfg
    if isinstance(bc_cfg, BCConfig) and not bc_cfg.fields:
        # Only the empty all-periodic BCConfig is unambiguous without a field name.
        return FieldBCConfig.uniform("periodic", ndim)
    if isinstance(bc_cfg, BCConfig):
        raise TypeError(
            "A populated BCConfig is field-keyed; pass one FieldBCConfig or "
            "use build_field_neighbor_maps()."
        )
    raise TypeError(f"Expected FieldBCConfig or BCConfig, got {type(bc_cfg).__name__}.")


def _compile_face_codes(policy: FieldBCConfig, ndim: int) -> tuple[int, ...]:
    """Compile active face kinds once and reject incomplete low-level input."""
    names = _FACE_NAMES_2D if ndim == 2 else _FACE_NAMES_3D
    missing = [name for name in names if getattr(policy, name) is None]
    if missing:
        raise ValueError(f"Boundary policy is missing active faces: {missing!r}.")
    return tuple(_bc_code(getattr(policy, name).kind) for name in names)


def _map_ndim(nmap: NeighborMap2D | NeighborMap3D) -> int:
    if isinstance(nmap, NeighborMap2D):
        return 2
    if isinstance(nmap, NeighborMap3D):
        return 3
    raise TypeError(f"Expected NeighborMap2D or NeighborMap3D, got {type(nmap).__name__}.")


def _fill_compiled(nmap: NeighborMap2D | NeighborMap3D, codes: tuple[int, ...], grid=None) -> None:
    """Launch exactly one topology kernel for one compiled signature."""
    if grid is not None and is_slab_grid(grid):
        # Per-rank extents are runtime arguments: every rank compiles the same kernel.
        extents = (grid.owned_start, grid.owned_count, grid.global_size[0], grid.halo)
        if isinstance(nmap, NeighborMap2D):
            _kernel_set_slab_2d(nmap, *codes, *extents)
            return
        if isinstance(nmap, NeighborMap3D):
            _kernel_set_slab_3d(nmap, *codes, *extents)
            return
    if isinstance(nmap, NeighborMap2D):
        _kernel_set_per_face_2d(nmap, *codes)
        return
    if isinstance(nmap, NeighborMap3D):
        _kernel_set_per_face_3d(nmap, *codes)
        return
    raise TypeError(f"Expected NeighborMap2D or NeighborMap3D, got {type(nmap).__name__}.")


def build_neighbor_map(
    grid,
    bc_cfg: FieldBCConfig | BCConfig,
    *,
    neighbor_map: NeighborMap2D | NeighborMap3D | None = None,
):
    """Fill ``neighbor_map`` (default: the grid's primary map) from one field policy."""
    nmap = grid.primary_neighbor_map if neighbor_map is None else neighbor_map
    ndim = _map_ndim(nmap)
    policy = _field_policy(bc_cfg, ndim)
    codes = _compile_face_codes(policy, ndim)
    _fill_compiled(nmap, codes, grid)
    return nmap


def build_field_neighbor_maps(
    grid,
    policies: Mapping[str, FieldBCConfig],
    *,
    primary_field: str = "phis",
) -> dict[str, NeighborMap2D | NeighborMap3D]:
    """Build one map per unique field-topology signature; the primary field reuses the grid's map.

    Dirichlet values do not enter the signature: they affect writeback, not topology.
    """
    if primary_field not in policies:
        raise ValueError(f"Missing primary boundary field {primary_field!r}.")

    primary_map = grid.primary_neighbor_map
    ndim = _map_ndim(primary_map)
    compiled = {name: _compile_face_codes(policy, ndim) for name, policy in policies.items()}

    primary_codes = compiled[primary_field]
    _fill_compiled(primary_map, primary_codes, grid)
    maps_by_signature = {primary_codes: primary_map}
    result = {primary_field: primary_map}

    for field_name, codes in compiled.items():
        if field_name == primary_field:
            continue
        nmap = maps_by_signature.get(codes)
        if nmap is None:
            nmap = grid.allocate_neighbor_map()
            _fill_compiled(nmap, codes, grid)
            maps_by_signature[codes] = nmap
        result[field_name] = nmap
    return result


@ti.kernel
def _kernel_set_per_face_2d(
    nmap: ti.template(),
    x_min_kind: ti.template(),
    x_max_kind: ti.template(),
    y_min_kind: ti.template(),
    y_max_kind: ti.template(),
):
    """Populate a 2-D map with compile-time face-kind dispatch."""
    for i, j in nmap.field:
        m = int((nmap.stencil - 1) / 2)
        for s in ti.static(range(nmap.stencil)):
            x_neighbor = i - (m - s)
            y_neighbor = j - (m - s)

            x_neighbor = _resolve_face_neighbor(
                x_neighbor, nmap.d_size[0], nmap.nx, x_min_kind, x_max_kind
            )
            y_neighbor = _resolve_face_neighbor(
                y_neighbor, nmap.d_size[1], nmap.ny, y_min_kind, y_max_kind
            )

            nmap.field[i, j].x[s] = x_neighbor
            nmap.field[i, j].y[s] = y_neighbor


@ti.kernel
def _kernel_set_per_face_3d(
    nmap: ti.template(),
    x_min_kind: ti.template(),
    x_max_kind: ti.template(),
    y_min_kind: ti.template(),
    y_max_kind: ti.template(),
    z_min_kind: ti.template(),
    z_max_kind: ti.template(),
):
    """Populate a 3-D map with six independent compile-time face kinds."""
    for i, j, k in nmap.field:
        m = int((nmap.stencil - 1) / 2)
        for s in ti.static(range(nmap.stencil)):
            x_neighbor = i - (m - s)
            y_neighbor = j - (m - s)
            z_neighbor = k - (m - s)

            x_neighbor = _resolve_face_neighbor(
                x_neighbor, nmap.d_size[0], nmap.nx, x_min_kind, x_max_kind
            )
            y_neighbor = _resolve_face_neighbor(
                y_neighbor, nmap.d_size[1], nmap.ny, y_min_kind, y_max_kind
            )
            z_neighbor = _resolve_face_neighbor(
                z_neighbor, nmap.d_size[2], nmap.nz, z_min_kind, z_max_kind
            )

            nmap.field[i, j, k].x[s] = x_neighbor
            nmap.field[i, j, k].y[s] = y_neighbor
            nmap.field[i, j, k].z[s] = z_neighbor


@ti.func
def _slab_x_neighbor(
    i, offset, x_start, owned, n_global, halo, min_kind: ti.template(), max_kind: ti.template()
):
    """Storage x index of the neighbor at ``offset`` of storage plane ``i``."""
    x_neighbor = i
    if i >= halo and i < halo + owned:
        gx = i - halo + x_start
        resolved = _resolve_cut_neighbor(gx + offset, n_global, n_global - 1, min_kind, max_kind)
        x_neighbor = i + (resolved - gx)
    return x_neighbor


@ti.kernel
def _kernel_set_slab_2d(
    nmap: ti.template(),
    x_min_kind: ti.template(),
    x_max_kind: ti.template(),
    y_min_kind: ti.template(),
    y_max_kind: ti.template(),
    x_start: ti.i32,
    owned: ti.i32,
    n_global: ti.i32,
    halo: ti.i32,
):
    """Populate a 2-D slab map: x from the global policy in storage indices, y as serial."""
    for i, j in nmap.field:
        m = int((nmap.stencil - 1) / 2)
        for s in ti.static(range(nmap.stencil)):
            x_neighbor = _slab_x_neighbor(
                i, s - m, x_start, owned, n_global, halo, x_min_kind, x_max_kind
            )
            y_neighbor = _resolve_face_neighbor(
                j - (m - s), nmap.d_size[1], nmap.ny, y_min_kind, y_max_kind
            )
            nmap.field[i, j].x[s] = x_neighbor
            nmap.field[i, j].y[s] = y_neighbor


@ti.kernel
def _kernel_set_slab_3d(
    nmap: ti.template(),
    x_min_kind: ti.template(),
    x_max_kind: ti.template(),
    y_min_kind: ti.template(),
    y_max_kind: ti.template(),
    z_min_kind: ti.template(),
    z_max_kind: ti.template(),
    x_start: ti.i32,
    owned: ti.i32,
    n_global: ti.i32,
    halo: ti.i32,
):
    """Populate a 3-D slab map: x from the global policy in storage indices, y and z as serial."""
    for i, j, k in nmap.field:
        m = int((nmap.stencil - 1) / 2)
        for s in ti.static(range(nmap.stencil)):
            x_neighbor = _slab_x_neighbor(
                i, s - m, x_start, owned, n_global, halo, x_min_kind, x_max_kind
            )
            y_neighbor = _resolve_face_neighbor(
                j - (m - s), nmap.d_size[1], nmap.ny, y_min_kind, y_max_kind
            )
            z_neighbor = _resolve_face_neighbor(
                k - (m - s), nmap.d_size[2], nmap.nz, z_min_kind, z_max_kind
            )
            nmap.field[i, j, k].x[s] = x_neighbor
            nmap.field[i, j, k].y[s] = y_neighbor
            nmap.field[i, j, k].z[s] = z_neighbor


__all__ = ["build_field_neighbor_maps", "build_neighbor_map"]
