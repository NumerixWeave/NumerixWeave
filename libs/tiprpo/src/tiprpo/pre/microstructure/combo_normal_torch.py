"""PyTorch ComBoNormal composite-boxel volume fractions and interface normals.

Entry point: :func:`supervoxelize_image_torch`. Inputs are z-y-x indexed
(``image[z, y, x]``, ``L = (Lz, Ly, Lx)``, ``voxel_size = (sz, sy, sx)``);
returned normals are in (x, y, z) order and point out of phase 1 into phase 0.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    import torch


TensorLike3 = Union[Sequence[int], "torch.Tensor"]
FloatSeq3 = Union[Sequence[float], "torch.Tensor"]


def _require_torch():
    """Import torch lazily (optional ``ml`` extra)."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "ComBoNormal Torch helpers require the optional 'ml' extra; "
            "install it with `pip install nw-tiprpo[ml]`."
        ) from exc
    return torch


@dataclass(frozen=True)
class SupervoxelResult:
    """Container returned by :func:`supervoxelize_image_torch`."""

    vol_frac: torch.Tensor  # [nz_c, ny_c, nx_c]
    normal: torch.Tensor  # [nz_c, ny_c, nx_c, 3], xyz vectors
    normal_classic: torch.Tensor  # [nz_c, ny_c, nx_c, 3], xyz vectors
    combi_mat: torch.Tensor  # uint8: 0 / 1 pure phase, 2 composite
    iface: torch.Tensor | None = None  # fine grid [nz, ny, nx] interface strength


def _as_3_tuple_int(x: TensorLike3, name: str) -> tuple[int, int, int]:
    torch = _require_torch()
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().tolist()
    if len(x) != 3:
        raise ValueError(f"{name} must have length 3, got {x!r}")
    return int(x[0]), int(x[1]), int(x[2])


def _as_tensor3(
    x: FloatSeq3, *, device: torch.device, dtype: torch.dtype, name: str
) -> torch.Tensor:
    torch = _require_torch()
    t = torch.as_tensor(x, device=device, dtype=dtype)
    if t.numel() != 3:
        raise ValueError(f"{name} must have length 3, got shape {tuple(t.shape)}")
    return t.reshape(3)


def _validate_binary_image(img: torch.Tensor) -> None:
    if img.ndim != 3:
        raise ValueError(f"img must be a 3D tensor with shape [nz, ny, nx], got {tuple(img.shape)}")
    vmin = img.min().item()
    vmax = img.max().item()
    if not (vmin == 0 and vmax == 1):
        raise ValueError(
            "img is expected to contain binary phase labels 0 and 1 only; "
            f"got min={vmin!r}, max={vmax!r}"
        )


def _block_mean_zyx(img: torch.Tensor, voxel_size: tuple[int, int, int]) -> torch.Tensor:
    """Mean over non-overlapping z-y-x blocks."""
    sz, sy, sx = voxel_size
    nz, ny, nx = img.shape
    return img.reshape(nz // sz, sz, ny // sy, sy, nx // sx, sx).mean(dim=(1, 3, 5))


def _periodic_laplacian_interface_fft(
    img_bool: torch.Tensor,
    L: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return ``|periodic anisotropic Laplacian(img)|`` via full complex FFT."""
    torch = _require_torch()
    device = img_bool.device
    img = img_bool.to(dtype=dtype)
    nz, ny, nx = img.shape
    lz = L[0] / nz
    ly = L[1] / ny
    lx = L[2] / nx

    stencil = torch.zeros_like(img, dtype=dtype, device=device)
    f = 3.0 / (lx * ly / lz + lz * ly / lx + lx * lz / ly)

    stencil[0, 0, 0] += 2.0 * f * (lx * ly / lz + lx * lz / ly + ly * lz / lx)
    stencil[1 % nz, 0, 0] += -f * lx * ly / lz
    stencil[-1, 0, 0] += -f * lx * ly / lz
    stencil[0, 1 % ny, 0] += -f * lx * lz / ly
    stencil[0, -1, 0] += -f * lx * lz / ly
    stencil[0, 0, 1 % nx] += -f * ly * lz / lx
    stencil[0, 0, -1] += -f * ly * lz / lx

    return torch.fft.ifftn(torch.fft.fftn(img) * torch.fft.fftn(stencil)).abs()


def _free_laplacian_interface(
    img_bool: torch.Tensor,
    L: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return ``|anisotropic Laplacian(img)|`` with edge-replicated (zero-flux) faces.

    Same stencil weights as the periodic form; a face voxel sees itself as its outer
    neighbour, so a free specimen face carries no interface strength.
    """
    torch = _require_torch()
    img = img_bool.to(dtype=dtype)
    nz, ny, nx = img.shape
    lz = L[0] / nz
    ly = L[1] / ny
    lx = L[2] / nx
    f = 3.0 / (lx * ly / lz + lz * ly / lx + lx * lz / ly)
    weights = (f * lx * ly / lz, f * lx * lz / ly, f * ly * lz / lx)

    lap = torch.zeros_like(img)
    for axis, w in enumerate(weights):
        first = img.narrow(axis, 0, 1)
        last = img.narrow(axis, img.shape[axis] - 1, 1)
        padded = torch.cat((first, img, last), dim=axis)
        prev = padded.narrow(axis, 0, img.shape[axis])
        nxt = padded.narrow(axis, 2, img.shape[axis])
        lap = lap + w * (2.0 * img - prev - nxt)
    return lap.abs()


def interface_strength_torch(
    img_bool: torch.Tensor,
    L: FloatSeq3,
    *,
    periodic: bool = True,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Fine-grid interface strength ``|Laplacian(img)|`` of a binary z-y-x image.

    ``periodic=True`` wraps the stencil (an RVE); ``periodic=False`` treats the image
    faces as free, which keeps a phase change across the box from showing up as a
    spurious interface at the faces of a specimen.
    """
    torch = _require_torch()
    if dtype is None:
        dtype = torch.float64
    L_t = _as_tensor3(L, device=img_bool.device, dtype=dtype, name="L")
    if periodic:
        return _periodic_laplacian_interface_fft(img_bool.bool(), L_t, dtype=dtype)
    return _free_laplacian_interface(img_bool.bool(), L_t, dtype=dtype)


def supervoxel_normal_torch(
    img: torch.Tensor,
    lap_img: torch.Tensor,
    l: FloatSeq3,
    vol_frac: float | torch.Tensor | None = None,
    *,
    eps_iface: float = 1.0e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the least-squares and barycenter unit normals (xyz) of one boxel.

    Args:
        img: binary phase block ``[sz, sy, sx]``.
        lap_img: interface strength on the same block.
        l: fine voxel edge lengths ``(lz, ly, lx)``.
        vol_frac: phase-1 volume fraction; ``img.mean()`` when omitted.
    """
    torch = _require_torch()
    if img.ndim != 3 or lap_img.ndim != 3:
        raise ValueError("img and lap_img must both be 3D tensors")
    if tuple(img.shape) != tuple(lap_img.shape):
        raise ValueError(
            f"img and lap_img shapes differ: {tuple(img.shape)} vs {tuple(lap_img.shape)}"
        )

    device = img.device
    dtype = lap_img.real.dtype if lap_img.is_complex() else lap_img.dtype
    if not torch.is_floating_point(lap_img):
        dtype = torch.float64
    img_f = img.to(device=device, dtype=dtype)
    lap_f = lap_img.to(device=device, dtype=dtype)
    l_t = _as_tensor3(l, device=device, dtype=dtype, name="l")

    N_i = torch.tensor(tuple(img.shape), device=device, dtype=torch.long)
    N = N_i.to(dtype=dtype)
    n_red = N.prod()
    l_combi = l_t * N
    tol_l = 1.0e-8 * l_combi.mean()

    c1 = img_f.mean() if vol_frac is None else torch.as_tensor(vol_frac, device=device, dtype=dtype)

    if torch.any(c1 <= 0) or torch.any(c1 >= 1):
        # Pure material has no interface: return zeros, not a fabricated normal.
        z = torch.zeros(3, device=device, dtype=dtype)
        return z, z

    w_grid = lap_f.abs()
    iface = torch.nonzero(w_grid > eps_iface, as_tuple=False)
    if iface.numel() == 0:
        z = torch.zeros(3, device=device, dtype=dtype)
        return z, z

    w = w_grid[iface[:, 0], iface[:, 1], iface[:, 2]].reshape(-1)
    w_sum = w.sum()
    if not torch.isfinite(w_sum) or w_sum <= 0:
        z = torch.zeros(3, device=device, dtype=dtype)
        return z, z
    w = w / w_sum

    # Weighted covariance in z-y-x; the smallest eigenvector is flipped to x-y-z.
    XX = iface.to(dtype=dtype).T * l_t[:, None]
    Xbar = (XX * w[None, :]).sum(dim=1)
    XX = XX - Xbar[:, None]
    Mmod = XX @ (XX * w[None, :]).T

    eigval, eigvec = torch.linalg.eigh(Mmod)
    ev = eigvec[:, torch.argmin(eigval)]
    normal_xyz = torch.flip(ev, dims=(0,))
    normal_xyz = normal_xyz / torch.linalg.vector_norm(normal_xyz).clamp_min(torch.finfo(dtype).eps)

    # Phase-1 barycenter relative to the boxel centre.
    coords = [
        (torch.arange(int(N_i[i].item()), device=device, dtype=dtype) + 0.5) / N[i] - 0.5
        for i in range(3)
    ]

    p_sum_z = img_f.sum(dim=(1, 2))
    z1_c = (p_sum_z * coords[0]).sum() / (n_red * c1) * l_combi[0]

    p_sum_yx = img_f.sum(dim=0)
    y1_c = (p_sum_yx.sum(dim=1) * coords[1]).sum() / (n_red * c1) * l_combi[1]
    x1_c = (p_sum_yx.sum(dim=0) * coords[2]).sum() / (n_red * c1) * l_combi[2]

    bary_xyz = torch.stack((x1_c, y1_c, z1_c))

    if torch.dot(bary_xyz, normal_xyz) > 0:
        normal_xyz = -normal_xyz

    bary_len = torch.linalg.vector_norm(bary_xyz)
    if bary_len < tol_l:
        normal_classic = torch.tensor((1.0, 0.0, 0.0), device=device, dtype=dtype)
    else:
        normal_classic = -bary_xyz / bary_len

    return normal_xyz, normal_classic


def supervoxelize_image_torch(
    img: torch.Tensor,
    L: FloatSeq3 = (1.0, 1.0, 1.0),
    voxel_size: TensorLike3 = (8, 8, 8),
    *,
    dtype: torch.dtype | None = None,
    return_iface: bool = False,
    hdfname: str | Path | None = None,
    groupname: str | None = None,
    overwrite: bool = False,
    gzip: bool = True,
    quiet: bool = True,
    periodic: bool = True,
) -> SupervoxelResult:
    """Coarse-grain a binary ``[nz, ny, nx]`` image into composite boxels with normals.

    Args:
        voxel_size: fine voxels per boxel ``(sz, sy, sx)``; must divide the image shape.
        hdfname: optional ``.h5`` path for a ComBoNormal-layout export.
        periodic: wrap the interface stencil (default, an RVE); ``False`` treats the
            image faces as free surfaces (see :func:`interface_strength_torch`).
    """
    torch = _require_torch()
    if dtype is None:
        dtype = torch.float64
    _validate_binary_image(img)

    device = img.device
    voxel_size_t = _as_3_tuple_int(voxel_size, "voxel_size")
    sz, sy, sx = voxel_size_t
    if min(voxel_size_t) <= 0:
        raise ValueError(f"voxel_size entries must be positive, got {voxel_size_t}")

    nz, ny, nx = img.shape
    if nz % sz or ny % sy or nx % sx:
        raise ValueError(
            "image dimensions must cleanly divide by voxel_size: "
            f"image={tuple(img.shape)}, voxel_size={voxel_size_t}"
        )

    L_t = _as_tensor3(L, device=device, dtype=dtype, name="L")
    if torch.any(L_t <= 0):
        raise ValueError(f"L entries must be positive, got {L!r}")

    img_bool = img.to(device=device).bool()
    img_f = img_bool.to(dtype=dtype)

    if not quiet:
        print(f"input image size: {tuple(img.shape)}, supervoxel size: {voxel_size_t}")

    vol_frac = _block_mean_zyx(img_f, voxel_size_t)
    s = float(sz * sy * sx)
    combo_mask = (vol_frac >= 1.0e-6) & (vol_frac <= (1.0 - 1.0e-6))

    normal = torch.zeros((*vol_frac.shape, 3), device=device, dtype=dtype)
    normal_classic = torch.zeros_like(normal)
    combi_mat = torch.zeros(vol_frac.shape, device=device, dtype=torch.uint8)
    combi_mat[vol_frac > (1.0 - 0.5 / s)] = 1
    combi_mat[combo_mask] = 2

    if periodic:
        iface = _periodic_laplacian_interface_fft(img_bool, L_t, dtype=dtype)
    else:
        iface = _free_laplacian_interface(img_bool, L_t, dtype=dtype)

    fine_l = torch.stack((L_t[0] / nz, L_t[1] / ny, L_t[2] / nx))
    combo_ids = torch.nonzero(combo_mask, as_tuple=False)

    if not quiet:
        print(
            f"found {combo_ids.shape[0]} composite voxels out of {vol_frac.numel()} coarse voxels"
        )

    for idx in combo_ids:
        iz, iy, ix = (int(idx[0].item()), int(idx[1].item()), int(idx[2].item()))
        z0, y0, x0 = iz * sz, iy * sy, ix * sx
        block = img_bool[z0 : z0 + sz, y0 : y0 + sy, x0 : x0 + sx]
        block_iface = iface[z0 : z0 + sz, y0 : y0 + sy, x0 : x0 + sx]
        n, n_classic = supervoxel_normal_torch(
            block,
            block_iface,
            fine_l,
            vol_frac=vol_frac[iz, iy, ix],
        )
        normal[iz, iy, ix] = n
        normal_classic[iz, iy, ix] = n_classic

    result = SupervoxelResult(
        vol_frac=vol_frac,
        normal=normal,
        normal_classic=normal_classic,
        combi_mat=combi_mat,
        iface=iface if return_iface else None,
    )

    if hdfname is not None:
        write_hdf5_result(
            hdfname,
            img=img_bool,
            iface=iface,
            result=result,
            groupname=groupname,
            overwrite=overwrite,
            gzip=gzip,
        )

    return result


def write_hdf5_result(
    hdfname: str | Path,
    *,
    img: torch.Tensor,
    iface: torch.Tensor,
    result: SupervoxelResult,
    groupname: str | None = None,
    overwrite: bool = False,
    gzip: bool = True,
) -> None:
    """Write the result using ComBoNormal's HDF5 dataset names."""
    torch = _require_torch()
    import h5py

    path = Path(hdfname)
    if path.suffix != ".h5":
        raise ValueError('HDF5 filename should end with ".h5"')
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it")
    if path.exists() and overwrite:
        path.unlink()

    compression = {"compression": "gzip", "compression_opts": 9} if gzip else {}

    def cpu_np(t: torch.Tensor):
        return t.detach().cpu().numpy()

    with h5py.File(path, "w") as hdf:
        grp = hdf.require_group(groupname) if groupname else hdf
        grp.create_dataset("raw/img", data=cpu_np(img.to(torch.uint8)), **compression)
        grp.create_dataset(
            "raw/iface", data=cpu_np((iface > 1.0e-5).to(torch.uint8)), **compression
        )
        grp.create_dataset("combi/vol_frac", data=cpu_np(result.vol_frac), **compression)
        grp.create_dataset("combi/normal", data=cpu_np(result.normal), **compression)
        grp.create_dataset(
            "combi/normal_classic", data=cpu_np(result.normal_classic), **compression
        )
        grp.create_dataset("combi/combimat", data=cpu_np(result.combi_mat), **compression)


def write_xdmf_lines(
    fname: str | Path,
    *,
    L: FloatSeq3 = (1.0, 1.0, 1.0),
    N: TensorLike3 = (1, 1, 1),
    fields: Sequence[torch.Tensor],
    labels: Sequence[str],
    h5name: Sequence[str],
    order_xyz: bool = False,
) -> list[str]:
    """Return XDMF lines for z-y-x HDF5 fields; ``order_xyz=False`` means L, N are z-y-x."""
    torch = _require_torch()
    N_t = torch.as_tensor(N, dtype=torch.long).reshape(3)
    L_t = torch.as_tensor(L, dtype=torch.float64).reshape(3)
    if torch.any(N_t <= 0) or torch.any(L_t <= 0):
        raise ValueError("N and L must contain positive values")

    dim = N_t.clone()
    L_use = L_t.clone()
    if order_xyz:
        dim = torch.flip(dim, dims=(0,))
        L_use = torch.flip(L_use, dims=(0,))

    dim_l = [int(x) for x in dim.tolist()]
    L_l = [float(x) for x in L_use.tolist()]
    fname = str(fname)

    lines = [
        '<Xdmf Version="2.2">',
        "  <Domain>",
        '    <Grid Collection="0" GridType="Uniform">',
        f'      <Topology Dimensions="{dim_l[0] + 1} {dim_l[1] + 1} {dim_l[2] + 1}" TopologyType="3DCORECTMesh" />',
        '      <Geometry GeometryType="ORIGIN_DXDYDZ">',
        f'        <DataItem Dimensions="3" Format="XML" Name="Origin" NumberType="Float" Precision="4">{-L_l[2] / 2.0:f} {-L_l[1] / 2.0:f} {-L_l[0] / 2.0:f}</DataItem>',
        f'        <DataItem Dimensions="3" Format="XML" Name="Spacing" NumberType="Float" Precision="4">{L_l[0] / dim_l[0]:f} {L_l[1] / dim_l[1]:f} {L_l[2] / dim_l[2]:f}</DataItem>',
        "      </Geometry>",
    ]

    for f, h, lab in zip(fields, h5name, labels):
        if tuple(f.shape[:3]) != tuple(int(x) for x in N_t.tolist()):
            raise ValueError(
                f"field {lab!r} shape {tuple(f.shape[:3])} does not match N={tuple(N_t.tolist())}"
            )
        if f.ndim == 3:
            lines.append(f'      <Attribute AttributeType="Scalar" Center="Cell" Name="{lab}">')
            lines.append("        <DataItem")
            lines.append(f'                Dimensions="{dim_l[0]} {dim_l[1]} {dim_l[2]}"')
        elif f.ndim == 4:
            lines.append(f'      <Attribute AttributeType="Vector" Center="Cell" Name="{lab}">')
            lines.append("        <DataItem")
            lines.append(
                f'                Dimensions="{dim_l[0]} {dim_l[1]} {dim_l[2]} {f.shape[3]}"'
            )
        else:
            raise ValueError(f"field {lab!r} must be 3D or 4D, got ndim={f.ndim}")

        lines.append('                Format="HDF"')
        if f.dtype in (torch.uint8, torch.bool):
            lines.append('                NumberType="UChar">')
        elif f.dtype in (torch.int16, torch.int32, torch.int64):
            lines.append('                NumberType="Int"')
            lines.append('                Precision="4">')
        else:
            lines.append('                NumberType="Float"')
            lines.append('                Precision="8">')
        lines.append(f"                {fname}:/{h}")
        lines.append("        </DataItem>")
        lines.append("      </Attribute>")

    lines.extend(["    </Grid>", "  </Domain>", "</Xdmf>"])
    return lines


if __name__ == "__main__":
    torch = _require_torch()
    img = torch.zeros((16, 16, 16), dtype=torch.uint8)
    img[:, :, :9] = 1
    out = supervoxelize_image_torch(img, voxel_size=(4, 4, 4), quiet=False)
    print("vol_frac shape:", tuple(out.vol_frac.shape))
    print("num composite:", int((out.combi_mat == 2).sum().item()))
    print(
        "first normal:",
        out.normal[out.combi_mat == 2][0].tolist() if (out.combi_mat == 2).any() else None,
    )
