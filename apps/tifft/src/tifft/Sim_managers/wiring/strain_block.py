"""Assemble the frozen per-voxel 6x6 Mandel tangent block from the live action.

``StrainBlockAssembly`` probes the constitutive action six times and keeps every
response component (the diagonal sibling keeps only one). Mandel order
``(xx, yy, zz, sqrt2*xy, sqrt2*xz, sqrt2*yz)`` so the block is symmetric for a
major-symmetric tangent; under Voigt its inverse would be the wrong map.
"""

import taichi as ti

from tisolvers.linear.projected_block_diagonal import ProjectedBlockDiagonalPreconditioner

_SQRT2 = 1.4142135623730951

# Column k = response to the k-th orthonormal Mandel basis tensor
# (e_ii for k < 3, (e_ij + e_ji)/sqrt2 for shears).
_MANDEL_AXES = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


@ti.data_oriented
class StrainBlockAssembly:
    """Six probes, without FFTs or host arrays; projection uses live G."""

    def __init__(self, sd, *, relative_floor: float = 1.0e-10, assemble_hook=None):
        self.sd = sd
        # Called after each probe sweep so the caller can count the six
        # operator applications, which bypass its own counter.
        self._assemble_hook = assemble_hook
        self.blocks = ti.Matrix.field(6, 6, sd.default_fp, shape=sd.strain.shape)
        self.preconditioner = ProjectedBlockDiagonalPreconditioner(
            self.blocks,
            sd.strain,
            self.project,
            self.assemble,
            relative_floor=relative_floor,
        )

    @ti.kernel
    def _probe(
        self,
        tensor: ti.types.ndarray(element_dim=2),
        i: ti.template(),
        j: ti.template(),
        scale: float,
    ):
        for I in ti.grouped(tensor):
            tensor[I] = ti.Matrix.zero(self.sd.default_fp, 3, 3)
            tensor[I][i, j] = scale
            tensor[I][j, i] = scale

    @ti.kernel
    def _extract_column(self, tensor: ti.types.ndarray(element_dim=2), column: ti.template()):
        for I in ti.grouped(self.blocks):
            self._write_column(I, tensor[I], column)

    @ti.kernel
    def _extract_field(self, tensor: ti.template(), column: ti.template()):
        for I in ti.grouped(self.blocks):
            self._write_column(I, tensor[I], column)

    @ti.func
    def _write_column(self, I, response, column: ti.template()):
        self.blocks[I][0, column] = response[0, 0]
        self.blocks[I][1, column] = response[1, 1]
        self.blocks[I][2, column] = response[2, 2]
        self.blocks[I][3, column] = _SQRT2 * 0.5 * (response[0, 1] + response[1, 0])
        self.blocks[I][4, column] = _SQRT2 * 0.5 * (response[0, 2] + response[2, 0])
        self.blocks[I][5, column] = _SQRT2 * 0.5 * (response[1, 2] + response[2, 1])

    def assemble(self):
        sd = self.sd
        for column, (i, j) in enumerate(_MANDEL_AXES):
            # 1/sqrt2 on each shear entry makes the basis tensor unit-norm.
            scale = 1.0 if i == j else 1.0 / _SQRT2
            if getattr(sd, "_field_fft_enabled", False):
                response = sd.mechanical_tangent_probe_fields(i, j, scale)
                self._extract_field(response, column)
                continue
            self._probe(sd._lhs_x_torch, i, j, scale)
            sd.Apply_mechanical_operator(sd._lhs_x_torch, sd.res1, sd.res2)
            self._extract_column(sd.res1, column)
        if self._assemble_hook is not None:
            self._assemble_hook()

    def project(self, out, vector):
        sd = self.sd
        if getattr(sd, "_field_fft_enabled", False):
            sd.project_mechanical_fields(out, vector)
            return
        from tifft.Sim_managers.wiring.sim_data_bridge import (
            _copy_field_to_torch_kernel,
            _copy_torch_to_field_kernel,
        )

        _copy_field_to_torch_kernel(sd.res1, vector)
        sd.res2.zero_()
        sd.fft.fft_tensor(sd.res1, sd.res2)
        sd.Apply_Gop(sd.res1, sd.res2)
        sd.fft.ifft_tensor(sd.res1, sd.res2)
        _copy_torch_to_field_kernel(out, sd.res1)
