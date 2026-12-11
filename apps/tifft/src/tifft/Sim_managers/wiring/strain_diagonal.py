"""Assemble the frozen local Mandel diagonal using the live constitutive action.

Pass the rebuilt preconditioner to the solve explicitly; see lesson L258.
"""

import taichi as ti

from tisolvers.linear.projected_diagonal import ProjectedDiagonalPreconditioner


@ti.data_oriented
class StrainDiagonalAssembly:
    """Six local probes, without FFTs or host arrays; projection uses live G."""

    def __init__(self, sd):
        self.sd = sd
        self.diagonal = ti.Matrix.field(3, 3, sd.default_fp, shape=sd.strain.shape)
        self.preconditioner = ProjectedDiagonalPreconditioner(
            self.diagonal, self.project, self.assemble
        )

    @ti.kernel
    def _probe(self, tensor: ti.types.ndarray(element_dim=2), i: ti.template(), j: ti.template()):
        for I in ti.grouped(tensor):
            tensor[I] = ti.Matrix.zero(self.sd.default_fp, 3, 3)
            tensor[I][i, j] = 1.0
            tensor[I][j, i] = 1.0

    @ti.kernel
    def _extract(self, tensor: ti.types.ndarray(element_dim=2), i: ti.template(), j: ti.template()):
        for I in ti.grouped(self.diagonal):
            self._write_probe(I, tensor[I], i, j)

    @ti.kernel
    def _extract_field(self, tensor: ti.template(), i: ti.template(), j: ti.template()):
        for I in ti.grouped(self.diagonal):
            self._write_probe(I, tensor[I], i, j)

    @ti.func
    def _write_probe(self, I, response, i: ti.template(), j: ti.template()):
        value = 0.5 * (response[i, j] + response[j, i])
        self.diagonal[I][i, j] = value
        self.diagonal[I][j, i] = value

    def assemble(self):
        sd = self.sd
        for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
            if getattr(sd, "_field_fft_enabled", False):
                self._extract_field(sd.mechanical_tangent_probe_fields(i, j), i, j)
                continue
            self._probe(sd._lhs_x_torch, i, j)
            sd.Apply_mechanical_operator(sd._lhs_x_torch, sd.res1, sd.res2)
            self._extract(sd.res1, i, j)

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
