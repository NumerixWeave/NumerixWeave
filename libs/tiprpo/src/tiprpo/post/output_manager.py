"""Voxel ``Output`` helper: homogenised histories, ``.npz`` and ``.vtk`` dumps."""

import os

import numpy as np
import pyvista as pv
import taichi as ti


@ti.data_oriented
class Output:
    def __init__(
        self,
        steps,
        dims,
        output_folder="Output",
        sim_name="sim",
        default_fp=ti.f64,
        delete_files=True,
    ):
        self.steps = steps
        self.output_folder = output_folder
        self.sim_name = sim_name
        self.delete_files = delete_files
        self.default_fp = default_fp
        self.dims = dims
        self.Nvoxels = dims[0] * dims[1] * dims[2]
        self.mat3 = ti.types.matrix(3, 3, self.default_fp)
        # Volume-averaged per-step histories.
        self.stress_out = ti.Matrix.field(3, 3, self.default_fp, (steps))
        self.D_out = ti.field(self.default_fp, (steps))
        self.strain_out = ti.Matrix.field(3, 3, self.default_fp, (steps))
        self.initialize()

    def initialize(self):
        """Zero the histories and prepare ``output_folder`` (wiped if ``delete_files``)."""
        self.stress_out.fill(0.0)
        self.D_out.fill(0.0)
        self.strain_out.fill(0.0)
        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)
        if len(os.listdir(self.output_folder)) > 0:
            if self.delete_files:
                for f in os.listdir(self.output_folder):
                    os.remove(os.path.join(self.output_folder, f))
                    print(f"Deleted {f}")
            else:
                raise ValueError(
                    "The output folder is not empty. Please empty the folder or set delete_files=True"
                )

    def dump_fields(self, stress, strain, damage, time):
        """Dump stress, strain and damage fields to ``<sim_name>_t<time>.npz``."""
        name = f"{self.output_folder}/{self.sim_name}_t{time}" + ".npz"
        np.savez(name, stress=stress.to_numpy(), strain=strain.to_numpy(), damage=damage.to_numpy())

    @ti.kernel
    def homogenize(
        self,
        time: ti.i32,
        stress_field: ti.template(),
        strain_field: ti.template(),
        damage_field: ti.template(),
    ):
        """Store the voxel averages of stress, strain and damage at history index ``time``."""
        stress_tensor = self.mat3(0.0)
        strain_tensor = self.mat3(0.0)
        damage = 0.0
        for I in ti.grouped(stress_field):
            stress_tensor += stress_field[I]
            damage += damage_field[I]
            strain_tensor += strain_field[I]
        self.stress_out[time] = stress_tensor / self.Nvoxels
        self.strain_out[time] = strain_tensor / self.Nvoxels
        self.D_out[time] = damage / self.Nvoxels

    def homogenize_tensor(self, time, tensor):
        """Return the voxel average of a 3x3 tensor field, in ``default_fp``.

        The f32 kernel exists for Metal, which compiles no f64 return value.
        """
        if self.default_fp == ti.f32:
            return self._homogenize_tensor_f32(time, tensor)
        return self._homogenize_tensor_f64(time, tensor)

    def homogenize_scalar(self, time, scalar):
        """Return the voxel average of a scalar field, in ``default_fp`` (f32 kernel for Metal)."""
        if self.default_fp == ti.f32:
            return self._homogenize_scalar_f32(time, scalar)
        return self._homogenize_scalar_f64(time, scalar)

    @ti.kernel
    def _homogenize_tensor_f64(self, time: ti.i32, tensor: ti.template()) -> ti.types.matrix(
        3, 3, ti.f64
    ):
        out_tensor = self.mat3(0.0)
        for I in ti.grouped(tensor):
            out_tensor += tensor[I]
        return out_tensor / self.Nvoxels

    @ti.kernel
    def _homogenize_tensor_f32(self, time: ti.i32, tensor: ti.template()) -> ti.types.matrix(
        3, 3, ti.f32
    ):
        out_tensor = self.mat3(0.0)
        for I in ti.grouped(tensor):
            out_tensor += tensor[I]
        return out_tensor / self.Nvoxels

    @ti.kernel
    def _homogenize_scalar_f64(self, time: ti.i32, scalar: ti.template()) -> ti.f64:
        out_scalar = 0.0
        for I in ti.grouped(scalar):
            out_scalar += scalar[I]
        return out_scalar / self.Nvoxels

    @ti.kernel
    def _homogenize_scalar_f32(self, time: ti.i32, scalar: ti.template()) -> ti.f32:
        out_scalar = 0.0
        for I in ti.grouped(scalar):
            out_scalar += scalar[I]
        return out_scalar / self.Nvoxels

    def get_mises(self, stress_tensor, strain_tensor):
        """Return von Mises stress sqrt(3/2 s:s) and equivalent strain sqrt(2/3 e:e)."""
        mean_stress = np.trace(stress_tensor) / 3
        dev_stress = stress_tensor - mean_stress * np.eye(3)

        mean_strain = np.trace(strain_tensor) / 3
        dev_strain = strain_tensor - mean_strain * np.eye(3)

        equiv_stress = np.sqrt(1.5 * np.sum(dev_stress * dev_stress))

        equiv_strain = np.sqrt(2.0 / 3.0 * np.sum(dev_strain * dev_strain))

        return equiv_stress, equiv_strain

    @staticmethod
    def calculate_stiffness_tensor(stress_t, stress_tdt, strain_t, strain_tdt):
        """Return the secant estimate C_ijkl = Δσ_ij / (Δε_kl + 1e-10) between two 3x3 states."""
        delta_sigma = stress_tdt - stress_t
        delta_epsilon = strain_tdt - strain_t

        C = np.zeros((3, 3, 3, 3))

        eps = 1e-10

        for i in range(3):
            for j in range(3):
                for k in range(3):
                    for l in range(3):
                        C[i, j, k, l] = delta_sigma[i, j] / (delta_epsilon[k, l] + eps)

        return C

    def output2vtk(self, stress, strain, damage, phase, time):
        """Write phase, stress/strain components and damage as cell data to a ``.vtk`` file.

        ``stress``/``strain`` are ``(nx, ny, nz, 3, 3)``; arrays are flattened in Fortran order.
        """
        _nx, _ny, _nz = self.dims
        grid = pv.ImageData()
        grid.dimensions = np.array(self.dims) + 1
        grid.origin = (0, 0, 0)
        filename = f"{self.output_folder}/{self.sim_name}_t{time}.vtk"

        grid.cell_data["phase"] = phase.flatten(order="F")
        stress_components = {
            "stress_xx": stress[..., 0, 0].flatten(order="F"),
            "stress_xy": stress[..., 0, 1].flatten(order="F"),
            "stress_xz": stress[..., 0, 2].flatten(order="F"),
            "stress_yy": stress[..., 1, 1].flatten(order="F"),
            "stress_yz": stress[..., 1, 2].flatten(order="F"),
            "stress_zz": stress[..., 2, 2].flatten(order="F"),
        }

        strain_components = {
            "strain_xx": strain[..., 0, 0].flatten(order="F"),
            "strain_xy": strain[..., 0, 1].flatten(order="F"),
            "strain_xz": strain[..., 0, 2].flatten(order="F"),
            "strain_yy": strain[..., 1, 1].flatten(order="F"),
            "strain_yz": strain[..., 1, 2].flatten(order="F"),
            "strain_zz": strain[..., 2, 2].flatten(order="F"),
        }

        for name, component in stress_components.items():
            grid.cell_data[name] = component

        for name, component in strain_components.items():
            grid.cell_data[name] = component

        damage_scalar = damage.flatten(order="F")
        grid.cell_data["damage"] = damage_scalar

        grid.save(filename)
