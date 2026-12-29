# %%
import os
import shutil

import numpy as np
import pyvista as pv
import taichi as ti


# %%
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
        self.stress_out = ti.Matrix.field(3, 3, self.default_fp, (steps))
        self.D_out = ti.field(self.default_fp, (steps))
        self.strain_out = ti.Matrix.field(3, 3, self.default_fp, (steps))
        self.initialize()

    def initialize(self):
        """Zero the homogenized histories and prepare an empty output folder.

        ``delete_files``: ``True`` empties the folder, ``False`` refuses one with files, and
        ``None`` leaves the files, for a run that continues them.
        """
        self.stress_out.fill(0.0)
        self.D_out.fill(0.0)
        self.strain_out.fill(0.0)
        # exist_ok, not exists-then-create: concurrent lanes sharing one folder race (TOCTOU).
        os.makedirs(self.output_folder, exist_ok=True)
        if self.delete_files is not None and len(os.listdir(self.output_folder)) > 0:
            if self.delete_files:
                for f in os.listdir(self.output_folder):
                    full_path = os.path.join(self.output_folder, f)
                    if os.path.isdir(full_path):
                        shutil.rmtree(full_path)
                    else:
                        os.remove(full_path)
                    print(f"Deleted {f}")
            else:
                raise ValueError(
                    "The output folder is not empty. Please empty the folder or set delete_files=True"
                )

    def dump_fields(self, stress, strain, damage, time):
        """Dump stress, strain and damage fields to one ``.npz`` file."""
        name = f"{self.output_folder}/{self.sim_name}_t{time}" + ".npz"
        np.savez(
            name,
            stress=stress.to_numpy(),
            strain=strain.to_numpy(),
            damage=damage.to_numpy(),
        )

    def dump_single_field(self, field, field_name, time):
        """Dump a single field to a ``.npz`` file."""
        name = f"{self.output_folder}/{self.sim_name}_t{time}_{field_name}" + ".npz"
        np.savez(name, field=field.to_numpy())

    @ti.kernel
    def homogenize(
        self,
        time: ti.i32,
        stress_field: ti.template(),
        strain_field: ti.template(),
        damage_field: ti.template(),
    ):
        """Store the volume averages of stress, strain and damage at step ``time``."""
        stress_tensor = self.mat3(0.0)
        strain_tensor = self.mat3(0.0)
        damage = 0.0
        for I in ti.grouped(damage_field):
            stress_tensor += stress_field[I]
            damage += damage_field[I]
            strain_tensor += strain_field[I]
        self.stress_out[time] = stress_tensor / self.Nvoxels
        self.strain_out[time] = strain_tensor / self.Nvoxels
        self.D_out[time] = damage / self.Nvoxels

    @ti.kernel
    def homogenize_tensor(self, tensor: ti.template()) -> ti.types.matrix(3, 3, ti.f64):
        """Return the volume average of a 3x3 tensor field."""
        out_tensor = self.mat3(0.0)
        for I in ti.grouped(tensor):
            out_tensor += tensor[I]
        return out_tensor / self.Nvoxels

    @ti.kernel
    def homogenize_scalar(self, scalar: ti.template()) -> ti.f64:
        """Return the volume average of a scalar field."""
        out_scalar = 0.0
        for I in ti.grouped(scalar):
            out_scalar += scalar[I]
        return out_scalar / self.Nvoxels

    def get_mises(self, stress_tensor, strain_tensor):
        """Return von Mises equivalent stress sqrt(3/2 s:s) and strain sqrt(2/3 e:e)."""
        mean_stress = np.trace(stress_tensor) / 3
        dev_stress = stress_tensor - mean_stress * np.eye(3)

        mean_strain = np.trace(strain_tensor) / 3
        dev_strain = strain_tensor - mean_strain * np.eye(3)

        equiv_stress = np.sqrt(1.5 * np.sum(dev_stress * dev_stress))

        equiv_strain = np.sqrt(2.0 / 3.0 * np.sum(dev_strain * dev_strain))

        return equiv_stress, equiv_strain

    def calculate_stiffness_tensor(self, stress_t, stress_tdt, strain_t, strain_tdt):
        """Return a rank-1 tangent C (3,3,3,3) consistent with one load increment.

        ``C_voigt = dsig_v (x) deps_v / |deps_v|^2`` with engineering Voigt strain
        (order 11,22,33,23,13,12; shear x2), so ``C_voigt @ deps_v = dsig_v`` exactly
        and the divisor never vanishes componentwise.

        Raises:
            ValueError: if the strain-increment norm is effectively zero.
        """
        delta_sigma = stress_tdt - stress_t
        delta_epsilon = strain_tdt - strain_t

        _voigt_ij = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]

        sigma_v = np.array([delta_sigma[i, j] for (i, j) in _voigt_ij])

        # engineering shear: gamma = 2 eps
        epsilon_v = np.array(
            [delta_epsilon[i, j] if i == j else 2.0 * delta_epsilon[i, j] for (i, j) in _voigt_ij]
        )

        norm_sq = np.dot(epsilon_v, epsilon_v)
        if norm_sq < 1e-30:
            raise ValueError(
                "Strain increment norm is effectively zero; "
                "tangent stiffness is undefined for this load step."
            )

        C_voigt = np.outer(sigma_v, epsilon_v) / norm_sq

        # Engineering-strain factor 2 cancels the minor-symmetry factor 2: no rescale on unpack.
        C = np.zeros((3, 3, 3, 3))
        for α, (i, j) in enumerate(_voigt_ij):
            for β, (k, l) in enumerate(_voigt_ij):
                val = C_voigt[α, β]
                C[i, j, k, l] = val
                C[j, i, k, l] = val
                C[i, j, l, k] = val
                C[j, i, l, k] = val

        return C

    def output2vtk(self, stress, strain, damage, phase, time):
        """Save the fields to a VTK image (cell data, Fortran order).

        Args:
            stress, strain: ``(nx, ny, nz, 3, 3)`` arrays.
            damage, phase: ``(nx, ny, nz)`` arrays.
            time: step index used in the filename.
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
