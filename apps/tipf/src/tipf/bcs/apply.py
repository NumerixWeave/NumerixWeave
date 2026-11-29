"""Component-aware Dirichlet lifting, projection, and slab writeback.

Each applicator owns one component-valued prescribed field ``g`` and one
spatial free mask for a model state field. Boundary state is compiled once;
each step launches one boundary-slab writeback kernel per target field, with no
Python face loop or host synchronization.
"""

import numpy as np
import taichi as ti

from tipf.bcs.schema import BCConfig, FieldBCConfig

_FACE_NAMES_2D = ("x_min", "x_max", "y_min", "y_max")
_FACE_NAMES_3D = (*_FACE_NAMES_2D, "z_min", "z_max")


@ti.data_oriented
class DirichletApplicator:
    """Bind one field policy to prescribed state and projector kernels."""

    def __init__(
        self,
        bc_cfg: FieldBCConfig | BCConfig,
        grid,
        fields: "dict[str, ti.lang.Field]",
    ):
        self.bc_cfg = bc_cfg
        self.grid = grid
        self.fields = fields
        self._rank = len(grid.d_size)
        if self._rank not in (2, 3):
            raise ValueError(f"DirichletApplicator requires a 2-D or 3-D grid, got {self._rank}-D.")

        self._policy = self._resolve_policy(bc_cfg)
        names = _FACE_NAMES_2D if self._rank == 2 else _FACE_NAMES_3D
        missing = [name for name in names if getattr(self._policy, name) is None]
        if missing:
            raise ValueError(f"Boundary policy is missing active faces: {missing!r}.")

        self._face_codes = tuple(getattr(self._policy, name).kind == "dirichlet" for name in names)
        self._has_dirichlet = any(self._face_codes)
        self.writeback_launches_per_field = 1 if self._has_dirichlet else 0

        # Empty compatibility views for older direct callers; no per-face fields are allocated.
        self._value_fields: dict[str, ti.lang.Field] = {}
        self._dirichlet_faces: list[tuple[str, int, int]] = []

        self.g = None
        self.free_mask = None
        self._components = 0
        self._dtype = None
        if not self._has_dirichlet:
            return
        if not fields:
            raise ValueError("Dirichlet boundary state requires at least one target field.")

        first = next(iter(fields.values()))
        self._components = int(getattr(first, "n", 1))
        self._dtype = first.dtype
        self._validate_targets()
        face_values = self._face_values_array(names)

        if self._components == 1:
            self.g = ti.field(dtype=self._dtype, shape=grid.d_size)
        else:
            self.g = ti.Vector.field(self._components, dtype=self._dtype, shape=grid.d_size)
        self.free_mask = ti.field(dtype=ti.int32, shape=grid.d_size)

        self._initialize_lifting_state()
        device_values = ti.ndarray(
            dtype=self._dtype,
            shape=(len(names), self._components),
        )
        device_values.from_numpy(face_values)
        if self._rank == 2:
            self._compile_boundary_state_2d(device_values)
        else:
            self._compile_boundary_state_3d(device_values)

    def _resolve_policy(self, bc_cfg: FieldBCConfig | BCConfig) -> FieldBCConfig:
        if isinstance(bc_cfg, FieldBCConfig):
            return bc_cfg
        if isinstance(bc_cfg, BCConfig) and not bc_cfg.fields:
            return FieldBCConfig.uniform("periodic", self._rank)
        if isinstance(bc_cfg, BCConfig):
            raise TypeError(
                "A populated BCConfig is field-keyed; construct one applicator "
                "from the selected FieldBCConfig."
            )
        raise TypeError(f"Expected FieldBCConfig or BCConfig, got {type(bc_cfg).__name__}.")

    def _validate_targets(self) -> None:
        if self._dtype not in (ti.f32, ti.f64):
            raise TypeError(f"Dirichlet target fields must use f32 or f64, got {self._dtype}.")
        for name, target in self.fields.items():
            if tuple(target.shape) != tuple(self.grid.d_size):
                raise ValueError(
                    f"Target field {name!r} has shape {target.shape}, expected {self.grid.d_size}."
                )
            components = int(getattr(target, "n", 1))
            if int(getattr(target, "m", 1)) != 1:
                raise ValueError(f"Target field {name!r} must be scalar or vector-valued.")
            if components != self._components:
                raise ValueError(
                    f"Target field {name!r} has {components} components, "
                    f"expected {self._components}."
                )
            if target.dtype != self._dtype:
                raise ValueError(
                    f"Target field {name!r} has dtype {target.dtype}, expected {self._dtype}."
                )

    def _face_values_array(self, names: tuple[str, ...]) -> np.ndarray:
        dtype = np.float64 if self._dtype == ti.f64 else np.float32
        values = np.zeros((len(names), self._components), dtype=dtype)
        for face_index, name in enumerate(names):
            face = getattr(self._policy, name)
            if face.kind != "dirichlet":
                continue
            if len(face.value) != self._components:
                raise ValueError(
                    f"Dirichlet face {name!r} has {len(face.value)} components, "
                    f"expected {self._components}."
                )
            values[face_index, :] = face.value
        return values

    def apply(self) -> None:
        """Write ``g`` on all configured slabs with one launch per field."""
        if not self._has_dirichlet:
            return
        for target in self.fields.values():
            self.apply_to(target)

    def apply_to(self, target) -> None:
        """Write ``g`` to one compatible physical or strategy-owned field."""
        if not self._has_dirichlet:
            return
        shape = tuple(target.shape)
        if shape != tuple(self.grid.d_size):
            raise ValueError(f"Writeback target shape {shape} does not match {self.grid.d_size}.")
        components = int(getattr(target, "n", 1))
        columns = int(getattr(target, "m", 1))
        if columns != 1 or components != self._components:
            raise ValueError(
                f"Writeback target has {components}x{columns} components, "
                f"expected {self._components}."
            )
        if target.dtype != self._dtype:
            raise TypeError(f"Writeback target dtype {target.dtype} does not match {self._dtype}.")
        if self._rank == 2:
            self._writeback_2d(target)
        else:
            self._writeback_3d(target)

    def project_free(self, source, destination) -> None:
        """Apply the spatial free projector ``P`` entirely on device."""
        if not self._has_dirichlet:
            destination.copy_from(source)
            return
        self._project_free_kernel(source, destination)

    def recover(self, free_state, destination) -> None:
        """Recover physical state as ``P(state) + g`` entirely on device."""
        if not self._has_dirichlet:
            destination.copy_from(free_state)
            return
        self._recover_kernel(free_state, destination)

    def sync_scalar_to_vector(self, scalar, vector, *, component: int) -> None:
        """Copy one scalar device field into one vector component."""
        components = int(getattr(vector, "n", 0))
        if not 0 <= component < components:
            raise ValueError(f"component must be in [0, {components}), got {component}.")
        self._sync_scalar_to_vector_kernel(scalar, vector, component)

    def sync_vector_to_scalar(self, vector, scalar, *, component: int) -> None:
        """Copy one vector component into one scalar device field."""
        components = int(getattr(vector, "n", 0))
        if not 0 <= component < components:
            raise ValueError(f"component must be in [0, {components}), got {component}.")
        self._sync_vector_to_scalar_kernel(vector, scalar, component)

    @ti.func
    def _set_constraint(self, index: ti.template(), values: ti.template(), face: ti.template()):
        self.free_mask[index] = 0
        if ti.static(self._components == 1):
            self.g[index] = values[face, 0]
        else:
            for component in ti.static(range(self._components)):
                self.g[index][component] = values[face, component]

    @ti.kernel
    def _initialize_lifting_state(self):
        for index in ti.grouped(self.free_mask):
            self.free_mask[index] = 1
            if ti.static(self._components == 1):
                self.g[index] = 0.0
            else:
                for component in ti.static(range(self._components)):
                    self.g[index][component] = 0.0

    @ti.kernel
    def _compile_boundary_state_2d(self, values: ti.types.ndarray()):
        if ti.static(self._face_codes[0]):
            for j in range(self.grid.d_size[1]):
                self._set_constraint(ti.Vector([0, j]), values, 0)
        if ti.static(self._face_codes[1]):
            for j in range(self.grid.d_size[1]):
                self._set_constraint(ti.Vector([self.grid.d_size[0] - 1, j]), values, 1)
        if ti.static(self._face_codes[2]):
            for i in range(self.grid.d_size[0]):
                self._set_constraint(ti.Vector([i, 0]), values, 2)
        if ti.static(self._face_codes[3]):
            for i in range(self.grid.d_size[0]):
                self._set_constraint(ti.Vector([i, self.grid.d_size[1] - 1]), values, 3)

    @ti.kernel
    def _compile_boundary_state_3d(self, values: ti.types.ndarray()):
        if ti.static(self._face_codes[0]):
            for j, k in ti.ndrange(self.grid.d_size[1], self.grid.d_size[2]):
                self._set_constraint(ti.Vector([0, j, k]), values, 0)
        if ti.static(self._face_codes[1]):
            for j, k in ti.ndrange(self.grid.d_size[1], self.grid.d_size[2]):
                self._set_constraint(ti.Vector([self.grid.d_size[0] - 1, j, k]), values, 1)
        if ti.static(self._face_codes[2]):
            for i, k in ti.ndrange(self.grid.d_size[0], self.grid.d_size[2]):
                self._set_constraint(ti.Vector([i, 0, k]), values, 2)
        if ti.static(self._face_codes[3]):
            for i, k in ti.ndrange(self.grid.d_size[0], self.grid.d_size[2]):
                self._set_constraint(ti.Vector([i, self.grid.d_size[1] - 1, k]), values, 3)
        if ti.static(self._face_codes[4]):
            for i, j in ti.ndrange(self.grid.d_size[0], self.grid.d_size[1]):
                self._set_constraint(ti.Vector([i, j, 0]), values, 4)
        if ti.static(self._face_codes[5]):
            for i, j in ti.ndrange(self.grid.d_size[0], self.grid.d_size[1]):
                self._set_constraint(ti.Vector([i, j, self.grid.d_size[2] - 1]), values, 5)

    @ti.kernel
    def _writeback_2d(self, target: ti.template()):
        if ti.static(self._face_codes[0]):
            for j in range(self.grid.d_size[1]):
                target[0, j] = self.g[0, j]
        if ti.static(self._face_codes[1]):
            for j in range(self.grid.d_size[1]):
                target[self.grid.d_size[0] - 1, j] = self.g[self.grid.d_size[0] - 1, j]
        if ti.static(self._face_codes[2]):
            for i in range(self.grid.d_size[0]):
                target[i, 0] = self.g[i, 0]
        if ti.static(self._face_codes[3]):
            for i in range(self.grid.d_size[0]):
                target[i, self.grid.d_size[1] - 1] = self.g[i, self.grid.d_size[1] - 1]

    @ti.kernel
    def _writeback_3d(self, target: ti.template()):
        if ti.static(self._face_codes[0]):
            for j, k in ti.ndrange(self.grid.d_size[1], self.grid.d_size[2]):
                target[0, j, k] = self.g[0, j, k]
        if ti.static(self._face_codes[1]):
            for j, k in ti.ndrange(self.grid.d_size[1], self.grid.d_size[2]):
                i = self.grid.d_size[0] - 1
                target[i, j, k] = self.g[i, j, k]
        if ti.static(self._face_codes[2]):
            for i, k in ti.ndrange(self.grid.d_size[0], self.grid.d_size[2]):
                target[i, 0, k] = self.g[i, 0, k]
        if ti.static(self._face_codes[3]):
            for i, k in ti.ndrange(self.grid.d_size[0], self.grid.d_size[2]):
                j = self.grid.d_size[1] - 1
                target[i, j, k] = self.g[i, j, k]
        if ti.static(self._face_codes[4]):
            for i, j in ti.ndrange(self.grid.d_size[0], self.grid.d_size[1]):
                target[i, j, 0] = self.g[i, j, 0]
        if ti.static(self._face_codes[5]):
            for i, j in ti.ndrange(self.grid.d_size[0], self.grid.d_size[1]):
                k = self.grid.d_size[2] - 1
                target[i, j, k] = self.g[i, j, k]

    @ti.kernel
    def _project_free_kernel(self, source: ti.template(), destination: ti.template()):
        for index in ti.grouped(source):
            destination[index] = source[index] * self.free_mask[index]

    @ti.kernel
    def _recover_kernel(self, free_state: ti.template(), destination: ti.template()):
        for index in ti.grouped(free_state):
            destination[index] = free_state[index] * self.free_mask[index] + self.g[index]

    @ti.kernel
    def _sync_scalar_to_vector_kernel(
        self,
        scalar: ti.template(),
        vector: ti.template(),
        component: ti.template(),
    ):
        for index in ti.grouped(scalar):
            vector[index][component] = scalar[index]

    @ti.kernel
    def _sync_vector_to_scalar_kernel(
        self,
        vector: ti.template(),
        scalar: ti.template(),
        component: ti.template(),
    ):
        for index in ti.grouped(scalar):
            scalar[index] = vector[index][component]


__all__ = ["DirichletApplicator"]
