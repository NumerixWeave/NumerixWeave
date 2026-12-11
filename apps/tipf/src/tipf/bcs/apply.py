"""Component-aware Dirichlet lifting, projection, and slab writeback.

Each applicator keeps the per-face prescribed values of one model state field in a small
device array, ``(faces, components)``. The writeback reads only that array: each step
launches one boundary-slab kernel per target field, with no Python face loop or host
synchronization, and no state at the grid size.

The full-size lifting state, the prescribed field ``g`` (zero off the Dirichlet faces) and
the spatial free mask, exists only for lifted solves (IMEX and implicit), which need
``P`` and ``g`` everywhere. :meth:`DirichletApplicator.ensure_lift_state` allocates and
fills it on first use; :meth:`~DirichletApplicator.project_free` and
:meth:`~DirichletApplicator.recover` call it. An explicit run never does, so it holds no
lifting state.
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

        # Full-size lifting state, allocated by ensure_lift_state() for lifted solves only.
        self.g = None
        self.free_mask = None
        self._face_values = None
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

        # Row f holds face f's prescribed value (zero on a face that is not Dirichlet), in
        # the face order of ``names``. An ndarray, so it adds no SNode tree.
        self._face_values = ti.ndarray(
            dtype=self._dtype,
            shape=(len(names), self._components),
        )
        self._face_values.from_numpy(face_values)

    @property
    def lift_state_allocated(self) -> bool:
        """Whether ``g`` and ``free_mask`` exist (always ``False`` without a Dirichlet face)."""
        return self.g is not None

    def ensure_lift_state(self) -> None:
        """Allocate and fill ``g`` and ``free_mask`` at the grid size, once.

        Only lifted solves need them (see lesson L20261128-m8bp). Fields declared before this call and not yet
        materialized (a caller's lift scratch, for instance) land in the same SNode tree:
        the initializing kernel materializes them all. A no-op without a Dirichlet face or
        when the state already exists.
        """
        if not self._has_dirichlet or self.g is not None:
            return
        size = self.grid.d_size
        if self._components == 1:
            self.g = ti.field(dtype=self._dtype, shape=size)
        else:
            self.g = ti.Vector.field(self._components, dtype=self._dtype, shape=size)
        self.free_mask = ti.field(dtype=ti.int32, shape=size)
        self._initialize_lifting_state()
        self._compile_boundary_state(self._face_values)

    def _compile_boundary_state(self, device_values) -> None:
        if self._rank == 2:
            self._compile_boundary_state_2d(device_values)
        else:
            self._compile_boundary_state_3d(device_values)

    def _writeback(self, target) -> None:
        if self._rank == 2:
            self._writeback_2d(target, self._face_values)
        else:
            self._writeback_3d(target, self._face_values)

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
        """Write the prescribed face values on all configured slabs, one launch per field."""
        if not self._has_dirichlet:
            return
        for target in self.fields.values():
            self.apply_to(target)

    def apply_to(self, target) -> None:
        """Write the prescribed face values to one compatible physical or strategy-owned field.

        Faces are written in the order ``x_min, x_max, y_min, ...``, so an edge or corner
        cell shared by two Dirichlet faces ends with the later face's value, the value
        :meth:`ensure_lift_state` puts in ``g`` there.
        """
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
        self._writeback(target)

    def project_free(self, source, destination) -> None:
        """Apply the spatial free projector ``P`` entirely on device."""
        if not self._has_dirichlet:
            destination.copy_from(source)
            return
        self.ensure_lift_state()
        self._project_free_kernel(source, destination)

    def recover(self, free_state, destination) -> None:
        """Recover physical state as ``P(state) + g`` entirely on device."""
        if not self._has_dirichlet:
            destination.copy_from(free_state)
            return
        self.ensure_lift_state()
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

    @ti.func
    def _write_face(self, target: ti.template(), index, values: ti.template(), face: ti.template()):
        if ti.static(self._components == 1):
            target[index] = values[face, 0]
        else:
            for component in ti.static(range(self._components)):
                target[index][component] = values[face, component]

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
    def _writeback_2d(self, target: ti.template(), values: ti.types.ndarray()):
        nx = self.grid.d_size[0]
        ny = self.grid.d_size[1]
        if ti.static(self._face_codes[0]):
            for j in range(ny):
                self._write_face(target, ti.Vector([0, j]), values, 0)
        if ti.static(self._face_codes[1]):
            for j in range(ny):
                self._write_face(target, ti.Vector([nx - 1, j]), values, 1)
        if ti.static(self._face_codes[2]):
            for i in range(nx):
                self._write_face(target, ti.Vector([i, 0]), values, 2)
        if ti.static(self._face_codes[3]):
            for i in range(nx):
                self._write_face(target, ti.Vector([i, ny - 1]), values, 3)

    @ti.kernel
    def _writeback_3d(self, target: ti.template(), values: ti.types.ndarray()):
        nx = self.grid.d_size[0]
        ny = self.grid.d_size[1]
        nz = self.grid.d_size[2]
        if ti.static(self._face_codes[0]):
            for j, k in ti.ndrange(ny, nz):
                self._write_face(target, ti.Vector([0, j, k]), values, 0)
        if ti.static(self._face_codes[1]):
            for j, k in ti.ndrange(ny, nz):
                self._write_face(target, ti.Vector([nx - 1, j, k]), values, 1)
        if ti.static(self._face_codes[2]):
            for i, k in ti.ndrange(nx, nz):
                self._write_face(target, ti.Vector([i, 0, k]), values, 2)
        if ti.static(self._face_codes[3]):
            for i, k in ti.ndrange(nx, nz):
                self._write_face(target, ti.Vector([i, ny - 1, k]), values, 3)
        if ti.static(self._face_codes[4]):
            for i, j in ti.ndrange(nx, ny):
                self._write_face(target, ti.Vector([i, j, 0]), values, 4)
        if ti.static(self._face_codes[5]):
            for i, j in ti.ndrange(nx, ny):
                self._write_face(target, ti.Vector([i, j, nz - 1]), values, 5)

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


@ti.data_oriented
class SlabDirichletApplicator(DirichletApplicator):
    """:class:`DirichletApplicator` on one rank's x-slab (:class:`~tipf.grid.slab_grid.SlabGrid`).

    The constrained cells are the global ones restricted to the owned planes: the x faces
    exist only on the ranks owning global plane 0 or ``Nx - 1``, and the y/z faces span the
    owned planes. Ghost planes are never constrained here; they receive the owner's
    written-back values at the next halo exchange. Faces are compiled in the serial order
    (``x_min, x_max, y_min, ...``), so an edge or corner cell keeps the value of the last
    face that claims it, as in the serial run. The per-rank extents are runtime kernel
    arguments, so every rank compiles the same kernels.
    """

    def __init__(self, bc_cfg, grid, fields):
        lo, hi = grid.owned_storage
        last = grid.global_size[0] - 1
        owns_min = grid.owned_start == 0
        owns_max = grid.owned_start <= last < grid.owned_stop
        self._extents = (
            lo,
            hi,
            int(owns_min),
            lo,
            int(owns_max),
            grid.storage_x(last) if owns_max else lo,
        )
        super().__init__(bc_cfg, grid, fields)

    def _compile_boundary_state(self, device_values) -> None:
        if self._rank == 2:
            self._compile_slab_2d(device_values, *self._extents)
        else:
            self._compile_slab_3d(device_values, *self._extents)

    def _writeback(self, target) -> None:
        if self._rank == 2:
            self._writeback_slab_2d(target, self._face_values, *self._extents)
        else:
            self._writeback_slab_3d(target, self._face_values, *self._extents)

    @ti.kernel
    def _compile_slab_2d(
        self,
        values: ti.types.ndarray(),
        x_lo: ti.i32,
        x_hi: ti.i32,
        min_rows: ti.i32,
        min_plane: ti.i32,
        max_rows: ti.i32,
        max_plane: ti.i32,
    ):
        if ti.static(self._face_codes[0]):
            for _r, j in ti.ndrange(min_rows, self.grid.d_size[1]):
                self._set_constraint(ti.Vector([min_plane, j]), values, 0)
        if ti.static(self._face_codes[1]):
            for _r, j in ti.ndrange(max_rows, self.grid.d_size[1]):
                self._set_constraint(ti.Vector([max_plane, j]), values, 1)
        if ti.static(self._face_codes[2]):
            for i in range(x_lo, x_hi):
                self._set_constraint(ti.Vector([i, 0]), values, 2)
        if ti.static(self._face_codes[3]):
            for i in range(x_lo, x_hi):
                self._set_constraint(ti.Vector([i, self.grid.d_size[1] - 1]), values, 3)

    @ti.kernel
    def _compile_slab_3d(
        self,
        values: ti.types.ndarray(),
        x_lo: ti.i32,
        x_hi: ti.i32,
        min_rows: ti.i32,
        min_plane: ti.i32,
        max_rows: ti.i32,
        max_plane: ti.i32,
    ):
        ny = self.grid.d_size[1]
        nz = self.grid.d_size[2]
        if ti.static(self._face_codes[0]):
            for _r, j, k in ti.ndrange(min_rows, ny, nz):
                self._set_constraint(ti.Vector([min_plane, j, k]), values, 0)
        if ti.static(self._face_codes[1]):
            for _r, j, k in ti.ndrange(max_rows, ny, nz):
                self._set_constraint(ti.Vector([max_plane, j, k]), values, 1)
        if ti.static(self._face_codes[2]):
            for i, k in ti.ndrange((x_lo, x_hi), nz):
                self._set_constraint(ti.Vector([i, 0, k]), values, 2)
        if ti.static(self._face_codes[3]):
            for i, k in ti.ndrange((x_lo, x_hi), nz):
                self._set_constraint(ti.Vector([i, ny - 1, k]), values, 3)
        if ti.static(self._face_codes[4]):
            for i, j in ti.ndrange((x_lo, x_hi), ny):
                self._set_constraint(ti.Vector([i, j, 0]), values, 4)
        if ti.static(self._face_codes[5]):
            for i, j in ti.ndrange((x_lo, x_hi), ny):
                self._set_constraint(ti.Vector([i, j, nz - 1]), values, 5)

    @ti.kernel
    def _writeback_slab_2d(
        self,
        target: ti.template(),
        values: ti.types.ndarray(),
        x_lo: ti.i32,
        x_hi: ti.i32,
        min_rows: ti.i32,
        min_plane: ti.i32,
        max_rows: ti.i32,
        max_plane: ti.i32,
    ):
        ny = self.grid.d_size[1]
        if ti.static(self._face_codes[0]):
            for _r, j in ti.ndrange(min_rows, ny):
                self._write_face(target, ti.Vector([min_plane, j]), values, 0)
        if ti.static(self._face_codes[1]):
            for _r, j in ti.ndrange(max_rows, ny):
                self._write_face(target, ti.Vector([max_plane, j]), values, 1)
        if ti.static(self._face_codes[2]):
            for i in range(x_lo, x_hi):
                self._write_face(target, ti.Vector([i, 0]), values, 2)
        if ti.static(self._face_codes[3]):
            for i in range(x_lo, x_hi):
                self._write_face(target, ti.Vector([i, ny - 1]), values, 3)

    @ti.kernel
    def _writeback_slab_3d(
        self,
        target: ti.template(),
        values: ti.types.ndarray(),
        x_lo: ti.i32,
        x_hi: ti.i32,
        min_rows: ti.i32,
        min_plane: ti.i32,
        max_rows: ti.i32,
        max_plane: ti.i32,
    ):
        ny = self.grid.d_size[1]
        nz = self.grid.d_size[2]
        if ti.static(self._face_codes[0]):
            for _r, j, k in ti.ndrange(min_rows, ny, nz):
                self._write_face(target, ti.Vector([min_plane, j, k]), values, 0)
        if ti.static(self._face_codes[1]):
            for _r, j, k in ti.ndrange(max_rows, ny, nz):
                self._write_face(target, ti.Vector([max_plane, j, k]), values, 1)
        if ti.static(self._face_codes[2]):
            for i, k in ti.ndrange((x_lo, x_hi), nz):
                self._write_face(target, ti.Vector([i, 0, k]), values, 2)
        if ti.static(self._face_codes[3]):
            for i, k in ti.ndrange((x_lo, x_hi), nz):
                self._write_face(target, ti.Vector([i, ny - 1, k]), values, 3)
        if ti.static(self._face_codes[4]):
            for i, j in ti.ndrange((x_lo, x_hi), ny):
                self._write_face(target, ti.Vector([i, j, 0]), values, 4)
        if ti.static(self._face_codes[5]):
            for i, j in ti.ndrange((x_lo, x_hi), ny):
                self._write_face(target, ti.Vector([i, j, nz - 1]), values, 5)


__all__ = ["DirichletApplicator", "SlabDirichletApplicator"]
