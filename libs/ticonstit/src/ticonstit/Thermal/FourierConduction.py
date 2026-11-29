"""Fourier conduction with piecewise-linear k(T) and rho*Cp(T) tables (``FourierConduction``).

Tables live in ``ti.field(shape=(nphases, max_table_entries))``, padded past the last
breakpoint; queries outside the table clamp to the end values.
"""

# No ``from __future__ import annotations``: it breaks Taichi type annotations.

import numpy as np
import taichi as ti

from .ThermalBase import ThermalBase


@ti.data_oriented
class FourierConduction(ThermalBase):
    """Fourier conduction with optional per-phase k(T) and rho*Cp(T) tables."""

    def __init__(
        self,
        nphases: int,
        max_table_entries: int = 32,
        dtype=ti.f64,
    ):
        super().__init__(nphases, dtype)

        self.max_table_entries = max_table_entries

        self.T_table_k = ti.field(dtype, shape=(nphases, max_table_entries))
        self.k_table = ti.field(dtype, shape=(nphases, max_table_entries))
        self.table_size_k = ti.field(ti.i32, shape=nphases)

        self.T_table_Cp = ti.field(dtype, shape=(nphases, max_table_entries))
        self.rho_Cp_table = ti.field(dtype, shape=(nphases, max_table_entries))
        self.table_size_Cp = ti.field(ti.i32, shape=nphases)

        # 0 = constant property, 1 = table lookup.
        self.use_k_table = ti.field(ti.i8, shape=nphases)
        self.use_Cp_table = ti.field(ti.i8, shape=nphases)

        self._init_tables()

    def _init_tables(self):
        """Reset every phase to single-entry (constant) tables."""
        for i in range(self.nphases):
            self.table_size_k[i] = 1
            self.table_size_Cp[i] = 1
            self.T_table_k[i, 0] = 0.0
            self.T_table_Cp[i, 0] = 0.0
            self.k_table[i, 0] = self.conductivity[i]
            self.rho_Cp_table[i, 0] = self.heat_capacity[i]
            self.use_k_table[i] = 0
            self.use_Cp_table[i] = 0

    def set_conductivity_table(
        self,
        mat_id: int,
        T_values: np.ndarray,
        k_values: np.ndarray,
    ):
        """Set a k(T) table: T [K] strictly increasing, k [W/(m K)], at most ``max_table_entries``."""
        T_arr = np.asarray(T_values, dtype=np.float64)
        k_arr = np.asarray(k_values, dtype=np.float64)

        if len(T_arr) != len(k_arr):
            raise ValueError("T_values and k_values must have same length")
        if len(T_arr) > self.max_table_entries:
            raise ValueError(
                f"Table size {len(T_arr)} exceeds max_table_entries {self.max_table_entries}"
            )
        if len(T_arr) < 1:
            raise ValueError("Table must have at least one entry")

        if len(T_arr) > 1 and not np.all(np.diff(T_arr) > 0):
            raise ValueError("T_values must be strictly monotonically increasing")

        n = len(T_arr)
        T_padded = np.zeros(self.max_table_entries, dtype=np.float64)
        k_padded = np.zeros(self.max_table_entries, dtype=np.float64)
        T_padded[:n] = T_arr
        k_padded[:n] = k_arr
        T_padded[n:] = T_arr[-1] + 1e10
        k_padded[n:] = k_arr[-1]

        for i in range(self.max_table_entries):
            self.T_table_k[mat_id, i] = T_padded[i]
            self.k_table[mat_id, i] = k_padded[i]

        self.table_size_k[mat_id] = n
        self.use_k_table[mat_id] = 1 if n > 1 else 0

        # The constant fallback takes the mid-table value.
        self.conductivity[mat_id] = k_arr[n // 2]

    def set_heat_capacity_table(
        self,
        mat_id: int,
        T_values: np.ndarray,
        rho_Cp_values: np.ndarray,
    ):
        """Set a rho*Cp(T) table: T [K] strictly increasing, rho*Cp [J/(m^3 K)]."""
        T_arr = np.asarray(T_values, dtype=np.float64)
        Cp_arr = np.asarray(rho_Cp_values, dtype=np.float64)

        if len(T_arr) != len(Cp_arr):
            raise ValueError("T_values and rho_Cp_values must have same length")
        if len(T_arr) > self.max_table_entries:
            raise ValueError(
                f"Table size {len(T_arr)} exceeds max_table_entries {self.max_table_entries}"
            )
        if len(T_arr) < 1:
            raise ValueError("Table must have at least one entry")

        if len(T_arr) > 1 and not np.all(np.diff(T_arr) > 0):
            raise ValueError("T_values must be strictly monotonically increasing")

        n = len(T_arr)
        T_padded = np.zeros(self.max_table_entries, dtype=np.float64)
        Cp_padded = np.zeros(self.max_table_entries, dtype=np.float64)
        T_padded[:n] = T_arr
        Cp_padded[:n] = Cp_arr
        T_padded[n:] = T_arr[-1] + 1e10
        Cp_padded[n:] = Cp_arr[-1]

        for i in range(self.max_table_entries):
            self.T_table_Cp[mat_id, i] = T_padded[i]
            self.rho_Cp_table[mat_id, i] = Cp_padded[i]

        self.table_size_Cp[mat_id] = n
        self.use_Cp_table[mat_id] = 1 if n > 1 else 0

        self.heat_capacity[mat_id] = Cp_arr[n // 2]

    def set_properties_from_dict(self, mat_id: int, props: dict):
        """Set one phase from a dict; ``k``/``conductivity`` and ``rho_Cp``/``heat_capacity``
        may be constants or ``{"T": [...], "values": [...]}`` tables; rho and Cp are constant."""
        k_prop = props.get("k", props.get("conductivity", 50.0))
        if isinstance(k_prop, dict):
            T_arr = np.array(k_prop["T"], dtype=np.float64)
            k_arr = np.array(k_prop["values"], dtype=np.float64)
            self.set_conductivity_table(mat_id, T_arr, k_arr)
        else:
            self.conductivity[mat_id] = float(k_prop)
            self.table_size_k[mat_id] = 1
            self.T_table_k[mat_id, 0] = 0.0
            self.k_table[mat_id, 0] = float(k_prop)
            self.use_k_table[mat_id] = 0

        rho = float(props.get("rho", props.get("density", 7800.0)))
        self.density[mat_id] = rho

        Cp = float(props.get("Cp", props.get("specific_heat", 500.0)))
        self.specific_heat[mat_id] = Cp

        self.tau_relaxation[mat_id] = float(props.get("tau_relaxation", 0.0))

        rho_Cp_prop = props.get("rho_Cp", props.get("heat_capacity"))
        if rho_Cp_prop is not None:
            if isinstance(rho_Cp_prop, dict):
                T_arr = np.array(rho_Cp_prop["T"], dtype=np.float64)
                Cp_arr = np.array(rho_Cp_prop["values"], dtype=np.float64)
                self.set_heat_capacity_table(mat_id, T_arr, Cp_arr)
            else:
                self.heat_capacity[mat_id] = float(rho_Cp_prop)
                self.table_size_Cp[mat_id] = 1
                self.T_table_Cp[mat_id, 0] = 0.0
                self.rho_Cp_table[mat_id, 0] = float(rho_Cp_prop)
                self.use_Cp_table[mat_id] = 0
        else:
            self.heat_capacity[mat_id] = rho * Cp
            self.table_size_Cp[mat_id] = 1
            self.T_table_Cp[mat_id, 0] = 0.0
            self.rho_Cp_table[mat_id, 0] = rho * Cp
            self.use_Cp_table[mat_id] = 0

    @ti.func
    def _interp_table(
        self,
        T_arr: ti.template(),
        val_arr: ti.template(),
        n,
        mat_id,
        T,
    ):
        """Piecewise-linear lookup of phase ``mat_id`` at T, clamped to the table ends.

        Linear search: for small tables it has better GPU occupancy than bisection.
        """
        result = val_arr[mat_id, 0]

        if n == 1:
            pass
        elif T_arr[mat_id, 0] >= T:
            result = val_arr[mat_id, 0]
        elif T_arr[mat_id, n - 1] <= T:
            result = val_arr[mat_id, n - 1]
        else:
            for i in range(n - 1):
                if T_arr[mat_id, i] <= T < T_arr[mat_id, i + 1]:
                    T0 = T_arr[mat_id, i]
                    T1 = T_arr[mat_id, i + 1]
                    v0 = val_arr[mat_id, i]
                    v1 = val_arr[mat_id, i + 1]
                    t = (T - T0) / ti.max(T1 - T0, 1e-30)
                    result = v0 + t * (v1 - v0)
                    break

        return result

    @ti.func
    def get_conductivity(self, mat_id, T):
        """Thermal conductivity k [W/(m K)] at T [K] (table or constant)."""
        result = self.conductivity[mat_id]

        if self.use_k_table[mat_id] != 0:
            result = self._interp_table(
                self.T_table_k,
                self.k_table,
                self.table_size_k[mat_id],
                mat_id,
                T,
            )

        return result

    @ti.func
    def get_heat_capacity(self, mat_id, T):
        """Volumetric heat capacity rho*Cp [J/(m^3 K)] at T [K] (table or constant)."""
        result = self.heat_capacity[mat_id]

        if self.use_Cp_table[mat_id] != 0:
            result = self._interp_table(
                self.T_table_Cp,
                self.rho_Cp_table,
                self.table_size_Cp[mat_id],
                mat_id,
                T,
            )

        return result

    def get_conductivity_table(self, mat_id: int) -> tuple:
        """Return the valid ``(T, k)`` conductivity table entries of one phase."""
        n = int(self.table_size_k[mat_id])
        T_all = self.T_table_k.to_numpy()[mat_id, :]
        k_all = self.k_table.to_numpy()[mat_id, :]
        return T_all[:n].copy(), k_all[:n].copy()

    def get_heat_capacity_table(self, mat_id: int) -> tuple:
        """Return the valid ``(T, rho_Cp)`` heat-capacity table entries of one phase."""
        n = int(self.table_size_Cp[mat_id])
        T_all = self.T_table_Cp.to_numpy()[mat_id, :]
        Cp_all = self.rho_Cp_table.to_numpy()[mat_id, :]
        return T_all[:n].copy(), Cp_all[:n].copy()

    def __repr__(self) -> str:
        lines = [
            f"FourierConduction(nphases={self.nphases}, max_table_entries={self.max_table_entries})"
        ]
        for i in range(self.nphases):
            k_mode = "table" if self.use_k_table[i] else "constant"
            Cp_mode = "table" if self.use_Cp_table[i] else "constant"
            lines.append(f"  Phase {i}: k={k_mode}, rho*Cp={Cp_mode}")
        return "\n".join(lines)
