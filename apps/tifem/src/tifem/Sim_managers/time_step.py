"""``SimTimeStep``: the sim's time step as a 0-d Taichi field that kernels read at run time.

Kernels read ``Sim.dt_field[None]``, never ``Sim.dt``: a Python float read inside a kernel body
is baked in as a compile-time constant, so every later step would reuse the first step's dt.
Python code keeps reading and writing ``sim.dt``; the setter writes the field.
"""

from __future__ import annotations

import taichi as ti


class SimTimeStep:
    """Mixin giving a sim a ``dt`` property backed by the 0-d field ``dt_field``.

    The field is allocated on the first write, with the runtime ``default_fp`` (the type a
    Python float literal had inside the kernels that used to read ``Sim.dt``), so constant-dt
    runs keep their arithmetic. Until the first write ``sim.dt`` and ``sim.dt_field`` raise
    ``AttributeError``, so a kernel that reads an unset dt still fails to compile.
    see lesson L20261107-7c4r
    """

    @property
    def dt(self) -> float:
        """The current time step (s)."""
        value = self.__dict__.get("_dt_value")
        if value is None:
            raise AttributeError(f"'{type(self).__name__}' has no time step yet (dt is unset)")
        return value

    @dt.setter
    def dt(self, value: float) -> None:
        value = float(value)
        field = self.__dict__.get("dt_field")
        if field is None:
            field = ti.field(ti.lang.impl.default_cfg().default_fp, shape=())
            self.__dict__["dt_field"] = field
        field[None] = value
        self.__dict__["_dt_value"] = value
