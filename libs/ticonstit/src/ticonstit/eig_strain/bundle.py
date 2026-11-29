"""Compile-time sum of eigenstrain contributions (``EigenstrainBundle``, ``ZeroEigenstrain``).

The total eigenstrain is ``eps* = sum_k eps*_k`` (all in the working frame given by ``Q``) and the
finite-strain stretch is ``F* = exp(eps*)``. The contribution list is fixed at construction and
unrolled with ``ti.static``, so an empty bundle compiles to nothing.

Driver values travel in one vector ``x`` of length ``n_slots``; slot ``k`` holds the driver of
``drivers[k]`` (one contribution per driver, so the slot is also the contribution index). Each
driver may appear once: two contributions on one driver (two thermal expansions, say) would
double-count, so construction rejects it.

Modes:

* ``"total"`` - the whole eigenstrain.
* ``"deviatoric"`` - only ``dev(eps*)`` is removed, ``F* = exp(dev eps*)`` (isochoric). It is
  for a law that owns the volumetric response, such as an equation of state that takes the
  pressure from the total volume ratio and the internal energy. The caller passes that law the
  total volumetric deformation (the trace of ``D`` uncorrected) and no thermal volume term: for
  ``EVP_Uni`` that means ``dT = 0`` (or ``D_is_mech = 0``), because with ``D_is_mech = 1`` it adds
  ``3 alpha dT`` to ``d ln J`` and the thermal volume would be counted twice. A law whose
  pressure comes from an elastic bulk modulus does not own the volume and needs ``"total"``;
  in deviatoric mode its thermal volume change would be lost. Isotropic contributions are
  dropped at construction in this mode, so they contribute exactly zero, and a bundle of only
  isotropic contributions is the zero bundle.

``strain_parts`` / ``increment_parts`` always return the volumetric and deviatoric parts of the
FULL eigenstrain (all contributions), whatever the mode.
"""

from collections.abc import Sequence

import numpy as np
import taichi as ti

from .base import (
    as_rotation_np,
    deviator,
    deviator_np,
    spherical,
    spherical_np,
    sym_exp,
    sym_exp_np,
    validate_eigenstrain_type,
)

MODES = ("total", "deviatoric")


@ti.data_oriented
class EigenstrainBundle:
    """Sum of eigenstrain contributions resolved at compile time.

    Args:
        contributions: objects satisfying the ``base`` contract (for example
            ``ThermalExpansion``), each with a distinct ``driver``.
        mode: ``"total"`` or ``"deviatoric"`` (see module docstring).
        ti_type: float type of the device results.
    """

    def __init__(self, contributions: Sequence = (), mode: str = "total", ti_type=ti.f64):
        if mode not in MODES:
            raise ValueError(f"Unknown eigenstrain mode {mode!r}; expected one of {MODES}.")
        contribs = list(contributions)
        seen: dict[str, object] = {}
        for c in contribs:
            validate_eigenstrain_type(type(c))
            if c.driver in seen:
                raise ValueError(
                    f"two eigenstrain contributions share the driver {c.driver!r} "
                    f"({seen[c.driver]!r} and {c!r}); combine them into one contribution."
                )
            seen[c.driver] = c
        self.float_ti = ti_type
        self.mode = mode
        self.deviatoric_only = mode == "deviatoric"
        self._all = contribs
        self.drivers = tuple(c.driver for c in contribs)
        self.n_slots = max(1, len(contribs))
        active = [
            (k, c) for k, c in enumerate(contribs) if not (self.deviatoric_only and c.is_isotropic)
        ]
        self._active = [c for _, c in active]
        self._active_slots = [k for k, _ in active]
        # Python bools for ti.static.
        self.is_zero = len(self._active) == 0
        self._n_active = len(self._active)
        self._all_active_isotropic = all(c.is_isotropic for c in self._active)

    @property
    def contributions(self) -> tuple:
        """All contributions, in slot order."""
        return tuple(self._all)

    def driver_slot(self, driver: str) -> int:
        """Slot of ``driver`` in the driver vector; ``KeyError`` if no contribution uses it."""
        if driver not in self.drivers:
            raise KeyError(
                f"no eigenstrain contribution is driven by {driver!r}; have {self.drivers}"
            )
        return self.drivers.index(driver)

    def __repr__(self) -> str:
        return f"EigenstrainBundle(mode={self.mode!r}, contributions={self._all!r})"

    # Device ---------------------------------------------------------------

    @ti.func
    def _zero3(self):
        return ti.Matrix.zero(self.float_ti, 3, 3)

    @ti.func
    def _sum_all_strain(self, x, Q):
        acc = self._zero3()
        for k in ti.static(range(len(self._all))):
            acc += self._all[k].strain(x[k], Q)
        return acc

    @ti.func
    def _sum_all_increment(self, x0, x1, Q):
        acc = self._zero3()
        for k in ti.static(range(len(self._all))):
            acc += self._all[k].increment(x0[k], x1[k], Q)
        return acc

    @ti.func
    def strain(self, x, Q):
        """Mode-selected eigenstrain at driver vector ``x`` (3x3, working frame)."""
        acc = self._zero3()
        for k in ti.static(range(self._n_active)):
            acc += self._active[k].strain(x[self._active_slots[k]], Q)
        if ti.static(self.deviatoric_only):
            acc = deviator(acc)
        return acc

    @ti.func
    def increment(self, x0, x1, Q):
        """Mode-selected ``eps*(x1) - eps*(x0)`` (3x3, working frame)."""
        acc = self._zero3()
        for k in ti.static(range(self._n_active)):
            s = self._active_slots[k]
            acc += self._active[k].increment(x0[s], x1[s], Q)
        if ti.static(self.deviatoric_only):
            acc = deviator(acc)
        return acc

    @ti.func
    def derivative(self, x, Q, slot: ti.template()):
        """Mode-selected ``d eps* / d x[slot]`` (3x3, units 1/[driver of slot])."""
        acc = self._zero3()
        for k in ti.static(range(self._n_active)):
            if ti.static(self._active_slots[k] == slot):
                acc = self._active[k].derivative(x[slot], Q)
        if ti.static(self.deviatoric_only):
            acc = deviator(acc)
        return acc

    @ti.func
    def _stretch_signed(self, x, Q, sign: ti.template()):
        """``exp(sign * eps*)`` with the cheapest exact route for the active set."""
        out = ti.Matrix.identity(self.float_ti, 3)
        if ti.static(self._n_active == 0):
            pass
        elif ti.static(self._all_active_isotropic):
            # Coaxial scalars commute: exp(sum theta_k) I (only reachable in total mode).
            theta = ti.cast(0.0, self.float_ti)
            for k in ti.static(range(self._n_active)):
                theta += self._active[k].strain(x[self._active_slots[k]], Q)[0, 0]
            out = ti.exp(sign * theta) * ti.Matrix.identity(self.float_ti, 3)
        elif ti.static(self._n_active == 1):
            xs = x[self._active_slots[0]]
            F1 = ti.Matrix.identity(self.float_ti, 3)
            if ti.static(sign > 0):
                F1 = self._active[0].stretch(xs, Q)
            else:
                F1 = self._active[0].stretch_inv(xs, Q)
            if ti.static(self.deviatoric_only):
                # exp(eps - m I) = exp(-m) exp(eps): I commutes with everything.
                e = self._active[0].strain(xs, Q)
                m = (e[0, 0] + e[1, 1] + e[2, 2]) / 3.0
                F1 = ti.exp(-sign * m) * F1
            out = F1
        else:
            out = sym_exp(sign * self.strain(x, Q))
        return out

    @ti.func
    def stretch(self, x, Q):
        """Stress-free stretch ``F* = exp(eps*)`` for the mode-selected eigenstrain."""
        return self._stretch_signed(x, Q, 1)

    @ti.func
    def stretch_inv(self, x, Q):
        """``F*^-1 = exp(-eps*)``."""
        return self._stretch_signed(x, Q, -1)

    @ti.func
    def strain_parts(self, x, Q):
        """``(vol, dev)`` of the full eigenstrain (all contributions): ``vol + dev = eps*``."""
        e = self._sum_all_strain(x, Q)
        return spherical(e), deviator(e)

    @ti.func
    def increment_parts(self, x0, x1, Q):
        """``(vol, dev)`` of the full eigenstrain increment."""
        e = self._sum_all_increment(x0, x1, Q)
        return spherical(e), deviator(e)

    # Host twins -----------------------------------------------------------

    def _slots_np(self, x) -> np.ndarray:
        x = np.atleast_1d(np.asarray(x, dtype=float))
        if x.shape != (self.n_slots,):
            raise ValueError(f"driver vector must have shape ({self.n_slots},), got {x.shape}.")
        return x

    def strain_np(self, x, Q=None) -> np.ndarray:
        """Host twin of :meth:`strain`."""
        x = self._slots_np(x)
        acc = np.zeros((3, 3))
        for c, s in zip(self._active, self._active_slots, strict=True):
            acc = acc + c.strain_np(x[s], Q)
        return deviator_np(acc) if self.deviatoric_only else acc

    def increment_np(self, x0, x1, Q=None) -> np.ndarray:
        """Host twin of :meth:`increment`."""
        x0, x1 = self._slots_np(x0), self._slots_np(x1)
        acc = np.zeros((3, 3))
        for c, s in zip(self._active, self._active_slots, strict=True):
            acc = acc + c.increment_np(x0[s], x1[s], Q)
        return deviator_np(acc) if self.deviatoric_only else acc

    def derivative_np(self, x, Q=None, slot: int = 0) -> np.ndarray:
        """Host twin of :meth:`derivative`."""
        x = self._slots_np(x)
        acc = np.zeros((3, 3))
        for c, s in zip(self._active, self._active_slots, strict=True):
            if s == slot:
                acc = c.derivative_np(x[s], Q)
        return deviator_np(acc) if self.deviatoric_only else acc

    def stretch_np(self, x, Q=None) -> np.ndarray:
        """Host twin of :meth:`stretch` (eigen-decomposition reference)."""
        return sym_exp_np(self.strain_np(x, as_rotation_np(Q)))

    def stretch_inv_np(self, x, Q=None) -> np.ndarray:
        """Host twin of :meth:`stretch_inv`."""
        return sym_exp_np(-self.strain_np(x, as_rotation_np(Q)))

    def strain_parts_np(self, x, Q=None) -> tuple[np.ndarray, np.ndarray]:
        """Host twin of :meth:`strain_parts`."""
        x = self._slots_np(x)
        e = sum((c.strain_np(x[k], Q) for k, c in enumerate(self._all)), np.zeros((3, 3)))
        return spherical_np(e), deviator_np(e)

    def increment_parts_np(self, x0, x1, Q=None) -> tuple[np.ndarray, np.ndarray]:
        """Host twin of :meth:`increment_parts`."""
        x0, x1 = self._slots_np(x0), self._slots_np(x1)
        e = sum(
            (c.increment_np(x0[k], x1[k], Q) for k, c in enumerate(self._all)), np.zeros((3, 3))
        )
        return spherical_np(e), deviator_np(e)


@ti.data_oriented
class ZeroEigenstrain(EigenstrainBundle):
    """The empty bundle: no eigenstrain; every coupling through it is a compile-time identity."""

    def __init__(self, ti_type=ti.f64):
        super().__init__((), "total", ti_type)


__all__ = ["MODES", "EigenstrainBundle", "ZeroEigenstrain"]
