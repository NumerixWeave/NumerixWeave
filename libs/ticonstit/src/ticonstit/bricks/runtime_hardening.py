"""Hardening carriers whose parameter values are read at run time (:class:`RuntimeRowHardening`).

Taichi's offline cache keys a kernel on its frontend IR, so a hardening value read as a
Python constant recompiles the kernel when it changes. :class:`RuntimeRowHardening` wraps a
typed hardening law (one with ``eval_components_params`` and a ``PARAM_NAMES`` row:
JohnsonCookGenerated and its JohnsonCook alias, PowerLawModel, PowerLawSimp,
VoceHardeningModel) and evaluates it from a one-row field, so a new row reuses the compiled kernel. :func:`runtime_hardening` picks the
runtime form a brick uses for a carrier and reports which one it chose.
"""

import numpy as np
import taichi as ti

#: Kinds reported by :func:`runtime_hardening`.
ROW = "row"
TWIN = "twin"
BAKED = "baked"


def has_parameter_row(hardening: object) -> bool:
    """Return whether ``hardening`` is a typed law with a runtime parameter row."""

    return (
        callable(getattr(hardening, "eval_components_params", None))
        and callable(getattr(hardening, "make_params", None))
        and getattr(hardening, "default_param_row", None) is not None
        and getattr(hardening, "PARAM_NAMES", None) is not None
    )


@ti.data_oriented
class RuntimeRowHardening:
    """A typed hardening law evaluated from a one-row (0-D) parameter field.

    Implements the device hardening contract of the anisotropic bricks
    (``eval_components``, ``static_yield``, ``get_dR``, ``get_dH``, ``get_dQ``) through the
    carrier's ``eval_components_params``. ``static_yield`` is ``R(p) Q(T)`` and its
    ``p`` slope, the rate factor left out. The field dies with ``ti.reset()``.
    """

    def __init__(self, hardening: object, ti_type=ti.f64) -> None:
        if not has_parameter_row(hardening):
            raise TypeError(
                f"{type(hardening).__name__} has no runtime parameter row "
                "(eval_components_params, make_params, default_param_row)."
            )
        self.carrier = hardening
        self.float_ti = ti_type
        self.param_names = tuple(hardening.PARAM_NAMES)
        self.row = tuple(float(v) for v in hardening.default_param_row.values)
        self.params = ti.types.vector(len(self.param_names), ti_type).field(shape=())
        self._write(self.row)

    def _write(self, row) -> None:
        dtype = np.float32 if self.float_ti == ti.f32 else np.float64
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            narrowed = np.asarray(row, dtype=dtype)
        if not np.all(np.isfinite(narrowed)):
            raise ValueError(
                f"{type(self.carrier).__name__} parameters become non-finite when "
                f"narrowed to {np.dtype(dtype).name}."
            )
        # A nonzero value must stay a normal number: the device may flush a subnormal to
        # zero (see lesson L118).
        tiny = np.finfo(dtype).tiny
        if np.any((np.asarray(row, dtype=np.float64) != 0.0) & (np.abs(narrowed) < tiny)):
            raise ValueError(
                f"{type(self.carrier).__name__} has a nonzero parameter below the smallest "
                f"normal {np.dtype(dtype).name}; it would change value on the device."
            )
        self.params[None] = [float(v) for v in narrowed]

    def set_constants(self, **constants) -> None:
        """Replace named row values without recompiling; omitted names keep their values.

        The merged row goes through the carrier's own ``make_params`` validation.
        """

        merged = dict(zip(self.param_names, self.row, strict=True))
        unknown = sorted(set(constants) - set(self.param_names))
        if unknown:
            raise ValueError(
                f"{type(self.carrier).__name__} has no parameter(s) {unknown}; "
                f"parameters are {list(self.param_names)}."
            )
        merged.update(constants)
        validated = self.carrier.make_params(merged)
        row = tuple(float(v) for v in validated.values)
        self._write(row)
        self.row = row

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        return self.carrier.eval_components_params(
            peeq, edot, temperature, yield_scale, self.params[None]
        )

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        R, _rate, thermal, dR, _drate, _dthermal = self.carrier.eval_components_params(
            peeq, exact_zero_rate(peeq), temperature, yield_scale, self.params[None]
        )
        return R * thermal, dR * thermal

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        _R, _rate, _thermal, dR, _drate, _dthermal = self.carrier.eval_components_params(
            peeq, exact_zero_rate(peeq), ti.cast(0.0, self.float_ti), yield_scale, self.params[None]
        )
        return dR

    @ti.func
    def get_dH(self, edot):
        zero = ti.cast(0.0, self.float_ti)
        _R, _rate, _thermal, _dR, drate, _dthermal = self.carrier.eval_components_params(
            zero, edot, zero, ti.cast(1.0, self.float_ti), self.params[None]
        )
        return drate

    @ti.func
    def get_dQ(self, temperature):
        zero = ti.cast(0.0, self.float_ti)
        _R, _rate, _thermal, _dR, _drate, dthermal = self.carrier.eval_components_params(
            zero, zero, temperature, ti.cast(1.0, self.float_ti), self.params[None]
        )
        return dthermal


@ti.func
def exact_zero_rate(peeq):
    """A zero rate of the same type as ``peeq``."""

    return peeq - peeq


def runtime_hardening(hardening: object, ti_type=ti.f64):
    """Return ``(device_carrier, kind)`` for a brick's hardening carrier.

    ``kind`` is :data:`ROW` for a typed law (wrapped in :class:`RuntimeRowHardening`),
    :data:`TWIN` for a carrier offering ``runtime_twin()`` (its field-backed twin), and
    :data:`BAKED` for any other carrier, whose values stay kernel constants.
    """

    if has_parameter_row(hardening):
        return RuntimeRowHardening(hardening, ti_type), ROW
    twin_factory = getattr(hardening, "runtime_twin", None)
    if callable(twin_factory):
        return twin_factory(), TWIN
    return hardening, BAKED


__all__ = [
    "BAKED",
    "ROW",
    "TWIN",
    "RuntimeRowHardening",
    "has_parameter_row",
    "runtime_hardening",
]
