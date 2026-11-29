"""Per-voxel stiffness weight for symmetric scaling of the Green operator.

``LocalStiffnessScaling`` builds ``w(x) = sqrt(s_ref / max(s(x), floor * s_ref))``
with ``s = tr(C_mandel)/6`` from the six-probe Mandel block and ``s_ref = <s>``,
for :class:`tisolvers.linear.SymmetricallyScaledPreconditioner`. The floor is
essential: unfloored, ``w`` amplifies by ``1/kappa`` on fully damaged voxels.
"""

# No ``from __future__ import annotations``: the kernels take ``ti.template()``.

import taichi as ti

from tifft.Sim_managers.wiring.strain_block import StrainBlockAssembly


@ti.kernel
def _stiffness_scalar(blocks: ti.template(), out: ti.template(), total: ti.template()):
    """``out = tr(C_mandel) / 6`` per voxel (basis-independent), sum into ``total``."""
    total[None] = 0.0
    for I in ti.grouped(out):
        s = 0.0
        for k in ti.static(range(6)):
            s += blocks[I][k, k]
        s *= 1.0 / 6.0
        out[I] = s
        total[None] += s


@ti.kernel
def _weights(
    s: ti.template(),
    weight: ti.template(),
    s_ref: float,
    floor: float,
    stats: ti.template(),
):
    """``w = sqrt(s_ref / max(s, floor * s_ref))``; the floor also stops NaN from ``s <= 0``.

    ``stats = (s_min, s_max, w_min, w_max, n_floored)``.
    """
    cut = floor * s_ref
    stats[None] = ti.Vector([1.0e300, -1.0e300, 1.0e300, -1.0e300, 0.0])
    for I in ti.grouped(weight):
        raw = s[I]
        eff = ti.max(raw, cut)
        w = ti.sqrt(s_ref / eff)
        weight[I] = w
        ti.atomic_min(stats[None][0], raw)
        ti.atomic_max(stats[None][1], raw)
        ti.atomic_min(stats[None][2], w)
        ti.atomic_max(stats[None][3], w)
        if raw < cut:
            stats[None][4] += 1.0


@ti.data_oriented
class LocalStiffnessScaling:
    """One weight field on the mechanical lattice, rebuilt per base linearization.

    Args:
        floor: ``s`` is clipped at ``floor * <s>``, bounding ``w`` by ``1/sqrt(floor)``;
            ``0 < floor <= 1``.
        assemble_hook: called after each six-probe sweep so the caller can count them.

    Fields are allocated once; :meth:`refresh` overwrites them (no SNode tree per pass).
    """

    def __init__(self, sd, *, floor: float, assemble_hook=None):
        if not 0.0 < float(floor) <= 1.0:
            raise ValueError(
                f"the local stiffness floor must satisfy 0 < floor <= 1; got {floor!r}"
            )
        self.sd = sd
        self.floor = float(floor)
        self.assembly = StrainBlockAssembly(sd, assemble_hook=assemble_hook)
        shape = self.assembly.blocks.shape
        self.scalar = ti.field(sd.default_fp, shape=shape)
        self.weight = ti.field(sd.default_fp, shape=shape)
        self._total = ti.field(ti.f64, shape=())
        self._stats = ti.Vector.field(5, ti.f64, shape=())
        self.voxels = 1
        for n in shape:
            self.voxels *= int(n)
        self.refreshes = 0
        self.last_report: dict | None = None

    def refresh(self) -> dict:
        """Six probes, then the weight. Host reductions, once per base linearization."""
        self.assembly.assemble()
        _stiffness_scalar(self.assembly.blocks, self.scalar, self._total)
        s_ref = float(self._total[None]) / float(self.voxels)
        if not (s_ref > 0.0):
            raise ValueError(
                "the mean voxel stiffness scalar is not positive "
                f"({s_ref!r}); the local scaling weight cannot be built from it"
            )
        _weights(self.scalar, self.weight, s_ref, self.floor, self._stats)
        stats = self._stats[None]
        self.refreshes += 1
        self.last_report = {
            "floor": self.floor,
            "mean_stiffness": s_ref,
            "min_stiffness": float(stats[0]),
            "max_stiffness": float(stats[1]),
            "weight_min": float(stats[2]),
            "weight_max": float(stats[3]),
            # 0: floor inert (plain local inverse); 1: constant weight, no scaling.
            "floored_fraction": float(stats[4]) / float(self.voxels),
            "voxels": int(self.voxels),
            "refreshes": int(self.refreshes),
        }
        return dict(self.last_report)

    def describe(self) -> dict:
        return {
            "object": type(self).__name__,
            "floor": self.floor,
            "scalar": "tr(C_mandel)/6 from the six-probe Mandel block",
            "weight": "sqrt(mean_stiffness / max(s, floor * mean_stiffness))",
        }
