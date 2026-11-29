"""Element-dump support for the TL plastic integrators: ``_TLDumpMixin``.

Exposes F and the material-frame PK2 (``_tl_Spk2``) and tensorial-Voigt PK2 tangent
(``_tl_Cmat``) per GP to ``ElementDumpManager``. Elastic / PF-elastic / VPF TL kernels do
not store these, so the mixin is plastic-only. The F scratch must be allocated before
the first kernel JIT (late field allocation is fragile on Taichi 1.7 arm64).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import taichi as ti

if TYPE_CHECKING:
    from collections.abc import Iterable


class _TLDumpMixin:
    """Element-dump mixin; the factory calls ``_setup_element_dump_scratch`` before any kernel JIT."""

    def _setup_element_dump_scratch(self) -> None:
        """Allocate the per-GP F field once; must run before any kernel of this integrator is JIT-compiled."""
        if getattr(self, "_element_dump_scratch_allocated", False):
            return

        nGP = int(getattr(self.Sim.element, "nGP", 0))
        NELM = int(self.NELM)
        if NELM <= 0 or nGP <= 0:
            # Test stubs / empty mesh: nothing to allocate.
            self._element_dump_scratch_allocated = False
            return

        self._F_dump_field = ti.Matrix.field(3, 3, self.float_ti, shape=(NELM, nGP))
        self._element_dump_scratch_allocated = True

    @ti.kernel
    def _compute_F_at_GP(self):
        """Fill ``_F_dump_field`` with F at every GP, via the same ``get_DefGrad`` path as the assembly."""
        ti.loop_config(block_dim=256)
        for element, GPi in ti.ndrange(self.NELM, self.Sim.element.nGP):
            Nodes_xyz = self.Sim.get_el_pos(element)
            D2 = self.Sim.getU(element)
            _Jd, _dN, F, _detF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D2)
            self._F_dump_field[element, GPi] = F

    def collect_element_dump(
        self,
        want: Iterable[str],
    ) -> dict[str, np.ndarray]:
        """Return host arrays for the requested subset of {"F", "PK2", "C_PK2"} (PK1 / C_PK1 are loader-side).

        The PK2 / tangent scratch is refreshed first so the dump is the converged end-of-step
        state; ``_element_dump_tangent_kind == "continuum"`` selects the continuum tangent,
        anything else the algorithmic one.
        """
        want_set = set(want)
        unknown = want_set - {"F", "PK2", "C_PK2"}
        if unknown:
            raise ValueError(
                f"_TLDumpMixin.collect_element_dump: unknown quantities "
                f"{sorted(unknown)}. Allowed: {{F, PK2, C_PK2}}. "
                "PK1 and C_PK1 are derived by the loader, not produced "
                "by the integrator."
            )
        if not want_set:
            return {}
        if "C_PK2" in want_set and getattr(self, "_tl_tangent_consistent", False):
            raise NotImplementedError(
                "_TLDumpMixin.collect_element_dump: C_PK2 is the 6x6 stretch tangent of the "
                "'symmetric' / 'exact' variants and cannot represent the dP/dF assembled under "
                "tl_tangent='consistent'. Dump F and PK2 only, or use another tl_tangent."
            )

        if "F" in want_set and not getattr(self, "_element_dump_scratch_allocated", False):
            raise RuntimeError(
                "_TLDumpMixin.collect_element_dump: F requested but "
                "_F_dump_field is not allocated. The factory must call "
                "integrator._setup_element_dump_scratch() pre-JIT when "
                "cfg.output.element_dump.enabled."
            )

        tangent_kind = getattr(self, "_element_dump_tangent_kind", "algorithmic")
        if tangent_kind == "continuum":
            self._tl_store_cmat_continuum_kernel()
        else:
            self._tl_store_cmat_kernel()

        out: dict[str, np.ndarray] = {}
        if "PK2" in want_set:
            out["PK2"] = self._tl_Spk2.to_numpy()
        if "C_PK2" in want_set:
            out["C_PK2"] = self._tl_Cmat.to_numpy()
        if "F" in want_set:
            self._compute_F_at_GP()
            out["F"] = self._F_dump_field.to_numpy()
        return out
