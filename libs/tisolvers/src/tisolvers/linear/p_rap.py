"""Matrix-free p-coarse operator ``A1 x_c = R_p(A0(P_p x_c))`` on device fields.

Entry point: :class:`PRapCoarseOperator`. ``R_p`` is the exact transpose of
``P_p`` because both kernels read the same staged ``P`` field (a mismatch
makes ``A1`` nonsymmetric and stalls CG); restriction is a race-free gather.
DOFs are node-major, ``f = node * ndof + d``, with ``P_u = P (x) I_ndof``.
"""

import numpy as np
import taichi as ti

from .base import PreconditionerBase
from .p_transfer import get_p_vector_form


@ti.data_oriented
class PRapCoarseOperator(PreconditionerBase):
    """Matrix-free p-coarse operator ``A1 x = R_p(A0(P_p x))`` for one element type.

    Args:
        elem_type: p-transfer registry name (``"HEX20"``, ``"Tet10"``, ...).
        A0_apply: ``A0_apply(out_f, in_f)`` on fine-DOF fields; symmetric A0
            gives symmetric A1.
        ndof: DOFs per node.
        selection: optional coarse mask (1.0 free / 0.0 constrained) applied on
            input and output, keeping ``S A1 S`` symmetric.
    """

    def __init__(
        self,
        elem_type: str,
        A0_apply,
        ndof: int = 1,
        dtype=ti.f64,
        selection=None,
    ):
        if ndof < 1:
            raise ValueError(f"ndof must be >= 1, got {ndof}")

        # P_host shape: (fine_nodes * ndof, coarse_nodes * ndof).
        P_host = np.ascontiguousarray(get_p_vector_form(elem_type, ndof), dtype=np.float64)
        if P_host.ndim != 2:
            raise ValueError(f"prolongation table must be 2-D; got shape {P_host.shape}")

        self.elem_type = elem_type
        self.ndof = int(ndof)
        self.dtype = dtype
        self._A0_apply = A0_apply
        self.selection = selection

        self.fine_dof = int(P_host.shape[0])
        self.coarse_dof = int(P_host.shape[1])
        if self.fine_dof < self.coarse_dof:
            raise ValueError(
                "p-coarse prolongation must map coarse -> fine "
                f"(fine_dof {self.fine_dof} < coarse_dof {self.coarse_dof})"
            )

        # One shared P field drives prolong and restrict, so R_p == P_p^T structurally.
        self._P = ti.field(dtype, shape=(self.fine_dof, self.coarse_dof))
        self._P.from_numpy(P_host)

        self._xf = ti.field(dtype, shape=(self.fine_dof,))  # P x_c
        self._yf = ti.field(dtype, shape=(self.fine_dof,))  # A0 (P x_c)

        self._xc_masked = (
            ti.field(dtype, shape=(self.coarse_dof,)) if selection is not None else None
        )

    @ti.kernel
    def _prolong_kern(self, xf: ti.template(), xc: ti.template(), P: ti.template()):
        ti.loop_config(block_dim=256)
        for f in range(self.fine_dof):
            acc = ti.cast(0.0, self.dtype)
            for c in range(self.coarse_dof):
                acc += P[f, c] * xc[c]
            xf[f] = acc

    @ti.kernel
    def _restrict_kern(self, yc: ti.template(), yf: ti.template(), P: ti.template()):
        """``yc = P^T yf`` as a race-free gather over fine DOFs (same ``P`` as prolong)."""
        ti.loop_config(block_dim=256)
        for c in range(self.coarse_dof):
            acc = ti.cast(0.0, self.dtype)
            for f in range(self.fine_dof):
                acc += P[f, c] * yf[f]
            yc[c] = acc

    @ti.kernel
    def _mask(self, v: ti.template(), s: ti.template()):
        """``v *= s`` in place; only for apply-owned outputs, never the caller's input."""
        ti.loop_config(block_dim=256)
        for c in range(self.coarse_dof):
            v[c] = v[c] * s[c]

    @ti.kernel
    def _mask_into(self, dst: ti.template(), src: ti.template(), s: ti.template()):
        """``dst = s * src``; masks the input without mutating the caller's buffer."""
        ti.loop_config(block_dim=256)
        for c in range(self.coarse_dof):
            dst[c] = s[c] * src[c]

    def prolong(self, xf, xc):
        """Prolongation ``xf = P_p x_c`` (coarse -> fine), pure Taichi."""
        self._prolong_kern(xf, xc, self._P)

    def restrict(self, yc, yf):
        """Restriction ``yc = R_p y_f = P_p^T y_f`` (fine -> coarse), pure Taichi."""
        self._restrict_kern(yc, yf, self._P)

    def apply(self, y_c, x_c):
        """``y_c = R_p(A0(P_p x_c))``; ``x_c`` is read-only, the mask is applied on both sides."""
        if self.selection is not None:
            self._mask_into(self._xc_masked, x_c, self.selection)
            self._prolong_kern(self._xf, self._xc_masked, self._P)
        else:
            self._prolong_kern(self._xf, x_c, self._P)

        self._A0_apply(self._yf, self._xf)
        self._restrict_kern(y_c, self._yf, self._P)

        if self.selection is not None:
            self._mask(y_c, self.selection)

    def matvec(self, y_c, x_c):
        """Alias for :meth:`apply` reading as an operator matvec ``y_c = A1 x_c``."""
        self.apply(y_c, x_c)

    def set_operator(self, A0_apply) -> None:
        """Re-point at a re-linearised fine operator without reallocating transfer fields."""
        self._A0_apply = A0_apply
