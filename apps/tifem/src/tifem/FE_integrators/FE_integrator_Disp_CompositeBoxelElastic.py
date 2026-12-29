"""Small-strain elastic integrator over every pure element of a composite-boxel run.

The generic elastic integrator compiles its phase stiffness into its kernels as a constant, so
each phase card (or material group) of a laminate built its own force and stiffness kernels,
about 17 s each on a CPU. Here every pure element is one integrator: the stiffness is a row of a
per-card table (``(n_cards, 6, 6)``), and each element carries its card id, so the two kernels
compile once whatever the number of phases.

Each row is the stiffness the generic integrator would use for that card:

- an anisotropic card: its law's Pattern-2 stiffness ``C_pattern2_np`` (ticonstit);
- an isotropic material group: the group law's own ``get_Lmat(is_eng)``, evaluated by a small
  kernel. The law stays in ticonstit (INV-IMP-4); this module only assembles.

The force and tangent repeat the generic integrator's small-strain operations one for one; only
the stiffness is loaded from the table instead of folded in at compile time. Small strain only,
without eigenstrains, hourglass control or per-point stiffness fields (the composite-boxel route
refuses those).
"""

from collections.abc import Sequence

import numpy as np
import taichi as ti

from .FE_integrator_Disp_Elastic import MechanicalIntegrator


@ti.kernel
def _store_group_lmat(table: ti.template(), row: ti.i32, law: ti.template()):
    table[row] = law.StressModel.elastic.get_Lmat(law.is_eng)


@ti.data_oriented
class CompositeBoxelElasticIntegrator(MechanicalIntegrator):
    """Elastic small-strain integrator whose stiffness is a per-card table row per element."""

    def bind_cards(
        self,
        constitutive: Sequence,
        element_ids: Sequence[np.ndarray],
        pattern2_laws: Sequence,
    ) -> None:
        """Bind the cards before the first JIT.

        Card ``c`` owns ``element_ids[c]`` (in that order: the elements are assembled card by
        card) with the stiffness of ``pattern2_laws[c]`` if it is not ``None`` (``C_pattern2``),
        else of the isotropic group law ``constitutive[c]``.
        """
        n_cards = len(element_ids)
        if not (n_cards and len(constitutive) == n_cards and len(pattern2_laws) == n_cards):
            raise ValueError("one constitutive law, element list and Pattern-2 law per card")
        if (
            self._formulation != "small_strain"
            or self._gp_indexed_small_strain
            or self._hourglass_control
            or self._eig_on
        ):
            raise ValueError(
                "the composite-boxel elastic integrator is small strain without per-point "
                "stiffness fields, hourglass control or eigenstrains"
            )
        ids = [np.asarray(e, dtype=np.int64).reshape(-1) for e in element_ids]
        # The metric of the tangent (_voigt_metric) and the bookkeeping come from card 0's law;
        # the metric is a property of the Voigt storage, the same for every law.
        self.set_constitutive_group(constitutive[0], np.concatenate(ids))
        card = np.full(int(self.NELM), -1, dtype=np.int32)
        for c, e in enumerate(ids):
            card[e] = c
        self.n_cards = n_cards
        self._card_of_element = ti.field(ti.i32, shape=int(self.NELM))
        self._card_of_element.from_numpy(card)
        self._C_table = ti.Matrix.field(6, 6, self.float_ti, shape=n_cards)
        for c, (law, p2) in enumerate(zip(constitutive, pattern2_laws, strict=True)):
            if p2 is not None:
                if getattr(p2, "C_pattern2_np", None) is None:
                    raise ValueError("an anisotropic card needs a law with C_pattern2_np")
                self._C_table[c] = ti.Matrix(np.asarray(p2.C_pattern2_np).tolist(), self.float_ti)
            else:
                _store_group_lmat(self._C_table, c, law)

    def lumped_mass_matrix(self):
        raise NotImplementedError("the composite-boxel route is quasi-static")

    @ti.kernel
    def _calc_inner_force_range(self, stop: ti.i32):
        """The generic small-strain force with the element's table stiffness."""
        ti.loop_config(block_dim=256)
        for index in range(stop):
            element = self._element_from_range(index)
            Nodes_xyz = self.Sim.get_el_pos(element)
            dU = self.Sim.getU(element)
            Forc_mat = self.Sim.element.NvecU(0.0)
            C_el = self._C_table[self._card_of_element[element]]
            for GPi in ti.ndrange(self.Sim.element.nGP):
                B, total_strain = self.Sim.element.get_small_strain(GPi, Nodes_xyz, dU)
                stress_new = C_el @ total_strain
                self.Sim.Strain[element, GPi] = total_strain
                self.Sim.Stress[element, GPi] = stress_new
                vol0 = self.Sim.Vol0[element, GPi]
                Forc_mat += self.Sim.element.Domain_B_Tensor_voigt(GPi, B, stress_new, vol0)
            for i in range(self.nverts):
                node = self.Sim.ICON[element, i]
                for c in ti.static(range(self.dim)):
                    ti.atomic_add(self.Sim.Force[node][c], Forc_mat[i * self.dim + c])
                    if ti.static(self._track_abs_force):
                        ti.atomic_add(self._abs_force[node][c], ti.abs(Forc_mat[i * self.dim + c]))

    @ti.func
    def get_E_tangent(self, element, Nodes_xyz, mirror: ti.template() = False):
        """The generic small-strain element tangent with the element's table stiffness."""
        K_local = ti.Matrix.zero(self.float_ti, self.nverts * self.dim, self.nverts * self.dim)
        C_el = self._C_table[self._card_of_element[element]]
        GC_el = self._constant_law._voigt_metric() @ C_el
        for GPi in ti.ndrange(self.Sim.element.nGP):
            Vwgt = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
            B = self.Sim.element.Btype(0.0)
            B = self.Sim.element.get_B(GPi, Nodes_xyz)
            GC_gp = GC_el
            BTC = ti.Matrix.zero(self.float_ti, self.nverts * self.dim, 6)
            for i in range(self.nverts * self.dim):
                for k in ti.static(range(6)):
                    for l in ti.static(range(6)):
                        BTC[i, l] += B[k, i] * GC_gp[k, l]
            if ti.static(mirror):
                for i in range(self.nverts * self.dim):
                    for j in range(i):
                        temp_sum = 0.0
                        for l in ti.static(range(6)):
                            temp_sum += BTC[i, l] * B[l, j]
                        val = temp_sum * Vwgt
                        K_local[i, j] += val
                        K_local[j, i] += val
                    diag_sum = 0.0
                    for l in ti.static(range(6)):
                        diag_sum += BTC[i, l] * B[l, i]
                    K_local[i, i] += diag_sum * Vwgt
            else:
                for i in range(self.nverts * self.dim):
                    for j in range(self.nverts * self.dim):
                        temp_sum = 0.0
                        for l in ti.static(range(6)):
                            temp_sum += BTC[i, l] * B[l, j]
                        K_local[i, j] += temp_sum * Vwgt
        for _i in range(self.nverts * self.dim):
            for _j in range(self.nverts * self.dim):
                self.Sim.Ktangent[element, _i, _j] = K_local[_i, _j]
