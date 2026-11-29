"""Per-GP accumulation of the PF drive state in the mechanics pass: ``PFDriveAccumulatorMixin``.

The drive terms that are path integrals (Zhang 2023 eqs. 19, 21) need state carried with the
mechanics: the deviatoric and tensile volumetric plastic works ``W_p_dev`` / ``W_p_vol_tensile``
and, for ``eos_energy: full``, the EOS energy ``psi_vol_eos_full`` with its internal energy
``E_int_eos``. The formulas are ticonstit's (``ticonstit.PFF.pf_drive``, ``EOS_functions``);
this mixin only binds the fields and adds the increments. Explicit route: the fields are live,
updated once per mechanical pass, and the stagger loop rolls them back together with ``PEEQ``.
Implicit route (``from_archive``): every Newton iterate rebuilds them from their ``*0`` archive
and the increment of the archived converged state, so only an accepted increment (archived by the
strategy) advances them and a rejected one leaves no trace.

``E_int_eos`` is one first-law energy per GP. When the mechanics carries the EOS pressure
(explicit VPF route, ``eos_stress``) it is the EOS return's internal energy, written before the
drive increment, and the drive reads it. On the implicit route the mechanics does not carry the
EOS, so this mixin advances it by the explicit return's ``EOS.energy: plastic_work`` rule: the
dissipated part of the plastic work the carried deviator does, ``chi J ws sigma_y,eff d eps_p``
(``ws`` after the spall closure), and nothing else. The binding refuses the cases that rule does
not cover: ``EOS.energy: full``, volumetric plastic flow, and an EOS drive without an archive.
"""

import taichi as ti

from ticonstit.PFF.pf_drive import (
    plastic_work_dev_increment,
    plastic_work_vol_tensile_increment,
)


class PFDriveAccumulatorMixin:
    """Bind the drive accumulators to a concrete material before JIT."""

    def _bind_pf_drive_accumulators(
        self, Sim, from_archive=False, eos_stress=False, *, constitutive=None
    ):
        """Set the ``_acc_*`` switches and fields; raise when a needed field is not allocated.

        ``from_archive`` (implicit route) also needs each field's ``*0`` archive. ``eos_stress``
        (explicit route only): the return map owns ``E_int_eos``, which must then be allocated.
        """
        constit = constitutive if constitutive is not None else getattr(Sim, "Constit", None)
        self._acc_constit = constit
        asb = None
        spall = None
        if getattr(constit, "has_asb", False):
            asb = getattr(getattr(constit, "PF_ASB", None), "drive", None)
        if getattr(constit, "has_spall", False):
            spall = getattr(getattr(constit, "PF_Spall", None), "drive", None)
        self._acc_wp_dev = asb is not None and asb.plastic
        self._acc_wp_vol = spall is not None and spall.plastic
        self._acc_eos_full = spall is not None and spall.elastic and spall.eos_energy == "full"
        self._acc_any = self._acc_wp_dev or self._acc_wp_vol or self._acc_eos_full
        self._acc_spall_drive = spall
        # Dissipated fraction of the plastic work heating E_int_eos (thermal.QT of the return).
        self._acc_chi = 0.0 if spall is None else spall.taylor_quinney
        self._acc_from_archive = bool(from_archive)
        self._acc_E_from_mechanics = bool(eos_stress)
        if self._acc_E_from_mechanics and self._acc_from_archive:
            raise RuntimeError("the EOS stress is wired on the explicit (live-state) route only")
        if self._acc_eos_full and not self._acc_E_from_mechanics:
            self._check_drive_built_energy(constit)
        needed = [
            (self._acc_E_from_mechanics, "E_int_eos"),
            (self._acc_wp_dev, "W_p_dev"),
            (self._acc_wp_vol, "W_p_vol_tensile"),
            (self._acc_eos_full, "psi_vol_eos_full"),
            (self._acc_eos_full, "E_int_eos"),
        ]
        if self._acc_from_archive:
            needed += [(used, name + "0") for used, name in needed]
        missing = [name for used, name in needed if used and getattr(Sim, name, None) is None]
        if missing:
            raise RuntimeError(
                f"PF drive needs the per-GP field(s) {missing}, which the sim did not allocate."
            )

    def _check_drive_built_energy(self, constit):
        """Refuse an ``E_int_eos`` this mixin cannot build by the EOS return's first-law rule."""
        if not self._acc_from_archive:
            # The explicit VPF route carries the EOS whenever the spall drive has one.
            raise RuntimeError(
                "the EOS path drive on a live-state route needs the EOS stress (eos_stress), "
                "whose return owns E_int_eos"
            )
        eos = getattr(getattr(constit, "StressModel", None), "EOS", None)
        if getattr(eos, "energy_mode", "plastic_work") == "full":
            raise NotImplementedError(
                "EOS.energy='full' needs the -p dJ work of the pressure the material carries, "
                "which only the explicit route's EOS return computes"
            )
        if getattr(constit, "pressure_dependent_plasticity", False):
            raise NotImplementedError(
                "the EOS path drive builds E_int_eos from isochoric plastic work only; this "
                "law's plastic flow has a volumetric part"
            )

    @ti.func
    def _carried_deviatoric_weight(self, d_s, d_t, stress_new):
        """``ws`` the mechanics applied to the deviator: the degradation after the spall closure.

        The closure is evaluated at the effective mean stress, recovered from the degraded
        ``stress_new`` (tension is degraded by ``wt``, compression is not), as the implicit
        return does with its isochoric trial mean stress.
        """
        ws, wt = self._acc_constit._pf_degradation_pair(d_s, d_t)
        h = (stress_new[0] + stress_new[1] + stress_new[2]) / 3.0
        if h > 0.0:
            h = h / wt
        return self._acc_constit._pf_deviatoric_weight(ws, wt, h)

    @ti.func
    def _accumulate_pf_drive(
        self,
        element,
        GPi,
        peeq_n,
        peeq_np1,
        edot,
        temp_n,
        yield_scale,
        dep,
        stress_new,
        d_s,
        d_t,
        J,
        lnJ_n,
        lnJ_np1,
    ):
        """Add one step's plastic works and EOS path increment at a GP (folds away when unused).

        ``peeq_n -> peeq_np1``, ``edot``, ``temp_n`` (start-of-step temperature) and ``yield_scale``
        are the return map's inputs/outputs, from which ``Constit.effective_flow_stress`` gives the
        undegraded flow stress; ``stress_new`` is the degraded stress for ``(d_s, d_t)``, ``dep``
        the plastic strain increment, ``J`` the end-of-step volume ratio (1 on small strain) and
        ``lnJ_n -> lnJ_np1`` the step's logarithmic volumetric strain (``tr eps`` on small strain).
        The ``E_int_eos`` this mixin builds is heated per reference volume at ``exp(lnJ_np1)``,
        the volume ratio the EOS return uses on both kinematics.
        """
        if ti.static(self._acc_any):
            flow_eff = self._acc_constit.effective_flow_stress(peeq_np1, edot, temp_n, yield_scale)
            dW_dev = plastic_work_dev_increment(peeq_np1 - peeq_n, flow_eff, J)
            dW_vol = 0.0 * dW_dev
            if ti.static(self._acc_wp_vol):
                _ws, wt = self._acc_constit._pf_degradation_pair(d_s, d_t)
                sigma_m = (stress_new[0] + stress_new[1] + stress_new[2]) / 3.0
                dW_vol = plastic_work_vol_tensile_increment(
                    sigma_m, wt, dep[0] + dep[1] + dep[2], J
                )
            if ti.static(self._acc_from_archive):
                if ti.static(self._acc_wp_dev):
                    self.Sim.W_p_dev[element, GPi] = self.Sim.W_p_dev0[element, GPi] + dW_dev
                if ti.static(self._acc_wp_vol):
                    self.Sim.W_p_vol_tensile[element, GPi] = (
                        self.Sim.W_p_vol_tensile0[element, GPi] + dW_vol
                    )
                if ti.static(self._acc_eos_full):
                    # chi J ws sigma_y,eff d eps_p, as CPP_EOS_eff with EOS.energy plastic_work.
                    ws = self._carried_deviatoric_weight(d_s, d_t, stress_new)
                    dQ = (
                        self._acc_chi
                        * ws
                        * plastic_work_dev_increment(peeq_np1 - peeq_n, flow_eff, ti.exp(lnJ_np1))
                    )
                    E_int = self.Sim.E_int_eos0[element, GPi] + dQ
                    self.Sim.E_int_eos[element, GPi] = E_int
                    self.Sim.psi_vol_eos_full[element, GPi] = self.Sim.psi_vol_eos_full0[
                        element, GPi
                    ] + self._acc_spall_drive.eos_full_increment(lnJ_n, lnJ_np1, E_int)
            else:
                if ti.static(self._acc_wp_dev):
                    self.Sim.W_p_dev[element, GPi] += dW_dev
                if ti.static(self._acc_wp_vol):
                    self.Sim.W_p_vol_tensile[element, GPi] += dW_vol
                if ti.static(self._acc_eos_full):
                    # The EOS return wrote this step's energy (live state needs eos_stress).
                    E_int = self.Sim.E_int_eos[element, GPi]
                    self.Sim.psi_vol_eos_full[element, GPi] += (
                        self._acc_spall_drive.eos_full_increment(lnJ_n, lnJ_np1, E_int)
                    )
