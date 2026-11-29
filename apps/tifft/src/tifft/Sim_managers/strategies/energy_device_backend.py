"""Device-resident V0/V1 assembly behind the energy transaction protocol.

Snapshots are a fixed-capacity pool leased by live handles; exhaustion fails rather than
overwriting or allocating mid-solve. Only scalar reductions leave the device during solves.
"""

import math
import weakref

import numpy as np
import taichi as ti

from ticonstit.CompositeLocalEnergyDevice import (
    DeviceLocalAcceptedSnapshot,
    DeviceLocalEnergySnapshot,
)
from tifft.Sim_managers.strategies.energy_certificates import evaluate_certificate_reductions
from tifft.Sim_managers.strategies.energy_minimization import (
    CertificateAssembly,
    CurvatureAssembly,
    EnergyAssembly,
    LocalSettlement,
    PhysicalCommitResult,
    RepeatAssembly,
)
from tifft.Sim_managers.strategies.incremental_energy import AcceptedAnchor, DeviceStateHandle
from tisolvers.utils import TaichiEnergyBlockVector
from tisolvers.utils.signed_reduction import SignedCompensatedReduction


class _FieldPair:
    def __init__(self, dims):
        self.mechanical = ti.Matrix.field(3, 3, ti.f64, shape=dims)
        self.damage = ti.field(ti.f64, shape=dims)


class _DeviceSnapshot:
    def __init__(self, local):
        self.state = _FieldPair(local.dims)
        self.gradient = _FieldPair(local.dims)
        self.local = DeviceLocalEnergySnapshot(local)
        self.identities = set()
        self.objective = math.nan
        self.branch = "unsettled"
        self.branch_anchor = None
        self.macro = None


@ti.data_oriented
class CompositeEnergyDeviceBackend:
    """Uniform-volume periodic field backend for the full-scalar pilot (``DeviceV1Energy`` or V0).

    Physical box ``[accepted_damage, 1]``, no cap; snapshot capacity 4..31 (i32 branch mask).
    """

    def __init__(
        self,
        problem,
        accepted,
        *,
        seed_q,
        accepted_z,
        model_id,
        store_namespace,
        tolerances,
        damage_scale,
        accepted_macro_strain,
        snapshot_capacity=6,
        deadline=None,
        restart_metadata=None,
    ):
        if ti.lang.impl.current_cfg().fast_math:
            raise ValueError("device energy increments require ti.init(fast_math=False)")
        if model_id not in ("V0_bulk_variational", "V1_equal_gc_interface"):
            raise ValueError("device energy backend requires an explicit V0 or V1 profile")
        if (model_id == "V1_equal_gc_interface") != problem.local.has_interface:
            raise ValueError("profile disagrees with the actual local interface law")
        if not isinstance(accepted, TaichiEnergyBlockVector) or accepted.damage.dtype != ti.f64:
            raise TypeError("device energy backend requires FP64 Taichi mixed fields")
        if (
            accepted.space.strain_scale != problem.strain_scale
            or accepted.space.energy_density_scale != problem.energy_density_scale
        ):
            raise ValueError("mixed metric and energy scales disagree")
        if tuple(accepted.damage.shape) != problem.dims:
            raise ValueError("mixed vector and energy grid disagree")
        if not accepted.all_finite() or not math.isfinite(damage_scale) or damage_scale <= 0:
            raise ValueError("accepted fields and damage scale must be finite")
        if not isinstance(snapshot_capacity, int) or not 4 <= snapshot_capacity <= 31:
            raise ValueError("snapshot_capacity must be between 4 and 31")
        self.problem, self.local = problem, problem.local
        self.deadline = deadline
        self.dims, self.vector_space = problem.dims, accepted.space
        self.n_voxels = math.prod(self.dims)
        self.model_id, self.store_namespace = model_id, store_namespace
        self.tolerances, self.damage_scale = tolerances, float(damage_scale)
        self.weights = ti.field(ti.f64, shape=self.dims)
        self.weights.fill(1.0)
        self._scalar = ti.field(ti.f64, shape=())
        self._signed_reduction = SignedCompensatedReduction(self.n_voxels)
        self._invalid = ti.field(ti.i32, shape=())
        self._check_uniform_weights(accepted.weights)
        if self._invalid[None]:
            raise ValueError("field objective requires finite positive uniform voxel weights")
        self.accepted = _FieldPair(self.dims)
        self._accepted_backup = _FieldPair(self.dims)
        self._local_anchor_backup = DeviceLocalAcceptedSnapshot(self.local)
        self._copy_pair(self.accepted, accepted)
        self.upper = ti.field(ti.f64, shape=self.dims)
        self.upper.fill(1.0)
        self._validate_initial_bounds()
        if self._invalid[None]:
            raise ValueError("accepted damage lies outside [0, 1]")
        self.problem.bind_accepted_state(seed_q, accepted_z)
        self.accepted_macro_strain = self._macro(accepted_macro_strain)
        self._accepted_macro = ti.Matrix.field(3, 3, ti.f64, shape=())
        self._accepted_macro[None] = self.accepted_macro_strain
        self.state = self.vector_factory()
        self.gradient = self.vector_factory()
        self._repeat_gradient = self.vector_factory()
        self._scratch_pair = self.vector_factory()
        self._delta = ti.field(ti.f64, shape=self.dims)
        self._action = ti.field(ti.f64, shape=self.dims)
        self._correction = ti.field(ti.f64, shape=self.dims)
        self._selector = ti.field(ti.i32, shape=self.dims)
        self._branch_id = 0
        self._reduced = ti.field(ti.f64, shape=12)
        self._local_certificate = ti.Vector.field(3, ti.f64, shape=self.dims)
        self._mean = ti.Matrix.field(3, 3, ti.f64, shape=())
        self._pool = [_DeviceSnapshot(self.local) for _ in range(snapshot_capacity)]
        self._leases = weakref.WeakValueDictionary()
        self._locations = {}
        self._current_slot = None
        self._objective = math.nan
        self._branch = "unsettled"
        self.local_solve_calls = 0
        self.accepted_anchor_id = "initial"
        self.accepted_history_generation = 0
        self.seed = object()
        self.anchor = AcceptedAnchor(
            "initial", model_id, self.vector_space, store_namespace, "initial-parent", 0, {}
        )
        if restart_metadata is not None:
            generation = restart_metadata["history_generation"]
            self.accepted_anchor_id = restart_metadata["anchor_id"]
            self.accepted_history_generation = generation
            history = DeviceStateHandle(
                f"{store_namespace}:restart-history",
                generation,
                model_id,
                self.vector_space,
                store_namespace,
                self.accepted_anchor_id,
                generation,
                "accepted_history",
            )
            self.anchor = AcceptedAnchor(
                self.accepted_anchor_id,
                model_id,
                self.vector_space,
                store_namespace,
                restart_metadata["parent_id"],
                generation,
                dict.fromkeys(
                    ("mechanical", "bulk_damage", "interface_damage", "local_coordinates"), history
                ),
            )
        self.restore_anchor(self.anchor)

    @staticmethod
    def _macro(value):
        result = np.array(value, dtype=np.float64, copy=True)
        if (
            result.shape != (3, 3)
            or not np.all(np.isfinite(result))
            or not np.allclose(result, result.T, rtol=0.0, atol=1e-14)
        ):
            raise ValueError("macro strain must be finite and symmetric")
        result.setflags(write=False)
        return result

    def vector_factory(self):
        fields = _FieldPair(self.dims)
        return TaichiEnergyBlockVector(
            fields.mechanical,
            fields.damage,
            self.weights,
            space=self.vector_space,
            projector=self.problem.projector.project,
        )

    @ti.kernel
    def _copy_pair(self, out: ti.template(), source: ti.template()):
        for I in ti.grouped(out.damage):
            out.mechanical[I], out.damage[I] = source.mechanical[I], source.damage[I]

    @ti.kernel
    def _check_uniform_weights(self, weights: ti.template()):
        self._invalid[None] = 0
        first = weights[0, 0, 0]
        for I in ti.grouped(weights):
            if (
                weights[I] != first
                or weights[I] <= 0
                or ti.math.isnan(weights[I])
                or ti.math.isinf(weights[I])
            ):
                ti.atomic_or(self._invalid[None], 1)

    @ti.kernel
    def _validate_initial_bounds(self):
        self._invalid[None] = 0
        for I in ti.grouped(self.accepted.damage):
            if self.accepted.damage[I] < 0 or self.accepted.damage[I] > 1:
                ti.atomic_or(self._invalid[None], 1)

    def _validate_anchor(self, anchor):
        if (
            anchor.identity != self.accepted_anchor_id
            or anchor.history_generation != self.accepted_history_generation
            or anchor.model_id != self.model_id
            or anchor.vector_space != self.vector_space
            or anchor.store_namespace != self.store_namespace
        ):
            raise ValueError("device backend received a foreign physical anchor")

    def restore_anchor(self, anchor):
        self._validate_anchor(anchor)
        self._copy_pair(self.state, self.accepted)
        self.local.restore_accepted_state()
        self._current_slot = None
        self._objective = math.nan

    def restore_seed(self, seed):
        if seed is not self.seed:
            raise ValueError("candidate must use this anchor's immutable local seed")

    def install_candidate(self, fields):
        self.state.require_compatible(fields)
        self._copy_pair(self.state, fields)
        self._current_slot = None

    @ti.kernel
    def _compare_retained_branches(self, eligible: ti.i32):
        self._invalid[None] = 0
        for I in ti.grouped(self.local.branch_code):
            mismatch = 0
            for index in ti.static(range(len(self._pool))):
                bit = ti.static(1 << index)
                if eligible & bit:
                    if self._pool[index].local.branch_code[I] != self.local.branch_code[I]:
                        mismatch |= bit
            if mismatch:
                ti.atomic_or(self._invalid[None], mismatch)

    def _update_branch(self):
        """Reuse live branch identities; see lesson L363."""
        anchor = (
            self.store_namespace,
            self.accepted_anchor_id,
            self.accepted_history_generation,
        )
        eligible = 0
        for index, slot in enumerate(self._pool):
            if (
                slot.local.valid
                and math.isfinite(slot.objective)
                and slot.branch_anchor == anchor
                and np.array_equal(slot.macro, self.problem.macro_strain)
                and any(identity in self._leases for identity in slot.identities)
            ):
                eligible |= 1 << index
        if eligible:
            self._compare_retained_branches(eligible)
            matches = eligible & ~int(self._invalid[None])
            if matches:
                index = (matches & -matches).bit_length() - 1
                self._branch = self._pool[index].branch
                return
        self._branch_id += 1
        self._branch = f"device-branch:{self._branch_id}"

    def settle_local(self, *, tolerance):
        if self.deadline is not None:
            self.deadline.check()
        self._current_slot = None
        self.problem.local_tolerance = tolerance
        self.local_solve_calls += 1
        try:
            self._objective = self.problem.value_and_gradient(
                self.state.mechanical,
                self.state.damage,
                self.gradient.mechanical,
                self.gradient.damage,
            )
        except RuntimeError as error:
            if not str(error).startswith("local_minimization_failed"):
                raise
            self._objective = math.nan
            return LocalSettlement(False, "local_minimization_failed", "failed", {})
        self._update_branch()
        return LocalSettlement(True, "converged", self._branch, {})

    def assemble(self, *, need_gradient):
        del need_gradient  # The device evaluator assembles both in the same call.
        if not math.isfinite(self._objective):
            raise RuntimeError("assemble requires successful local settlement")
        return EnergyAssembly(self._objective, {"total": self._objective})

    def _lookup(self, handle):
        if (
            self._leases.get(handle.identity) is not handle
            or handle.store_namespace != self.store_namespace
        ):
            raise ValueError("snapshot is expired or belongs to another backend/anchor")
        return self._pool[self._locations[handle.identity]]

    def _lease(self, slot, *, identity, role, generation, token):
        handle = DeviceStateHandle(
            identity,
            generation,
            token.model_id,
            token.vector_space,
            token.store_namespace,
            token.anchor_id,
            token.anchor_history_generation,
            role,
        )
        self._leases[identity] = handle
        self._locations[identity] = slot
        self._pool[slot].identities.add(identity)
        return handle

    def capture_snapshot(self, *, identity, role, generation, token):
        if role == "gradient_snapshot" and self._current_slot is not None:
            return self._lease(
                self._current_slot, identity=identity, role=role, generation=generation, token=token
            )
        free = None
        for i, slot in enumerate(self._pool):
            expired = slot.identities.difference(self._leases.keys())
            for key in expired:
                self._locations.pop(key, None)
            slot.identities.difference_update(expired)
            if not slot.identities and free is None:
                free = i
        if free is None:
            raise RuntimeError("fixed device snapshot pool exhausted by live evaluations")
        slot = self._pool[free]
        self._copy_pair(slot.state, self.state)
        self._copy_pair(slot.gradient, self.gradient)
        self.local.capture_into(slot.local)
        slot.objective, slot.branch = self._objective, self._branch
        slot.branch_anchor = (
            self.store_namespace,
            self.accepted_anchor_id,
            self.accepted_history_generation,
        )
        slot.macro = self.problem.macro_strain
        self._current_slot = free
        return self._lease(free, identity=identity, role=role, generation=generation, token=token)

    def restore_snapshot(self, handle):
        slot = self._lookup(handle)
        if not np.array_equal(slot.macro, self.problem.macro_strain):
            raise ValueError("snapshot belongs to a different load target")
        self._copy_pair(self.state, slot.state)
        self._copy_pair(self.gradient, slot.gradient)
        self.problem.restore_linearization(slot.local)
        self._objective, self._branch = slot.objective, slot.branch
        self._current_slot = self._locations[handle.identity]

    def copy_gradient(self, out, gradient):
        if out.space != self.vector_space:
            raise ValueError("gradient vector space mismatch")
        self._copy_pair(out, self._lookup(gradient).gradient)

    def damage_bounds(self, anchor):
        self._validate_anchor(anchor)
        return self.accepted.damage, self.upper

    def freeze_factors(self, evaluation, *, identity):
        slot = self._lookup(evaluation.candidate_state)
        if not slot.local.valid:
            raise ValueError("cannot freeze an invalid local state")
        return self._lease(
            self._locations[evaluation.candidate_state.identity],
            identity=identity,
            role="linearization_factors",
            generation=evaluation.evaluation_generation,
            token=evaluation.token,
        )

    def apply_frozen_hessian(self, out, direction, factors):
        if self.deadline is not None:
            self.deadline.check()
        self._lookup(factors)
        if self._current_slot != self._locations[factors.identity]:
            self.restore_snapshot(factors)
        self.problem.hessian_action(
            direction.mechanical, direction.damage, out.mechanical, out.damage
        )

    @ti.kernel
    def _damage_increment(self, base: ti.template(), trial: ti.template()):
        for I in ti.grouped(self._delta):
            self._delta[I] = trial.state.damage[I] - base.state.damage[I]

    @ti.kernel
    def _reduce_change(self, base: ti.template(), trial: ti.template()):
        """Assemble one signed term per voxel for compensated device folding.

        see lesson L367
        """
        for I in ti.grouped(self._delta):
            de = trial.state.mechanical[I] - base.state.mechanical[I]
            linear = (base.gradient.mechanical[I] * de).sum()
            linear += base.gradient.damage[I] * self._delta[I]
            remainder = self._correction[I] + 0.5 * self._delta[I] * self._action[I]
            linear_index = 0
            if ti.static(len(self.dims) == 1):
                linear_index = I[0]
            elif ti.static(len(self.dims) == 2):
                linear_index = I[0] * ti.static(self.dims[1]) + I[1]
            else:
                linear_index = (I[0] * ti.static(self.dims[1]) + I[1]) * ti.static(
                    self.dims[2]
                ) + I[2]
            self._signed_reduction.terms[linear_index] = (
                linear + remainder / self.problem.energy_density_scale
            )

    def stable_energy_change(self, base, trial):
        b, t = self._lookup(base), self._lookup(trial)
        if not np.array_equal(b.macro, t.macro):
            raise ValueError("energy increment crosses load targets")
        self.local.increment_correction(self._correction, b.local, t.local)
        self._damage_increment(b, t)
        self.problem.fracture.hessian_action(self._action, self._delta)
        self._reduce_change(b, t)
        self._signed_reduction.reduce_into(self._scalar)
        return float(self._scalar[None]) / math.prod(self.dims)

    @ti.kernel
    def _selector_kernel(self, state: ti.template(), gradient: ti.template(), face: ti.i32):
        for I in ti.grouped(self._selector):
            d, lo, hi = state.damage[I], self.accepted.damage[I], self.upper[I]
            free = lo < d < hi
            if face == 0:
                free = (
                    free
                    or (d <= lo and gradient.damage[I] < 0.0)
                    or (d >= hi and gradient.damage[I] > 0.0)
                )
            self._selector[I] = ti.cast(free and lo < hi, ti.i32)

    def free_damage_selector(self, state, gradient):
        self._selector_kernel(state, gradient, 0)
        return self._selector

    def free_face(self, state):
        self._selector_kernel(state, state, 1)
        return self._selector

    @ti.kernel
    def _box_limit(self, point: ti.template(), direction: ti.template()):
        self._scalar[None] = float("inf")
        for I in ti.grouped(point.damage):
            p, v = point.damage[I], direction.damage[I]
            if v > 0.0:
                ti.atomic_min(self._scalar[None], ti.max(0.0, (self.upper[I] - p) / v))
            elif v < 0.0:
                ti.atomic_min(self._scalar[None], ti.max(0.0, (self.accepted.damage[I] - p) / v))

    def box_step_limit(self, point, direction):
        self._box_limit(point, direction)
        return float(self._scalar[None])

    @ti.kernel
    def _branch_equal(self, slot: ti.template()):
        self._invalid[None] = 0
        for I in ti.grouped(self.local.branch_code):
            if slot.local.branch_code[I] != self.local.branch_code[I]:
                ti.atomic_or(self._invalid[None], 1)

    def repeat_evaluation(self, evaluation, *, tolerance):
        expected = self._lookup(evaluation.candidate_state)
        self._copy_pair(self._repeat_gradient, expected.gradient)
        local = self.settle_local(tolerance=tolerance)
        if not local.valid:
            return RepeatAssembly(math.inf, math.inf, False, False, local.status, 1, 0)
        self._branch_equal(expected)
        matches = self._invalid[None] == 0
        self._repeat_gradient.axpy(-1.0, self.gradient)
        return RepeatAssembly(
            abs(self._objective - evaluation.objective),
            self._repeat_gradient.rms_norm(),
            matches,
            True,
            "converged",
        )

    def curvature_diagnostic(self, evaluation, *, budget):
        del evaluation, budget
        return CurvatureAssembly("first_order_only", None, 0)

    @ti.kernel
    def _certificate_reduce(self):
        for j in range(12):
            self._reduced[j] = 0.0
        self._mean[None] = ti.Matrix.zero(ti.f64, 3, 3)
        self._invalid[None] = 0
        for I in ti.grouped(self.state.damage):
            d, lo, hi = self.state.damage[I], self.accepted.damage[I], self.upper[I]
            r = self.gradient.damage[I] * self.problem.energy_density_scale
            natural = d - ti.min(hi, ti.max(lo, d - r / self.damage_scale))
            mech = self.gradient.mechanical[I] * (
                self.problem.energy_density_scale / self.problem.strain_scale
            )
            compatibility = (self._scratch_pair.mechanical[I] - self.state.mechanical[I]).max()
            compatibility = ti.max(
                compatibility, (self.state.mechanical[I] - self._scratch_pair.mechanical[I]).max()
            )
            ti.atomic_add(self._reduced[0], mech.norm_sqr())
            ti.atomic_max(self._reduced[1], ti.abs(natural))
            ti.atomic_add(self._reduced[2], natural * natural)
            ti.atomic_max(self._reduced[3], ti.max(0.0, ti.max(lo - d, d - hi)))
            ti.atomic_max(self._reduced[4], compatibility)
            for a, b in ti.static(ti.ndrange(3, 3)):
                ti.atomic_add(self._mean[None][a, b], self.state.mechanical[I][a, b])
            for j in ti.static(range(3)):
                ti.atomic_max(self._reduced[5 + j], self._local_certificate[I][j])
            de = self.state.mechanical[I] - self.accepted.mechanical[I]
            de += (
                self.problem._macro[None] - self._accepted_macro[None]
            ) / self.problem.strain_scale
            dq = self.local.q[I] - self.local._accepted_q[I]
            local_move = 0.0
            for j in ti.static(range(3)):
                local_move += (dq[j] / self.problem.strain_scale) ** 2
                local_move += (self.local.area[I] * dq[j + 3] / self.problem.strain_scale) ** 2
            local_move += (self.local.z_trial[I] - self.local.z_accepted[I]) ** 2
            ti.atomic_add(self._reduced[8], de.norm_sqr() + (d - lo) ** 2 + local_move)
            invalid = ti.math.isnan(d) or ti.math.isinf(d) or ti.math.isnan(r) or ti.math.isinf(r)
            for a, b in ti.static(ti.ndrange(3, 3)):
                v = self.state.mechanical[I][a, b]
                g = mech[a, b]
                invalid = (
                    invalid
                    or ti.math.isnan(v)
                    or ti.math.isinf(v)
                    or ti.math.isnan(g)
                    or ti.math.isinf(g)
                )
            for j in ti.static(range(3)):
                v = self._local_certificate[I][j]
                invalid = invalid or ti.math.isnan(v) or ti.math.isinf(v)
            if invalid:
                ti.atomic_or(self._invalid[None], 1)
        # The mean is a separate pass after the grid reduction barrier.
        for a, b in ti.static(ti.ndrange(3, 3)):
            self._reduced[9] = ti.max(
                self._reduced[9], ti.abs(self._mean[None][a, b]) / self.n_voxels
            )

    def assemble_certificate(self, evaluation, repeat):
        del evaluation
        self.problem.projector.project(self._scratch_pair.mechanical, self.state.mechanical)
        self.local.certificate_components(self._local_certificate)
        self._certificate_reduce()
        r = [float(self._reduced[i]) for i in range(10)]
        n = math.prod(self.dims)
        diagnostics = {
            "raw_finite": float(self._invalid[None] == 0),
            "mechanical_residual_rms": math.sqrt(r[0] / n),
            "damage_natural_map_max": r[1],
            "damage_natural_map_rms": math.sqrt(r[2] / n),
            "bound_violation_max": r[3],
            "compatibility_max": max(r[4], r[9]),
            "local_kkt_max": r[5],
            "local_traction_max": r[6],
            "local_kinematic_max": r[7],
            "movement_rms": math.sqrt(r[8] / n),
            "repeat_objective_error": abs(repeat.objective_error),
            "repeat_gradient_rms": repeat.gradient_rms,
            "repeat_branch_matches": float(repeat.branch_matches),
            "repeat_local_valid": float(repeat.local_valid),
        }
        result = evaluate_certificate_reductions(diagnostics, self.tolerances)
        return CertificateAssembly(result.passed, result.status, result.diagnostics)

    @ti.kernel
    def _validate_commit(self, slot: ti.template()):
        self._invalid[None] = 0
        for I in ti.grouped(slot.state.damage):
            d, z = slot.state.damage[I], slot.local.z_trial[I]
            invalid = (
                d < self.accepted.damage[I] or d > 1.0 or z < self.local.z_accepted[I] or z > 1.0
            )
            invalid = (
                invalid
                or ti.math.isnan(d)
                or ti.math.isinf(d)
                or ti.math.isnan(z)
                or ti.math.isinf(z)
            )
            for a, b in ti.static(ti.ndrange(3, 3)):
                v = slot.state.mechanical[I][a, b]
                invalid = invalid or ti.math.isnan(v) or ti.math.isinf(v)
            for j in ti.static(range(6)):
                v = slot.local.q[I][j]
                invalid = invalid or ti.math.isnan(v) or ti.math.isinf(v)
            if invalid:
                ti.atomic_or(self._invalid[None], 1)

    def _publish_fields(self, slot, macro):
        """Physical publication seam; failure is rolled back by the caller."""
        self.problem.set_macro_strain(macro)
        self.problem.bind_accepted_state(slot.local.q, slot.local.z_trial)
        self._copy_pair(self.accepted, slot.state)

    def _commit_physical_state(self, evaluation, *, anchor, next_macro_strain, namespace, identity):
        self._validate_anchor(anchor)
        slot = self._lookup(evaluation.candidate_state)
        if (
            not slot.local.valid
            or slot.objective != evaluation.objective
            or not np.array_equal(slot.macro, self.problem.macro_strain)
        ):
            raise ValueError("physical commit requires the stored current-target candidate")
        macro = self._macro(next_macro_strain)
        self._validate_commit(slot)
        if self._invalid[None]:
            raise ValueError("physical commit violates irreversible finite damage/history bounds")
        generation = anchor.history_generation + 1
        history = DeviceStateHandle(
            f"{namespace}:accepted-state",
            generation,
            self.model_id,
            self.vector_space,
            namespace,
            identity,
            generation,
            "accepted_history",
        )
        next_anchor = AcceptedAnchor(
            identity,
            self.model_id,
            self.vector_space,
            namespace,
            anchor.identity,
            generation,
            dict.fromkeys(
                ("mechanical", "bulk_damage", "interface_damage", "local_coordinates"), history
            ),
        )
        seed = object()
        self._copy_pair(self._accepted_backup, self.accepted)
        self.local.capture_accepted_into(self._local_anchor_backup)
        old_target = self.problem.macro_strain
        try:
            self._publish_fields(slot, macro)
            self._accepted_macro[None] = old_target
            self._copy_pair(self.state, self.accepted)
            self.local.restore_accepted_state()
        except BaseException:
            self.problem.set_macro_strain(old_target)
            self._accepted_macro[None] = self.accepted_macro_strain
            self.local.rollback_accepted(self._local_anchor_backup)
            self._copy_pair(self.accepted, self._accepted_backup)
            self.restore_anchor(anchor)
            raise
        self.accepted_macro_strain = old_target
        self.accepted_anchor_id = identity
        self.accepted_history_generation = generation
        self.store_namespace = namespace
        self.anchor, self.seed = next_anchor, seed
        self._leases.clear()
        self._locations.clear()
        for entry in self._pool:
            entry.identities.clear()
        self._current_slot = None
        self._objective = math.nan
        return PhysicalCommitResult(next_anchor, seed)

    def export_accepted_state(self):
        """Explicit checkpoint boundary: never export an optimizer candidate."""
        return {
            "mechanical": self.accepted.mechanical.to_numpy(),
            "bulk_damage": self.accepted.damage.to_numpy(),
            "local_coordinates": self.local._accepted_q.to_numpy(),
            "interface_damage": self.local.z_accepted.to_numpy(),
            "accepted_macro_strain": self.accepted_macro_strain.copy(),
            "target_macro_strain": self.problem.macro_strain.copy(),
        }
