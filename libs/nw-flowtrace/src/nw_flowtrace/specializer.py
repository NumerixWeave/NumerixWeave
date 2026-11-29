from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .models import (
    CallGraph,
    ConfigFacts,
    EdgeEvidence,
    FlowTrace,
    RuntimeTrace,
    SourceRoutingInfo,
    SymbolInfo,
    TraceEdge,
    TraceNode,
)


@dataclass(slots=True)
class FlowTemplateNode:
    key: str
    label: str
    category: str = "normal"
    symbol_suffix: str | None = None
    note: str | None = None


@dataclass(slots=True)
class FlowTemplateEdge:
    src: str
    dst: str
    label: str | None = None
    dashed: bool = False


class NumerixWeaveSpecializer:
    """Config/runtime specializer for NumerixWeave/TiFEM flow traces.

    It does not try to replace static analysis. It converts config/runtime facts
    into a selected flow and asks the call graph for file/line/symbol metadata.
    """

    def __init__(
        self,
        facts: ConfigFacts,
        graph: CallGraph | None = None,
        runtime: RuntimeTrace | None = None,
        source_routes: SourceRoutingInfo | None = None,
        entry_file: str | None = None,
        prefer_path: str | None = "/apps/tifem/",
    ) -> None:
        self.facts = facts
        self.graph = graph or CallGraph()
        self.runtime = runtime
        self.source_routes = source_routes or SourceRoutingInfo()
        # The real entrypoint script (the demo's run.py), so the entry node does
        # not mis-resolve to an arbitrary ``.main`` elsewhere in the tree.
        self.entry_file = entry_file
        # TiFEM is the primary app: prefer its copy of duplicated symbols.
        if prefer_path:
            self.graph.prefer_path = prefer_path

    def build(self) -> FlowTrace:
        nodes_t, edges_t = self._template()
        nodes = [self._resolve_node(n) for n in nodes_t]
        edges = [
            TraceEdge(
                src=e.src,
                dst=e.dst,
                label=e.label,
                dashed=e.dashed,
                evidence={
                    EdgeEvidence.CONFIG_SELECTED,
                    *({EdgeEvidence.SOURCE_DERIVED} if self._uses_source_routes() else set()),
                },
            )
            for e in edges_t
        ]
        flow = FlowTrace(
            nodes=nodes,
            edges=edges,
            decisions=self._decisions(),
            runtime=self.runtime,
            static_graph=self.graph,
            metadata={
                "config_name": self.facts.name,
                "source_routing": self._source_routing_metadata(),
            },
        )
        return flow

    def _strategy_class(self) -> str:
        if self._runtime_class("strategy"):
            return self._runtime_class("strategy") or "UnknownStrategy"

        # Explicit forward-Euler PFF is a ``solver_approach`` specialization chosen
        # at runtime in SolveStrategyOrchestrator.create(); the source _STRATEGY_MAP
        # only carries the (analysis_type, damage_model) default. Resolve it from
        # the config fact so static-only traces still show the right strategy.
        if (
            self.facts.analysis_type == "explicit_dynamic"
            and self.facts.damage_model == "phase_field"
            and self.facts.solver_approach == "explicit"
        ):
            return "ExplicitForwardEulerPFFStrategy"

        # Prefer the implementation's own source-derived _STRATEGY_MAP when available.
        source_target = self.source_routes.strategy_for(
            self.facts.analysis_type, self.facts.damage_model
        )
        if source_target:
            return source_target

        # Fallback for repositories where source extraction was disabled or could not find the map.
        if (
            self.facts.analysis_type == "explicit_dynamic"
            and self.facts.damage_model == "phase_field"
        ):
            return "ExplicitDynamicPFFStrategy"
        if self.facts.analysis_type == "explicit_dynamic" and self.facts.damage_model == "gtn":
            return "ExplicitDynamicGTNStrategy"
        if self.facts.analysis_type == "explicit_dynamic":
            return "ExplicitDynamicStrategy"
        if self.facts.analysis_type == "quasi_static":
            return "QuasiStaticStrategy"
        if self.facts.analysis_type == "implicit_dynamic":
            return "ImplicitDynamicStrategy"
        return "SolveStrategyBase"

    def _mech_integrator_class(self) -> str:
        return self._runtime_class("mechanical_integrator") or (
            "MechanicalVPFIntegrator"
            if self.facts.analysis_type == "explicit_dynamic"
            and self.facts.damage_model == "phase_field"
            else "MechanicalIntegrator"
        )

    def _pf_integrator_class(self) -> str:
        rt = self._runtime_class("phase_field_integrator")
        if rt:
            return rt
        if (
            self.facts.damage_model == "phase_field"
            and self.facts.analysis_type == "explicit_dynamic"
        ):
            # FEOperatorFactory selects key='vpf' for explicit_dynamic + phase_field.
            # If _import_integrator was extracted, use its source-derived target.
            source_targets = self.source_routes.integrator_targets_for_key("vpf")
            if source_targets:
                return source_targets[-1]
            return "ViscoplasticPFIntegrator"
        return "none"

    def _runtime_class(self, role: str) -> str | None:
        if not self.runtime:
            return None
        obj = self.runtime.objects.get(role)
        return obj.class_name if obj else None

    def _source_routing_metadata(self) -> dict[str, Any]:
        return {
            "strategy_map": dict(self.source_routes.strategy_map),
            "import_integrator_map": dict(self.source_routes.import_integrator_map),
            "select_integrator_returns": list(self.source_routes.select_integrator_returns),
            "literal_maps": dict(self.source_routes.literal_maps),
            "files": list(self.source_routes.files),
            "notes": list(self.source_routes.notes),
        }

    def _uses_source_routes(self) -> bool:
        return self.source_routes.has_data

    def _template(self) -> tuple[list[FlowTemplateNode], list[FlowTemplateEdge]]:
        strat = self._strategy_class()
        mech_int = self._mech_integrator_class()
        pf_int = self._pf_integrator_class()
        pft = self.facts.pf_type
        form = self.facts.formulation
        solver_approach = self.facts.solver_approach

        # ---- common pipeline: setup through the mechanical step ----
        pre_nodes = [
            FlowTemplateNode("entry", "run.py::main()", "normal", ".main"),
            FlowTemplateNode("simconfig", "SimConfig(**raw)", "normal", ".SimConfig"),
            FlowTemplateNode(
                "manager", "UnifiedSimManager.__init__()", "normal", ".UnifiedSimManager.__init__"
            ),
            FlowTemplateNode("mesh", "MeshFactory.create()", "normal", ".MeshFactory.create"),
            FlowTemplateNode(
                "fields", "FieldAllocator.allocate()", "normal", ".FieldAllocator.allocate"
            ),
            FlowTemplateNode("vol0", "Fill_Vol0()", "kernel", ".UnifiedSimManager.Fill_Vol0"),
            FlowTemplateNode("seed", "apply_initial_damage()", "kernel", ".apply_initial_damage"),
            FlowTemplateNode(
                "components", "ComponentFactory.build()", "normal", ".ComponentFactory.build"
            ),
            FlowTemplateNode(
                "materials", "MaterialFactory.create()", "normal", ".MaterialFactory.create"
            ),
            FlowTemplateNode(
                "ticonstit", "build_material_objects()", "normal", ".build_material_objects"
            ),
            FlowTemplateNode("pfdecision", f"PF type = {pft}?", "decision"),
            FlowTemplateNode("pfcore", self._pf_core_label(pft), "kernel", ".UniPF_Frac"),
            FlowTemplateNode(
                "solvers",
                f"SolverFactory.create(); {solver_approach}",
                "normal",
                ".SolverFactory.create",
            ),
            FlowTemplateNode(
                "operators", "FEOperatorFactory.create()", "normal", ".FEOperatorFactory.create"
            ),
            FlowTemplateNode(
                "mechop", f"Mechanical operator / integrator: {mech_int}", "normal", f".{mech_int}"
            ),
            FlowTemplateNode(
                "pfop",
                f"Phase-field operator / integrator: {pf_int}",
                "normal",
                f".{pf_int}" if pf_int != "none" else None,
            ),
            FlowTemplateNode(
                "strategy_decision",
                "SolveStrategyOrchestrator.create()",
                "decision",
                ".SolveStrategyOrchestrator.create",
            ),
            FlowTemplateNode("strategy", strat, "normal", f".{strat}"),
            FlowTemplateNode(
                "execute", "SolveStrategyBase.execute()", "normal", ".SolveStrategyBase.execute"
            ),
            FlowTemplateNode("init", f"{strat}.initialize()", "normal", f".{strat}.initialize"),
            FlowTemplateNode("step", f"{strat}._step()", "normal", f".{strat}._step"),
            FlowTemplateNode("bcs", "Update time-dependent BCs", "normal", "._update_bcs"),
            FlowTemplateNode("mechstep", "Mechanical step", "normal", "._mechanical_step"),
            FlowTemplateNode(
                "disp",
                "Central-difference displacement predictor",
                "kernel",
                "._update_displacement",
            ),
            FlowTemplateNode("formdecision", f"formulation = {form}?", "decision"),
            FlowTemplateNode(
                "force", f"{mech_int}.Calc_Inner_Force()", "kernel", f".{mech_int}.Calc_Inner_Force"
            ),
            FlowTemplateNode(
                "kin", "kinematics_and_rotation()", "kernel", ".kinematics_and_rotation"
            ),
            FlowTemplateNode("mid", "stress_to_voigt_MID()", "kernel", ".stress_to_voigt_MID"),
            FlowTemplateNode(
                "cpp", "Closest_Point_Projection()", "kernel", ".Closest_Point_Projection"
            ),
            FlowTemplateNode(
                "endrot",
                "update_stress_voigt_from_MID()",
                "kernel",
                ".update_stress_voigt_from_MID",
            ),
            FlowTemplateNode(
                "pk2", "spatial_to_PK2() + TL internal force", "kernel", ".spatial_to_PK2"
            ),
            FlowTemplateNode(
                "acc",
                "Acceleration / velocity corrector",
                "kernel",
                "._update_acceleration_velocity",
            ),
        ]
        post_nodes = [
            FlowTemplateNode("swap", "swap_state_fields()", "normal", ".swap_state_fields"),
            FlowTemplateNode(
                "outdecision", "should_write_output?", "decision", ".OutputManager.should_write"
            ),
            FlowTemplateNode("fieldsout", "_get_output_fields()", "output", "._get_output_fields"),
            FlowTemplateNode(
                "write",
                f"OutputManager.write_step(); {self.facts.output_format}",
                "output",
                ".OutputManager.write_step",
            ),
            FlowTemplateNode(
                "dump", f"Dump to {self.facts.output_directory}", "output", ".FastDumpManager"
            ),
        ]

        # ---- phase-field damage portion (depends on solver_approach) ----
        if solver_approach == "explicit":
            # ExplicitForwardEulerPFFStrategy: no inner PF solve. The nodal damage
            # advances by phi <- phi0 - dt * R / Mass_phi with a lumped damage-mass.
            pf_nodes = [
                FlowTemplateNode(
                    "hist", "Update history H=max(psi,H_old)", "kernel", "._update_history"
                ),
                FlowTemplateNode("pfr", "PF_R() -> Force_phi (residual)", "kernel", ".PF_R"),
                FlowTemplateNode(
                    "fe",
                    "forward_euler_damage: phi <- phi0 - dt*R/Mass_phi",
                    "kernel",
                    ".forward_euler_damage_kernel",
                ),
                FlowTemplateNode(
                    "irr",
                    "Enforce Phi irreversibility; clamp [0,1]",
                    "kernel",
                    "._enforce_irreversibility",
                ),
            ]
            pf_edges = [
                FlowTemplateEdge("acc", "hist", "mechanics -> PF history", True),
                FlowTemplateEdge("hist", "pfr"),
                FlowTemplateEdge("pfr", "fe", "explicit forward-Euler"),
                FlowTemplateEdge("fe", "irr"),
            ]
            if pft == "coupled":
                pf_nodes.append(
                    FlowTemplateNode(
                        "feshear",
                        "SHEAR sweep: forward_euler_damage (Mass_phi_shear)",
                        "kernel",
                        ".forward_euler_damage_kernel",
                    )
                )
                pf_edges += [
                    FlowTemplateEdge("irr", "feshear", "coupled: ASB driver"),
                    FlowTemplateEdge("feshear", "swap"),
                ]
            else:
                pf_edges.append(FlowTemplateEdge("irr", "swap"))
        else:
            # history (linear) or damage_solver (FISTA): an inner phase-field solve.
            pf_nodes = [
                FlowTemplateNode(
                    "hist", "Update history H=max(psi,H_old)", "kernel", "._update_history"
                ),
                FlowTemplateNode("pfsolve", "solve_phase_field()", "kernel", ".solve_phase_field"),
                FlowTemplateNode("pfk", "PF_K()", "kernel", ".PF_K"),
                FlowTemplateNode("pfr", "PF_R()", "kernel", ".PF_R"),
                FlowTemplateNode(
                    "linpf",
                    "linear history solve: K_phi dPhi = -R"
                    if solver_approach == "history"
                    else "FISTA box-constrained damage solve",
                    "kernel",
                    "._linear_history_pf_solve" if solver_approach == "history" else ".fista",
                ),
                FlowTemplateNode(
                    "irr", "Enforce Phi irreversibility", "kernel", "._enforce_irreversibility"
                ),
            ]
            pf_edges = [
                FlowTemplateEdge("acc", "hist", "mechanics -> PF history", True),
                FlowTemplateEdge("hist", "pfsolve"),
                FlowTemplateEdge("pfsolve", "pfk"),
                FlowTemplateEdge("pfk", "pfr"),
                FlowTemplateEdge("pfr", "linpf", solver_approach),
                FlowTemplateEdge("linpf", "irr"),
                FlowTemplateEdge("irr", "swap"),
            ]

        nodes = pre_nodes + pf_nodes + post_nodes

        pre_edges = [
            FlowTemplateEdge("entry", "simconfig"),
            FlowTemplateEdge("simconfig", "manager"),
            FlowTemplateEdge("manager", "mesh"),
            FlowTemplateEdge("manager", "fields"),
            FlowTemplateEdge("fields", "vol0"),
            FlowTemplateEdge("vol0", "seed"),
            FlowTemplateEdge("seed", "components"),
            FlowTemplateEdge("components", "materials"),
            FlowTemplateEdge("materials", "ticonstit"),
            FlowTemplateEdge("ticonstit", "pfdecision"),
            FlowTemplateEdge("pfdecision", "pfcore", pft),
            FlowTemplateEdge("components", "solvers"),
            FlowTemplateEdge("components", "operators"),
            FlowTemplateEdge("operators", "mechop"),
            FlowTemplateEdge("operators", "pfop"),
            FlowTemplateEdge("operators", "strategy_decision"),
            FlowTemplateEdge("strategy_decision", "strategy"),
            FlowTemplateEdge("strategy", "execute"),
            FlowTemplateEdge("execute", "init"),
            FlowTemplateEdge("init", "step"),
            FlowTemplateEdge("step", "bcs"),
            FlowTemplateEdge("bcs", "mechstep"),
            FlowTemplateEdge("mechstep", "disp"),
            FlowTemplateEdge("disp", "formdecision"),
            FlowTemplateEdge("formdecision", "force", form),
            FlowTemplateEdge("force", "kin"),
            FlowTemplateEdge("kin", "mid"),
            FlowTemplateEdge("mid", "cpp"),
            FlowTemplateEdge("cpp", "endrot"),
            FlowTemplateEdge("endrot", "pk2"),
            FlowTemplateEdge("pk2", "acc"),
        ]
        post_edges = [
            FlowTemplateEdge("swap", "outdecision"),
            FlowTemplateEdge("outdecision", "fieldsout", "yes"),
            FlowTemplateEdge("fieldsout", "write"),
            FlowTemplateEdge("write", "dump"),
        ]
        edges = pre_edges + pf_edges + post_edges
        return nodes, edges

    @staticmethod
    def _pf_core_label(pft: str) -> str:
        if pft == "spall":
            return "UniPF_Frac + SPALL adapter"
        if pft == "asb":
            return "UniPF_Frac + ASB adapter"
        if pft == "coupled":
            return "UniPF_Frac adapters: ASB + SPALL"
        return "UniPF_Frac / no active PF"

    def _resolve_node(self, t: FlowTemplateNode) -> TraceNode:
        symbol = None
        evidence = {EdgeEvidence.CONFIG_SELECTED}
        if self._uses_source_routes():
            evidence.add(EdgeEvidence.SOURCE_DERIVED)
        if t.key == "entry" and self.entry_file:
            # The real demo entrypoint, not an arbitrary ``.main`` elsewhere.
            symbol = SymbolInfo(
                qname="run.py::main",
                short_name="main",
                kind="function",
                module="run",
                file=self.entry_file,
            )
            evidence.add(EdgeEvidence.SOURCE_DERIVED)
        elif t.symbol_suffix:
            symbol = self.graph.find_by_suffix(t.symbol_suffix)
            if symbol:
                evidence.add(EdgeEvidence.AST_STATIC)
            else:
                evidence.add(EdgeEvidence.UNRESOLVED)
        runtime_match = self._runtime_symbol_for_node(t)
        if runtime_match:
            evidence.add(EdgeEvidence.RUNTIME_OBJECT)
        if t.category == "kernel":
            evidence.add(EdgeEvidence.KERNEL_HINT)
        return TraceNode(
            key=t.key,
            label=t.label,
            category=t.category,
            symbol=symbol,
            evidence=evidence,
            note=t.note,
        )

    def _runtime_symbol_for_node(self, t: FlowTemplateNode) -> str | None:
        if not self.runtime:
            return None
        label = t.label
        for obj in self.runtime.objects.values():
            if obj.class_name and obj.class_name in label:
                return obj.qname
        return None

    def _decisions(self) -> list[dict[str, Any]]:
        return [
            {
                "decision": "strategy",
                "source": "runtime object / source-derived _STRATEGY_MAP / fallback",
                "value": f"{self.facts.analysis_type} + {self.facts.damage_model}",
                "selected": self._strategy_class(),
            },
            {
                "decision": "mechanical integrator",
                "source": "runtime object or config fallback",
                "value": self._mech_integrator_class(),
                "selected": self._mech_integrator_class(),
            },
            {
                "decision": "phase-field integrator",
                "source": "runtime object / source-derived _import_integrator / fallback",
                "value": self._pf_integrator_class(),
                "selected": self._pf_integrator_class(),
            },
            {
                "decision": "formulation",
                "source": "physics.mechanics.formulation",
                "value": self.facts.formulation,
                "selected": "total-Lagrangian branch"
                if self.facts.formulation == "total_lagrangian"
                else "small-strain branch",
            },
            {
                "decision": "PF type",
                "source": "physics.damage.pf_type / override",
                "value": self.facts.pf_type,
                "selected": self._pf_core_label(self.facts.pf_type),
            },
            {
                "decision": "PF solver",
                "source": "physics.damage.solver_approach",
                "value": self.facts.solver_approach,
                "selected": "linear history solve"
                if self.facts.solver_approach == "history"
                else "constrained damage solver",
            },
            {
                "decision": "output",
                "source": "output.format + output.directory",
                "value": self.facts.output_format,
                "selected": self.facts.output_directory,
            },
        ]
