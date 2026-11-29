from __future__ import annotations

import inspect
import os
import sys
import time
from pathlib import Path
from types import FrameType
from typing import Any

from .models import RuntimeEvent, RuntimeObjectInfo, RuntimeTrace


def _rel(path: str | None, repo: Path) -> str | None:
    if not path:
        return None
    try:
        return str(Path(path).resolve().relative_to(repo.resolve()))
    except Exception:
        return path


def _safe_source(obj: Any, repo: Path) -> dict[str, Any]:
    try:
        file = inspect.getsourcefile(obj) or inspect.getfile(obj)
    except Exception:
        file = None
    try:
        _, line = inspect.getsourcelines(obj)
    except Exception:
        line = None
    return {
        "file": _rel(file, repo),
        "line": line,
        "qualname": getattr(obj, "__qualname__", None),
        "module": getattr(obj, "__module__", None),
    }


def _object_info(
    role: str, obj: Any, repo: Path, extra: dict[str, Any] | None = None
) -> RuntimeObjectInfo:
    if obj is None:
        return RuntimeObjectInfo(role=role, class_name=None, extra=extra or {})
    cls = obj if inspect.isclass(obj) else type(obj)
    src = _safe_source(cls, repo)
    return RuntimeObjectInfo(
        role=role,
        class_name=cls.__name__,
        module=src.get("module"),
        file=src.get("file"),
        line=src.get("line"),
        qualname=src.get("qualname"),
        extra=extra or {},
    )


class PythonCallProfiler:
    """sys.setprofile based tracer for Python-level calls during setup.

    The profiler deliberately records first occurrences only, to avoid drowning
    reports in repeated mesh/helper calls. It cannot see inside Taichi device IR.
    """

    def __init__(self, repo: Path, prefixes: tuple[str, ...]) -> None:
        self.repo = repo.resolve()
        self.prefixes = prefixes
        self.events: list[RuntimeEvent] = []
        self._seen: set[tuple[str, str, int]] = set()

    def _keep(self, frame: FrameType) -> bool:
        module = frame.f_globals.get("__name__", "")
        if self.prefixes and not module.startswith(self.prefixes):
            return False
        filename = frame.f_code.co_filename
        try:
            Path(filename).resolve().relative_to(self.repo)
        except Exception:
            return False
        return True

    def _profile(self, frame: FrameType, event: str, arg: Any):
        if event != "call" or not self._keep(frame):
            return self._profile
        code = frame.f_code
        module = frame.f_globals.get("__name__", "")
        cls_name = None
        if "self" in frame.f_locals:
            cls_name = type(frame.f_locals["self"]).__name__
        elif "cls" in frame.f_locals and inspect.isclass(frame.f_locals["cls"]):
            cls_name = frame.f_locals["cls"].__name__
        key = (
            module,
            f"{cls_name}.{code.co_name}" if cls_name else code.co_name,
            code.co_firstlineno,
        )
        if key not in self._seen:
            self._seen.add(key)
            self.events.append(
                RuntimeEvent(
                    module=module,
                    class_name=cls_name,
                    function=code.co_name,
                    file=_rel(code.co_filename, self.repo),
                    line=code.co_firstlineno,
                    event=event,
                )
            )
        return self._profile

    def __enter__(self) -> PythonCallProfiler:
        sys.setprofile(self._profile)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        sys.setprofile(None)


class RuntimeInspector:
    """Instantiate the app and inspect the actual object graph.

    This does not patch _step(). It constructs UnifiedSimManager and optionally
    calls strategy.initialize(), then stops. That captures selected factories and
    initialized operators without taking the first physics step.
    """

    def __init__(
        self,
        repo: Path,
        config_path: Path,
        *,
        backend: str = "cpu",
        run_initialize: bool = True,
        trace_prefixes: tuple[str, ...] = ("tifem", "ticonstit", "tiprpo", "tisolvers"),
        extra_sys_paths: tuple[Path, ...] = (),
    ) -> None:
        self.repo = repo.resolve()
        self.config_path = config_path.resolve()
        self.backend = backend
        self.run_initialize = run_initialize
        self.trace_prefixes = trace_prefixes
        self.extra_sys_paths = extra_sys_paths

    def run(self) -> RuntimeTrace:
        self._prepare_sys_path()
        os.environ.setdefault("TI_OFFLINE_CACHE", "1")

        import taichi as ti
        import yaml

        arch = {
            "cpu": ti.cpu,
            "cuda": ti.cuda,
            "metal": ti.metal,
            "vulkan": ti.vulkan,
        }.get(self.backend, ti.cpu)

        # Repeated ti.init can fail in long-lived processes. Reset when possible.
        try:
            ti.reset()
        except Exception:
            pass
        ti.init(arch=arch, default_fp=ti.f32, offline_cache=True)

        from tifem.Sim_managers.config.schema import SimConfig
        from tifem.Sim_managers.unified_manager import UnifiedSimManager

        raw = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        config = SimConfig(**raw)

        started = time.perf_counter()
        with PythonCallProfiler(self.repo, self.trace_prefixes) as profiler:
            manager = UnifiedSimManager(config=config)
            if self.run_initialize:
                manager.strategy.initialize()
        elapsed = time.perf_counter() - started

        trace = RuntimeTrace(
            events=profiler.events,
            objects=self._summarize_manager(manager),
            elapsed_seconds=elapsed,
            notes=[
                "Trace stops after UnifiedSimManager construction and optional strategy.initialize().",
                "No strategy._step() patching is performed by this implementation.",
                "Python tracing observes Python calls and Taichi kernel wrapper calls only, not compiled device-side kernel bodies.",
            ],
        )
        return trace

    def _prepare_sys_path(self) -> None:
        candidates = [
            self.repo / "apps" / "tifem" / "src",
            self.repo / "libs" / "ticonstit" / "src",
            self.repo / "libs" / "tisolvers" / "src",
            self.repo / "apps" / "tiprpo" / "src",
            self.repo / "libs" / "tiprpo" / "src",
        ]
        candidates.extend(self.extra_sys_paths)
        for item in reversed(candidates):
            if item.exists():
                s = str(item)
                if s not in sys.path:
                    sys.path.insert(0, s)

    def _summarize_manager(self, manager: Any) -> dict[str, RuntimeObjectInfo]:
        out: dict[str, RuntimeObjectInfo] = {}
        repo = self.repo
        components = getattr(manager, "components", None)
        strategy = getattr(manager, "strategy", None)
        fe_ops = getattr(components, "fe_operators", {}) if components is not None else {}
        materials = getattr(components, "materials", {}) if components is not None else {}
        solvers = getattr(components, "solvers", None) if components is not None else None

        mech_op = fe_ops.get("mechanical") if isinstance(fe_ops, dict) else None
        pf_op = fe_ops.get("phase_field") if isinstance(fe_ops, dict) else None
        thermal_op = fe_ops.get("thermal") if isinstance(fe_ops, dict) else None
        mech_integrator = getattr(mech_op, "integrator", None)
        pf_integrator = getattr(pf_op, "integrator", None)

        first_mat = None
        if isinstance(materials, dict) and materials:
            first_mat = next(iter(materials.values()))

        stress_model = getattr(first_mat, "StressModel", None)
        elastic = getattr(stress_model, "elastic", None) if stress_model is not None else None
        plastic = getattr(stress_model, "plastic", None) if stress_model is not None else None
        pf_model = getattr(stress_model, "PF_model", None) if stress_model is not None else None
        damage_solver = getattr(solvers, "damage", None) if solvers is not None else None

        out["manager"] = _object_info(
            "manager",
            manager,
            repo,
            extra={
                "NELM": getattr(manager, "NELM", None),
                "Nnodes": getattr(manager, "Nnodes", None),
                "dim": getattr(manager, "dim", None),
            },
        )
        out["strategy"] = _object_info("strategy", strategy, repo)
        out["mechanical_operator"] = _object_info("mechanical_operator", mech_op, repo)
        out["phase_field_operator"] = _object_info("phase_field_operator", pf_op, repo)
        out["thermal_operator"] = _object_info("thermal_operator", thermal_op, repo)
        out["mechanical_integrator"] = _object_info("mechanical_integrator", mech_integrator, repo)
        out["phase_field_integrator"] = _object_info("phase_field_integrator", pf_integrator, repo)
        out["constitutive"] = _object_info("constitutive", first_mat, repo)
        out["stress_model"] = _object_info("stress_model", stress_model, repo)
        out["elastic"] = _object_info("elastic", elastic, repo)
        out["plastic"] = _object_info("plastic", plastic, repo)
        out["damage_solver"] = _object_info("damage_solver", damage_solver, repo)

        if isinstance(pf_model, (list, tuple)):
            for i, obj in enumerate(pf_model):
                out[f"pf_model_{i}"] = _object_info(f"pf_model_{i}", obj, repo)
        elif pf_model is not None:
            out["pf_model_0"] = _object_info("pf_model_0", pf_model, repo)
        else:
            out["pf_model_0"] = _object_info("pf_model_0", None, repo)
        return out
