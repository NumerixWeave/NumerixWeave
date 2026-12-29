"""Checks of demo 29 (short-beam interlaminar shear) from the files of one run.

Reads ``run_info.json``, ``path_history.npz`` and ``roller_history.csv`` from the output
directory, and the config and the mesh ``.meta.npz`` that ``run_info.json`` names. Prints
one line per check with the reference, the computed value and their relative difference,
writes the same to ``checks.json``, and returns 1 when an asserted check fails.

Checks (``b`` width, ``h`` thickness, ``L`` span, ``P`` actuator load):

- Initial compliance against a Timoshenko beam with the laminate shear modulus:
  ``delta / P = L^3 / (48 E1 I) + L / (4 kappa G13 A)``, ``kappa = 5/6``. ``delta`` is the
  deflection of the midplane at midspan against the midplane above the supports, so the
  indentation under the rollers is left out. The beam is expected to be stiffer than the
  reference: with ``L / h = 4`` and ``E1 / G13 = 31`` the shear term is 70 % of the
  reference, and it assumes a parabolic shear stress over the whole span, which the
  section at midspan (it cannot warp) and the sections near the rollers do not have.
- Shear force carried by the midplane over one half of the beam against the beam-theory
  axial force of one half-laminate at midspan, ``3 P L / (8 h)`` (reported). The computed
  force is expected to be lower for the same reason: the parabolic distribution needs a
  length of the order ``(h / (2 pi)) sqrt(E1 / G13)`` (3.5 mm) to build up, and nose and
  support are 8 mm apart.
- Onset of damage: the interface law starts to damage where
  ``(<T_n> / sigma_n)^2 + (tau / sigma_s)^2`` reaches 1, which is ``tau = sigma_s`` wherever
  the interface is closed. The onset load extrapolated from the last undamaged step must
  not exceed the load of the first damaged step. The shear traction is nearly constant
  between nose and support, so one step damages many faces at once: the position check
  passes when the node with the largest onset measure lies within one element of a face
  that is damaged in the first damaged step.
- Short-beam strength ``0.75 P_max / (b h)`` against ``sigma_s`` (reported).
- The drop after the peak is traced down to ``stop_load_drop`` times the peak.
- Reactions of the two midspan pin lines: zero before the first damage of an intact,
  symmetric beam; reported afterwards.

Reported beside the checks, to judge how the path was followed:

- The arc-length control the run used (``run.py --control``):

  - ``roller_travel``: nose displacement control, ``dlambda = ds``. It cannot follow the
    path past the peak load: the step after the peak fails.
  - ``point``: the mean slip at the beam ends (``end_slip_plus`` minus ``end_slip_minus``
    along ``x``) plus ``lambda_weight * dlambda``. The end slip stays near zero until a
    delamination reaches a beam end, so it follows the drop only after that.
  - ``interface_mean``: the mean slip over the whole midplane (``slip_plus`` minus
    ``slip_minus``) plus ``lambda_weight * dlambda``. It grows wherever the interface
    softens, so it follows the drop from the first damage on.

- The mean slip over the midplane (whatever the control) and, for an indirect control,
  its measure at the first damage, at the peak and at the end, and the share of the
  measure's increment in the arc length ``lambda_weight * dlambda + d(measure)`` before
  and after the first damage. The measure steers the path only where its share is large.
- The mean slip of the half ``x > 0`` against the half ``x < 0``: equal while both sides
  fail together, different once one side runs ahead.
- ``load_travel.png``: the load against the nose travel ``lambda * |travel|``, with the
  first damage and the peak marked (needs matplotlib).
- The work of the solver per accepted step before and after the first damage:
  tangent-times-vector products, cut-backs, corrector iterations and wall time.

A run with a pre-existing delamination has no closed-form reference: its numbers are
reported and only the load drop is asserted.

Usage::

    uv run python postprocess.py                      # results of config.yaml
    uv run python postprocess.py results/sim29_ilss_short_beam_precrack
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

DEMO_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS = DEMO_DIR / "results" / "sim29_ilss_short_beam_intact"
HISTORY_FILE = "path_history.npz"
RUN_INFO_FILE = "run_info.json"
ROLLER_FILE = "roller_history.csv"
CHECKS_FILE = "checks.json"
PLOT_FILE = "load_travel.png"
MEASURE_NAMES = {
    "roller_travel": "none, the arc length is dlambda",
    "point": "mean slip at the beam ends",
    "interface_mean": "mean midplane slip",
}

SHEAR_CORRECTION = 5.0 / 6.0  # rectangular section
STIFFNESS_TOLERANCE = 0.10
ONSET_TOLERANCE = 0.05
PIN_TOLERANCE = 1.0e-4  # pin reaction over the actuator load
DAMAGE_EPS = 1.0e-12  # damage above this counts as started


@dataclass
class Check:
    """One line of the report. ``tolerance`` is None for a value that is only reported."""

    name: str
    reference: float | None
    computed: float | None
    tolerance: float | None = None
    passed: bool | None = None
    note: str = ""

    @property
    def difference(self) -> float | None:
        if self.reference is None or self.computed is None or self.reference == 0.0:
            return None
        return (self.computed - self.reference) / abs(self.reference)


def within(computed: float, reference: float, tolerance: float) -> bool:
    return bool(abs(computed - reference) <= tolerance * abs(reference))


def load_run(out_dir: Path) -> dict:
    """Files of one run: run info, raw config, path history, mesh arrays and roller rows."""
    out_dir = Path(out_dir)
    info = json.loads((out_dir / RUN_INFO_FILE).read_text(encoding="utf-8"))
    raw = yaml.safe_load(Path(info["config"]).read_text(encoding="utf-8"))
    if "arc_length" in info:
        # The block as run: run.py --control replaces the one of the config.
        raw["solver"]["arc_length"] = info["arc_length"]
    with np.load(out_dir / HISTORY_FILE) as data:
        history = {key: data[key] for key in data.files}
    with np.load(info["mesh_meta"]) as data:
        meta = {key: data[key] for key in data.files}
    with (out_dir / ROLLER_FILE).open(encoding="utf-8", newline="") as handle:
        rollers = list(csv.DictReader(handle))
    return {"info": info, "raw": raw, "history": history, "meta": meta, "rollers": rollers}


def material_cards(raw: dict) -> tuple[np.ndarray, dict[str, float]]:
    """Stiffness matrix [Pa] of the bulk card and the parameters of the cohesive card."""
    bulk = next(card for card in raw["materials"] if card.get("Elastic") is not None)
    cohesive = next(card for card in raw["materials"] if card.get("Cohesive") is not None)
    stiffness = np.asarray(bulk["Elastic"]["C_voigt"], dtype=np.float64)
    law = {
        key: float(cohesive["Cohesive"][key])
        for key in ("sigma_n", "sigma_s", "G_Ic", "G_IIc", "K_n", "K_s")
    }
    return stiffness, law


def engineering_constants(stiffness: np.ndarray) -> dict[str, float]:
    """``E1``, ``E3`` and ``G13`` [Pa] of an orthotropic stiffness in the order 11 22 33 12 13 23."""
    compliance = np.linalg.inv(stiffness[:3, :3])
    return {"E1": 1.0 / compliance[0, 0], "E3": 1.0 / compliance[2, 2], "G13": stiffness[4, 4]}


def timoshenko_compliance(span, width, thickness, e1, g13) -> float:
    """Midspan deflection per unit load [m/N] of a simply supported beam under a midspan load."""
    inertia = width * thickness**3 / 12.0
    area = width * thickness
    return span**3 / (48.0 * e1 * inertia) + span / (4.0 * SHEAR_CORRECTION * g13 * area)


def interface_jumps(connectivity: np.ndarray, displacement: np.ndarray) -> np.ndarray:
    """Displacement jump upper minus lower side at every face node, ``(faces, 4, 3)`` [m]."""
    nface = connectivity.shape[1] // 2
    return displacement[connectivity[:, nface:]] - displacement[connectivity[:, :nface]]


def onset_measure(jumps: np.ndarray, law: dict[str, float]) -> np.ndarray:
    """``sqrt((<d_n>/d_n0)^2 + (d_s/d_s0)^2)`` at every face node; damage starts at 1.

    The interface is flat and normal to ``z``: ``d_n`` is the ``z`` jump (its opening part)
    and ``d_s`` the in-plane jump. ``d_n0 = sigma_n / K_n``, ``d_s0 = sigma_s / K_s``.
    """
    opening = np.maximum(jumps[..., 2], 0.0) / (law["sigma_n"] / law["K_n"])
    slip = np.hypot(jumps[..., 0], jumps[..., 1]) / (law["sigma_s"] / law["K_s"])
    return np.hypot(opening, slip)


def face_areas(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area [m^2] of every quad face (half the cross product of its diagonals)."""
    p = points[faces]
    return 0.5 * np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1)


def first_damaged_step(history: dict, intact: np.ndarray) -> int | None:
    """Index of the first accepted step at which a face that started intact has damage."""
    grown = history["damage"][:, intact] - history["start_damage"][intact]
    if grown.size == 0:
        return None
    steps = np.flatnonzero(grown.reshape(grown.shape[0], -1).max(axis=1) > DAMAGE_EPS)
    return int(steps[0]) if steps.size else None


def indirect_steps(rollers: list[dict], n_steps: int) -> np.ndarray:
    """Steps whose arc length is the indirect measure: all but the dissipation steps.

    ``roller_history.csv`` has the column ``constraint`` under control type dissipation
    only; ``trial`` marks a step constrained by the dissipated energy.
    """
    kinds = [row.get("constraint") for row in rollers[:n_steps]]
    kinds += [None] * (n_steps - len(kinds))
    return np.array([kind != "trial" for kind in kinds], dtype=bool)


def energy_report(rollers: list[dict]) -> list[Check]:
    """Entry into dissipation control and the energy balance of ``roller_history.csv``.

    Empty when the file has no energy columns (control type indirect). ``work_total`` is
    the trapezoidal external work and ``dissipation_total`` the energy the interface
    dissipated; their difference is the stored energy up to the trapezoidal error.
    """
    if not rollers or "dissipation_total" not in rollers[0]:
        return []
    entry = next((row for row in rollers if row["constraint"] == "trial"), None)
    end = rollers[-1]
    work, dissipated = float(end["work_total"]), float(end["dissipation_total"])
    out = []
    if entry is not None:
        out.append(
            Check(
                "first step under dissipation control",
                None,
                float(entry["step"]),
                note=f"lambda = {float(entry['lam']):.6g}, load {float(entry['P']):.6g} N; "
                "the steps before follow the indirect measure; reported",
            )
        )
    else:
        out.append(Check("first step under dissipation control", None, None, note="never entered"))
    out.append(
        Check(
            "external work up to the end [J]",
            None,
            work,
            note=f"trapezoidal, step {end['step']}; reported",
        )
    )
    out.append(
        Check(
            "energy dissipated by the interface up to the end [J]",
            None,
            dissipated,
            note=f"{dissipated / work:.4g} of the work; stored energy = work - dissipation = "
            f"{work - dissipated:.6g} J up to the trapezoidal error; reported",
        )
    )
    return out


def start_control(control: dict) -> dict:
    """The control a run starts with: the control itself, or under type dissipation the
    control named by ``start`` (default ``indirect``) with the same measure keys."""
    if control["type"] != "dissipation":
        return control
    return {**control, "type": control.get("start", "indirect")}


def control_measure(control: dict, meta: dict, displacement: np.ndarray) -> np.ndarray:
    """Measure of an indirect control at every step [m]: mean of ``direction . u`` over
    ``plus`` minus its mean over ``minus``. Zero for ``load_factor``, which has none."""
    if control["type"] != "indirect":
        return np.zeros(displacement.shape[0])
    a = np.asarray(control["direction"], dtype=np.float64)
    a = a / np.linalg.norm(a)
    out = (displacement[:, meta[f"set_{control['plus']}"]] @ a).mean(axis=1)
    if control.get("minus"):
        out = out - (displacement[:, meta[f"set_{control['minus']}"]] @ a).mean(axis=1)
    return out


def control_report(run: dict, first: int | None, peak: int) -> list[Check]:
    """How the arc-length control moved along the path (reported values).

    One step has the arc length ``lambda_weight * dlambda + dmeasure`` under an indirect
    control and ``dlambda`` under ``load_factor``; the share of ``dmeasure`` in it tells
    whether the measure or the load parameter led. The mean midplane slip (``slip_plus``
    minus ``slip_minus`` along ``x``) is reported under every control.
    """
    raw, history, meta = run["raw"], run["history"], run["meta"]
    control = raw["solver"]["arc_length"]["control"]
    name = run["info"].get("control", "interface_mean")
    start = start_control(control)
    indirect = start["type"] == "indirect"
    weight = float(control["lambda_weight"]) if indirect else 1.0
    displacement = history["displacement"]
    ux = displacement[:, :, 0]
    lam = history["lam"]
    n_steps = int(lam.size)
    measure = control_measure(start, meta, displacement)
    plus, minus = meta["set_slip_plus"], meta["set_slip_minus"]
    slip = ux[:, plus].mean(axis=1) - ux[:, minus].mean(axis=1)
    d_measure = np.diff(measure, prepend=0.0)
    d_lam = np.diff(lam, prepend=0.0)
    arc = weight * d_lam + d_measure
    share = d_measure / np.where(arc != 0.0, arc, np.nan)
    onset = n_steps if first is None else first
    # Under control type dissipation the arc length of the steps roller_history.csv marks
    # "trial" is the dissipated energy [J]: the share and the arc-length ratio below take
    # the steps of the start control only.
    start_steps = indirect_steps(run["rollers"], n_steps)
    out: list[Check] = [
        Check(
            f"arc-length control: {name} ({control['type']}"
            + (f", start {start['type']})" if start is not control else ")"),
            None,
            None,
            note=f"measure: {MEASURE_NAMES.get(name, 'indirect')}"
            + (f"; lambda_weight {weight:g} m" if indirect else "")
            + "; reported",
        )
    ]

    for label, step in (
        ("the first damage", first),
        ("the peak", peak),
        ("the end", n_steps - 1),
    ):
        if step is not None:
            note = f"step {step}, lambda = {lam[step]:.6g}"
            if indirect:
                note += f", control measure {measure[step]:.5g} m"
            out.append(
                Check(
                    f"mean midplane slip at {label} [m]",
                    None,
                    float(slip[step]),
                    note=note + "; reported",
                )
            )
    spans = (("before the first damage", slice(0, onset)), ("after it", slice(onset, n_steps)))
    for label, span in spans:
        values = share[span][start_steps[span]]
        if indirect and values.size:
            out.append(
                Check(
                    f"share of the control measure in the arc length {label}",
                    None,
                    float(np.nanmedian(values)),
                    note=f"median over {values.size} steps, range "
                    f"{np.nanmin(values):.3g} to {np.nanmax(values):.3g}; the measure "
                    "steers the path where this is near 1; reported",
                )
            )
    if indirect and onset < n_steps:
        out.append(
            Check(
                "smallest control measure increment of a step after the first damage [m]",
                None,
                float(d_measure[onset:].min()),
                note="positive when the control measure grows all along the damaged path; reported",
            )
        )
    out.append(
        Check(
            "load parameter at the end over its largest value",
            None,
            float(lam[-1] / lam.max()),
            note="below 1 when the nose displacement went back (snap-back); reported",
        )
    )
    if "step_ds" in history and start["type"] != "spherical" and start_steps.any():
        ratio = (arc / history["step_ds"])[start_steps]
        out.append(
            Check(
                "arc length from the recorded path over the arc length of the solver",
                1.0,
                float(np.median(ratio)),
                note=f"median over {ratio.size} steps of the start control, range {np.min(ratio):.6g} to "
                f"{np.max(ratio):.6g}; 1 when this file and the solver use the same "
                "measure; reported",
            )
        )
    out.extend(energy_report(run["rollers"]))

    # Mean slip of each half: slip_plus minus slip_minus over the nodes of one sign of x.
    x = meta["points"][:, 0]
    right = ux[:, plus[x[plus] > 0.0]].mean(axis=1) - ux[:, minus[x[minus] > 0.0]].mean(axis=1)
    left = ux[:, plus[x[plus] < 0.0]].mean(axis=1) - ux[:, minus[x[minus] < 0.0]].mean(axis=1)
    for label, step in (("the peak", peak), ("the end", n_steps - 1)):
        out.append(
            Check(
                f"mean slip of the half x > 0 at {label} [m]",
                float(left[step]),
                float(right[step]),
                note=f"step {step}; reference: the half x < 0; equal while both sides fail "
                "together; reported",
            )
        )
    return out


def nose_travel(raw: dict, lam: np.ndarray) -> np.ndarray:
    """Travel [m] of the driven roller, ``lambda * |travel|``; the supports are fixed, so this
    is the change of the vertical distance between nose and supports."""
    driven = next(c for c in raw["contact"]["rollers"] if c.get("travel") is not None)
    return lam * float(np.linalg.norm(driven["travel"]))


def plot_load_travel(out_dir: Path, run: dict) -> Path | None:
    """Write the load against the nose travel; None without matplotlib or accepted steps."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    history = run["history"]
    load = history["load"]
    if load.size == 0:
        return None
    travel_mm = 1.0e3 * nose_travel(run["raw"], history["lam"])
    intact = history["start_damage"].max(axis=1) < DAMAGE_EPS
    first = first_damaged_step(history, intact)
    peak = int(np.argmax(load))
    fig, ax = plt.subplots(figsize=(6, 4))
    # The path starts unloaded at zero travel.
    ax.plot(np.r_[0.0, travel_mm], np.r_[0.0, load], "-o", ms=2, lw=1)
    if first is not None:
        ax.plot(travel_mm[first], load[first], "s", label=f"first damage (step {first})")
    ax.plot(travel_mm[peak], load[peak], "^", label=f"peak (step {peak})")
    ax.set_xlabel("nose travel [mm]")
    ax.set_ylabel("load P [N]")
    ax.set_title(f"Demo 29, control {run['info'].get('control', 'interface_mean')}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = Path(out_dir) / PLOT_FILE
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def work_report(history: dict, first: int | None) -> list[Check]:
    """Work of the path solver per accepted step, before and after the first damage."""
    if "step_jvp_calls" not in history:
        return []
    n_steps = int(history["lam"].size)
    onset = n_steps if first is None else first
    out: list[Check] = []
    ds = history["step_ds"]
    out.append(
        Check(
            "smallest arc length of a step over the first one",
            None,
            float(ds.min() / ds[0]),
            note=f"step {int(np.argmin(ds))}; first arc length {ds[0]:.4g} m; reported",
        )
    )
    series = {
        "corrector iterations": history["step_corrector_iters"],
        "cut-backs": history["step_cutbacks"],
        "wall time [s]": np.diff(history["step_wall_time_s"], prepend=0.0),
    }
    if history["step_jvp_calls"].min() >= 0.0:
        # The count runs over the whole path, failed attempts included.
        series["tangent products"] = np.diff(history["step_jvp_calls"], prepend=0.0)
    spans = (("before the first damage", slice(0, onset)), ("after it", slice(onset, n_steps)))
    for name, values in series.items():
        for label, span in spans:
            if values[span].size:
                out.append(
                    Check(
                        f"{name} per step {label}",
                        None,
                        float(values[span].mean()),
                        note=f"mean over {values[span].size} steps, largest "
                        f"{values[span].max():.4g}, sum {values[span].sum():.6g}; reported",
                    )
                )
    return out


def evaluate(run: dict) -> list[Check]:
    """All checks of one run."""
    info, raw, history, meta = run["info"], run["raw"], run["history"], run["meta"]
    checks: list[Check] = []
    load = history["load"]
    n_steps = int(load.size)
    if n_steps == 0:
        return [Check("accepted steps", None, 0.0, 0.0, False, "the run has no accepted step")]

    stiffness, law = material_cards(raw)
    moduli = engineering_constants(stiffness)
    span, width, thickness = (float(meta[k]) for k in ("span_m", "width_m", "thickness_m"))
    he = float(meta["element_size_m"])
    points = meta["points"]
    connectivity = history["cohesive_connectivity"]
    lower_faces = connectivity[:, : connectivity.shape[1] // 2]
    upper_faces = connectivity[:, connectivity.shape[1] // 2 :]
    if np.abs(points[lower_faces] - points[upper_faces]).max() > 1.0e-9 * thickness:
        raise ValueError("the cohesive node pairs of the run do not coincide in the mesh file")
    intact = history["start_damage"].max(axis=1) < DAMAGE_EPS
    precracked = not bool(intact.all())
    # A beam with a pre-existing delamination has no closed-form reference.
    asserted = not precracked
    u = history["displacement"]

    # ---- initial compliance, from the first accepted step
    mid = np.concatenate([meta["set_pin_lower"], meta["set_pin_upper"]])
    supports = meta["set_midplane_supports"]
    deflection = float(u[0][supports, 2].mean() - u[0][mid, 2].mean())
    reference = timoshenko_compliance(span, width, thickness, moduli["E1"], moduli["G13"])
    computed = deflection / load[0]
    checks.append(
        Check(
            "initial compliance, midplane deflection per load [m/N]",
            reference,
            computed,
            STIFFNESS_TOLERANCE if asserted else None,
            within(computed, reference, STIFFNESS_TOLERANCE) if asserted else None,
            f"Timoshenko, E1 = {moduli['E1']:.4g} Pa, G13 = {moduli['G13']:.4g} Pa, step 0",
        )
    )

    # ---- shear force carried by the midplane over the half x < 0, first accepted step
    centroids = points[lower_faces].mean(axis=1)
    on_midplane = np.abs(points[lower_faces][..., 2]).max(axis=1) < 1.0e-3 * he
    half = on_midplane & intact & (centroids[:, 0] < 0.0)
    jumps = interface_jumps(connectivity, u[0])
    # Nodal quadrature: each face node carries a quarter of the face area.
    shear_force = abs(
        float(
            np.sum(
                0.25 * face_areas(points, lower_faces)[half, None] * law["K_s"] * jumps[half, :, 0]
            )
        )
    )
    checks.append(
        Check(
            "midplane shear force over the half x < 0 [N]",
            3.0 * load[0] * span / (8.0 * thickness),
            shear_force,
            note="beam theory 3 P L / (8 h), step 0; reported",
        )
    )

    # ---- onset of damage
    first = first_damaged_step(history, intact)
    if first is None:
        checks.append(
            Check("onset of damage", None, None, ONSET_TOLERANCE, False, "no damage on the path")
        )
    elif first == 0:
        checks.append(
            Check(
                "onset of damage",
                None,
                float(load[0]),
                ONSET_TOLERANCE,
                False if asserted else None,
                "the first accepted step is already damaged; reduce arc_length.dlam0",
            )
        )
    else:
        last = first - 1
        jumps = interface_jumps(connectivity, u[last])
        measure = np.where(intact[:, None], onset_measure(jumps, law), 0.0)
        row, corner = np.unravel_index(int(np.argmax(measure)), measure.shape)
        reference = float(load[last] / measure[row, corner])
        bracketed = (
            load[last] * (1.0 - ONSET_TOLERANCE)
            <= reference
            <= load[first] * (1.0 + ONSET_TOLERANCE)
        )
        checks.append(
            Check(
                "onset load [N]",
                reference,
                float(load[first]),
                ONSET_TOLERANCE if asserted else None,
                bool(bracketed) if asserted else None,
                f"reference: load of step {last} ({load[last]:.6g} N) over its largest onset "
                f"measure ({measure[row, corner]:.4f}); computed: load of the first damaged "
                f"step {first}; passes when the reference lies between the two loads",
            )
        )
        # The shear traction is nearly constant between nose and support, so the first
        # damaged step damages a whole zone. The node with the largest onset measure must
        # lie in that zone or within one element of it.
        node_xy = points[lower_faces[row, corner], :2]
        grown = (history["damage"][first] - history["start_damage"]).max(axis=1)
        damaged = intact & (grown > DAMAGE_EPS)
        corners_xy = points[lower_faces[damaged]][..., :2]
        nearest = np.clip(node_xy, corners_xy.min(axis=1), corners_xy.max(axis=1))
        distance = np.linalg.norm(nearest - node_xy, axis=1)
        closest = int(np.argmin(distance))
        zone = np.abs(centroids[damaged, 0])
        checks.append(
            Check(
                "onset position |x| [m]",
                abs(float(node_xy[0])),
                abs(float(nearest[closest, 0])),
                None,
                bool(distance[closest] <= he) if asserted else None,
                f"reference: node with the largest onset measure at step {last}; computed: "
                f"nearest point of a face damaged at step {first}; passes within one element "
                f"({he:.3g} m); {int(damaged.sum())} faces damaged at step {first}, face "
                f"centres at |x| from {zone.min():.4g} to {zone.max():.4g} m",
            )
        )
        slip = np.hypot(jumps[..., 0], jumps[..., 1])
        tau_max = float(law["K_s"] * np.where(intact[:, None], slip, 0.0).max())
        checks.append(
            Check(
                "onset load from the shear traction alone [N]",
                float(load[last] * law["sigma_s"] / tau_max),
                float(load[first]),
                note=f"sigma_s P / max tau at step {last}, max tau = {tau_max:.4g} Pa; reported",
            )
        )

    # ---- peak
    peak = int(np.argmax(load))
    strength = 0.75 * float(load[peak]) / (width * thickness)
    checks.append(
        Check(
            "short-beam strength 0.75 P_max / (b h) [Pa]",
            law["sigma_s"],
            strength,
            note=f"P_max = {load[peak]:.6g} N at step {peak}, lambda = "
            f"{history['lam'][peak]:.5g}; reference sigma_s; reported",
        )
    )

    # ---- drop after the peak
    stop = raw["solver"]["arc_length"].get("stop_load_drop")
    ratio = float(load[-1] / load[peak])
    if stop is None:
        checks.append(Check("load at the end over the peak load", None, ratio, note="reported"))
    else:
        traced = bool(info.get("completed")) and ratio <= float(stop)
        checks.append(
            Check(
                "load at the end over the peak load",
                float(stop),
                ratio,
                0.0,
                traced,
                "passes when the run ended without a failed step at or below stop_load_drop"
                + ("" if info.get("completed") else f"; run failed: {info.get('error')}"),
            )
        )

    # ---- reactions of the midspan pin lines (force of each pin on its half, along x)
    upper = history["reaction_pin_upper"][:, 0]
    lower = history["reaction_pin_lower"][:, 0]
    undamaged = n_steps if first is None else first
    if undamaged > 0:
        worst = float(
            np.max(
                np.maximum(np.abs(upper[:undamaged]), np.abs(lower[:undamaged])) / load[:undamaged]
            )
        )
        checks.append(
            Check(
                "largest pin reaction over P before the first damage",
                0.0,
                worst,
                PIN_TOLERANCE if asserted else None,
                bool(worst <= PIN_TOLERANCE) if asserted else None,
                "zero by symmetry for an intact beam",
            )
        )
    rollers = run["rollers"]
    for label, step in (("peak", peak), ("end", n_steps - 1)):
        note = f"step {step}: R_upper + R_lower = {upper[step] + lower[step]:.4g} N"
        if step < len(rollers):
            row = rollers[step]
            note += (
                f", supports F_z = {float(row['support_left_Fz']):.6g} N (left), "
                f"{float(row['support_right_Fz']):.6g} N (right)"
            )
        checks.append(
            Check(
                f"pin shear Q = (R_upper - R_lower) / 2 at the {label} [N]",
                None,
                float(0.5 * (upper[step] - lower[step])),
                note=note + "; reported",
            )
        )
    checks.extend(control_report(run, first, peak))
    checks.extend(work_report(history, first))
    return checks


def print_report(out_dir: Path, run: dict, checks: list[Check]) -> None:
    info = run["info"]
    state = "completed" if info.get("completed") else f"FAILED ({info.get('error')})"
    wall = float(info.get("wall_time_s", float("nan")))
    print(f"Demo 29 checks: {out_dir}")
    print(f"  run {state}; {info.get('steps')} accepted steps; wall time {wall:.1f} s")
    header = ("check", "reference", "computed", "rel. diff", "tol", "status")
    print("  {:58s} {:>12s} {:>12s} {:>10s} {:>8s}  {}".format(*header))
    for check in checks:
        reference = "-" if check.reference is None else f"{check.reference:.5g}"
        computed = "-" if check.computed is None else f"{check.computed:.5g}"
        diff = "-" if check.difference is None else f"{100.0 * check.difference:+.2f} %"
        tolerance = "-" if not check.tolerance else f"{100.0 * check.tolerance:g} %"
        status = "reported" if check.passed is None else ("PASS" if check.passed else "FAIL")
        print(
            f"  {check.name:58s} {reference:>12s} {computed:>12s} {diff:>10s} "
            f"{tolerance:>8s}  {status}"
        )
        if check.note:
            print(f"      {check.note}")


def report(out_dir: Path) -> int:
    """Evaluate, print and store the checks of ``out_dir``; 1 when an asserted check fails."""
    out_dir = Path(out_dir)
    run = load_run(out_dir)
    checks = evaluate(run)
    print_report(out_dir, run, checks)
    plot = plot_load_travel(out_dir, run)
    if plot is not None:
        print(f"  load against nose travel: {plot}")
    summary = [{**asdict(check), "difference": check.difference} for check in checks]
    (out_dir / CHECKS_FILE).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    failed = [check.name for check in checks if check.passed is False]
    if failed:
        print(f"  FAILED: {'; '.join(failed)}")
    return 1 if failed or not run["info"].get("completed") else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", nargs="?", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    results = args.results
    if not results.is_absolute() and not results.exists():
        results = DEMO_DIR / results
    raise SystemExit(report(results))
