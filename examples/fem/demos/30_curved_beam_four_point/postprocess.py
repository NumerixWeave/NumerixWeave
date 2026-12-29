"""Checks of demo 30 (curved laminate in 4-point bending) from the files of one run.

Reads ``run_info.json``, ``path_history.npz`` and ``roller_history.csv`` from the output
directory, and the config and the mesh ``.meta.npz`` that ``run_info.json`` names. Prints
one line per check with the reference, the computed value and their relative difference,
writes the same to ``checks.json``, and returns 1 when an asserted check fails.

Quantities (``w`` width, ``t`` thickness, ``r_i``, ``r_o`` inner and outer radius of the
bend, ``P`` actuator load, the sum over both loading rollers):

- ``CBS`` [N], the bending moment per unit width in the bend. It is taken from statics: a
  frictionless roller force passes through the roller axis, so the moment about the apex
  section of the forces on one half of the specimen is ``sum (c - p) x F`` over the two
  rollers of that half (``c`` roller axis point, ``p`` the mid-thickness point of the apex
  section). The ASTM D6415 expression, which needs only ``P`` and the roller centres, is
  printed beside it: ``CBS = P / (2 w cos(phi)) * (d_x / cos(phi) + (D + t) tan(phi))``
  with ``sin(phi) = (-d_x (D + t) + d_y sqrt(d_x^2 + d_y^2 - (D + t)^2)) / (d_x^2 + d_y^2)``,
  ``d_x``, ``d_y`` the offsets between a loading and a support roller centre and ``D`` the
  roller diameter.
- The radial stress in the bend against Lekhnitskii's solution for pure bending of a
  cylindrically orthotropic curved beam (``kappa = sqrt(E_theta / E_r)``,
  ``rho = r_i / r_o``)::

      sigma_r(r) = -CBS / (r_o^2 g) * [1 - c1 (r / r_o)^(kappa - 1) - c2 (r_o / r)^(kappa + 1)]
      c1 = (1 - rho^(kappa + 1)) / (1 - rho^(2 kappa))
      c2 = (1 - rho^(kappa - 1)) / (1 - rho^(2 kappa)) * rho^(kappa + 1)
      g  = (1 - rho^2) / 2 - kappa / (kappa + 1) * (1 - rho^(kappa + 1))^2 / (1 - rho^(2 kappa))
           + kappa rho^2 / (kappa - 1) * (1 - rho^(kappa - 1))^2 / (1 - rho^(2 kappa))
      r_m = r_o [rho^(kappa + 1) (1 - rho^(kappa - 1)) (kappa + 1)
                 / ((1 - rho^(kappa + 1)) (kappa - 1))]^(1 / (2 kappa))     (position of the peak)

  The computed profile is the normal traction of the ply interfaces at the apex, at
  mid-width (``K_n`` times the opening), and, as a second measure, the radial stress at the
  centroids of the elements next to the apex, from the recorded displacements.
- Onset of damage against the moment at which the largest Lekhnitskii radial stress on a
  ply interface reaches ``sigma_n``.
- Peak load and ``CBS`` at the peak (reported), and the drop after the peak down to
  ``stop_load_drop`` times the peak.

Reported beside the checks, to judge how the path was followed:

- The arc-length control the run used (``run.py --control``):

  - ``roller_travel``: roller displacement control, ``dlambda = ds``. It cannot follow the
    path past the peak load: the step after the peak fails.
  - ``point``: the thickness change at the apex (``apex_outer`` minus ``apex_inner`` along
    ``z``) plus ``lambda_weight * dlambda``. It follows the drop while a delamination opens
    at the apex.
  - ``interface_mean``: the mean opening of all ply interfaces over the bend (``open_plus``
    minus ``open_minus`` along ``z``) plus ``lambda_weight * dlambda``. It grows wherever an
    interface softens in the bend.

- The mean opening over the bend and the thickness change at the apex (whatever the
  control) and, for an indirect control, its measure at the first damage, at the peak and
  at the end, and the share of the measure's increment in the arc length
  ``lambda_weight * dlambda + d(measure)`` before and after the first damage. The measure
  steers the path only where its share is large.
- The mean opening of the half ``x > 0`` against the half ``x < 0``: equal while a
  delamination grows to both sides alike.
- ``load_travel.png``: the load against the roller travel ``lambda * |travel|``, with the
  first damage and the intact peak or pre-cracked plateau marked (needs matplotlib).
- The work of the solver per accepted step before and after the first damage:
  tangent-times-vector products, cut-backs, corrector iterations and wall time.

The pre-cracked deck tracks fully damaged front faces, the mesh regression
load and the direct energy balance through support transfers.

Usage::

    uv run python postprocess.py                      # results of config.yaml
    uv run python postprocess.py results/sim30_curved_beam_precrack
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
DEFAULT_RESULTS = DEMO_DIR / "results" / "sim30_curved_beam_intact"
HISTORY_FILE = "path_history.npz"
RUN_INFO_FILE = "run_info.json"
ROLLER_FILE = "roller_history.csv"
CHECKS_FILE = "checks.json"
PLOT_FILE = "load_travel.png"
MEASURE_NAMES = {
    "roller_travel": "none, the arc length is dlambda",
    "point": "thickness change at the apex",
    "interface_mean": "mean interface opening over the bend",
}

STRESS_TOLERANCE = 0.05  # radial-stress peak against Lekhnitskii
ONSET_TOLERANCE = 0.10
CLOSED_FORM_TOLERANCE = 1.0e-5
DAMAGE_EPS = 1.0e-12  # damage above this counts as started

# Corner signs of the HEX8 reference element, in the node order of the mesh.
_XI = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=np.float64,
)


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


# ---------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------
def _lekhnitskii_constants(kappa: float, rho: float) -> tuple[float, float, float, float]:
    """``(kappa, c1, c2, g)`` of the module docstring; ``kappa = 1`` is moved off the pole."""
    if abs(kappa - 1.0) < 1.0e-6:
        kappa = 1.0 + 1.0e-6
    den = 1.0 - rho ** (2.0 * kappa)
    c1 = (1.0 - rho ** (kappa + 1.0)) / den
    c2 = (1.0 - rho ** (kappa - 1.0)) / den * rho ** (kappa + 1.0)
    g = (
        0.5 * (1.0 - rho**2)
        - kappa / (kappa + 1.0) * (1.0 - rho ** (kappa + 1.0)) ** 2 / den
        + kappa * rho**2 / (kappa - 1.0) * (1.0 - rho ** (kappa - 1.0)) ** 2 / den
    )
    return kappa, c1, c2, g


def radial_stress_per_moment(r, r_inner: float, r_outer: float, kappa: float):
    """Lekhnitskii ``sigma_r / CBS`` [1/m^2] at radius ``r`` [m]; tension for an opening moment."""
    kappa, c1, c2, g = _lekhnitskii_constants(kappa, r_inner / r_outer)
    x = np.asarray(r, dtype=np.float64) / r_outer
    return -(1.0 - c1 * x ** (kappa - 1.0) - c2 * x ** (-(kappa + 1.0))) / (r_outer**2 * g)


def radial_stress_peak(r_inner: float, r_outer: float, kappa: float) -> tuple[float, float]:
    """Radius [m] of the largest Lekhnitskii radial stress and its value per unit ``CBS`` [1/m^2]."""
    rho = r_inner / r_outer
    kappa = _lekhnitskii_constants(kappa, rho)[0]
    ratio = (
        rho ** (kappa + 1.0)
        * (1.0 - rho ** (kappa - 1.0))
        * (kappa + 1.0)
        / ((1.0 - rho ** (kappa + 1.0)) * (kappa - 1.0))
    )
    r_peak = r_outer * ratio ** (1.0 / (2.0 * kappa))
    return float(r_peak), float(radial_stress_per_moment(r_peak, r_inner, r_outer, kappa))


def d6415_moment_per_width(load, d_x, d_y, diameter, thickness, width) -> tuple[float, float]:
    """ASTM D6415 ``CBS`` [N] and leg angle ``phi`` [rad] from the roller centre offsets [m]."""
    reach = diameter + thickness
    sin_phi = (-d_x * reach + d_y * np.sqrt(d_x**2 + d_y**2 - reach**2)) / (d_x**2 + d_y**2)
    cos_phi = np.sqrt(1.0 - sin_phi**2)
    cbs = load / (2.0 * width * cos_phi) * (d_x / cos_phi + reach * sin_phi / cos_phi)
    return float(cbs), float(np.arcsin(sin_phi))


# ---------------------------------------------------------------------------
# Run files
# ---------------------------------------------------------------------------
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


def orthotropy_ratios(stiffness: np.ndarray) -> tuple[float, float]:
    """``kappa`` for plane stress and for plane strain across the width.

    Material axes: 1 the fibre (hoop), 2 the width, 3 the ply normal (radial). Plane
    stress: ``kappa^2 = S33 / S11 = E_theta / E_r``. Plane strain: the same ratio of the
    compliances reduced for zero strain along axis 2.
    """
    s = np.linalg.inv(stiffness)
    plane_stress = np.sqrt(s[2, 2] / s[0, 0])
    plane_strain = np.sqrt((s[2, 2] - s[1, 2] ** 2 / s[1, 1]) / (s[0, 0] - s[0, 1] ** 2 / s[1, 1]))
    return float(plane_stress), float(plane_strain)


def roller_states(run: dict, step: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per roller the axis point [m] and the force on the specimen [N] at an accepted step."""
    rows = run["rollers"]
    lam = float(run["history"]["lam"][step])
    if step >= len(rows) or abs(float(rows[step]["lam"]) - lam) > 1.0e-9 * max(1.0, abs(lam)):
        raise ValueError(f"{ROLLER_FILE} has no row that matches accepted step {step}")
    row = rows[step]
    return {
        cfg["name"]: (
            np.array([float(row[f"{cfg['name']}_c{axis}"]) for axis in "xyz"]),
            np.array([float(row[f"{cfg['name']}_F{axis}"]) for axis in "xyz"]),
        )
        for cfg in run["raw"]["contact"]["rollers"]
    }


def moment_per_width(states: dict, pivot: np.ndarray, width: float) -> tuple[float, float, float]:
    """``CBS`` [N] from statics, and the moments about ``y`` [N m] of the left and right half."""
    moments = []
    for side in (-1.0, 1.0):
        moment = 0.0
        for centre, force in states.values():
            if side * centre[0] > 0.0:
                arm = centre - pivot
                moment += arm[2] * force[0] - arm[0] * force[2]
        moments.append(moment)
    return 0.5 * (abs(moments[0]) + abs(moments[1])) / width, moments[0], moments[1]


def d6415_from_states(run: dict, states: dict, load: float, thickness: float, width: float):
    """ASTM D6415 ``CBS`` [N] and leg angle [rad], mean of the left and the right roller pair."""
    cfg = run["raw"]["contact"]["rollers"]
    values = []
    for side in (-1.0, 1.0):
        pair = [c for c in cfg if side * states[c["name"]][0][0] > 0.0]
        loading = next(c for c in pair if c.get("travel") is not None)
        support = next(c for c in pair if c.get("travel") is None)
        c_load, c_support = states[loading["name"]][0], states[support["name"]][0]
        values.append(
            d6415_moment_per_width(
                load,
                abs(c_support[0] - c_load[0]),
                c_load[2] - c_support[2],
                2.0 * float(loading["radius"]),
                thickness,
                width,
            )
        )
    return tuple(np.mean(values, axis=0))


# ---------------------------------------------------------------------------
# Fields from the recorded displacements
# ---------------------------------------------------------------------------
def through_thickness_radius(points: np.ndarray, half_angle: float) -> np.ndarray:
    """Radius [m] of each point in the bend; on a leg, the radius of the ply surface it lies on."""
    ax, z = np.abs(points[..., 0]), points[..., 2]
    along = ax * np.cos(half_angle) - z * np.sin(half_angle)  # > 0 on a leg
    on_leg = ax * np.sin(half_angle) + z * np.cos(half_angle)
    return np.where(along > 0.0, on_leg, np.hypot(ax, z))


def apex_interface_nodes(points, connectivity, tol):
    """Lower and upper node of every interface on the line ``x = 0, y = 0``, sorted by radius."""
    bottom, top = connectivity[:, :4], connectivity[:, 4:]
    on_line = (np.abs(points[bottom][..., 0]) < tol) & (np.abs(points[bottom][..., 1]) < tol)
    rows, cols = np.nonzero(on_line)
    lower, first = np.unique(bottom[rows, cols], return_index=True)
    upper = top[rows[first], cols[first]]
    faces = rows[first]
    order = np.argsort(points[lower, 2])
    return lower[order], upper[order], faces[order]


def centroid_green_strain(points, cells, displacement) -> np.ndarray:
    """Green-Lagrange strain ``(cells, 3, 3)`` at the centroid of each HEX8, global frame."""
    dn = _XI / 8.0  # shape-function derivatives at the element centre
    jac = np.einsum("mai,aj->mij", points[cells], dn)
    dn_dx = np.einsum("ak,mkj->maj", dn, np.linalg.inv(jac))
    h = np.einsum("mai,maj->mij", displacement[cells], dn_dx)
    return 0.5 * (h + h.transpose(0, 2, 1) + np.einsum("mki,mkj->mij", h, h))


def ply_normal_stress(strain, angle, stiffness) -> np.ndarray:
    """Stress [Pa] along the ply normal (the radial direction in the bend) of each cell.

    ``angle`` [rad] is the rotation of the material frame about ``+y``: fibre
    ``(cos a, 0, -sin a)``, width ``(0, 1, 0)``, ply normal ``(sin a, 0, cos a)``. The
    stress is the second Piola-Kirchhoff component of an orthotropic card (no coupling
    between normal and shear components), equal to the true stress at these small strains.
    """
    c, s, zero, one = np.cos(angle), np.sin(angle), np.zeros_like(angle), np.ones_like(angle)
    axes = (
        np.stack([c, zero, -s], axis=1),
        np.stack([zero, one, zero], axis=1),
        np.stack([s, zero, c], axis=1),
    )
    normal = [np.einsum("mi,mij,mj->m", e, strain, e) for e in axes]
    return stiffness[2, 0] * normal[0] + stiffness[2, 1] * normal[1] + stiffness[2, 2] * normal[2]


def parabola_peak(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Vertex ``(x, y)`` of the parabola through the largest sample and its two neighbours."""
    i = int(np.argmax(y))
    if i == 0 or i == y.size - 1:
        return float(x[i]), float(y[i])
    a, b, c = np.polyfit(x[i - 1 : i + 2] - x[i], y[i - 1 : i + 2], 2)
    if a >= 0.0:
        return float(x[i]), float(y[i])
    return float(x[i] - b / (2.0 * a)), float(c - b * b / (4.0 * a))


def first_damaged_step(history: dict, intact: np.ndarray) -> int | None:
    """Index of the first accepted step at which a face that started intact has damage."""
    grown = history["damage"][:, intact] - history["start_damage"][intact]
    if grown.size == 0:
        return None
    steps = np.flatnonzero(grown.reshape(grown.shape[0], -1).max(axis=1) > DAMAGE_EPS)
    return int(steps[0]) if steps.size else None


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def closed_form_check() -> Check:
    """The coded closed form against values worked by hand for ``kappa = 2``, ``rho = 0.5``, ``r_o = 1``."""
    r_peak, peak = radial_stress_peak(0.5, 1.0, 2.0)
    error = max(abs(r_peak / 0.680375 - 1.0), abs(peak / 4.24554 - 1.0))
    return Check(
        "closed form at kappa = 2, rho = 0.5: largest relative error",
        0.0,
        float(error),
        CLOSED_FORM_TOLERANCE,
        bool(error <= CLOSED_FORM_TOLERANCE),
        f"r_m / r_o = {r_peak:.6f} (0.680375), sigma_r,max r_o^2 / CBS = {peak:.5f} (4.24554)",
    )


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


def control_report(run: dict, first: int | None, peak: int | None) -> list[Check]:
    """How the arc-length control moved along the path (reported values).

    One step has the arc length ``lambda_weight * dlambda + dmeasure`` under an indirect
    control and ``dlambda`` under ``load_factor``; the share of ``dmeasure`` in it tells
    whether the measure or the load parameter led. The mean opening over the bend
    (``open_plus`` minus ``open_minus`` along ``z``) and the thickness change at the apex are
    reported under every control.
    """
    raw, history, meta = run["raw"], run["history"], run["meta"]
    control = raw["solver"]["arc_length"]["control"]
    name = run["info"].get("control", "interface_mean")
    start = start_control(control)
    indirect = start["type"] == "indirect"
    weight = float(control["lambda_weight"]) if indirect else 1.0
    displacement = history["displacement"]
    uz = displacement[:, :, 2]
    lam = history["lam"]
    n_steps = int(lam.size)
    measure = control_measure(start, meta, displacement)
    plus, minus = meta["set_open_plus"], meta["set_open_minus"]
    opening = uz[:, plus].mean(axis=1) - uz[:, minus].mean(axis=1)
    d_measure = np.diff(measure, prepend=0.0)
    d_lam = np.diff(lam, prepend=0.0)
    arc = weight * d_lam + d_measure
    share = d_measure / np.where(arc != 0.0, arc, np.nan)
    onset = n_steps if first is None else first
    # Under control type dissipation the arc length of the steps roller_history.csv marks
    # "trial" is the dissipated energy [J]: the share and the arc-length ratio below take
    # the steps of the start control only.
    start_steps = indirect_steps(run["rollers"], n_steps)
    apex = uz[:, meta["set_apex_outer"]].mean(axis=1) - uz[:, meta["set_apex_inner"]].mean(axis=1)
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
            note = f"step {step}, lambda = {lam[step]:.6g}; thickness change at the apex "
            note += f"{apex[step]:.5g} m"
            if indirect:
                note += f", control measure {measure[step]:.5g} m"
            out.append(
                Check(
                    f"mean opening over the bend at {label} [m]",
                    None,
                    float(opening[step]),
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
            note="below 1 when the roller displacement went back (snap-back); reported",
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

    # Mean opening of each half: open_plus minus open_minus over the nodes of one sign of x.
    x = meta["points"][:, 0]
    right = uz[:, plus[x[plus] > 0.0]].mean(axis=1) - uz[:, minus[x[minus] > 0.0]].mean(axis=1)
    left = uz[:, plus[x[plus] < 0.0]].mean(axis=1) - uz[:, minus[x[minus] < 0.0]].mean(axis=1)
    for label, step in (("the peak", peak), ("the end", n_steps - 1)):
        if step is None:
            continue
        out.append(
            Check(
                f"mean opening of the half x > 0 at {label} [m]",
                float(left[step]),
                float(right[step]),
                note=f"step {step}; reference: the half x < 0; equal while a delamination "
                "grows to both sides alike; reported",
            )
        )
    return out


def roller_travel(raw: dict, lam: np.ndarray) -> np.ndarray:
    """Travel [m] of the loading rollers, ``lambda * |travel|``; the supports are fixed, so
    this is the change of the vertical distance between loading and support rollers."""
    driven = next(c for c in raw["contact"]["rollers"] if c.get("travel") is not None)
    return lam * float(np.linalg.norm(driven["travel"]))


def plot_load_travel(out_dir: Path, run: dict) -> Path | None:
    """Write the load against the roller travel; None without matplotlib or accepted steps."""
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
    travel_mm = 1.0e3 * roller_travel(run["raw"], history["lam"])
    intact = history["start_damage"].max(axis=1) < DAMAGE_EPS
    first = first_damaged_step(history, intact)
    peak = int(np.argmax(load))
    fig, ax = plt.subplots(figsize=(6, 4))
    # The path starts unloaded at zero travel.
    ax.plot(np.r_[0.0, travel_mm], np.r_[0.0, load], "-o", ms=2, lw=1)
    if first is not None:
        ax.plot(travel_mm[first], load[first], "s", label=f"first damage (step {first})")
    if intact.all():
        ax.plot(travel_mm[peak], load[peak], "^", label=f"peak (step {peak})")
    else:
        onset, _ = front_onset(history)
        if onset is not None:
            ax.plot(travel_mm[onset], load[onset], "^", label="first fully damaged front face")
        ax.axvspan(0.600, 0.620, alpha=0.15, label="growth plateau")
    ax.set_xlabel("roller travel [mm]")
    ax.set_ylabel("load P [N]")
    ax.set_title(f"Demo 30, control {run['info'].get('control', 'interface_mean')}")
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


def roller_penetration(run: dict, roller: dict, nodes: np.ndarray) -> np.ndarray:
    """Penetration of each candidate node at every recorded state, in metres."""
    points = run["meta"]["points"]
    u = run["history"]["displacement"]
    axis = np.asarray(roller["axis"])
    axis = axis / np.linalg.norm(axis)
    centres = np.array([roller_states(run, i)[roller["name"]][0] for i in range(len(u))])
    offset = points[nodes] + u[:, nodes] - centres[:, None, :]
    radial = offset - (offset @ axis)[..., None] * axis
    penetration = np.maximum(float(roller["radius"]) - np.linalg.norm(radial, axis=-1), 0)
    return penetration


def roller_checks(run: dict) -> list[Check]:
    """Use local seating pitches and check every active row against the track edges."""
    h, meta = run["history"], run["meta"]
    states0 = roller_states(run, 0)
    checks = []
    run["track_ok"] = True
    for cfg in run["raw"]["contact"]["rollers"]:
        name = cfg["name"]
        kind = "load" if cfg.get("travel") is not None else "support"
        pitch = float(meta.get(kind + "_element_m", meta["leg_element_m"]))
        travel = np.asarray(cfg.get("travel") or [0.0, 0.0, 0.0])
        start = states0[name][0] - float(h["lam"][0]) * travel
        shift = float(np.linalg.norm(start - cfg["center"]))
        checks.append(
            Check(f"{name} seating shift below local pitch [m]", pitch, shift, 0.0, shift < pitch)
        )
        if pitch >= float(meta["leg_element_m"]):
            continue
        nodes = meta["set_" + cfg["region"]]
        active = roller_penetration(run, cfg, nodes) > 0
        # Track membership is a material coordinate, independent of current deflection.
        points = meta["points"][nodes]
        angle = float(meta["half_angle_rad"])
        station = abs(points[:, 0]) * np.cos(angle) - points[:, 2] * np.sin(angle)
        lo, hi = meta[kind + "_track_m"]
        # Boundary nodes touch a coarse cell on one side.
        outside = (station <= lo + 1e-12) | (station >= hi - 1e-12)
        bad = np.flatnonzero(active[:, outside].any(axis=1))
        ok = not bad.size
        run["track_ok"] &= ok
        note = f"track {lo * 1000:g} to {hi * 1000:g} mm"
        if not ok:
            note += f", first violation at step {bad[0]}, widen the refined track"
        checks.append(
            Check(f"{name} steps outside refined track", 0.0, float(bad.size), None, ok, note)
        )
    return checks


def stored_energy(run: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate ply, interface and roller energies. Flag changes in support nodes."""
    raw, history, meta = run["raw"], run["history"], run["meta"]
    points, cells = meta["points"], meta["cells"]
    stiffness, law = material_cards(raw)
    angle_map = dict(zip(meta["region_ids"], meta["region_angle_rad"], strict=True))
    angles = np.array([angle_map[r] for r in meta["region"]])
    c, s = np.cos(angles), np.sin(angles)
    rotation = np.zeros((len(cells), 3, 3))
    rotation[:, 0, 0] = rotation[:, 2, 2] = c
    rotation[:, 1, 1] = 1.0
    rotation[:, 2, 0], rotation[:, 0, 2] = -s, s
    # Full HEX8 integration. Rotate the deformation gradient's material axes
    # before taking Green strain. The card uses engineering shear components.
    gradients, volumes = [], []
    for xi in _XI / np.sqrt(3.0):
        dn = np.empty_like(_XI)
        for j in range(3):
            other = [k for k in range(3) if k != j]
            dn[:, j] = _XI[:, j] * (1 + _XI[:, other] * xi[other]).prod(axis=1) / 8
        jac = points[cells].transpose(0, 2, 1) @ dn
        gradients.append(dn @ np.linalg.inv(jac) @ rotation)
        volumes.append(np.linalg.det(jac))
    grad = np.stack(gradients)
    volume = np.stack(volumes)
    conn = history["cohesive_connectivity"]
    # Nodal Newton-Cotes quadrature on the four corners of a bilinear face.
    uv = _XI[:4, :2]
    du = uv[:, 0] * (1 + np.outer(uv[:, 1], uv[:, 1])) / 4
    dv = uv[:, 1] * (1 + np.outer(uv[:, 0], uv[:, 0])) / 4
    u = history["displacement"]
    bulk, interface, contact = np.zeros((3, len(u)))
    changed = np.zeros(len(u), dtype=bool)
    for i, disp in enumerate(u):
        f = rotation + disp[cells].transpose(0, 2, 1) @ grad
        e = (f.swapaxes(-1, -2) @ f - np.eye(3)) * 0.5
        v = e[..., [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        v[..., 3:] *= 2
        bulk[i] = 0.5 * np.sum(volume * np.sum((v @ stiffness.T) * v, axis=-1))
        x = points + disp
        lower, upper = x[conn[:, :4]], x[conn[:, 4:]]
        mid, jump = (upper + lower) / 2, upper - lower
        cross = np.cross(du @ mid, dv @ mid)
        area = np.linalg.norm(cross, axis=-1)
        normal = np.sum(cross * jump, axis=-1) / area
        shear2 = np.maximum(np.sum(jump**2, axis=-1) - normal**2, 0)
        tensile = law["K_n"] * np.maximum(normal, 0) ** 2 + law["K_s"] * shear2
        compression = law["K_n"] * np.minimum(normal, 0) ** 2
        interface[i] = 0.5 * np.sum(area * (compression + (1 - history["damage"][i]) * tensile))
    # Roller regions are subsets of the inner or outer ply surface.
    faces = np.concatenate((cells[:, :4], cells[:, 4:]))
    for roller in raw["contact"]["rollers"]:
        nodes = meta["set_" + roller["region"]]
        patch = faces[np.isin(faces, nodes).all(axis=1)]
        p = points[patch]
        areas = 0.5 * np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1)
        tributary = np.zeros(len(points))
        np.add.at(tributary, patch, areas[:, None] / 4)
        penetration = roller_penetration(run, roller, nodes)
        contact += 0.5 * float(roller["penalty"]) * (penetration**2 @ tributary[nodes])
        if not roller.get("travel"):
            changed |= np.any((penetration > 0) != (penetration[0] > 0), axis=1)
    return bulk, interface, contact, changed


def plateau_load(travel_mm: np.ndarray, load: np.ndarray) -> float | None:
    """Average the first outward crossings, so cut-backs and reversals add no weight."""
    samples = []
    for target in (0.600, 0.610, 0.620):
        hits = np.flatnonzero(travel_mm >= target)
        if not hits.size or hits[0] == 0:
            return None
        i = hits[0]
        samples.append(np.interp(target, travel_mm[i - 1 : i + 1], load[i - 1 : i + 1]))
    return float(np.mean(samples))


def front_onset(history: dict) -> tuple[int | None, np.ndarray]:
    """First accepted state with every point failed on one intact crack-front face."""
    bottom = history["cohesive_connectivity"][:, :4]
    start = history["start_damage"]
    cracked = start.min(axis=1) >= 1 - DAMAGE_EPS

    def edges(face):
        for i, node in enumerate(face):
            yield tuple(sorted((node, face[i - 1])))

    boundary = {edge for face in bottom[cracked] for edge in edges(face)}
    front = [
        i
        for i in np.flatnonzero(start.max(axis=1) < DAMAGE_EPS)
        if any(edge in boundary for edge in edges(bottom[i]))
    ]
    if not front:
        raise ValueError("No intact face shares an edge with the pre-crack")
    progress = history["damage"][:, front].min(axis=2).max(axis=1)
    steps = np.flatnonzero(progress >= 1 - DAMAGE_EPS)
    return (int(steps[0]) if steps.size else None), progress


def precrack_report(run: dict, first: int | None) -> list[Check]:
    """Check tip growth, the mesh regression load and the energy balance in joules."""
    h, rows = run["history"], run["rollers"]
    travel = roller_travel(run["raw"], h["lam"])
    load = h["load"]
    first_point = None if first is None else float(load[first])
    index, progress = front_onset(h)
    onset = None if index is None else float(load[index])
    stop = np.flatnonzero(travel >= 0.65e-3)
    # A longer diagnostic can observe onset after the regression window.
    failed_by_stop = index is not None and (not stop.size or index <= stop[0])
    step_travel = 1000 * np.abs(np.diff(travel, prepend=0.0))
    energy = np.array([r["constraint"] == "trial" for r in rows])
    max_energy_travel = float(step_travel[energy].max()) if energy.any() else None
    plateau = plateau_load(travel * 1000, load)
    bulk, interface, contact, changed = stored_energy(run)
    stored = bulk + interface + contact
    work = np.array([float(r["work_total"]) for r in rows])
    dissipated = np.array([float(r["dissipation_total"]) for r in rows])
    # Half P u is only a secant estimate with finite rotations and roller contact.
    secant = 0.5 * load * travel
    error = work - dissipated - stored
    relative = np.abs(error) / np.maximum(stored, 1e-15)
    proxy = np.abs(work - dissipated - secant) / np.maximum(secant, 1e-15)
    run["balance"] = {
        "step": np.arange(len(rows)),
        "travel_mm": 1000 * travel,
        "load_N": load,
        "front_max_min_damage": progress,
        "first_point_N": [first_point if i == first else None for i in range(len(rows))],
        "onset_N": [onset if i == index else None for i in range(len(rows))],
        "work_J": work,
        "dissipation_J": dissipated,
        "bulk_J": bulk,
        "interface_J": interface,
        "contact_J": contact,
        "stored_J": stored,
        "balance_error_J": error,
        "increment_error_J": np.diff(error, prepend=0.0),
        "relative_error": relative,
        "half_Pu_J": secant,
        "secant_relative_error": proxy,
        "support_changed": changed.astype(int),
    }
    worst = float(relative.max())
    run["precrack"] = {
        "first_point_N": first_point,
        "onset_N": onset,
        "onset_step": index,
        "front_failed_by_stop": bool(failed_by_stop),
        "max_energy_travel_mm": max_energy_travel,
        "plateau_N": plateau,
        "max_relative_error": worst,
        "support_changed": bool(changed.any()),
        "track_ok": run["track_ok"],
        "support_pitch_mm": float(run["meta"]["support_element_m"]) * 1000,
    }
    return [
        Check("first damaged point [N] (mesh dependent)", None, first_point),
        Check(
            "first fully damaged crack-front face [N]",
            None,
            onset,
            note="not observed" if index is None else f"all points failed at step {index}",
        ),
        Check(
            "reached regression travel [mm]",
            0.65,
            float(travel.max() * 1000),
            passed=bool(stop.size),
            note="a step-count stop before the crossing is incomplete",
        ),
        Check(
            "fully damaged front face by first 0.65 mm crossing",
            0.0,
            float(failed_by_stop),
            passed=not bool(failed_by_stop) if stop.size else None,
            note="the regression ends before full-face onset",
        ),
        Check(
            "mesh and route regression plateau [N]",
            136.993,
            plateau,
            0.03,
            plateau is not None and within(plateau, 136.993, 0.03),
            "first crossings at 0.600, 0.610 and 0.620 mm, 0.25 mm track, eta_E = 10.67 uJ",
        ),
        Check(
            "largest relative stored energy error",
            None,
            worst,
            0.005,
            worst <= 0.005,
            "maximum |W - D - U| / U over accepted states",
        ),
        Check(
            "steps with support nodes different from the initial set", None, float(changed.sum())
        ),
    ]


def evaluate(run: dict) -> list[Check]:
    """All checks of one run."""
    info, raw, history, meta = run["info"], run["raw"], run["history"], run["meta"]
    checks = [closed_form_check()]
    load = history["load"]
    n_steps = int(load.size)
    if n_steps == 0:
        return [
            *checks,
            Check("accepted steps", None, 0.0, 0.0, False, "the run has no accepted step"),
        ]

    stiffness, law = material_cards(raw)
    kappa, kappa_strain = orthotropy_ratios(stiffness)
    r_inner, thickness, width = (float(meta[k]) for k in ("r_inner_m", "thickness_m", "width_m"))
    r_outer = r_inner + thickness
    half_angle = float(meta["half_angle_rad"])
    he_r = float(meta["radial_element_m"])
    points, cells, ijk = meta["points"], meta["cells"], meta["ijk"]
    connectivity = history["cohesive_connectivity"]
    bottom, top = connectivity[:, :4], connectivity[:, 4:]
    if np.abs(points[bottom] - points[top]).max() > 1.0e-9 * thickness:
        raise ValueError("the cohesive node pairs of the run do not coincide in the mesh file")
    intact = history["start_damage"].max(axis=1) < DAMAGE_EPS
    precracked = not bool(intact.all())
    # A bend with a pre-existing delamination has no closed-form reference.
    asserted = not precracked
    u = history["displacement"]
    pivot = np.array([0.0, 0.0, r_inner + 0.5 * thickness])

    def moment(step: int) -> float:
        return moment_per_width(roller_states(run, step), pivot, width)[0]

    r_peak, peak_per_moment = radial_stress_peak(r_inner, r_outer, kappa)
    r_peak_strain, peak_per_moment_strain = radial_stress_peak(r_inner, r_outer, kappa_strain)
    kedward = 1.5 / (thickness * np.sqrt(r_inner * r_outer))
    radii = np.asarray(meta["interface_radius_m"], dtype=np.float64)
    on_interfaces = radial_stress_per_moment(radii, r_inner, r_outer, kappa)
    critical = int(np.argmax(on_interfaces))
    onset_moment = law["sigma_n"] / float(on_interfaces[critical])

    first = first_damaged_step(history, intact)
    undamaged = n_steps if first is None else first

    checks.extend(roller_checks(run))

    # ---- moment per width: statics against the ASTM D6415 expression
    if undamaged > 0:
        # Half way to the first damage: large enough forces, small change of shape.
        step = (undamaged - 1) // 2
        states = roller_states(run, step)
        cbs, m_left, m_right = moment_per_width(states, pivot, width)
        cbs_astm, phi = d6415_from_states(run, states, float(load[step]), thickness, width)
        checks.append(
            Check(
                "CBS from the roller forces [N]",
                cbs_astm,
                cbs,
                note=f"reference: ASTM D6415 expression, phi = {np.degrees(phi):.3f} deg; step "
                f"{step}, P = {load[step]:.6g} N; half moments {m_left:.5g} and "
                f"{m_right:.5g} N m; reported",
            )
        )

        # ---- radial stress through the thickness at the apex
        if not precracked:
            tol = 1.0e-6 * he_r
            lower, upper, _ = apex_interface_nodes(points, connectivity, tol)
            r_nodes = points[lower, 2]
            traction = law["K_n"] * (u[step][upper, 2] - u[step][lower, 2])
            r_fe, s_fe = parabola_peak(r_nodes, traction)
            reference = peak_per_moment * cbs
            checks.append(
                Check(
                    "radial-stress peak at the apex, interface tractions [Pa]",
                    reference,
                    s_fe,
                    STRESS_TOLERANCE,
                    within(s_fe, reference, STRESS_TOLERANCE),
                    f"Lekhnitskii, plane stress, kappa = {kappa:.4f}; plane strain (kappa = "
                    f"{kappa_strain:.4f}) gives {peak_per_moment_strain * cbs:.5g} Pa, the "
                    f"approximation 1.5 CBS / (t sqrt(r_i r_o)) {kedward * cbs:.5g} Pa; step {step}",
                )
            )
            checks.append(
                Check(
                    "radius of the radial-stress peak, interface tractions [m]",
                    r_peak,
                    r_fe,
                    None,
                    bool(abs(r_fe - r_peak) <= he_r),
                    f"passes within one element through the thickness ({he_r:.3g} m); plane "
                    f"strain gives {r_peak_strain:.5g} m",
                )
            )

            nx = int(ijk[:, 0].max()) + 1
            near_apex = (ijk[:, 0] == nx // 2 - 1) | (ijk[:, 0] == nx // 2)
            angle_of_region = dict(
                zip(meta["region_ids"].tolist(), meta["region_angle_rad"].tolist(), strict=True)
            )
            angles = np.array([angle_of_region[int(r)] for r in meta["region"][near_apex]])
            strain = centroid_green_strain(points, cells[near_apex], u[step])
            stress = ply_normal_stress(strain, angles, stiffness)
            layer = ijk[near_apex, 2]
            n_layers = int(layer.max()) + 1
            s_cells = np.array([stress[layer == k].mean() for k in range(n_layers)])
            r_cells = r_inner + (np.arange(n_layers) + 0.5) * he_r
            r_bulk, s_bulk = parabola_peak(r_cells, s_cells)
            checks.append(
                Check(
                    "radial-stress peak at the apex, element centroids [Pa]",
                    reference,
                    s_bulk,
                    note=f"mean over the width of the two element columns next to the apex; "
                    f"peak at r = {r_bulk:.5g} m; reported",
                )
            )
            run["profile"] = {
                "step": step,
                "cbs": cbs,
                "interface": (r_nodes, traction),
                "centroid": (r_cells, s_cells),
                "kappa": kappa,
            }

    # ---- onset of damage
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
        cbs_before, cbs_first = moment(first - 1), moment(first)
        bracketed = (
            cbs_before * (1.0 - ONSET_TOLERANCE)
            <= onset_moment
            <= cbs_first * (1.0 + ONSET_TOLERANCE)
        )
        checks.append(
            Check(
                "CBS at the onset of damage [N]",
                onset_moment,
                cbs_first,
                ONSET_TOLERANCE if asserted else None,
                bool(bracketed) if asserted else None,
                f"reference: sigma_n over the largest Lekhnitskii sigma_r / CBS on a ply "
                f"interface (r = {radii[critical]:.4g} m); computed: step {first}, the first "
                f"with damage (P = {load[first]:.6g} N); the step before has CBS = "
                f"{cbs_before:.6g} N; passes when the reference lies between the two",
            )
        )
        grown = (history["damage"][first] - history["start_damage"]).max(axis=1)
        grown[~intact] = 0.0
        face = int(np.argmax(grown))
        r_face = float(through_thickness_radius(points[bottom[face]], half_angle).mean())
        centre = points[bottom[face]].mean(axis=0)
        checks.append(
            Check(
                "radius of the first damaged interface [m]",
                float(radii[critical]),
                r_face,
                None,
                bool(abs(r_face - radii[critical]) <= 1.5 * thickness / float(meta["n_ply"]))
                if asserted
                else None,
                f"most damaged face at step {first}: polar angle "
                f"{np.degrees(np.arctan2(centre[0], centre[2])):.2f} deg; passes on the interface "
                "with the largest Lekhnitskii stress or on one next to it",
            )
        )

    if precracked:
        if "dissipation_total" in run["rollers"][0]:
            checks.extend(precrack_report(run, first))
        checks.extend(control_report(run, first, None))
        checks.extend(work_report(history, first))
        return checks

    # ---- peak
    peak = int(np.argmax(load))
    cbs_peak = moment(peak)
    checks.append(
        Check(
            "CBS at the peak load [N]",
            onset_moment,
            cbs_peak,
            note=f"P_max = {load[peak]:.6g} N at step {peak}, lambda = {history['lam'][peak]:.5g}; "
            "reference: the onset moment above; reported",
        )
    )
    checks.append(
        Check(
            "Lekhnitskii sigma_r,max at the peak load [Pa]",
            law["sigma_n"],
            peak_per_moment * cbs_peak,
            note="apparent interlaminar tensile strength against sigma_n; reported",
        )
    )
    loading = [c["name"] for c in raw["contact"]["rollers"] if c.get("travel") is not None]
    states_peak = roller_states(run, peak)
    leg_force = float(np.mean([np.linalg.norm(states_peak[name][1]) for name in loading]))
    checks.append(
        Check(
            "leg shear stress 1.5 P_b / (w t) at the peak load [Pa]",
            law["sigma_s"],
            1.5 * leg_force / (width * thickness),
            note="must stay below sigma_s for the bend to fail first; reported",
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

    # ---- constraint reactions
    for name, axis in (("sym_plane", 0), ("mid_line", 1)):
        key = f"reaction_{name}"
        if key in history:
            checks.append(
                Check(
                    f"reaction of {name} along {'xyz'[axis]} at the peak load [N]",
                    None,
                    float(history[key][peak, axis]),
                    note="reported",
                )
            )
    checks.extend(control_report(run, first, peak))
    checks.extend(work_report(history, first))
    return checks


def print_report(out_dir: Path, run: dict, checks: list[Check]) -> None:
    info = run["info"]
    state = "completed" if info.get("completed") else f"FAILED ({info.get('error')})"
    wall = float(info.get("wall_time_s", float("nan")))
    print(f"Demo 30 checks: {out_dir}")
    print(f"  run {state}; {info.get('steps')} accepted steps; wall time {wall:.1f} s")
    header = ("check", "reference", "computed", "rel. diff", "tol", "status")
    print("  {:60s} {:>12s} {:>12s} {:>10s} {:>8s}  {}".format(*header))
    for check in checks:
        reference = "-" if check.reference is None else f"{check.reference:.5g}"
        computed = "-" if check.computed is None else f"{check.computed:.5g}"
        diff = "-" if check.difference is None else f"{100.0 * check.difference:+.2f} %"
        tolerance = "-" if not check.tolerance else f"{100.0 * check.tolerance:g} %"
        status = "reported" if check.passed is None else ("PASS" if check.passed else "FAIL")
        print(
            f"  {check.name:60s} {reference:>12s} {computed:>12s} {diff:>10s} "
            f"{tolerance:>8s}  {status}"
        )
        if check.note:
            print(f"      {check.note}")
    profile = run.get("profile")
    if profile is not None:
        meta = run["meta"]
        r_inner = float(meta["r_inner_m"])
        r_outer = r_inner + float(meta["thickness_m"])
        print(f"  radial stress at the apex, step {profile['step']}, CBS = {profile['cbs']:.6g} N")
        print(f"  {'source':12s} {'r [m]':>12s} {'computed [Pa]':>14s} {'Lekhnitskii [Pa]':>17s}")
        for source in ("interface", "centroid"):
            radius, stress = profile[source]
            closed = profile["cbs"] * radial_stress_per_moment(
                radius, r_inner, r_outer, profile["kappa"]
            )
            for r, s, ref in zip(radius, stress, closed, strict=True):
                print(f"  {source:12s} {r:12.5g} {s:14.5g} {ref:17.5g}")


def report(out_dir: Path) -> int:
    """Evaluate, print and store the checks of ``out_dir``; 1 when an asserted check fails."""
    out_dir = Path(out_dir)
    run = load_run(out_dir)
    checks = evaluate(run)
    if "balance" in run:
        with (out_dir / "energy_balance.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(run["balance"])
            writer.writerows(zip(*run["balance"].values(), strict=True))
        (out_dir / "precrack.json").write_text(
            json.dumps(run["precrack"], indent=2), encoding="utf-8"
        )
    print_report(out_dir, run, checks)
    plot = plot_load_travel(out_dir, run)
    if plot is not None:
        print(f"  load against roller travel: {plot}")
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
