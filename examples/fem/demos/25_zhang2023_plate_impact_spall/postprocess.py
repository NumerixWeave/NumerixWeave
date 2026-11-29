"""Free-surface velocity of demo fem/25 against the Zhang (2021b/2023) characteristic values.

Reads ``<results>/free_surface_velocity.csv`` written by ``run.py`` and reports the shock
arrival, the plateau (symmetric impact: ~V), the pullback minimum, the pullback
``dv = v_plateau - v_min`` with the acoustic spall strength ``sigma_sp = rho0 C0 dv / 2``, and
the spall plane (``z`` of the damage maximum). Writes ``summary.json`` and, with matplotlib,
``free_surface_velocity.png`` next to the CSV.

The digitised Fig. 6 curve is not in the paper text; the reference values are the paper's
stated characteristics (Zhang 2021b Table I, experiment A3: V = 246 m/s, flyer 0.42 mm, target
0.82 mm, measured spall strength 1.3 GPa) and the 1-D estimates derived from them.

Usage::

    uv run python postprocess.py                         # results/demo25_zhang2023_A3
    uv run python postprocess.py path/to/results_dir --rho0 7900 --c0 4570 --v 246
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
CSV_NAME = "free_surface_velocity.csv"


def reference(
    rho0: float,
    c0: float,
    s1: float,
    v: float,
    t_flyer: float,
    l_target: float,
    spall_strength: float,
):
    """1-D symmetric-impact estimates: Hugoniot, arrival, spall plane, pullback of ``sp``."""
    t_f, l_t, sp = t_flyer, l_target, spall_strength
    u_p = 0.5 * v
    u_s = c0 + s1 * u_p
    return {
        "u_p_m_s": u_p,
        "shock_speed_m_s": u_s,
        "shock_pressure_Pa": rho0 * u_s * u_p,
        "t_arrival_s": l_t / u_s,
        "v_plateau_m_s": v,
        "z_spall_m": l_t - t_f,
        "spall_strength_Pa": sp,
        "pullback_dv_m_s": 2.0 * sp / (rho0 * c0),
    }


def analyse(t: np.ndarray, v: np.ndarray, phi: np.ndarray, z_phi: np.ndarray, rho0, c0) -> dict:
    """Arrival, plateau, pullback and spall plane of one free-surface trace."""
    v_peak = float(v.max())
    i_arr = int(np.argmax(v > 0.5 * v_peak))
    i_peak = int(np.argmax(v))
    after = slice(i_peak, None)
    i_min = i_peak + int(np.argmin(v[after]))
    # The pullback minimum is the first local minimum after the plateau, not a late rebound.
    dv = v_peak - float(v[i_min])
    spalled = phi.max() > 0.5
    k = int(np.argmax(phi > 0.5)) if spalled else int(np.argmax(phi))
    return {
        "t_arrival_s": float(t[i_arr]),
        "v_plateau_m_s": v_peak,
        "t_plateau_s": float(t[i_peak]),
        "v_pullback_min_m_s": float(v[i_min]),
        "t_pullback_min_s": float(t[i_min]),
        "pullback_dv_m_s": dv,
        "spall_strength_acoustic_Pa": 0.5 * rho0 * c0 * dv,
        "phi_max": float(phi.max()),
        "t_spall_onset_s": float(t[k]) if spalled else None,
        "z_spall_m": float(z_phi[-1]),
    }


def summarize(results: Path, **ref_kw) -> dict:
    """``{"simulation", "reference"}`` of a run directory; writes ``summary.json``.

    ``ref_kw``: ``rho0, c0, s1, v, t_flyer, l_target, spall_strength`` (see ``reference``).
    """
    data = np.genfromtxt(results / CSV_NAME, delimiter=",", names=True)
    t, v = data["t_s"], data["v_free_surface_m_s"]
    sim = analyse(t, v, data["phi_max"], data["z_phi_max_m"], ref_kw["rho0"], ref_kw["c0"])
    ref = reference(**ref_kw)
    summary = {"simulation": sim, "reference": ref}
    (results / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "results", nargs="?", type=Path, default=DEMO_DIR / "results/demo25_zhang2023_A3"
    )
    p.add_argument("--rho0", type=float, default=8924.0)
    p.add_argument("--c0", type=float, default=3910.0)
    p.add_argument("--s1", type=float, default=1.51)
    p.add_argument("--v", type=float, default=246.0, help="impact velocity [m/s]")
    p.add_argument("--t-flyer", type=float, default=0.42e-3)
    p.add_argument("--l-target", type=float, default=0.82e-3)
    p.add_argument("--spall-strength", type=float, default=1.3e9, help="measured [Pa]")
    a = p.parse_args()

    summary = summarize(
        a.results,
        rho0=a.rho0,
        c0=a.c0,
        s1=a.s1,
        v=a.v,
        t_flyer=a.t_flyer,
        l_target=a.l_target,
        spall_strength=a.spall_strength,
    )
    sim, ref = summary["simulation"], summary["reference"]
    for key in ("t_arrival_s", "v_plateau_m_s", "pullback_dv_m_s", "z_spall_m"):
        print(f"{key:>22s}: sim {sim[key]:.4g}   ref {ref[key]:.4g}")
    print(
        f"{'spall strength':>22s}: sim {sim['spall_strength_acoustic_Pa'] / 1e9:.3f} GPa   "
        f"measured {a.spall_strength / 1e9:.3f} GPa"
    )

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: plot skipped")
        return 0
    data = np.genfromtxt(a.results / CSV_NAME, delimiter=",", names=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(data["t_s"] * 1e6, data["v_free_surface_m_s"], label="tifem (spall-only Zhang model)")
    ax.axhline(ref["v_plateau_m_s"], ls=":", c="k", lw=0.8, label="V (symmetric impact)")
    ax.axhline(
        ref["v_plateau_m_s"] - ref["pullback_dv_m_s"],
        ls="--",
        c="tab:red",
        lw=0.8,
        label=f"pullback of {a.spall_strength / 1e9:.1f} GPa (acoustic)",
    )
    ax.axvline(ref["t_arrival_s"] * 1e6, ls=":", c="gray", lw=0.8, label="L / U_s")
    ax.set_xlabel("t [us]")
    ax.set_ylabel("free-surface velocity [m/s]")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.results / "free_surface_velocity.png", dpi=150)
    print(f"plot: {a.results / 'free_surface_velocity.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
