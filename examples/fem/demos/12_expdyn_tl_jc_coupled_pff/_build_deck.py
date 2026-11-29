"""Build a self-contained HTML slide deck for a demo 12 variant.

Reads:
    examples/fem/demos/12_expdyn_tl_jc_coupled_pff/
        results/{variant}/telemetry.json     <- from _extract_telemetry.py
        _{variant}.yaml                       <- the simulation config

Produces:
    examples/fem/demos/12_expdyn_tl_jc_coupled_pff/
        {variant}_deck.html                   <- standalone HTML, inline assets

Theme matches tifem-simulation-guide-deck.html ("Blueprint Editorial":
cream paper + blueprint navy + oxidized copper, Instrument Serif headings).

Usage:
    uv run python _build_deck.py spall_only_refined_v250
    uv run python _build_deck.py asb_only_refined_v250
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
from textwrap import dedent

import matplotlib.pyplot as plt
import numpy as np
import yaml

HERE = Path(__file__).parent

DRIVER_INFO = {
    "spall": {
        "title": "SPALL-only (volumetric-tensile driver)",
        "subtitle": "Demo 12 ablation — Total-Lagrangian + Johnson-Cook + PFF",
        "driver_math": r"\(\psi_{\text{drive}}^{\text{spall}} \;=\; \tfrac{1}{2}\,K\,\langle\mathrm{tr}\,\boldsymbol{\varepsilon}\rangle_+^{\,2}\)",
        "driver_words": (
            "Volumetric-tensile elastic energy. Active only when the bulk "
            "is under hydrostatic tension — physically, when the reflected "
            "tensile pulse focuses behind the free face."
        ),
        "seed_words": (
            "Axial penny seed at the bar midspan (normal along the impact "
            "axis, d<sub>0</sub>=0.1). Mild bias — full damage must still "
            "nucleate from the tensile reflection, not from the seed."
        ),
        "accent": "var(--accent)",
    },
    "asb": {
        "title": "ASB-only (adiabatic shear / deviatoric driver)",
        "subtitle": "Demo 12 ablation — Total-Lagrangian + Johnson-Cook + PFF",
        "driver_math": r"\(\psi_{\text{drive}}^{\text{asb}} \;=\; \dfrac{\boldsymbol{\sigma}':\boldsymbol{\sigma}'}{4\mu^{2}}\)",
        "driver_words": (
            "Deviatoric stress energy. Active whenever the material yields "
            "plastically — physically, the shear-band branch of the coupled "
            "phase-field decomposition."
        ),
        "seed_words": (
            "45-degree slanted penny seed at midspan, normal in the xz "
            "plane (d<sub>0</sub>=0.1). Aligns the seed plane with the "
            "maximum-shear orientation under uniaxial impact loading."
        ),
        "accent": "var(--copper)",
    },
}


def _fig_to_b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _style_axes(ax: plt.Axes, dark: bool = False) -> None:
    fg = "#1a1814" if not dark else "#e8e2d0"
    bg = "#fffdf5" if not dark else "#0f1a2a"
    ax.set_facecolor(bg)
    for spine in ax.spines.values():
        spine.set_color(fg)
        spine.set_linewidth(0.7)
    ax.tick_params(colors=fg, labelsize=9)
    ax.xaxis.label.set_color(fg)
    ax.yaxis.label.set_color(fg)
    ax.title.set_color(fg)
    ax.grid(True, color=fg, alpha=0.08, linewidth=0.5)


def _plot_damage_vs_stress(tel: dict, accent_hex: str) -> str:
    t_us = np.array(tel["time"]) * 1e6
    pf_max = np.array(tel["phase_field_max"])
    pf_frac = np.array(tel["phase_field_frac_above_0p95"]) * 100.0
    vm_GPa = np.array(tel["von_mises_max"]) / 1e9

    fig, ax1 = plt.subplots(figsize=(8.5, 4.2), facecolor="#fffdf5")
    _style_axes(ax1)
    ax1.plot(t_us, pf_max, color=accent_hex, lw=2.0, label=r"max $d$")
    ax1.fill_between(
        t_us, 0, pf_frac / 100.0, color=accent_hex, alpha=0.12, label=r"fraction $d>0.95$"
    )
    ax1.set_xlabel("time [µs]")
    ax1.set_ylabel("phase-field damage", color=accent_hex)
    ax1.set_ylim(0, 1.05)
    ax1.tick_params(axis="y", labelcolor=accent_hex)

    ax2 = ax1.twinx()
    _style_axes(ax2)
    ax2.plot(t_us, vm_GPa, color="#a72929", lw=1.6, ls="--", label=r"peak $\sigma_{\mathrm{vM}}$")
    ax2.set_ylabel(r"peak $\sigma_{\mathrm{vM}}$ [GPa]", color="#a72929")
    ax2.tick_params(axis="y", labelcolor="#a72929")

    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(
        lines, [ln.get_label() for ln in lines], loc="upper left", framealpha=0.85, fontsize=9
    )
    fig.tight_layout()
    return _fig_to_b64(fig)


def _plot_plasticity_and_heat(tel: dict) -> str:
    t_us = np.array(tel["time"]) * 1e6
    peeq = np.array(tel["peeq_max"])
    T = np.array(tel["temperature_max"])

    fig, ax1 = plt.subplots(figsize=(8.5, 4.2), facecolor="#fffdf5")
    _style_axes(ax1)
    ax1.plot(t_us, peeq, color="#5f7e4a", lw=2.0, label="peak peeq")
    ax1.set_xlabel("time [µs]")
    ax1.set_ylabel("peak equivalent plastic strain", color="#5f7e4a")
    ax1.tick_params(axis="y", labelcolor="#5f7e4a")

    ax2 = ax1.twinx()
    _style_axes(ax2)
    ax2.plot(t_us, T, color="#b5651d", lw=1.6, ls="--", label="peak temperature")
    ax2.axhline(293.0, color="#b5651d", alpha=0.3, lw=0.7)
    ax2.set_ylabel("peak temperature [K]", color="#b5651d")
    ax2.tick_params(axis="y", labelcolor="#b5651d")

    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(
        lines, [ln.get_label() for ln in lines], loc="upper left", framealpha=0.85, fontsize=9
    )
    fig.tight_layout()
    return _fig_to_b64(fig)


def _plot_dt(tel: dict) -> str:
    t_us = np.array(tel["time"]) * 1e6
    dt_ns = np.array(tel["dt"]) * 1e9
    fig, ax = plt.subplots(figsize=(8.5, 2.8), facecolor="#fffdf5")
    _style_axes(ax)
    ax.plot(t_us, dt_ns, color="#1e3a5f", lw=1.4)
    ax.set_xlabel("time [µs]")
    ax.set_ylabel("dt [ns]")
    ax.set_title("Time step (CFL-bound, refined mesh)", fontsize=10)
    fig.tight_layout()
    return _fig_to_b64(fig)


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _kv_table(rows: list[tuple[str, str]]) -> str:
    cells = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
    return f'<table class="kv">{cells}</table>'


def _build_slides(
    variant: str, info: dict, tel: dict, cfg: dict, png_dmg: str, png_plast: str, png_dt: str
) -> str:
    final_pf = tel["phase_field_max"][-1]
    peak_vm_GPa = max(tel["von_mises_max"]) / 1e9
    peak_peeq = max(tel["peeq_max"])
    peak_T = max(tel["temperature_max"])
    dt_min_ns = min(tel["dt"]) * 1e9
    dt_max_ns = max(tel["dt"]) * 1e9
    t_final_us = tel["time"][-1] * 1e6

    mat = cfg["materials"][0]
    el = mat["Elastic"]
    pl = mat["Plastic"]
    th = mat["Thermal"]
    pf = mat["PF_model"]["params"]
    seed = cfg["physics"]["damage"]["initial_damage"][0]

    knob_rows = [
        ("Mesh", f"{tel['Ne']:,} HEX8 elements, {tel['Np']:,} nodes (refined)"),
        ("Formulation", "Total-Lagrangian (PK2 internal force)"),
        ("Integrator", "Central difference, CFL=0.4 auto-dt"),
        ("PF approach", "history-variable, single CG solve per step"),
        (
            "Element retirement",
            "none (the retired gp_failure_threshold was inert; see damage.erosion)",
        ),
        ("Driver", info["driver_math"]),
        ("Seed", info["seed_words"]),
    ]

    def _f(x: object) -> float:
        return float(x) if not isinstance(x, (int, float)) else float(x)  # noqa: RUF034 (kept explicit for symmetry with the branch above)

    pf_rows: list[tuple[str, str]]
    if variant.startswith("spall"):
        pf_rows = [
            ("preset", str(pf["model"])),
            ("G<sub>f</sub>", f"{_f(pf['Gf']):.3g} J/m²"),
            ("f<sub>t</sub>", f"{_f(pf['ft']):.3g} Pa"),
            ("b (PF length)", f"{_f(pf['b']):.3g} m"),
            ("κ (residual stiff.)", f"{_f(pf['kappa']):.0e}"),
            ("η<sub>d</sub>", f"{_f(pf['eta_d']):.0e}"),
            ("volumetric tangent", str(pf["volumetric_tangent"])),
        ]
    else:
        pf_rows = [
            ("preset", str(pf["model"])),
            ("G<sub>c</sub>", f"{_f(pf['Gc']):.3g} J/m²"),
            ("ℓ (PF length)", f"{_f(pf['ell']):.3g} m"),
            ("ξ", "1.0 (default)"),
            ("m", "2.0 (default)"),
            ("κ (residual stiff.)", "1e-8 (default)"),
            ("η<sub>d</sub>", "1e-6 (default)"),
        ]
    mat_rows = [
        ("E", f"{_f(el['E']):.3g} Pa"),
        ("ν", str(el["nu"])),
        ("ρ", f"{_f(el['rho']):.0f} kg/m³"),
        ("A (yield)", f"{_f(pl['A']):.3g} Pa"),
        ("B (hardening)", f"{_f(pl['B']):.3g} Pa"),
        ("n", str(pl["n"])),
        ("C (rate)", str(pl["C"])),
        ("m (thermal)", str(pl["m"])),
        ("ε̇₀", f"{pl['edot0']} s⁻¹"),
        ("T<sub>ref</sub>", f"{pl['T_ref']} K"),
        ("T<sub>melt</sub>", f"{pl['T_melt']} K"),
        ("c<sub>p</sub>", f"{th['specific_heat']} J/(kg·K)"),
        ("Q<sub>T</sub> (Taylor-Quinney)", str(th["QT_factor"])),
    ]
    seed_rows = [
        ("pattern", f"{seed['pattern']} ({seed['family'].upper()})"),
        (
            "center",
            f"({_f(seed['center'][0]):.3g}, {_f(seed['center'][1]):.3g}, "
            f"{_f(seed['center'][2]):.3g}) m",
        ),
        ("normal", "[" + ", ".join(f"{_f(x):.4g}" for x in seed["normal"]) + "]"),
        ("radius", f"{_f(seed['radius']):.3g} m"),
        ("d<sub>0</sub>", str(seed["d0"])),
        ("profile", seed["profile"]),
        ("ℓ<sub>0</sub>", f"{_f(seed['ell0']):.3g} m"),
        ("FFT grid", f"{seed['grid_size'][0]}³"),
    ]
    bc_rows = [
        (
            "Initial velocity",
            f"v<sub>z</sub>(0) = {cfg['boundary_conditions']['initial_velocity'][0]['value']} m/s (all nodes)",
        ),
        ("Impact face BC", "v<sub>z</sub> cosine ramp from -250 to 0 over 0–5 µs"),
        ("Free face BC", "traction-free"),
        ("Total time", f"{cfg['solver']['time']['total'] * 1e6:.0f} µs"),
    ]
    summary_rows = [
        ("Final max d", f"<b>{final_pf:.4f}</b>"),
        ("Peak σ<sub>vM</sub>", f"{peak_vm_GPa:.3f} GPa"),
        ("Peak peeq", f"{peak_peeq:.3f}"),
        ("Peak T", f"{peak_T:.1f} K (ΔT = {peak_T - 293.0:+.1f} K)"),
        ("Steps", f"{tel['n_snapshots']} snapshots; dt ∈ [{dt_min_ns:.2f}, {dt_max_ns:.2f}] ns"),
        ("Simulated time", f"{t_final_us:.1f} µs"),
    ]

    output_dir = cfg["output"]["directory"]
    vti_hint = f"results/{Path(output_dir).name}/vtu_derived_no_spr/series.pvd"

    slides_html = dedent(f"""
    <section class="slide cover">
      <div class="frame"></div>
      <span class="eyebrow">{info["subtitle"]}</span>
      <h1>{info["title"]}</h1>
      <p class="lede">{info["driver_words"]}</p>
      <div class="cover-meta">
        <span><strong>Mesh</strong> refined HEX8 · {tel["Ne"]:,} elements</span>
        <span><strong>v₀</strong> {cfg["boundary_conditions"]["initial_velocity"][0]["value"]} m/s</span>
        <span><strong>t</strong> {t_final_us:.0f} µs</span>
        <span><strong>Final d<sub>max</sub></strong> {final_pf:.3f}</span>
      </div>
    </section>

    <section class="slide">
      <div class="slide-head">
        <span class="num">02</span>
        <h2>Physics ingredients</h2>
      </div>
      <div class="two-col">
        <div>
          <h3>Mechanics</h3>
          <ul>
            <li><b>Formulation:</b> Total Lagrangian, PK2 internal force.</li>
            <li><b>Integrator:</b> central difference, CFL = 0.4 on h<sub>min</sub>.</li>
            <li><b>Plasticity:</b> Johnson-Cook
              <code>σ<sub>y</sub> = (A + B·ε<sub>p</sub><sup>n</sup>)·(1 + C·ln ε̇<sup>*</sup>)·(1 − T*<sup>m</sup>)</code>.</li>
            <li><b>Heating:</b> locally adiabatic, ΔT = Q<sub>T</sub>·W<sub>p</sub>/(ρc<sub>p</sub>).</li>
          </ul>
        </div>
        <div>
          <h3>Phase-field driver — this run</h3>
          <p class="big-math">{info["driver_math"]}</p>
          <p>{info["driver_words"]}</p>
          <p class="caption">{info["seed_words"]}</p>
        </div>
      </div>
    </section>

    <section class="slide">
      <div class="slide-head">
        <span class="num">03</span>
        <h2>Configuration knobs</h2>
      </div>
      <div class="three-col">
        <div>
          <h3>Numerics</h3>
          {_kv_table(knob_rows)}
        </div>
        <div>
          <h3>PF parameters</h3>
          {_kv_table(pf_rows)}
        </div>
        <div>
          <h3>Initial-damage seed</h3>
          {_kv_table(seed_rows)}
        </div>
      </div>
      <div class="two-col" style="margin-top: 1.4em">
        <div>
          <h3>Material (AISI 4340)</h3>
          {_kv_table(mat_rows)}
        </div>
        <div>
          <h3>Boundary &amp; time</h3>
          {_kv_table(bc_rows)}
        </div>
      </div>
    </section>

    <section class="slide">
      <div class="slide-head">
        <span class="num">04</span>
        <h2>Damage growth vs. stress relaxation</h2>
      </div>
      <p class="caption">
        Left axis: peak phase-field <i>d</i> (solid) and fraction of nodes with
        <i>d</i>&gt;0.95 (shaded). Right axis: peak von Mises stress (dashed).
        As <i>d</i> opens, σ<sub>vM</sub> relaxes — the classic softening
        signature of localized PF damage.
      </p>
      <img class="plot" alt="damage vs stress"
           src="data:image/png;base64,{png_dmg}"/>
    </section>

    <section class="slide">
      <div class="slide-head">
        <span class="num">05</span>
        <h2>Plasticity &amp; adiabatic heating</h2>
      </div>
      <p class="caption">
        Peak equivalent plastic strain (left axis) and peak temperature
        (right axis). The bar plastifies to ε<sub>p</sub> ≈ {peak_peeq:.2f}
        and self-heats by ΔT ≈ {peak_T - 293.0:+.0f} K via the Taylor-Quinney
        factor Q<sub>T</sub> = {th["QT_factor"]} — feeding back into JC
        thermal softening.
      </p>
      <img class="plot" alt="plasticity and heat"
           src="data:image/png;base64,{png_plast}"/>
      <img class="plot small" alt="dt history"
           src="data:image/png;base64,{png_dt}"/>
    </section>

    <section class="slide">
      <div class="slide-head">
        <span class="num">06</span>
        <h2>Headline numbers</h2>
      </div>
      <div class="two-col">
        <div>
          {_kv_table(summary_rows)}
          <p class="caption" style="margin-top:1em">
            Run finished in <b>{tel["n_snapshots"]}</b> snapshots of the
            <b>{cfg["output"]["mode"]}</b> writer at
            <b>{cfg["output"]["time_interval"] * 1e6:.2g} µs</b> cadence.
          </p>
        </div>
        <div>
          <h3>What to look at in ParaView</h3>
          <ul>
            <li>Open <code>{vti_hint}</code> (derived-fields no-SPR series).</li>
            <li>Color by <code>phase_field</code> to see damage localization.</li>
            <li>Color by <code>von_mises</code> for stress relaxation pattern.</li>
            <li>Color by <code>peeq</code> for plastic localization.</li>
            <li>Color by <code>temperature</code> for adiabatic hotspots.</li>
            <li>The <code>vtu_derived_spr/</code> sibling carries the same
                fields with SPR smoothing.</li>
          </ul>
        </div>
      </div>
    </section>

    <section class="slide closing">
      <div class="frame"></div>
      <span class="eyebrow">demo 12 · variant deck</span>
      <h2 class="closing-title">{info["title"]}</h2>
      <p class="lede">
        Config: <code>_{variant}.yaml</code><br/>
        Results: <code>results/{variant}/</code><br/>
        Branch: <code>feat/tifem-element-tangent-dump</code>
      </p>
    </section>
    """).strip()
    return slides_html


def _build_html(variant: str, slides_html: str) -> str:
    return dedent(f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8"/>
      <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
      <title>Demo 12 — {variant}</title>
      <link rel="preconnect" href="https://fonts.googleapis.com"/>
      <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
      <link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=IBM+Plex+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet"/>
      <script>MathJax = {{ tex: {{ inlineMath: [['\\\\(','\\\\)']] }} }};</script>
      <script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
      <style>
        :root {{
          --font-display: 'Instrument Serif', Georgia, serif;
          --font-body: 'IBM Plex Sans', system-ui, sans-serif;
          --font-mono: 'JetBrains Mono', 'SF Mono', Consolas, monospace;
          --bg: #f5efe0; --surface: #fffdf5; --surface2: #ebe3ce;
          --text: #1a1814; --text-dim: #6b5d4a;
          --accent: #1e3a5f; --copper: #b5651d;
          --sage: #5f7e4a; --brick: #a72929;
          --border: rgba(30,58,95,0.18);
        }}
        html, body {{ background: var(--bg); color: var(--text);
          font-family: var(--font-body); margin: 0;
          font-size: 16px; line-height: 1.55; }}
        main {{ max-width: 1180px; margin: 0 auto; padding: 0 1em; }}
        .slide {{ background: var(--surface);
          border: 1px solid var(--border); border-radius: 6px;
          padding: 2.2em 2.6em; margin: 1.6em 0;
          box-shadow: 0 1px 0 rgba(0,0,0,0.04);
          position: relative; }}
        .slide.cover, .slide.closing {{
          background: linear-gradient(135deg, var(--surface) 0%, var(--surface2) 100%);
          padding: 4em 2.6em;
        }}
        .slide.cover .frame, .slide.closing .frame {{
          position: absolute; inset: 1.2em; border: 1px solid var(--accent);
          opacity: 0.18; pointer-events: none; border-radius: 4px;
        }}
        .eyebrow {{ font-family: var(--font-mono); font-size: 0.78em;
          letter-spacing: 0.18em; color: var(--copper);
          text-transform: uppercase; display: block; margin-bottom: 0.6em; }}
        h1 {{ font-family: var(--font-display); font-size: 3.4em; line-height: 1.05;
          margin: 0 0 0.4em 0; color: var(--accent); font-weight: 400; }}
        h2 {{ font-family: var(--font-display); font-size: 2.2em; line-height: 1.1;
          margin: 0; color: var(--accent); font-weight: 400; }}
        h3 {{ font-family: var(--font-body); font-size: 0.92em;
          font-weight: 600; letter-spacing: 0.05em;
          text-transform: uppercase; color: var(--copper);
          margin: 0 0 0.6em 0; }}
        .slide-head {{ display: flex; align-items: baseline; gap: 1em;
          border-bottom: 1px solid var(--border);
          padding-bottom: 0.6em; margin-bottom: 1.2em; }}
        .slide-head .num {{ font-family: var(--font-mono);
          color: var(--copper); font-size: 0.85em; }}
        .lede {{ font-family: var(--font-display); font-size: 1.4em;
          font-style: italic; line-height: 1.35; color: var(--text-dim);
          max-width: 38em; margin: 0.4em 0 1.4em 0; }}
        .closing-title {{ font-size: 2.6em; }}
        .cover-meta {{ display: flex; gap: 2em; flex-wrap: wrap;
          font-family: var(--font-mono); font-size: 0.9em;
          color: var(--text-dim); margin-top: 1.4em; }}
        .cover-meta strong {{ color: var(--accent); }}
        .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 2.2em; }}
        .three-col {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 1.6em; }}
        ul {{ padding-left: 1.2em; margin: 0.4em 0; }}
        li {{ margin: 0.3em 0; }}
        code {{ font-family: var(--font-mono); background: var(--surface2);
          padding: 0.06em 0.35em; border-radius: 3px; font-size: 0.92em; }}
        table.kv {{ border-collapse: collapse; width: 100%;
          font-family: var(--font-mono); font-size: 0.85em; }}
        table.kv th, table.kv td {{ padding: 0.32em 0.7em; text-align: left;
          border-bottom: 1px solid var(--border); vertical-align: top; }}
        table.kv th {{ color: var(--text-dim); font-weight: 500; width: 38%; }}
        table.kv td {{ color: var(--text); }}
        .big-math {{ font-size: 1.4em; text-align: center; margin: 0.8em 0;
          padding: 0.6em; background: var(--surface2); border-radius: 4px; }}
        .caption {{ font-size: 0.93em; color: var(--text-dim);
          margin: 0.4em 0 1em 0; max-width: 50em; }}
        img.plot {{ display: block; width: 100%; max-width: 1080px;
          margin: 0.6em auto; border-radius: 4px;
          box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
        img.plot.small {{ max-width: 760px; }}
        @media print {{
          .slide {{ break-after: page; margin: 0; box-shadow: none; }}
        }}
      </style>
    </head>
    <body>
      <main>
        {slides_html}
      </main>
    </body>
    </html>
    """).strip()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("variant", help="e.g. spall_only_refined_v250")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    variant = args.variant
    kind = "spall" if "spall" in variant else "asb"
    info = DRIVER_INFO[kind]

    tel = json.loads((HERE / "results" / variant / "telemetry.json").read_text())
    cfg = _load_yaml(HERE / f"_{variant}.yaml")

    accent_hex = "#1e3a5f" if kind == "spall" else "#b5651d"
    png_dmg = _plot_damage_vs_stress(tel, accent_hex)
    png_plast = _plot_plasticity_and_heat(tel)
    png_dt = _plot_dt(tel)

    slides_html = _build_slides(variant, info, tel, cfg, png_dmg, png_plast, png_dt)
    out = args.out or (HERE / f"{variant}_deck.html")
    out.write_text(_build_html(variant, slides_html))
    print(f"Wrote {out}  ({out.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
