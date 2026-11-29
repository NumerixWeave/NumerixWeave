"""Build a self-contained tabbed HTML version of DOCS.md.

Embeds the slice PNGs as base64 data URIs from
``examples/damage_seeding/_slice_bundle.json`` so the output is a single
file with no external assets aside from the MathJax CDN script that
renders the equations.

Run from the repo root:

    uv run python docs/libs/tiprpo/damage_seeding/build_docs_html.py

Writes ``DOCS.html`` next to ``DOCS.md``.

The canonical, published rendering of this guide is the MkDocs page built from
``DOCS.md`` (see the tiprpo docs nav). This single-file HTML is an *optional*
offline export produced on demand; it is not tracked in git (like the rest of
the generated ``site/`` output), so regenerate it locally when you need it.
"""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent


def _img(b64: str, alt: str) -> str:
    return f'<img alt="{alt}" src="data:image/png;base64,{b64}">'


def main() -> Path:
    here = Path(__file__).resolve().parent
    # here = docs/libs/tiprpo/damage_seeding → parents[3] = repo root.
    repo_root = here.parents[3]
    bundle_path = repo_root / "examples" / "damage_seeding" / "_slice_bundle.json"
    bundle = json.loads(bundle_path.read_text())

    g1 = bundle["01_gaussian_blobs"]
    g2 = bundle["02_pf_czm_penny_crack"]
    g3 = bundle["03_pf_czm_curved_band"]

    tabs = [
        ("overview", "Overview"),
        ("equations", "Equations"),
        ("layout", "Module Layout"),
        ("entry", "Entry Points"),
        ("api", "Public Surface"),
        ("examples", "Examples"),
        ("ok-flag", "PF-CZM ok-Flag"),
    ]

    tabs_html = "\n".join(
        f'<button class="tab" data-target="{tid}">{label}</button>' for tid, label in tabs
    )

    # --- Tab bodies ---------------------------------------------------------

    overview = """
<h2>tiprpo.pre.damage_seeding</h2>
<p>Pre-seeding the phase-field damage variable \\(d(\\mathbf{x})\\) (a.k.a. \\(\\varphi\\))
before a simulation starts. Two seeding families are exposed:</p>
<ul>
  <li><strong>Gaussian blobs</strong> &mdash; Taichi GPU kernels that paint anisotropic
  Gaussian defects onto an unstructured node field. Ideal for stochastic defect
  populations (porosity, inclusions, distributed microcracks).</li>
  <li><strong>Analytic crack patterns + FFT PF-CZM equilibrium</strong> &mdash; closed-form
  3D damage shapes (penny crack, conic-capped cylinder, curved band on a ring)
  relaxed against the PF-CZM governing balance on a local FFT grid so the seeded
  field is statically admissible with the chosen constitutive model.</li>
</ul>
<p>The module is consumed by both <code>apps/tifem</code> and <code>apps/tifft</code>;
it has no dependencies on either app and lives in <code>tiprpo</code> (the workspace
pre/post library) to keep the dependency graph clean
(<code>INV-DG-1</code>).</p>

<h3>When to reach for which family</h3>
<table>
<thead><tr><th>Family</th><th>Backend</th><th>Output</th><th>Input field type</th></tr></thead>
<tbody>
<tr><td>Gaussian</td><td>Taichi GPU/CPU</td><td>mutates a <code>ti.field</code> in-place</td><td>unstructured nodes</td></tr>
<tr><td>PF-CZM</td><td>NumPy FFT (CPU)</td><td><code>d</code>, \\(H\\), \\(\\nabla d\\), \\(\\Delta d\\) at query points</td><td>(N,3) numpy array</td></tr>
</tbody>
</table>
"""

    equations = r"""
<h2>Equations</h2>

<h3>PF-CZM governing balance</h3>
<p><code>PFCZMSeederFFT</code> enforces the standard phase-field cohesive-zone-model
equilibrium equation in its strong form</p>
<p style="text-align:center">$$\nabla \!\cdot\! \mathbf{q}(d) + Q(d, H) = 0$$</p>
<p>with</p>
<p style="text-align:center">$$\mathbf{q}(d) = \frac{2\,\ell_0}{c_\alpha}\, G_f\, \nabla d
\qquad
Q(d,H) = -\omega'(d)\,H - \frac{G_f}{c_\alpha\,\ell_0}\,\alpha'(d)$$</p>
<p>so the <strong>residual functional</strong> evaluated on a seeded field
\(d_h(\mathbf{x})\) is</p>
<p style="text-align:center">$$\mathcal{R}(\mathbf{x}) \;=\;
\frac{2\,\ell_0}{c_\alpha}\, G_f\, \Delta d_h
\;-\; \omega'(d_h)\,H
\;-\; \frac{G_f}{c_\alpha\,\ell_0}\,\alpha'(d_h)$$</p>

<table>
<thead><tr><th>symbol</th><th>meaning</th></tr></thead>
<tbody>
<tr><td>\(\ell_0\)</td><td>phase-field regularisation length (m)</td></tr>
<tr><td>\(G_f\)</td><td>fracture energy density (J/m&sup2;)</td></tr>
<tr><td>\(f_t\)</td><td>tensile strength (Pa); sets the nucleation threshold \(Y_0 = f_t^2/(2 E_0)\)</td></tr>
<tr><td>\(E_0\)</td><td>virgin Young's modulus (Pa)</td></tr>
<tr><td>\(c_\alpha\)</td><td>normalisation constant (default \(\pi\) for the CZM choice)</td></tr>
<tr><td>\(\omega(d)\)</td><td>energetic degradation function &mdash; <code>omega_prime</code> is its derivative</td></tr>
<tr><td>\(\alpha(d)\)</td><td>geometric crack-density function &mdash; <code>alpha_prime</code> is its derivative</td></tr>
<tr><td>\(H\)</td><td>history-variable / driving force; inverted from the equation to satisfy \(\mathcal{R} = 0\)</td></tr>
</tbody>
</table>

<h3>Default degradation and crack-density choices (linear softening CZM)</h3>
<p style="text-align:center">$$\omega'(d) = -\,\frac{a_1 (1-d)}{D(d)^2},\qquad
D(d) = (1-d)^2 + a_1\, d\!\left(1 - \tfrac{d}{2}\right),\qquad
a_1 = \frac{4}{\pi}\,\frac{\ell_{ch}}{\ell_0},\qquad
\ell_{ch} = \frac{E_0\, G_f}{f_t^2}$$</p>

<p style="text-align:center">$$\alpha(d) = 2d - d^2 \;\Rightarrow\; \alpha'(d) = 2 - 2d$$</p>

<p>Both can be overridden via the <code>omega_prime</code> / <code>alpha_prime</code>
kwargs to <code>PFCZMSeederFFT.__init__</code>.</p>

<h3>History inversion</h3>
<p>Given a seeded damage profile \(d_h\) on the local FFT grid, the seeder
<strong>inverts the equilibrium</strong> for \(H\) pointwise. With
<code>use_laplacian_history=True</code>:</p>
<p style="text-align:center">$$H_{\text{raw}}(\mathbf{x}) =
\frac{(G_f/c_\alpha)\bigl[\alpha'(d_h)/\ell_0 - 2\,\ell_0\,\Delta d_h\bigr]}
     {\max\bigl(-\omega'(d_h),\, 10^{-30}\bigr)}$$</p>
<p>With <code>use_laplacian_history=False</code> the Laplacian term is dropped
(local Wu-style inversion):</p>
<p style="text-align:center">$$H_{\text{raw}}(\mathbf{x}) =
\frac{G_f}{c_\alpha\,\ell_0}\;\frac{\alpha'(d_h)}{-\omega'(d_h)}$$</p>

<p>The raw history is then clamped to enforce physics:</p>
<p style="text-align:center">$$H = \max(H_{\text{raw}},\, 0)\quad\text{and optionally}\quad H = \max(H,\, Y_0)$$</p>

<p>with \(Y_0 = f_t^2/(2 E_0)\) the <strong>nucleation threshold</strong>
(Wu's lower bound). A user-supplied <code>H_cap</code> additionally truncates
from above.</p>

<h3>FFT differentiation</h3>
<p>Gradients and Laplacian on the local grid are computed in the spectral
domain (periodic; the edge-band check guards against leakage):</p>
<p style="text-align:center">$$\widehat{\nabla d}_\xi = i\,\mathbf{k}_\xi\, \hat d(\mathbf{k}),
\qquad
\widehat{\Delta d}  = -\,|\mathbf{k}|^2\, \hat d(\mathbf{k})$$</p>
<p>with \(\mathbf{k}\) from <code>np.fft.fftfreq(N, d=h) * 2&pi;</code>.</p>

<h3>Analytic damage profiles</h3>
<p><code>damage_profile(dist, ell0, kind)</code> maps a signed-distance field to
damage:</p>
<p style="text-align:center">$$\text{profile}(r;\ell_0) =
\begin{cases}
\exp\!\bigl(-(r/\ell_0)^2\bigr) & \text{``gaussian''}\\
\exp\!\bigl(-|r/\ell_0|\bigr)   & \text{``exp''}\\
1 - \tanh(|r|/\ell_0) & \text{``tanh''}
\end{cases}$$</p>
<p>with an underflow clamp at \(-700\) in the exponent.</p>

<h3>Pattern distance fields</h3>
<p><strong>Penny-shaped crack</strong> (disc of radius \(R\) in the plane through
<code>center</code> with normal \(\hat{\mathbf{n}}\)). Local cylindrical
coordinates \((\rho, z)\) aligned with the normal:</p>
<p style="text-align:center">$$\mathrm{dist}(\mathbf{x}) =
\sqrt{z^2 + \mathrm{dr}(\rho)^2},
\qquad
\mathrm{dr}(\rho) = \tfrac{1}{2}\bigl[(\rho - R) + \sqrt{(\rho-R)^2 + \epsilon^2}\bigr]$$</p>
<p>with \(\epsilon = 0.2\,\ell_0\) by default.</p>

<p><strong>Cylindrical crack with conic faces</strong> (axis
\(\hat{\mathbf{a}}\) through <code>center</code>, total length \(L\), conic
taper \(\ell_c\)):</p>
<p style="text-align:center">$$R_{\text{eff}}(a) =
\begin{cases}
R                          & a \le L/2 - \ell_c \\
R\,(L/2 - a)/\ell_c        & L/2 - \ell_c < a < L/2 \\
0                          & a \ge L/2
\end{cases}$$</p>
<p style="text-align:center">$$\mathrm{dist}(\mathbf{x}) = \sqrt{(\rho - R_{\text{eff}}(a))^2 + \max(a - L/2,\,0)^2}$$</p>

<p><strong>Curved band on a ring</strong> (ring radius \(R\) in the plane
through <code>center</code> with normal \(\hat{\mathbf{n}}\), anisotropic
thicknesses \(t_x, t_y, t_z\)). In local ring coordinates:</p>
<p style="text-align:center">$$\Delta r = \rho - R,\qquad
s_\tau = R\,\text{wrap}_{[-\pi,\pi]}(\theta - \theta_0)$$</p>
<p style="text-align:center">$$q = \Bigl(\frac{\Delta r}{t_x/2}\Bigr)^2
  + \Bigl(\frac{s_\tau}{t_y/2}\Bigr)^2
  + \Bigl(\frac{z}{t_z/2}\Bigr)^2,
\qquad
\mathrm{dist}_{\text{eff}} = \sqrt{q}\,\ell_0$$</p>
<p>setting \(t_y\) small &rarr; tangentially-localised arc, \(t_y \to \infty\)
&rarr; full ring.</p>

<h3>Gaussian-blob decay (Taichi)</h3>
<p>With \(\boldsymbol\delta = \mathbf{p}_1 - \mathbf{p}_0\), a single blob is an
anisotropic Gaussian blended with a flat-top window:</p>
<p style="text-align:center">$$g(\boldsymbol\delta) =
\exp\!\Bigl(-\sum_{i=1}^{3}(\delta_i/\sigma_i)^2\Bigr)$$</p>
<p style="text-align:center">$$w(\boldsymbol\delta) =
\frac{1}{1 + \exp\!\bigl(s\,(\hat r_c - 1)\bigr)},
\qquad
\hat r_c = \sqrt{\sum_{i=1}^{3}(\delta_i/c_i)^2}$$</p>
<p style="text-align:center">$$f(\boldsymbol\delta) = w(\boldsymbol\delta) + \bigl(1 - w(\boldsymbol\delta)\bigr)\,g(\boldsymbol\delta)$$</p>
<p>so inside the cutoff radii damage is \(\approx 1\) (flat top), beyond
that it decays as a Gaussian with scales \(\sigma_i\). Many blobs are
summed via atomic adds. A <code>UniformNodeGrid</code> bucket grid lets each blob touch
only the cells whose extent overlaps
\(\pm(c_i + \sigma_i\sqrt{-\ln\tau})\) where \(\tau\) is
<code>gaussian_threshold</code>.</p>
"""

    layout = """
<h2>Module Layout</h2>
<pre><code>tiprpo.pre.damage_seeding/
&#9500;&#9472;&#9472; __init__.py           # public surface &mdash; re-exports everything below
&#9500;&#9472;&#9472; patterns.py           # DamagePattern / DamagePatterns3D / damage_profile
&#9500;&#9472;&#9472; pf_czm.py             # PFCZMSeederFFT (FFT equilibrium solver)
&#9500;&#9472;&#9472; pattern_seeder.py     # PF_PatternSeeder (glue layer with run_penny/etc.)
&#9492;&#9472;&#9472; gaussian.py           # DamageSeeder (Taichi GPU Gaussian-blob seeder)
                          # + UniformNodeGrid + Poisson-disk samplers
</code></pre>

<h3>Dependency invariants</h3>
<ul>
<li><strong>INV-DG-1</strong> &mdash; <code>tiprpo</code> is a pure leaf library; no app
imports. Apps (<code>tifem</code>, <code>tifft</code>) consume this module via
<code>from tiprpo.pre.damage_seeding import ...</code>.</li>
<li>Runtime deps: <code>numpy</code>, <code>scipy</code>, <code>taichi</code>, <code>plotly</code>
(for the FFT seeder&apos;s built-in diagnostic plots) &mdash; all already declared in
<code>libs/tiprpo/pyproject.toml</code>.</li>
<li>Internal subpackage layout follows the same convention as
<code>tiprpo.pre.microstructure</code> &mdash; snake_case files, a flat public surface
exported by <code>__init__.py</code>.</li>
</ul>
"""

    entry = """
<h2>Entry Points and Branching</h2>

<h3>At a glance</h3>
<table>
<thead><tr><th>Entry point</th><th>Returns</th><th>Branches on</th></tr></thead>
<tbody>
<tr><td><code>seed_damage_with_gaussians(position, damage, params_np, &hellip;)</code></td>
    <td><code>(seeder, grid)</code> &mdash; mutates <code>damage</code> in place</td>
    <td><code>params_np.shape[0]</code> (number of blobs)</td></tr>
<tr><td><code>DamageSeeder(&hellip;).accumulate_all()</code></td>
    <td>mutates <code>damage</code></td>
    <td>per-blob cutoff vs Gaussian extent (cell-AABB visit list)</td></tr>
<tr><td><code>DamagePatterns3D.penny_shaped_crack(&hellip;)</code></td>
    <td><code>DamagePattern</code></td>
    <td><code>profile</code> &isin; {gaussian, exp, tanh}</td></tr>
<tr><td><code>DamagePatterns3D.cylindrical_crack_with_conic_faces(&hellip;)</code></td>
    <td><code>DamagePattern</code></td>
    <td><code>cone_length == 0</code> (cylinder) vs &gt; 0 (conic taper)</td></tr>
<tr><td><code>DamagePatterns3D.curved_band_ring(&hellip;)</code></td>
    <td><code>DamagePattern</code></td>
    <td><code>use_anisotropic_metric</code> (arc band vs full ring)</td></tr>
<tr><td><code>PFCZMSeederFFT.run(&hellip;)</code></td>
    <td><code>PFCZMSeedingResult</code></td>
    <td><code>method</code> &isin; {callable, taylor}, <code>use_laplacian_history</code>, <code>enforce_Y0</code>, <code>relax_d</code></td></tr>
<tr><td><code>PF_PatternSeeder.run_pattern(&hellip;)</code></td>
    <td><code>PatternRunResult</code></td>
    <td>takes any <code>DamagePattern</code></td></tr>
<tr><td><code>PF_PatternSeeder.run_penny / run_cylinder_conic / run_curved_band</code></td>
    <td><code>PatternRunResult</code></td>
    <td>calls the appropriate pattern factory then <code>run_pattern</code></td></tr>
</tbody>
</table>

<h3>PF-CZM seeder control flow</h3>
<pre><code>PFCZMSeederFFT.run(d0, xyz, Npoints, &hellip;)
&#9500;&#9472;&#9472; _make_grid           # local FFT grid centred on xyz, size grid_size, spacing h
&#9500;&#9472;&#9472; gen_dspread          # generate d on grid
&#9474;   &#9500;&#9472;&#9472; method='callable' &rarr; d_func(grid_points)
&#9474;   &#9492;&#9472;&#9472; method='taylor'   &rarr; d0 + grad_func(xyz)&middot;(grid_points - xyz)
&#9500;&#9472;&#9472; _check_edges         # max(d) in (edge_band_factor * ell0)-thick boundary band &le; edge_tol?
&#9500;&#9472;&#9472; _fft_grad_and_lap    # spectral &nabla;d and &Delta;d
&#9500;&#9472;&#9472; _compute_history     # H_raw from equation, then clamp to [0, Y0 or 0]
&#9500;&#9472;&#9472; if relax_d:          # optional micro-relaxation against PF-CZM balance
&#9474;     for outer in range(relax_outer):
&#9474;         recompute H from d
&#9474;         _relax_d_with_fft_seed_limited(&hellip;)   # forbids growth, keeps core
&#9474;         if res_inf &le; relax_tol: break
&#9500;&#9472;&#9472; _residual_grid       # raw and clamped residuals
&#9500;&#9472;&#9472; _evaluate_seed_quality  # p99 + frac_need_clamp metrics
&#9500;&#9472;&#9472; _trilinear_interpolate  # d, H, &nabla;d, &Delta;d, residual at Npoints
&#9492;&#9472;&#9472; assemble PFCZMSeedingResult
</code></pre>

<h3>Switches the user controls</h3>
<ul>
<li><code>method='callable'</code> (default) &mdash; requires
<code>d_func(points) -&gt; (N,)</code>, a unit-peak shape; the seeded field is
<code>d0 * d_func</code>, so its peak is <code>d0</code>. Use this with any pattern from
<code>DamagePatterns3D</code>.</li>
<li><code>method='taylor'</code> &mdash; first-order Taylor expansion around
<code>xyz</code> from a gradient callable. Convenient when only the slope at
the seed point is known.</li>
<li><code>use_laplacian_history=False</code> drops the \\(\\Delta d\\) term from
the history inversion (Wu-style local closed form). Faster but less
consistent for sharp seeds.</li>
<li><code>enforce_Y0=True</code> (default) clamps \\(H \\ge Y_0\\), which prevents
an FE consumer from healing the seed in step 0. Set
<code>enforce_Y0_during_seed=True</code> to apply the same clamp during the
micro-relaxation loop.</li>
<li><code>relax_d=True</code> runs the (slow) outer/inner relaxation that adjusts
\\(d\\) to drive the PF-CZM residual to <code>relax_tol</code>. Default
<code>False</code> &mdash; the cheap interpolation + history inversion is usually
sufficient.</li>
<li><code>edge_band_factor</code>, <code>edge_tol</code> &mdash; defines the boundary
band the seeder checks for leakage; the <code>ok=False</code> &quot;Edge check
failed&quot; message is raised if the analytic profile decays too slowly relative
to the grid extent.</li>
</ul>

<h3>Gaussian-blob control flow</h3>
<pre><code>seed_damage_with_gaussians(position, damage, params_np, grid_cell_size, &hellip;)
&#9500;&#9472;&#9472; UniformNodeGrid(position, cell_size, pad)
&#9474;   &#9500;&#9472;&#9472; position.to_numpy()                # host: cell bucketing
&#9474;   &#9500;&#9472;&#9472; counting sort by linear cell index
&#9474;   &#9492;&#9472;&#9472; upload cell_start / node_ids to ti.field
&#9500;&#9472;&#9472; DamageSeeder(position, damage, grid, max_K=params_np.shape[0])
&#9500;&#9472;&#9472; seeder.load_gaussians(params_np)        # from_numpy of params (one-time)
&#9492;&#9472;&#9472; seeder.accumulate_all()                 # GPU kernel &mdash; no host sync
</code></pre>
<p><code>accumulate_all</code> is the <em>only</em> hot-path kernel; audited
against Issue #48 (no host-device sync). The bucket grid lets each blob
visit only the cells whose AABB overlaps its effective extent
\\(c_i + s_\\sigma\\,\\sigma_i\\), where \\(s_\\sigma = \\sqrt{-\\ln \\tau}\\) is set
once from <code>gaussian_threshold</code>.</p>
"""

    api = """
<h2>Public Surface</h2>
<pre><code>from tiprpo.pre.damage_seeding import (
    # Analytic shapes
    DamagePattern, DamagePatterns3D, damage_profile,
    # PF-CZM FFT equilibrium seeder
    PFCZMSeederFFT, PFCZMSeedingResult,
    # Pattern &rarr; FFT glue
    PF_PatternSeeder, PatternRunResult,
    # Gaussian-blob (Taichi)
    DamageSeeder, UniformNodeGrid, seed_damage_with_gaussians,
    # Stochastic centre samplers
    poisson_disk_3d, draw_gaussians_with_poisson,
)
</code></pre>

<table>
<thead><tr><th>Name</th><th>Where</th><th>Purpose</th></tr></thead>
<tbody>
<tr><td><code>DamagePattern</code></td><td><code>patterns</code></td>
    <td>container <code>(name, eval, grad)</code> for an analytic profile</td></tr>
<tr><td><code>DamagePatterns3D</code></td><td><code>patterns</code></td>
    <td>factory for the three built-in shapes</td></tr>
<tr><td><code>damage_profile</code></td><td><code>patterns</code></td>
    <td><code>dist -&gt; d</code> mapping (<code>gaussian</code> / <code>exp</code> / <code>tanh</code>)</td></tr>
<tr><td><code>PFCZMSeederFFT</code></td><td><code>pf_czm</code></td>
    <td>the FFT equilibrium solver</td></tr>
<tr><td><code>PFCZMSeedingResult</code></td><td><code>pf_czm</code></td>
    <td>dataclass with <code>d_points</code>, <code>H_points</code>, residuals, flags</td></tr>
<tr><td><code>PF_PatternSeeder</code></td><td><code>pattern_seeder</code></td>
    <td>glue with <code>run_penny</code> / <code>run_cylinder_conic</code> / <code>run_curved_band</code></td></tr>
<tr><td><code>PatternRunResult</code></td><td><code>pattern_seeder</code></td>
    <td><code>(pattern_name, result: PFCZMSeedingResult)</code></td></tr>
<tr><td><code>DamageSeeder</code></td><td><code>gaussian</code></td>
    <td>Taichi Gaussian-blob seeder</td></tr>
<tr><td><code>UniformNodeGrid</code></td><td><code>gaussian</code></td>
    <td>bucket grid acceleration structure</td></tr>
<tr><td><code>seed_damage_with_gaussians</code></td><td><code>gaussian</code></td>
    <td>one-shot: grid + load + accumulate</td></tr>
<tr><td><code>poisson_disk_3d</code></td><td><code>gaussian</code></td>
    <td>Bridson sampler</td></tr>
<tr><td><code>draw_gaussians_with_poisson</code></td><td><code>gaussian</code></td>
    <td>Poisson centres + uniform-randomly-drawn parameters</td></tr>
</tbody>
</table>

<h3>PFCZMSeedingResult fields</h3>
<table>
<thead><tr><th>field</th><th>shape / type</th><th>meaning</th></tr></thead>
<tbody>
<tr><td><code>d_points</code></td><td>(N,) float</td><td>damage at the requested query points</td></tr>
<tr><td><code>H_points</code></td><td>(N,) float</td><td>clamped history (with \\(\\ge 0\\) and optional \\(\\ge Y_0\\) floors)</td></tr>
<tr><td><code>H_seed_floor_points</code></td><td>(N,) float</td><td>seed-support-only history floor &mdash; hand this to FEM to prevent healing</td></tr>
<tr><td><code>grad_d_points</code></td><td>(N,3) float</td><td>FFT-derived gradient at the query points</td></tr>
<tr><td><code>lap_d_points</code></td><td>(N,) float</td><td>FFT-derived Laplacian at the query points</td></tr>
<tr><td><code>residual_inf_grid_raw</code></td><td>float</td><td>\\(L^\\infty\\) of the residual with raw \\(H\\) on the local grid</td></tr>
<tr><td><code>residual_inf_grid_clamped</code></td><td>float</td><td>\\(L^\\infty\\) of the residual with clamped \\(H\\) on the local grid</td></tr>
<tr><td><code>residual_inf_points_raw</code> / <code>residual_inf_points_clamped</code></td><td>float</td><td>same, but interpolated to query points</td></tr>
<tr><td><code>seed_p99_residual_raw</code> / <code>seed_p99_residual_clamped</code></td><td>float</td><td>p99 over the seeded support (\\(d \\ge d_{\\text{active}}\\))</td></tr>
<tr><td><code>seed_frac_need_clamp</code></td><td>float</td><td>fraction of seeded voxels that needed the \\(H\\)-floor (raw was negative or below \\(Y_0\\))</td></tr>
<tr><td><code>frac_H_negative_raw_grid</code> / <code>frac_H_at_floor_grid</code></td><td>float</td><td>diagnostic counts</td></tr>
<tr><td><code>ok</code></td><td>bool</td><td>edge check passed AND quality metrics passed</td></tr>
<tr><td><code>message</code></td><td>str</td><td>human-readable summary of <code>ok</code> conditions</td></tr>
</tbody>
</table>
"""

    examples = f"""
<h2>Examples</h2>
<p>All three runnable examples live under
<code>examples/damage_seeding/</code>. Each writes a <code>damage.vti</code>
that can be opened in ParaView; the slice plots shown below are produced
by <code>examples/damage_seeding/_visualize.py</code>.</p>

<h3>Example 1 &mdash; Gaussian blobs (stochastic defects)</h3>
<p><code>examples/damage_seeding/01_gaussian_blobs/run.py</code> seeds a
regular 64&sup3; node lattice with 40 anisotropic Gaussian defects whose
centres come from a Poisson-disk sample.</p>
<pre><code>import taichi as ti, numpy as np
from tiprpo.pre.damage_seeding import (
    draw_gaussians_with_poisson, seed_damage_with_gaussians,
)

ti.init(arch=ti.cpu)
nx = ny = nz = 64;  h = 1.0
position = ti.Vector.field(3, dtype=ti.f32, shape=nx*ny*nz)
damage   = ti.field(dtype=ti.f32, shape=nx*ny*nz)
# ... fill `position` with regular grid coords ...

params = draw_gaussians_with_poisson(
    K=40,
    min_corner=np.array([4*h, 4*h, 4*h], dtype=np.float32),
    max_corner=np.array([(nx-4)*h, (ny-4)*h, (nz-4)*h], dtype=np.float32),
    min_distance=6.0*h,
    ranges={{
        "cx": (2*h, 4*h), "cy": (2*h, 4*h), "cz": (2*h, 4*h),
        "dx": (1.5*h, 3.5*h), "dy": (1.5*h, 3.5*h), "dz": (1.5*h, 3.5*h),
        "steepness": (12.0, 18.0),
    }},
    seed=2025,
)

seed_damage_with_gaussians(
    position=position, damage=damage,
    params_np=params, grid_cell_size=4.0*h,
    default_steepness=15.0, gaussian_threshold=1e-4, pad=2.0*h,
)
</code></pre>

<table>
<thead><tr><th>max(d)</th><th>frac d&gt;0.1</th><th>frac d&gt;0.5</th><th>grid</th></tr></thead>
<tbody>
<tr><td>{g1["max_damage"]:.3f}</td><td>{g1["frac_gt_0p1"]:.4f}</td><td>{g1["frac_gt_0p5"]:.4f}</td><td>63&sup3; cells</td></tr>
</tbody>
</table>

<p>Max-intensity projections (xy, xz, yz) of the seeded damage:</p>
{_img(g1["png_b64"], "Gaussian blobs slices")}

<h3>Example 2 &mdash; PF-CZM penny crack</h3>
<p><code>examples/damage_seeding/02_pf_czm_penny_crack/run.py</code> plants a
disc of radius \\(6\\ell_0\\) in the \\(z = z_c\\) plane, relaxed against the
PF-CZM balance on a 96&sup3; local FFT grid.</p>
<pre><code>import numpy as np
from tiprpo.pre.damage_seeding import PF_PatternSeeder, PFCZMSeederFFT

ell0 = 0.5e-3;  Gf = 100.0;  ft = 3.0e6;  E0 = 30.0e9
seeder = PFCZMSeederFFT(ell0=ell0, Gf=Gf, ft=ft, E0=E0)
pat    = PF_PatternSeeder(seeder)

grid_size = (96, 96, 96);  spacing = ell0 / 3.0
centre = np.array(grid_size, dtype=float) * spacing * 0.5

xs = (np.arange(grid_size[0]) + 0.5) * spacing
ys = (np.arange(grid_size[1]) + 0.5) * spacing
zs = (np.arange(grid_size[2]) + 0.5) * spacing
X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
Npoints = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

out = pat.run_penny(
    d0=0.98, xyz=centre, Npoints=Npoints,
    center=centre, normal=[0.0, 0.0, 1.0],
    radius=6.0*ell0, ell0=ell0, profile="gaussian",
    grid_size=grid_size, spacing=spacing,
    residual_tol=1e-4, use_laplacian_history=True,
)
d = out.result.d_points.reshape(grid_size)   # damage field
H = out.result.H_points.reshape(grid_size)   # history floor
</code></pre>

<table>
<thead><tr><th>max(d)</th><th>frac d&gt;0.5</th><th>grid</th></tr></thead>
<tbody>
<tr><td>{g2["max_damage"]:.3f}</td><td>{g2["frac_gt_0p5"]:.4f}</td><td>96&sup3; cells</td></tr>
</tbody>
</table>

<p>Three orthogonal mid-slices through the seeded damage field. The
<code>xy</code> plane (<code>z = mid</code>) shows the disc; the <code>xz</code>
and <code>yz</code> planes show the \\(\\ell_0\\)-thick smeared region:</p>
{_img(g2["png_b64"], "Penny crack slices")}

<h3>Example 3 &mdash; PF-CZM curved band (full ring)</h3>
<p><code>examples/damage_seeding/03_pf_czm_curved_band/run.py</code> plants a
circumferential surface defect at ring radius \\(10\\ell_0\\) with
\\(t_y = 10^3\\,\\ell_0\\) to recover the <strong>full ring</strong> mode.</p>
<pre><code>out = pat.run_curved_band(
    d0=0.99, xyz=centre, Npoints=Npoints,
    center=centre, normal=[0.0, 0.0, 1.0],
    radius=10.0*ell0,
    tx=1.5*ell0,     # in-plane radial thickness
    ty=1.0e3*ell0,   # tangential thickness &rarr; full ring (set small for arc)
    tz=ell0,         # out-of-plane thickness
    ell0=ell0, profile="gaussian",
    grid_size=(96, 96, 64), spacing=ell0/3.0,
    residual_tol=1e-4, use_laplacian_history=True,
)
</code></pre>

<table>
<thead><tr><th>max(d)</th><th>frac d&gt;0.5</th><th>grid</th><th>ring mode</th></tr></thead>
<tbody>
<tr><td>{g3["max_damage"]:.3f}</td><td>{g3["frac_gt_0p5"]:.4f}</td><td>96 &times; 96 &times; 64</td><td>full ring</td></tr>
</tbody>
</table>

<p>The <code>xy</code> slice shows the closed ring at \\(\\rho = R\\); the
<code>xz</code> and <code>yz</code> slices intersect the ring at two points each,
showing the \\(\\ell_0\\)-thick out-of-plane decay:</p>
{_img(g3["png_b64"], "Curved band slices")}
"""

    ok_flag = """
<h2>Interpreting the PF-CZM <code>ok</code> flag</h2>
<p><code>PFCZMSeederFFT.run</code> returns <code>ok = False</code> when <em>any</em> of
these is true:</p>
<ol>
<li><strong>Edge leakage</strong> &mdash; <code>max(d)</code> inside an
<code>edge_band_factor * ell0</code>-thick boundary band exceeds <code>edge_tol</code>.
Fix by enlarging the local grid or shrinking the seed.</li>
<li><strong>Residual quality fails</strong> &mdash; measured as
<code>p99(|residual|) &le; 10 * residual_tol</code> on the seeded support
<code>d &ge; d_active</code>.</li>
<li><strong>Excess clamping</strong> &mdash; <code>frac_need_clamp &gt; 1e-3</code>,
i.e. more than 0.1% of seeded voxels had \\(H_{\\text{raw}} &lt; 0\\) (or
\\(&lt; Y_0\\)) and needed the physical floor.</li>
</ol>

<p>The emitted damage field is <em>still usable</em> even when
<code>ok=False</code>; the flag is a quality signal. For production use, accept
on <code>p99</code> and <code>frac_need_clamp</code>, <em>not</em> on the raw
<code>inf</code>-norm (which is typically dominated by a single rim voxel at
the active-set boundary). Always hand the FE consumer the
<code>H_seed_floor_points</code> array to prevent the seed from healing
in step 0.</p>

<h3>Suggested acceptance recipe</h3>
<pre><code>res = pat.run_penny(&hellip;).result
accept = (
    res.seed_p99_residual_clamped &lt;= 10.0 * residual_tol
    and res.seed_frac_need_clamp &lt;= 1e-3
)
if not accept:
    # try larger grid_size, finer spacing, or a different profile/d0
    &hellip;
# pass d_points, H_seed_floor_points to the consuming simulator
</code></pre>

<h3>Where to go next</h3>
<ul>
<li><strong>Consumer wiring (tifem)</strong> &mdash; plumbing for a
<code>physics.damage.initial_damage</code> config block that selects between
<code>{gaussian, pattern, fft}</code> types and dispatches to this module.</li>
<li><strong>Consumer wiring (tifft)</strong> &mdash; voxel-mask ingest will be
the natural extension; an NPZ written by the Gaussian-blob example is
already in the right shape.</li>
<li><strong>PFAT models</strong> &mdash;
<code>pattern_seeder.PF_PatternSeeder</code> includes TYPE_CHECKING-guarded
stubs for <code>PFAT1SeederFFT</code> / <code>PFAT2SeederFFT</code> variants;
those alternate degradation functions can be dropped into
<code>PFCZMSeederFFT</code> by overriding <code>omega_prime</code> /
<code>alpha_prime</code>.</li>
</ul>
"""

    tab_bodies = {
        "overview": overview,
        "equations": equations,
        "layout": layout,
        "entry": entry,
        "api": api,
        "examples": examples,
        "ok-flag": ok_flag,
    }

    panels_html = "\n".join(
        f'<section class="panel" id="panel-{tid}">{body}</section>'
        for tid, body in tab_bodies.items()
    )

    css = dedent(
        """
        :root {
          --fg:        #1a1a1a;
          --muted:     #555;
          --bg:        #fbfbfd;
          --panel-bg:  #ffffff;
          --accent:    #1b6cb6;
          --accent-bg: #e8f1fa;
          --border:    #d6d9df;
          --code-bg:   #f4f5f9;
          --shadow:    0 1px 3px rgba(0,0,0,.06), 0 0 0 1px rgba(0,0,0,.04);
        }
        html { box-sizing: border-box; }
        *, *:before, *:after { box-sizing: inherit; }
        body {
          margin: 0;
          font-family: -apple-system, "Segoe UI", system-ui, sans-serif;
          color: var(--fg);
          background: var(--bg);
          line-height: 1.55;
          font-size: 15.5px;
        }
        header {
          padding: 22px 28px 12px;
          border-bottom: 1px solid var(--border);
          background: var(--panel-bg);
        }
        header h1 { margin: 0; font-size: 22px; }
        header p.lead { margin: 6px 0 0; color: var(--muted); font-size: 14px; }
        .tabs {
          display: flex;
          flex-wrap: wrap;
          gap: 4px;
          padding: 12px 28px 0;
          background: var(--panel-bg);
          border-bottom: 1px solid var(--border);
          position: sticky;
          top: 0;
          z-index: 10;
        }
        .tab {
          appearance: none;
          background: transparent;
          border: 1px solid transparent;
          border-bottom: none;
          padding: 8px 14px;
          font-size: 14px;
          color: var(--muted);
          cursor: pointer;
          border-radius: 6px 6px 0 0;
          font-family: inherit;
        }
        .tab:hover { color: var(--fg); background: var(--accent-bg); }
        .tab.active {
          color: var(--accent);
          background: var(--bg);
          border-color: var(--border);
          border-bottom: 1px solid var(--bg);
          margin-bottom: -1px;
          font-weight: 600;
        }
        .container {
          max-width: 1080px;
          margin: 0 auto;
          padding: 24px 28px 80px;
        }
        .panel {
          display: none;
          background: var(--panel-bg);
          border: 1px solid var(--border);
          border-radius: 8px;
          padding: 26px 30px;
          box-shadow: var(--shadow);
        }
        .panel.active { display: block; }
        h2 { margin-top: 0; font-size: 20px; }
        h3 { margin-top: 1.6em; font-size: 16px; }
        p { margin: 0.6em 0; }
        code {
          background: var(--code-bg);
          padding: 1px 5px;
          border-radius: 3px;
          font-size: 0.92em;
          font-family: "SF Mono", "Menlo", "Consolas", monospace;
        }
        pre {
          background: var(--code-bg);
          padding: 12px 14px;
          border-radius: 6px;
          overflow-x: auto;
          font-size: 13.5px;
          line-height: 1.5;
          border: 1px solid var(--border);
        }
        pre code { background: transparent; padding: 0; font-size: inherit; }
        table {
          border-collapse: collapse;
          margin: 12px 0;
          font-size: 14px;
        }
        th, td {
          border: 1px solid var(--border);
          padding: 6px 10px;
          text-align: left;
          vertical-align: top;
        }
        th { background: var(--accent-bg); font-weight: 600; }
        img { max-width: 100%; height: auto; border-radius: 4px; }
        ul, ol { margin: 0.6em 0; padding-left: 22px; }
        li { margin: 0.2em 0; }
        footer {
          color: var(--muted);
          font-size: 13px;
          text-align: center;
          padding: 16px;
        }
        """
    ).strip()

    mathjax = dedent(
        """
        <script>
        window.MathJax = {
          tex: {
            inlineMath: [['\\\\(', '\\\\)'], ['$', '$']],
            displayMath: [['\\\\[', '\\\\]'], ['$$', '$$']],
            processEscapes: true
          },
          svg: { fontCache: 'global' }
        };
        </script>
        <script id="MathJax-script" async
          src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
        """
    ).strip()

    js = dedent(
        """
        document.addEventListener('DOMContentLoaded', () => {
          const tabs = document.querySelectorAll('.tab');
          const panels = document.querySelectorAll('.panel');
          function activate(target) {
            tabs.forEach(t => t.classList.toggle('active', t.dataset.target === target));
            panels.forEach(p => p.classList.toggle('active', p.id === 'panel-' + target));
            if (window.MathJax && window.MathJax.typesetPromise) {
              window.MathJax.typesetPromise();
            }
            history.replaceState(null, '', '#' + target);
          }
          tabs.forEach(t => t.addEventListener('click', () => activate(t.dataset.target)));
          const initial = (location.hash || '#overview').slice(1);
          activate(document.getElementById('panel-' + initial) ? initial : 'overview');
        });
        """
    ).strip()

    html = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "  <title>tiprpo.pre.damage_seeding &mdash; documentation</title>\n"
        f"  <style>{css}</style>\n"
        f"  {mathjax}\n"
        "</head>\n"
        "<body>\n"
        "  <header>\n"
        "    <h1>tiprpo.pre.damage_seeding</h1>\n"
        '    <p class="lead">Pre-seeding the phase-field damage variable for '
        "fracture simulations &mdash; Gaussian-blob (Taichi) and PF-CZM "
        "FFT-equilibrium families. Module reference.</p>\n"
        "  </header>\n"
        f'  <nav class="tabs">\n{tabs_html}\n  </nav>\n'
        f'  <main class="container">\n{panels_html}\n  </main>\n'
        "  <footer>Source: <code>libs/tiprpo/src/tiprpo/pre/damage_seeding/</code></footer>\n"
        f"  <script>{js}</script>\n"
        "</body>\n"
        "</html>\n"
    )

    out_path = here / "DOCS.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"wrote {out_path}  ({len(html) / 1024:.1f} KB)")
    return out_path


if __name__ == "__main__":
    main()
