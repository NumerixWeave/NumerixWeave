#!/usr/bin/env python3
"""
verify_dump.py — green-light gate for the demo_RMT explicit runs.
==================================================================
Adapted from the user's upstream verify_dump.py to consume the actual
demo_RMT element_dump layout:

* dump is a *folder* per step (step_NNNNNNNN/) containing F.npy, PK2.npy,
  C_PK2.npy plus a meta.npz, NOT a single .npz snapshot;
* tensor fields are stored per (element, GP), i.e. F has shape
  (Nelem, nGP, 3, 3), PK2 (Nelem, nGP, 3, 3), C_PK2 (Nelem, nGP, 6, 6);
* C_PK2 is in TENSORIAL Voigt (no engineering factor of 2), index order
  [xx, yy, zz, xy, xz, yz] (confirmed by the dump manifest); the material-
  frame push-back computes C_IJKL = J * Finv_Ii Finv_Jj c_ijkl Finv_Kk
  Finv_Ll, so this IS dS/dE (no factor-of-2 vs dS/dC fix needed);
* optional state fields (T, edot, peeq) live in the matching VTU step
  folder (step_NNNNNN/, six-digit padding) as <field>.bin per the
  fast-dump format documented in the run's manifest.json.

The script's checks (S symmetric, C minor symmetries, det F > 0, acoustic
tensor build, mu* margin scan) are unchanged from the upstream verifier.

USAGE
-----
    uv run python verify_dump.py results/adiabatic_75k_80us/element_dumps/step_00011080
    uv run python verify_dump.py results/adiabatic_75k_80us/element_dumps/step_00011080 \
                                 --dirs 600

The script accepts either a single element_dump step folder or, if the
upstream single-snapshot .npz form ever appears, a single .npz file (it
auto-detects via os.path.isdir).

WHAT "PASS" MEANS
    - shapes parse; S symmetric; C has minor symmetries on (N,L) and (M,J);
      det F > 0 across the sampled points;
    - acoustic tensor builds; mu* is finite.
    A pass means the pipeline can consume the data. mu* <= 0 somewhere is
    NOT a failure -- it means that point has reached loss of ellipticity
    (localization), which is expected post-localization; the script
    reports where.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

# ---- import the verified acoustic-tensor machinery from the package ----
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    from rmt_loc.acoustic import acoustic_tensor, critical_margin  # type: ignore
except Exception:
    # fallback: inline the verified pull-back so this script is self-contained
    def acoustic_tensor(n, C, F, S):
        n = np.asarray(n, float)
        G = np.einsum("j,mjnl,l->mn", n, C, n)
        A = F @ G @ F.T + (n @ S @ n) * np.eye(3)
        return 0.5 * (A + A.T)

    def _fib_sphere(m=600):
        i = np.arange(m)
        phi = np.pi * (3 - np.sqrt(5))
        y = 1 - 2 * (i + 0.5) / m
        r = np.sqrt(np.clip(1 - y * y, 0, 1))
        th = phi * i
        return np.c_[r * np.cos(th), y, r * np.sin(th)]

    def critical_margin(C, F, S, m=600, refine=True):
        best = np.inf
        nb = None
        for n in _fib_sphere(m):
            lam = np.linalg.eigvalsh(acoustic_tensor(n, C, F, S))[0]
            if lam < best:
                best = lam
                nb = n
        return best, nb, None, None


# ---------------------------------------------------------------------------
# demo_RMT-specific adapter
# ---------------------------------------------------------------------------
# tifem element_dump stores C_PK2 in tensorial Voigt with this index order
# (manifest.json -> voigt_order). NB: this is NOT the Abaqus convention
# [11,22,33,12,13,23]; tifem uses [xx,yy,zz,xy,xz,yz].
_VOIGT_TO_IJ = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


def expand_voigt_6x6_to_full(C66: np.ndarray) -> np.ndarray:
    """(N, 6, 6) tensorial-Voigt -> (N, 3, 3, 3, 3) full tensor.

    tensorial Voigt: no factor-of-2 on storage (the metric diag(1,1,1,2,2,2)
    is applied at contraction time in tifem; for the full-tensor
    representation we just broadcast each scalar to all 4 minor-symmetric
    index permutations).
    """
    if C66.ndim != 3 or C66.shape[1:] != (6, 6):
        raise ValueError(f"expected (N,6,6); got {C66.shape}")
    n = C66.shape[0]
    C_full = np.zeros((n, 3, 3, 3, 3), dtype=C66.dtype)
    for A, (i, j) in enumerate(_VOIGT_TO_IJ):
        for B, (k, l) in enumerate(_VOIGT_TO_IJ):
            c = C66[:, A, B]
            # minor symmetries (i<->j) and (k<->l)
            C_full[:, i, j, k, l] = c
            C_full[:, j, i, k, l] = c
            C_full[:, i, j, l, k] = c
            C_full[:, j, i, l, k] = c
    return C_full


def load_element_dump_folder(folder: Path):
    """Load F/PK2/C_PK2 from a tifem element_dump step folder.

    Layout in the folder (per the run manifest):
        F.npy      (Nelem, nGP, 3, 3)
        PK2.npy    (Nelem, nGP, 3, 3)
        C_PK2.npy  (Nelem, nGP, 6, 6)   tensorial Voigt
    Returns (F, S, C) each flattened to (Ngp, ...).
    """
    F_raw = np.load(folder / "F.npy")
    S_raw = np.load(folder / "PK2.npy")
    C_raw = np.load(folder / "C_PK2.npy")

    if F_raw.ndim != 4 or F_raw.shape[2:] != (3, 3):
        raise ValueError(f"unexpected F shape {F_raw.shape}; expected (Nelem,nGP,3,3)")
    if S_raw.shape != F_raw.shape:
        raise ValueError(f"PK2 shape {S_raw.shape} != F shape {F_raw.shape}")
    if C_raw.ndim != 4 or C_raw.shape[:2] != F_raw.shape[:2] or C_raw.shape[2:] != (6, 6):
        raise ValueError(f"unexpected C_PK2 shape {C_raw.shape}; expected (Nelem,nGP,6,6)")

    nelem, ngp = F_raw.shape[:2]
    F = F_raw.reshape(nelem * ngp, 3, 3)
    S = S_raw.reshape(nelem * ngp, 3, 3)
    C66 = C_raw.reshape(nelem * ngp, 6, 6)
    C = expand_voigt_6x6_to_full(C66)
    return F, S, C, (nelem, ngp)


def _vtu_step_from_dump_step(dump_folder: Path) -> int | None:
    """element_dump folders are step_NNNNNNNN (8 digits); VTU step folders
    are step_NNNNNN (6 digits) and live in the parent of element_dumps/.
    """
    name = dump_folder.name  # e.g. "step_00000272"
    try:
        return int(name.split("_")[-1])
    except ValueError:
        return None


def load_optional_state_fields(dump_folder: Path):
    """Try to load T / edot / peeq from the matching fast-dump VTU folder.

    The element_dump folder is at <run>/element_dumps/step_NNNNNNNN; the
    VTU step lives at <run>/step_NNNNNN. Match by integer step number,
    re-pad to 6 digits.
    """
    step = _vtu_step_from_dump_step(dump_folder)
    if step is None:
        return {}
    run_root = dump_folder.parent.parent
    vtu_dir = run_root / f"step_{step:06d}"
    if not vtu_dir.is_dir():
        return {}
    out = {}
    # temperature.bin holds absolute kelvin: the Gauss-point El_Temp (seeded
    # with physics.thermal.initial_temperature) on the adiabatic routes, the
    # nodal Temperature on the conduction routes.
    T_path = vtu_dir / "temperature.bin"
    if T_path.is_file():
        try:
            out["T"] = np.fromfile(T_path, dtype=np.float32).astype(np.float64)
        except Exception:
            pass
    peeq_path = vtu_dir / "peeq.bin"
    if peeq_path.is_file():
        try:
            out["eps_p"] = np.fromfile(peeq_path, dtype=np.float32).astype(np.float64)
        except Exception:
            pass
    # demo_RMT VTU stream does not currently include EPrate -- omit unless
    # we ever add it. (The element_dump's edot proxy is computable from F
    # if the user ever wants it.)
    return out


# ---- field-name normalization (kept for compatibility with the upstream
# single-snapshot loader path; unused for the demo_RMT folder path).
DEFAULT_MAP = {"F": "F", "S": "PK2", "C": "C_PK2", "T": "T", "edot": "edot", "eps_p": "eps_p"}


def _get(d, key, mapping):
    name = mapping.get(key, key)
    if name in d:
        return d[name]
    aliases = {
        "S": ["PK2", "S", "Spk2", "pk2", "stress_pk2"],
        "C": ["C_PK2", "C", "dSdE", "tangent", "Cpk2"],
        "F": ["F", "defgrad", "F_def"],
        "T": ["T", "temp", "temperature"],
        "edot": ["edot", "strain_rate", "eps_dot", "epsdot"],
        "eps_p": ["eps_p", "pe", "epbar", "eq_plastic_strain", "peeq"],
    }
    for a in aliases.get(key, []):
        if a in d:
            return d[a]
    return None


def _as_pointwise(arr, per_point_shape):
    arr = np.asarray(arr, float)
    k = int(np.prod(per_point_shape))
    if arr.shape[1:] == per_point_shape:
        return arr
    if arr.ndim == 2 and arr.shape[1] == k:
        return arr.reshape(arr.shape[0], *per_point_shape)
    if arr.size % k == 0:
        return arr.reshape(-1, *per_point_shape)
    raise ValueError(f"cannot reshape field {arr.shape} to (N,{per_point_shape})")


# ---------------------------------------------------------------------------
# Per-point sanity checks (UNCHANGED from upstream -- do NOT loosen)
# ---------------------------------------------------------------------------
def check_point(C, F, S, atol=1e-5):
    probs = []
    if np.linalg.norm(S - S.T) > atol * (np.linalg.norm(S) + 1e-30):
        probs.append("S not symmetric (PK2 must be symmetric -- dumped PK1/Cauchy?)")
    if np.linalg.norm(C - np.transpose(C, (0, 1, 3, 2))) > atol * (np.linalg.norm(C) + 1e-30):
        probs.append("C lacks (N,L) minor symmetry (spatial tangent? dS/dC vs dS/dE?)")
    if np.linalg.norm(C - np.transpose(C, (1, 0, 2, 3))) > atol * (np.linalg.norm(C) + 1e-30):
        probs.append("C lacks (M,J) minor symmetry")
    if np.linalg.det(F) <= 0:
        probs.append(f"det(F)={np.linalg.det(F):.3e} <= 0")
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "snapshot",
        help=(
            "Either a tifem element_dump step folder (step_NNNNNNNN/ with "
            "F.npy + PK2.npy + C_PK2.npy) OR an upstream single .npz "
            "snapshot. Folders are auto-detected."
        ),
    )
    ap.add_argument("--dirs", type=int, default=600, help="directions for mu* scan")
    ap.add_argument("--max-check", type=int, default=200, help="how many points to sanity-check")
    ap.add_argument(
        "--margin-stride",
        type=int,
        default=0,
        help=(
            "Run the mu* scan on every k-th point only (0 = every point). "
            "Set k>=10 if 153k GPs * 600 dirs is too slow; the script prints "
            "the effective sample count."
        ),
    )
    args = ap.parse_args()

    snap = Path(args.snapshot)
    print(f"snapshot: {snap}")

    # ----- demo_RMT element_dump folder path -----
    if snap.is_dir():
        F, S, C, (nelem, ngp) = load_element_dump_folder(snap)
        state = load_optional_state_fields(snap)
        print(f"layout : folder, (Nelem,nGP)=({nelem},{ngp}) -> Ngp={nelem * ngp}")
        Ngp = F.shape[0]
    else:
        # ----- upstream single-snapshot .npz path -----
        d = np.load(snap, allow_pickle=True)
        print(f"keys   : {list(d.keys())}")
        Fr = _get(d, "F", DEFAULT_MAP)
        Sr = _get(d, "S", DEFAULT_MAP)
        Cr = _get(d, "C", DEFAULT_MAP)
        if Fr is None or Sr is None or Cr is None:
            print("\nFAIL: could not find F / PK2 / C_PK2 in the snapshot.")
            sys.exit(2)
        F = _as_pointwise(Fr, (3, 3))
        S = _as_pointwise(Sr, (3, 3))
        Cr = np.asarray(Cr, float)
        if Cr.ndim >= 2 and Cr.shape[-2:] == (6, 6):
            C = expand_voigt_6x6_to_full(Cr.reshape(-1, 6, 6))
        else:
            C = _as_pointwise(Cr, (3, 3, 3, 3))
        state = {
            k: _get(d, k, DEFAULT_MAP)
            for k in ("T", "edot", "eps_p")
            if _get(d, k, DEFAULT_MAP) is not None
        }
        Ngp = F.shape[0]

    print(f"Ngp    : {Ngp}")

    # 1. sanity checks on a sample of points
    nbad = 0
    first_bad = None
    step = max(1, Ngp // args.max_check)
    sampled = list(range(0, Ngp, step))
    for i in sampled:
        probs = check_point(C[i], F[i], S[i])
        if probs:
            nbad += 1
            if first_bad is None:
                first_bad = (i, probs)
    if first_bad:
        i, probs = first_bad
        print(f"\nFAIL: {nbad} of ~{len(sampled)} sampled points have problems.")
        print(f"  first at point {i}:")
        for p in probs:
            print(f"    - {p}")
        print("  -> the dump is NOT in the expected form; do not run the full job yet.")
        sys.exit(1)
    print(f"sanity : PASS on {len(sampled)} sampled points")

    # 2. scan all points for the most-critical margin
    if args.margin_stride and args.margin_stride > 1:
        scan_idx = np.arange(0, Ngp, args.margin_stride)
    else:
        scan_idx = np.arange(Ngp)
    mus = np.empty(scan_idx.size)
    for j, i in enumerate(scan_idx):
        mu, _, _, _ = critical_margin(C[i], F[i], S[i], m=args.dirs)
        mus[j] = mu
    icrit_local = int(np.argmin(mus))
    icrit = int(scan_idx[icrit_local])
    print(f"\nmargin mu* = min_n lambda_min(A(n)) over {scan_idx.size} sampled points:")
    print(f"  min   mu* = {mus[icrit_local]:.4e}  at point {icrit}")
    print(f"  median    = {np.median(mus):.4e}")
    print(f"  fraction with mu*<=0 (localized): {np.mean(mus <= 0) * 100:.2f}% of sampled")
    if mus[icrit_local] <= 0:
        print("  -> loss of ellipticity reached (expected post-localization).")
    else:
        print("  -> all sampled points still elliptic (pre-localization or early).")

    # 3. optional state fields
    for key, label in [
        ("T", "temperature [K]"),
        ("edot", "strain rate [1/s]"),
        ("eps_p", "eq. plastic strain"),
    ]:
        v = state.get(key)
        if v is not None:
            v = np.asarray(v, float).ravel()
            print(f"  {label:24s} range [{np.nanmin(v):.4g}, {np.nanmax(v):.4g}]")

    print("\nRESULT: dump is USABLE by the RMT pipeline.")
    print("        (feed the chosen near-onset snapshot to close_presentation.py)")


if __name__ == "__main__":
    main()
