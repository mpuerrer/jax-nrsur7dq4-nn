#!/usr/bin/env python
"""Forward-remap a bilby posterior from spins-at-t[0] to spins-at-f_ref.

Companion to ``bilby_run_nrsur7dq4nn.py`` with ``spin_remap_backend="t0"``.
Posteriors sampled in the t[0] convention have spin parameters defined at
the surrogate's start (~-4300 M).  This script forward-integrates each
sample's NN-predicted spin/quaternion trajectory to the requested f_ref
(default 20 Hz) and writes a *sidecar* result file with the standard
LALSim-convention quantities added.

Usage
-----
    python remap_posterior_t0_to_fref.py RESULT.json
    python remap_posterior_t0_to_fref.py RESULT.json --f-ref-hz 20.0

The sidecar is written next to the input as ``<stem>_at_fref.<ext>``.

Added columns (per row of ``result.posterior``)
-----------------------------------------------
  Cartesian (inertial-at-t_ref frame, gwsurrogate convention):
    chiA_x_at_fref, chiA_y_at_fref, chiA_z_at_fref,
    chiB_x_at_fref, chiB_y_at_fref, chiB_z_at_fref
  Diagnostics:
    t_ref_M_at_fref, omega_at_fref, in_range_at_fref
  Derived spin summaries:
    chi_eff_at_fref, chi_p_at_fref
  Bilby angles at f_ref (inverse of bilby_to_lalsimulation_spins):
    a_1_at_fref, a_2_at_fref, tilt_1_at_fref, tilt_2_at_fref,
    phi_12_at_fref, phi_jl_at_fref, theta_jn_at_fref

Out-of-range samples (those whose 20 Hz is past the safe inspiral region
for their mass) are kept in the output but flagged via ``in_range_at_fref``;
downstream analyses should filter on that column.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("result", help="Path to bilby result file (.json/.hdf5/.pkl)")
    p.add_argument(
        "--f-ref-hz", type=float, default=20.0,
        help="Target reference frequency in Hz (default 20)",
    )
    p.add_argument(
        "--sampling-fref-hz", type=float, default=20.0,
        help="reference_frequency used during sampling (for "
             "bilby_to_lalsimulation_spins).  Should match the "
             "reference_frequency in waveform_arguments of the run that "
             "produced this result.  Default 20.",
    )
    p.add_argument(
        "--output", default=None,
        help="Output path.  Default: <input_stem>_at_fref<ext> next to input.",
    )
    return p


def _compute_chi_eff(q_mass_ratio, chiA_z, chiB_z):
    """chi_eff = (m1*s1z + m2*s2z) / (m1 + m2) with q = m1/m2 >= 1."""
    return (q_mass_ratio * chiA_z + chiB_z) / (1.0 + q_mass_ratio)


def _compute_chi_p(q_mass_ratio, chiA_xy, chiB_xy):
    """chi_p = max(s1_perp, q*(4q+3)/(4+3q) * s2_perp), q = m1/m2 >= 1.

    Hannam et al. 2014 convention.  ``chi*_xy`` are 2-component perpendicular
    spin vectors with magnitude ``s_perp = sqrt(sx^2 + sy^2)``.
    """
    import numpy as np
    s1_perp = np.linalg.norm(chiA_xy, axis=-1)
    s2_perp = np.linalg.norm(chiB_xy, axis=-1)
    factor = q_mass_ratio * (4.0 * q_mass_ratio + 3.0) / (4.0 + 3.0 * q_mass_ratio)
    return np.maximum(s1_perp, factor * s2_perp)


def _cartesian_to_bilby_angles_row(
    incl, s1, s2, mass_1, mass_2, f_ref_Hz, phase,
):
    """Single-row inverse of bilby_to_lalsimulation_spins.

    Wraps ``lalsimulation.SimInspiralTransformPrecessingWvf2PE`` (the LAL
    inverse function used by bilby internally).  Returns
    ``(theta_jn, phi_jl, tilt_1, tilt_2, phi_12, a_1, a_2)``.

    ``incl`` is the inclination (L-N angle) at f_ref.  We approximate it
    with the iota returned by ``bilby_to_lalsimulation_spins`` at the
    sampling reference frequency; for precessing systems with significant
    L precession between t[0] and t_ref(f_ref) this is an approximation
    (theta_jn is conserved exactly; iota is not).  The returned bilby
    angles are correct in their L-aligned-at-t_ref interpretation as long
    as that approximation is acceptable.
    """
    import lalsimulation as lalsim
    out = lalsim.SimInspiralTransformPrecessingWvf2PE(
        float(incl),
        float(s1[0]), float(s1[1]), float(s1[2]),
        float(s2[0]), float(s2[1]), float(s2[2]),
        float(mass_1), float(mass_2), float(f_ref_Hz), float(phase),
    )
    theta_jn, phi_jl, tilt_1, tilt_2, phi_12, a_1, a_2 = out
    return theta_jn, phi_jl, tilt_1, tilt_2, phi_12, a_1, a_2


def main() -> int:
    args = _build_parser().parse_args()

    # ── Set up JAX before bilby imports anything heavy ─────────────────
    os.environ.setdefault("JAX_ENABLE_X64", "True")
    import jax
    jax.config.update("jax_enable_x64", True)

    import numpy as np
    import bilby
    from bilby.core.utils.constants import solar_mass as SOLAR_MASS_KG
    from bilby.gw.conversion import bilby_to_lalsimulation_spins

    from jax_nrsur7dq4_nn import (
        NRSur7dq4NNModelGeometric,
        forward_remap_t0_to_fref_batch,
    )

    # ── Load the bilby result file ─────────────────────────────────────
    in_path = Path(args.result)
    if not in_path.is_file():
        print(f"[ERROR] file not found: {in_path}", file=sys.stderr)
        return 2
    print(f"Loading {in_path} ...", file=sys.stderr)
    result = bilby.core.result.read_in_result(filename=str(in_path))
    posterior = result.posterior.copy()
    n_samples = len(posterior)
    print(f"  {n_samples} posterior samples", file=sys.stderr)

    # ── Extract the columns we need ────────────────────────────────────
    required = [
        "mass_1", "mass_2",
        "a_1", "tilt_1", "phi_12", "a_2", "tilt_2", "phi_jl",
        "theta_jn", "phase",
    ]
    missing = [c for c in required if c not in posterior.columns]
    if missing:
        print(f"[ERROR] missing required columns in posterior: {missing}",
              file=sys.stderr)
        return 2

    # ── Step 1: cartesian spins at t[0] (= cartesian fed to NN at sampling time) ──
    print("Computing cartesian spins from bilby angles ...", file=sys.stderr)
    s1_t0 = np.zeros((n_samples, 3))
    s2_t0 = np.zeros((n_samples, 3))
    iotas = np.zeros(n_samples)
    for i, row in enumerate(posterior.itertuples(index=False)):
        iota, s1x, s1y, s1z, s2x, s2y, s2z = bilby_to_lalsimulation_spins(
            theta_jn=float(row.theta_jn),
            phi_jl=float(row.phi_jl),
            tilt_1=float(row.tilt_1),
            tilt_2=float(row.tilt_2),
            phi_12=float(row.phi_12),
            a_1=float(row.a_1),
            a_2=float(row.a_2),
            mass_1=float(row.mass_1) * SOLAR_MASS_KG,
            mass_2=float(row.mass_2) * SOLAR_MASS_KG,
            reference_frequency=float(args.sampling_fref_hz),
            phase=float(row.phase),
        )
        s1_t0[i] = (s1x, s1y, s1z)
        s2_t0[i] = (s2x, s2y, s2z)
        iotas[i] = iota

    mass_1 = posterior["mass_1"].to_numpy()
    mass_2 = posterior["mass_2"].to_numpy()
    M_total = mass_1 + mass_2
    q_mass_ratio = mass_1 / mass_2

    params = np.empty((n_samples, 7))
    params[:, 0] = q_mass_ratio
    params[:, 1:4] = s1_t0
    params[:, 4:7] = s2_t0

    # ── Step 2: forward-remap to f_ref ─────────────────────────────────
    print(f"Loading NN surrogate ...", file=sys.stderr)
    model = NRSur7dq4NNModelGeometric()
    print(f"Forward-remapping to f_ref = {args.f_ref_hz} Hz ...", file=sys.stderr)
    out = forward_remap_t0_to_fref_batch(
        model, params, M_total, f_ref_Hz=args.f_ref_hz,
    )
    chiA = out["chiA_at_fref"]   # (N, 3) inertial-at-t_ref
    chiB = out["chiB_at_fref"]
    n_oor = int(np.sum(~out["in_range"]))
    if n_oor:
        print(f"  WARNING: {n_oor}/{n_samples} samples have f_ref past safe "
              "inspiral range (flagged in_range_at_fref=False)",
              file=sys.stderr)

    # ── Step 3: derived quantities ─────────────────────────────────────
    chi_eff = _compute_chi_eff(q_mass_ratio, chiA[:, 2], chiB[:, 2])
    chi_p = _compute_chi_p(q_mass_ratio, chiA[:, :2], chiB[:, :2])

    # ── Step 4: inverse to bilby angles at f_ref ───────────────────────
    print("Inverting to bilby angles at f_ref ...", file=sys.stderr)
    a_1_f = np.empty(n_samples)
    a_2_f = np.empty(n_samples)
    tilt_1_f = np.empty(n_samples)
    tilt_2_f = np.empty(n_samples)
    phi_12_f = np.empty(n_samples)
    phi_jl_f = np.empty(n_samples)
    theta_jn_f = np.empty(n_samples)
    phase_arr = posterior["phase"].to_numpy()
    for i in range(n_samples):
        try:
            theta_jn_f[i], phi_jl_f[i], tilt_1_f[i], tilt_2_f[i], \
                phi_12_f[i], a_1_f[i], a_2_f[i] = (
                    _cartesian_to_bilby_angles_row(
                        iotas[i], chiA[i], chiB[i],
                        mass_1[i], mass_2[i],
                        args.f_ref_hz, phase_arr[i],
                    )
                )
        except Exception as e:
            # LAL can fail for pathological inputs (NaN spins, etc.).  Mark
            # this row out-of-range and fill with NaN.
            a_1_f[i] = a_2_f[i] = tilt_1_f[i] = tilt_2_f[i] = np.nan
            phi_12_f[i] = phi_jl_f[i] = theta_jn_f[i] = np.nan
            out["in_range"][i] = False

    # ── Step 5: write sidecar ──────────────────────────────────────────
    new_cols = {
        "chiA_x_at_fref": chiA[:, 0],
        "chiA_y_at_fref": chiA[:, 1],
        "chiA_z_at_fref": chiA[:, 2],
        "chiB_x_at_fref": chiB[:, 0],
        "chiB_y_at_fref": chiB[:, 1],
        "chiB_z_at_fref": chiB[:, 2],
        "t_ref_M_at_fref": out["t_ref_M"],
        "omega_at_fref": out["omega_at_fref"],
        "in_range_at_fref": out["in_range"],
        "chi_eff_at_fref": chi_eff,
        "chi_p_at_fref": chi_p,
        "a_1_at_fref": a_1_f,
        "a_2_at_fref": a_2_f,
        "tilt_1_at_fref": tilt_1_f,
        "tilt_2_at_fref": tilt_2_f,
        "phi_12_at_fref": phi_12_f,
        "phi_jl_at_fref": phi_jl_f,
        "theta_jn_at_fref": theta_jn_f,
    }
    for k, v in new_cols.items():
        posterior[k] = v
    result.posterior = posterior

    # Determine output path & extension.
    in_ext = in_path.suffix.lstrip(".")  # "json", "hdf5", "pkl"
    if args.output:
        out_path = Path(args.output)
    else:
        out_path = in_path.with_name(in_path.stem + "_at_fref" + in_path.suffix)

    # bilby's save_to_file uses outdir + label + extension; but the simplest
    # path is to set outdir/label to match the chosen output path.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir = str(out_path.parent)
    out_label = out_path.stem
    print(f"Writing {out_path} ...", file=sys.stderr)
    result.save_to_file(
        outdir=out_dir,
        filename=str(out_path),
        extension=in_ext,
    )
    print(f"  wrote {out_path}", file=sys.stderr)
    print(f"  added {len(new_cols)} columns; {n_oor} samples flagged out-of-range",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
