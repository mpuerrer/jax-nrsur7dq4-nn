#!/usr/bin/env python
"""Forward-remap a bilby posterior from spins-at-t[0] to spins-at-f_ref.

Companion to ``bilby_run_nrsur7dq4nn.py`` with ``spin_remap_backend="t0"``.
Posteriors sampled in the t[0] convention have spin parameters defined at
the surrogate's start (~-4300 M).  This script forward-integrates each
sample's NN-predicted spin/quaternion trajectory to the requested f_ref
(default 20 Hz) and writes a *remapped* result file with the standard
LALSim-convention quantities **overwriting** the original spin columns.

Usage
-----
    python remap_posterior_t0_to_fref.py RESULT.json
    python remap_posterior_t0_to_fref.py RESULT.json --f-ref-hz 20.0

Default output path is ``<input_stem>_remapped_fref<N>Hz<ext>`` next to
the input.  ``result.meta_data["spin_remap"]`` is stamped with the remap
target frequency, the original convention, and the method, so downstream
consumers can detect that a result has been remapped.

Posterior columns
-----------------
The standard bilby spin/orientation columns are **overwritten** with their
values at f_ref:
    a_1, a_2, tilt_1, tilt_2, phi_12, phi_jl, theta_jn,
    spin_1x, spin_1y, spin_1z, spin_2x, spin_2y, spin_2z,
    iota, cos_tilt_1, cos_tilt_2, chi_1_in_plane, chi_2_in_plane,
    chi_eff, chi_p, phi_1, phi_2, reference_frequency
(derived columns are regenerated via ``generate_all_bbh_parameters``).

Diagnostic columns are added with a ``_remap`` suffix:
    t_ref_M_remap   — t_ref in units of M (gwsurrogate convention).
    omega_ref_remap — π · f_ref · M_sec (orbital ω at t_ref, sanity).
    in_range_remap  — bool; False if f_ref past safe inspiral region.

Out-of-range samples are kept in the output but flagged via
``in_range_remap``; downstream analyses should filter on that column.
"""

from __future__ import annotations

import argparse
import datetime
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
        help="Output path.  Default: <input_stem>_remapped_fref<N>Hz<ext>.",
    )
    p.add_argument(
        "--remap-backend", choices=["nn", "gwsurrogate"], default="nn",
        help="Forward-remap backend.  ``nn`` (default) uses the JAX NN's "
             "predicted spin/quaternion trajectory and is fast (vmap'd, "
             "seconds for a 10^4-sample posterior).  ``gwsurrogate`` integrates "
             "the actual NRSur7dq4 spin ODE on CPU per sample (minutes for "
             "10^4 samples) — slower but exact w.r.t. the surrogate's "
             "dynamics, so prefer it when the NN's spin model is the "
             "suspected dominant error source (strongly precessing systems).",
    )
    return p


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
    from bilby.gw.conversion import (
        bilby_to_lalsimulation_spins,
        generate_spin_parameters,
    )

    from jax_nrsur7dq4_nn import (
        NRSur7dq4NNModelGeometric,
        forward_remap_t0_to_fref_batch,
        forward_remap_t0_to_fref_gwsur_batch,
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

    params = np.empty((n_samples, 7))
    params[:, 0] = mass_1 / mass_2
    params[:, 1:4] = s1_t0
    params[:, 4:7] = s2_t0

    # ── Step 2: forward-remap to f_ref ─────────────────────────────────
    if args.remap_backend == "nn":
        print(f"Loading NN surrogate ...", file=sys.stderr)
        model = NRSur7dq4NNModelGeometric()
        print(f"Forward-remapping (NN) to f_ref = {args.f_ref_hz} Hz ...",
              file=sys.stderr)
        out = forward_remap_t0_to_fref_batch(
            model, params, M_total, f_ref_Hz=args.f_ref_hz,
        )
    else:
        print(f"Loading gwsurrogate ...", file=sys.stderr)
        import gwsurrogate
        sur = gwsurrogate.LoadSurrogate("NRSur7dq4")
        dyn_sur = sur._sur_dimless.dynamics_sur
        print(f"Forward-remapping (gwsurrogate ODE) to f_ref = {args.f_ref_hz} Hz ...",
              file=sys.stderr)
        print(f"  ({n_samples} samples, ~30-100 ms each on CPU; please wait) ...",
              file=sys.stderr)
        out = forward_remap_t0_to_fref_gwsur_batch(
            dyn_sur, params, M_total, f_ref_Hz=args.f_ref_hz, progress=True,
        )
    chiA = out["chiA_at_fref"]   # (N, 3) inertial-at-t_ref
    chiB = out["chiB_at_fref"]
    in_range = np.asarray(out["in_range"]).astype(bool)
    n_oor = int(np.sum(~in_range))
    if n_oor:
        print(f"  WARNING: {n_oor}/{n_samples} samples have f_ref past safe "
              "inspiral range (flagged in_range_remap=False)",
              file=sys.stderr)

    # ── Step 3: inverse to bilby angles at f_ref ───────────────────────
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
        except Exception:
            # LAL can fail for pathological inputs (NaN spins, etc.).  Mark
            # this row out-of-range and fill with NaN.
            a_1_f[i] = a_2_f[i] = tilt_1_f[i] = tilt_2_f[i] = np.nan
            phi_12_f[i] = phi_jl_f[i] = theta_jn_f[i] = np.nan
            in_range[i] = False

    # ── Step 4: overwrite standard bilby columns with remapped values ──
    posterior["a_1"] = a_1_f
    posterior["a_2"] = a_2_f
    posterior["tilt_1"] = tilt_1_f
    posterior["tilt_2"] = tilt_2_f
    posterior["phi_12"] = phi_12_f
    posterior["phi_jl"] = phi_jl_f
    posterior["theta_jn"] = theta_jn_f
    posterior["reference_frequency"] = float(args.f_ref_hz)

    # Drop derived spin columns so generate_all_bbh_parameters re-derives
    # them consistently from the new angles + f_ref.
    derived_to_drop = [
        "iota",
        "spin_1x", "spin_1y", "spin_1z",
        "spin_2x", "spin_2y", "spin_2z",
        "cos_tilt_1", "cos_tilt_2",
        "chi_1_in_plane", "chi_2_in_plane",
        "chi_eff", "chi_p",
        "phi_1", "phi_2",
    ]
    posterior = posterior.drop(
        columns=[c for c in derived_to_drop if c in posterior.columns]
    )

    # Add diagnostics under _remap suffix (distinguishes from any future
    # bilby column reusing these names).
    posterior["t_ref_M_remap"] = np.asarray(out["t_ref_M"])
    posterior["omega_ref_remap"] = np.asarray(out["omega_at_fref"])
    posterior["in_range_remap"] = in_range

    # ── Step 5: regenerate bilby-derived spin columns at f_ref ─────────
    # NOTE: we use generate_spin_parameters rather than the more general
    # generate_all_bbh_parameters because the latter (via
    # _generate_all_cbc_parameters) unconditionally overrides
    # ``reference_frequency`` with its hardcoded default of 50 Hz when no
    # likelihood is passed, which would silently regenerate the cartesian
    # spins at the wrong frame.  generate_spin_parameters honours the
    # per-row reference_frequency column.
    print("Regenerating derived spin columns ...", file=sys.stderr)
    posterior = generate_spin_parameters(posterior)
    result.posterior = posterior

    # ── Step 6: stamp meta_data and write ──────────────────────────────
    if not isinstance(result.meta_data, dict):
        result.meta_data = {}
    if args.remap_backend == "nn":
        method_str = (
            "NN forward integration of (chiA, chiB, quat) trajectories, "
            "frame-rotated by q(t_ref)^-1 into inertial-at-t_ref "
            "(gwsurrogate f_ref convention)"
        )
    else:
        method_str = (
            "gwsurrogate dynamics-surrogate ODE (CPU per sample): forward-"
            "integrate from t_native[0] with init_orbphase=0, init_quat=I; "
            "find t_ref by inverting d(orbphase)/dt = pi*f_ref*M_sec; report "
            "chiA(t_ref), chiB(t_ref) in the LAL-source-at-t_ref frame "
            "(gwsurrogate f_ref convention)"
        )
    result.meta_data["spin_remap"] = {
        "remapped_to_fref_Hz": float(args.f_ref_hz),
        "sampling_fref_Hz": float(args.sampling_fref_hz),
        "original_convention": "spins-at-t[0] (NRSur7dq4 native t_native[0])",
        "remap_backend": args.remap_backend,
        "method": method_str,
        "iota_approximation": "inclination at f_ref approximated by iota at "
                              "sampling_fref_Hz when feeding the LAL inverse "
                              "transform; theta_jn is exact, iota is "
                              "approximate when sampling_fref != remap fref",
        "n_out_of_range": int(n_oor),
        "remapped_at_utc": datetime.datetime.now(datetime.timezone.utc)
                                                  .isoformat(),
    }

    # Determine output path & extension.
    in_ext = in_path.suffix.lstrip(".")  # "json", "hdf5", "pkl"
    if args.output:
        out_path = Path(args.output)
    else:
        f_ref_tag = f"{int(round(args.f_ref_hz))}Hz" if float(args.f_ref_hz).is_integer() \
            else f"{args.f_ref_hz:g}Hz".replace(".", "p")
        out_path = in_path.with_name(
            f"{in_path.stem}_remapped_fref{f_ref_tag}{in_path.suffix}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir = str(out_path.parent)
    print(f"Writing {out_path} ...", file=sys.stderr)
    result.save_to_file(
        outdir=out_dir,
        filename=str(out_path),
        extension=in_ext,
    )
    print(f"  wrote {out_path}", file=sys.stderr)
    print(f"  overwrote standard spin columns at f_ref={args.f_ref_hz} Hz; "
          f"{n_oor} samples flagged out-of-range",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
