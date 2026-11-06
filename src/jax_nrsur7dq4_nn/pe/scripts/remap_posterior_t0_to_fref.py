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
    a_1, a_2, tilt_1, tilt_2, phi_12, phi_jl, theta_jn, phase,
    spin_1x, spin_1y, spin_1z, spin_2x, spin_2y, spin_2z,
    iota, cos_tilt_1, cos_tilt_2, chi_1_in_plane, chi_2_in_plane,
    chi_eff, chi_p, phi_1, phi_2, reference_frequency
(derived columns are regenerated via ``generate_spin_parameters``.)

Note that ``phase`` and ``psi`` are remapped too: phase_tref is the
reference phase that makes ``(iota_tref, spins_at_tref, phase_tref)``
mutually consistent in the LAL source frame at the new f_ref, and psi_tref
compensates the rotation of the polarisation basis between the two source
frames (their z axes are L(t0) and L(t_ref)). With both, the remapped sample
reproduces the original detector strain without phase maximisation
(``examples/diag_remap_round_trip.py``). The original values are preserved in
the diagnostic columns ``phase_t0_remap`` and ``psi_t0_remap``.

Diagnostic columns are added with a ``_remap`` suffix:
    t_ref_M_remap        — t_ref in units of M (gwsurrogate convention).
    omega_ref_remap      — π · f_ref · M_sec (orbital ω at t_ref, sanity).
    orbphase_at_tref_remap — orbital phase accumulated from t[0] to t_ref.
    iota_tref_remap      — inclination ∠(L̂(t_ref), N̂) used by Wvf2PE.
    phase_t0_remap       — original (sampling-frame) phase, for reference.
    in_range_remap       — bool; False if f_ref past safe inspiral region.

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
        "--remap-backend", choices=["nn", "gwsurrogate"], default="gwsurrogate",
        help="Forward-remap backend.  ``gwsurrogate`` (default) integrates "
             "the actual NRSur7dq4 spin ODE on CPU per sample (minutes for "
             "10^4 samples) and is exact w.r.t. the surrogate's dynamics; "
             "this is the trustworthy path.  ``nn`` uses the JAX NN's "
             "predicted spin trajectory and is fast (vmap'd, seconds for "
             "10^4 samples), but on strongly-precessing configurations the "
             "NN's spin-evolution training residual can be O(50%%) of the "
             "z-component, badly violating chi_eff conservation.  Prefer "
             "``gwsurrogate`` whenever you are not constrained on time.",
    )
    return p


def _quat_R(q):
    """Return the 3x3 rotation matrix for the unit quaternion q = (w, x, y, z).

    Uses the convention ``v_inertial = R(q) v_coprecessing``, matching the NN
    surrogate's quaternion output and gwsurrogate's ``init_quat=I`` convention.
    """
    import numpy as _np
    w, x, y, z = q
    return _np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _rotate_spin(v, phase):
    """Components of ``v`` in a frame rotated by ``+phase`` about z (gwsurrogate's rotate_spin)."""
    import numpy as _np
    c, s_ = _np.cos(phase), _np.sin(phase)
    return _np.array([v[0] * c + v[1] * s_, -v[0] * s_ + v[1] * c, v[2]])


def _polarisation_rotation(z_old, z_new, N):
    """Signed angle about ``N`` from the polar unit vector of a source frame with
    z axis ``z_old`` to that of one with z axis ``z_new`` (polarisation-basis
    rotation; add to psi to keep the detector strain unchanged)."""
    import numpy as _np

    def e_theta(z):
        e_phi = _np.cross(z, N)
        e_phi = e_phi / _np.linalg.norm(e_phi)
        return _np.cross(e_phi, N)
    a, b = e_theta(z_old), e_theta(z_new)
    return float(_np.arctan2(_np.dot(_np.cross(a, b), N), _np.dot(a, b)))


def orientation_at_tref(iota_t0, phase_t0, q_ref, orbphase_at_tref):
    """Inclination, reference phase and psi shift at t_ref for a t[0]-convention sample.

    ``(iota_t0, phase_t0)`` place the line of sight in the LAL source frame at
    t[0]; ``q_ref`` and ``orbphase_at_tref`` come from the forward remap.
    Returns ``(iota_tref, phase_tref, dpsi)`` such that, with the remapped LAL
    spins, ``(iota_tref, phase_tref)`` describe the same observer in the LAL
    source frame at t_ref and ``psi + dpsi`` keeps the detector strain
    unchanged.
    """
    import numpy as _np
    N = _np.array([_np.sin(iota_t0) * _np.sin(phase_t0),
                   _np.sin(iota_t0) * _np.cos(phase_t0), _np.cos(iota_t0)])
    R_ref = _quat_R(q_ref)
    N_lal = _rotate_spin(R_ref.T @ N, orbphase_at_tref)
    iota_tref = float(_np.arccos(_np.clip(N_lal[2], -1.0, 1.0)))
    phase_tref = float((0.5 * _np.pi - _np.arctan2(N_lal[1], N_lal[0])) % (2.0 * _np.pi))
    z_hat = _np.array([0.0, 0.0, 1.0])
    dpsi = _polarisation_rotation(z_hat, R_ref @ z_hat, N)
    return iota_tref, phase_tref, dpsi


def _cartesian_to_bilby_angles_row(
    incl, s1, s2, mass_1, mass_2, f_ref_Hz, phase,
):
    """Single-row inverse of bilby_to_lalsimulation_spins.

    Wraps ``lalsimulation.SimInspiralTransformPrecessingWvf2PE``.  Returns
    ``(theta_jn, phi_jl, tilt_1, tilt_2, phi_12, a_1, a_2)``.

    The inverse expects ``(incl, s1, s2, phase)`` to be mutually consistent
    at ``f_ref_Hz`` — i.e. ``incl`` is the L̂(t_ref)-N̂ angle, the spins are
    in the ``L̂(t_ref) = ẑ`` frame, and ``phase`` is the orbital phase such
    that ``N̂ = (sin incl · sin phase, sin incl · cos phase, cos incl)``
    in that same spin frame.  The caller (``main``) builds these from
    ``q_ref`` and ``orbphase_at_tref`` returned by the forward remap.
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
    )
    from jax_nrsur7dq4_nn.pe import forward_remap_t0_to_fref_gwsur_batch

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
        print("Loading NN surrogate ...", file=sys.stderr)
        model = NRSur7dq4NNModelGeometric()
        print(f"Forward-remapping (NN) to f_ref = {args.f_ref_hz} Hz ...",
              file=sys.stderr)
        out = forward_remap_t0_to_fref_batch(
            model, params, M_total, f_ref_Hz=args.f_ref_hz,
        )
    else:
        print("Loading gwsurrogate ...", file=sys.stderr)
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
    chiA = out["chiA_at_fref"]   # (N, 3) LAL source frame at t_ref (L̂ = ẑ, n̂ = x̂)
    chiB = out["chiB_at_fref"]
    q_ref = np.asarray(out["q_ref"])                     # (N, 4)
    orbphase_at_tref = np.asarray(out["orbphase_at_tref"])  # (N,)
    in_range = np.asarray(out["in_range"]).astype(bool)
    n_oor = int(np.sum(~in_range))
    if n_oor:
        print(f"  WARNING: {n_oor}/{n_samples} samples have f_ref past safe "
              "inspiral range (flagged in_range_remap=False)",
              file=sys.stderr)

    # ── Step 3: build (iota_tref, phase_tref, psi_tref) consistent at t_ref ──
    #
    # The Wvf2PE inverse requires (incl, spins, phase) all defined at the same
    # instant and in the same frame. The spins come back in the LAL source
    # frame at t_ref (z = L(t_ref), x = separation vector). The line of sight
    # is fixed in space; in the LAL source frame at sampling time (inertial at
    # t[0], z = L(t0), x = separation at t0) it is
    #     N = (sin iota_t0 sin phase_t0, sin iota_t0 cos phase_t0, cos iota_t0).
    # Its components in the spin frame at t_ref are
    #     N_lal = rotate_spin(R(q_ref)^T N, orbphase_at_tref),
    # and iota_tref, phase_tref follow from the same LAL relation. Measuring
    # the phase in the co-precessing frame instead (before this fix) offsets it
    # by orbphase_at_tref.
    #
    # The polarisation basis of the waveform is tied to the source frame's z
    # axis, which moves from L(t0) to L(t_ref). Keeping the detector strain
    # unchanged needs psi_tref = psi_t0 + dpsi, with dpsi the signed angle about
    # N from the polar unit vector of the t[0] frame to that of the t_ref frame.
    # Verified on detector strain without phase maximisation in
    # examples/diag_remap_round_trip.py.
    print("Computing iota_tref, phase_tref, psi_tref from q_ref and N̂ ...", file=sys.stderr)
    phase_arr = posterior["phase"].to_numpy()
    psi_arr = posterior["psi"].to_numpy() if "psi" in posterior.columns else None
    iota_tref = np.full(n_samples, np.nan)
    phase_tref = np.full(n_samples, np.nan)
    dpsi = np.full(n_samples, np.nan)
    for i in range(n_samples):
        if not in_range[i] or not np.all(np.isfinite(q_ref[i])):
            continue
        iota_tref[i], phase_tref[i], dpsi[i] = orientation_at_tref(
            iotas[i], phase_arr[i], q_ref[i], orbphase_at_tref[i])

    # ── Step 4: inverse to bilby angles at f_ref ───────────────────────
    print("Inverting to bilby angles at f_ref ...", file=sys.stderr)
    a_1_f = np.empty(n_samples)
    a_2_f = np.empty(n_samples)
    tilt_1_f = np.empty(n_samples)
    tilt_2_f = np.empty(n_samples)
    phi_12_f = np.empty(n_samples)
    phi_jl_f = np.empty(n_samples)
    theta_jn_f = np.empty(n_samples)
    for i in range(n_samples):
        if not in_range[i] or not np.isfinite(iota_tref[i]):
            a_1_f[i] = a_2_f[i] = tilt_1_f[i] = tilt_2_f[i] = np.nan
            phi_12_f[i] = phi_jl_f[i] = theta_jn_f[i] = np.nan
            in_range[i] = False
            continue
        try:
            theta_jn_f[i], phi_jl_f[i], tilt_1_f[i], tilt_2_f[i], \
                phi_12_f[i], a_1_f[i], a_2_f[i] = (
                    _cartesian_to_bilby_angles_row(
                        iota_tref[i], chiA[i], chiB[i],
                        mass_1[i], mass_2[i],
                        args.f_ref_hz, phase_tref[i],
                    )
                )
        except Exception:
            # LAL can fail for pathological inputs (NaN spins, etc.).  Mark
            # this row out-of-range and fill with NaN.
            a_1_f[i] = a_2_f[i] = tilt_1_f[i] = tilt_2_f[i] = np.nan
            phi_12_f[i] = phi_jl_f[i] = theta_jn_f[i] = np.nan
            in_range[i] = False

    # ── Step 5: overwrite standard bilby columns with remapped values ──
    # Note: ``phase`` is overwritten with phase_tref because the orbital
    # phase that anchors N̂ in the spin frame at t_ref differs from the
    # phase at t[0] by the accumulated orbphase between the two instants.
    # Keeping the t[0] phase would feed the inverse Wvf2PE an inconsistent
    # (incl, spins, phase) triple and corrupt theta_jn / phi_jl reconstruction.
    posterior["a_1"] = a_1_f
    posterior["a_2"] = a_2_f
    posterior["tilt_1"] = tilt_1_f
    posterior["tilt_2"] = tilt_2_f
    posterior["phi_12"] = phi_12_f
    posterior["phi_jl"] = phi_jl_f
    posterior["theta_jn"] = theta_jn_f
    posterior["phase"] = phase_tref
    if psi_arr is not None:
        posterior["psi"] = (psi_arr + dpsi) % np.pi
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
    posterior["orbphase_at_tref_remap"] = orbphase_at_tref
    posterior["iota_tref_remap"] = iota_tref
    posterior["phase_t0_remap"] = phase_arr  # original phase at sampling f_ref
    if psi_arr is not None:
        posterior["psi_t0_remap"] = psi_arr  # original polarisation angle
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
            "NN forward integration of (chiA, chiB, quat) trajectories; "
            "spins rotated by q(t_ref)^-1 into coprecessing-at-t_ref "
            "(L̂(t_ref) = ẑ).  iota_tref and phase_tref derived from N̂ "
            "rotated into the same frame, ensuring (incl, spins, phase) "
            "are mutually consistent at t_ref for the Wvf2PE inverse."
        )
    else:
        method_str = (
            "gwsurrogate dynamics-surrogate ODE (CPU per sample): forward-"
            "integrate from t_native[0] with init_orbphase=0, init_quat=I; "
            "spins reported in coprecessing-at-t_ref (L̂(t_ref) = ẑ).  "
            "iota_tref and phase_tref derived from N̂ rotated into the "
            "same frame using q_ref, so (incl, spins, phase) are mutually "
            "consistent at t_ref for the Wvf2PE inverse."
        )
    result.meta_data["spin_remap"] = {
        "remapped_to_fref_Hz": float(args.f_ref_hz),
        "sampling_fref_Hz": float(args.sampling_fref_hz),
        "original_convention": "spins-at-t[0] (NRSur7dq4 native t_native[0])",
        "remap_backend": args.remap_backend,
        "method": method_str,
        "phase_overwritten": (
            "the ``phase`` column is overwritten with phase_tref (orbital "
            "phase such that N̂ has azimuth pi/2 - phase in the spin frame "
            "at t_ref).  The original sampling-frame phase is preserved in "
            "``phase_t0_remap``."
        ),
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
