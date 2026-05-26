#!/usr/bin/env python
"""TD/FD comparison: NN vs LAL-NRSur (matched conditioning) vs LAL-NRSur (FD native).

Renders three templates at a single parameter point through bilby's
``WaveformGenerator`` so each goes through its production source function
end-to-end:

  - NN     : ``nrsur7dq4_nn_frequency_domain``      (NN surrogate + in-house
                                                     Tukey/FFT/epoch)
  - LAL-TD : ``lal_nrsur7dq4_td_frequency_domain``  (LAL NRSur TD + same
                                                     in-house conditioning)
  - LAL-FD : ``bilby.gw.source.lal_binary_black_hole`` with
             ``waveform_approximant="NRSur7dq4"`` (LAL NRSur via
             ``SimInspiralFD``: Planck taper + internal high-pass)

The pairwise differences isolate clean things:

  * NN − LAL-TD : NN waveform vs reference NRSur, conditioning held fixed.
  * LAL-TD − LAL-FD : conditioning difference (in-house Tukey vs
                      SimInspiralFD Planck/HP), waveform held fixed.
  * NN − LAL-FD : the situation bilby's standard NN-vs-NRSur comparison
                  is in — both effects mixed.

The FD strain is converted back to TD via ``irfft`` so the TD plots show
*post-conditioning* waveforms (windows + tapers visible). This is the
meaningful frame for the bilby likelihood.

Outputs (under ``examples/diag_nn_vs_lal_td/``):
  - td_full.png              both polarisations on the canonical grid
  - td_window_left.png       zoom on Tukey roll-off / LAL low-f taper region
  - td_window_right.png      zoom on the post-merger Tukey roll-off
  - fd_amp_phase.png         |h_+(f)|, arg(h_+(f)), and ratio in band
  - fd_residual.png          (h_NN - h_LAL) on the bilby frequency grid
  - summary.txt              numerical sanity checks (peak time, max, etc.)

Use to verify that LAL's Planck-taper at f_min sits *outside* the analysis
band, that the two waveforms are time-aligned to the merger, and that the
expected constant phase offset (≈ 0.6 rad NN training residual) is the
dominant difference.

Usage
-----
    python examples/diag_nn_vs_lal_td.py

    # Override the parameter point:
    python examples/diag_nn_vs_lal_td.py --mass-1 60 --mass-2 30 --a1 0.5
"""

from __future__ import annotations

import argparse
import os
import numpy as np


def _setup_jax() -> None:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    jax.config.update("jax_enable_x64", True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--outdir", default="diag_nn_vs_lal_td")
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--sampling-frequency", type=float, default=4096.0)
    parser.add_argument("--minimum-frequency", type=float, default=20.0)
    parser.add_argument("--reference-frequency", type=float, default=20.0)
    parser.add_argument("--post-merger", type=float, default=2.0)
    parser.add_argument("--tukey-alpha", type=float, default=0.1)
    parser.add_argument("--mass-1", type=float, default=56.0)
    parser.add_argument("--mass-2", type=float, default=39.0)
    parser.add_argument("--luminosity-distance", type=float, default=400.0)
    parser.add_argument("--a1", type=float, default=0.1)
    parser.add_argument("--tilt1", type=float, default=0.5)
    parser.add_argument("--phi-12", type=float, default=1.7)
    parser.add_argument("--a2", type=float, default=0.05)
    parser.add_argument("--tilt2", type=float, default=1.0)
    parser.add_argument("--phi-jl", type=float, default=0.3)
    parser.add_argument("--theta-jn", type=float, default=0.4)
    parser.add_argument("--phase", type=float, default=1.3)
    parser.add_argument(
        "--nn-spin-backend", choices=["t0", "gwsurrogate", "newton"],
        default="gwsurrogate",
        help="Spin convention for the NN side (default 'gwsurrogate' to match "
             "LAL's f_ref convention).",
    )
    args = parser.parse_args()

    _setup_jax()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import bilby
    from jax_nrsur7dq4_nn import (
        LazyDynSur,
        NRSur7dq4NNModelGeometric,
        build_td_grid,
        lal_nrsur7dq4_td_frequency_domain,
        nrsur7dq4_nn_frequency_domain,
    )

    os.makedirs(args.outdir, exist_ok=True)

    params = dict(
        mass_1=args.mass_1, mass_2=args.mass_2,
        luminosity_distance=args.luminosity_distance,
        a_1=args.a1, tilt_1=args.tilt1, phi_12=args.phi_12,
        a_2=args.a2, tilt_2=args.tilt2, phi_jl=args.phi_jl,
        theta_jn=args.theta_jn, phase=args.phase,
        # Extrinsic params bilby's WaveformGenerator doesn't pass to source models,
        # but priors/conversion would expect them; harmless to include.
        psi=0.0, geocent_time=0.0, ra=0.0, dec=0.0,
    )

    duration = args.duration
    f_s = args.sampling_frequency

    # ── NN waveform generator ───────────────────────────────────────────
    geo_model = NRSur7dq4NNModelGeometric()
    nn_args = dict(
        geometric_model=geo_model,
        duration=duration,
        sampling_frequency=f_s,
        reference_frequency=args.reference_frequency,
        post_merger=args.post_merger,
        tukey_alpha=args.tukey_alpha,
        spin_remap_backend=args.nn_spin_backend,
    )
    if args.nn_spin_backend == "gwsurrogate":
        nn_args["gwsurrogate_dyn_sur"] = LazyDynSur()
    wfg_nn = bilby.gw.WaveformGenerator(
        duration=duration, sampling_frequency=f_s,
        frequency_domain_source_model=nrsur7dq4_nn_frequency_domain,
        waveform_arguments=nn_args,
    )

    # ── LAL TD waveform generator (matched conditioning) ────────────────
    wfg_lal_td = bilby.gw.WaveformGenerator(
        duration=duration, sampling_frequency=f_s,
        frequency_domain_source_model=lal_nrsur7dq4_td_frequency_domain,
        waveform_arguments=dict(
            duration=duration,
            sampling_frequency=f_s,
            reference_frequency=args.reference_frequency,
            minimum_frequency=args.minimum_frequency,
            post_merger=args.post_merger,
            tukey_alpha=args.tukey_alpha,
            lal_f_min=0.0,
        ),
    )

    # ── LAL FD waveform generator (bilby native; SimInspiralFD path) ────
    # Same NRSur7dq4 waveform as wfg_lal_td but routed through bilby's
    # standard FD pipeline (Planck taper at f_min + internal high-pass).
    # (LAL_TD − LAL_FD) is the pure conditioning effect.
    wfg_lal_fd = bilby.gw.WaveformGenerator(
        duration=duration, sampling_frequency=f_s,
        frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
        waveform_arguments=dict(
            waveform_approximant="NRSur7dq4",
            reference_frequency=args.reference_frequency,
            minimum_frequency=args.minimum_frequency,
        ),
    )

    print("Evaluating NN template...")
    pol_nn = wfg_nn.frequency_domain_strain(parameters=dict(params))
    print("Evaluating LAL-TD (matched conditioning) template...")
    pol_lal_td = wfg_lal_td.frequency_domain_strain(parameters=dict(params))
    print("Evaluating LAL-FD (bilby native) template...")
    pol_lal_fd = wfg_lal_fd.frequency_domain_strain(parameters=dict(params))

    f_bilby = wfg_nn.frequency_array
    band = (f_bilby >= args.minimum_frequency) & (f_bilby <= f_s / 2.0)

    # ── FD → TD via irfft so we see the post-conditioning waveform ─────
    # The FD outputs are on bilby's frequency_array (rfftfreq(N, dt)).
    N, dt, t_start, t_phys = build_td_grid(duration, f_s, args.post_merger)

    # Undo the source function's epoch correction (× exp(-2πi f t_start)) and
    # rfft normalisation (× dt) so we recover the windowed TD waveform on
    # ``t_phys`` (peak at t=0 by construction).
    f_arr = np.fft.rfftfreq(N, dt)
    phase_undo = np.exp(2j * np.pi * f_arr * t_start)

    def _to_td(pol):
        hp_t = np.fft.irfft(np.asarray(pol["plus"]) * phase_undo, n=N) / dt
        hc_t = np.fft.irfft(np.asarray(pol["cross"]) * phase_undo, n=N) / dt
        return hp_t, hc_t

    hp_nn, hc_nn = _to_td(pol_nn)
    hp_lal_td, hc_lal_td = _to_td(pol_lal_td)
    hp_lal_fd, hc_lal_fd = _to_td(pol_lal_fd)

    traces = [
        ("NN",      "C0", hp_nn,     hc_nn,     pol_nn),
        ("LAL-TD",  "C1", hp_lal_td, hc_lal_td, pol_lal_td),
        ("LAL-FD",  "C2", hp_lal_fd, hc_lal_fd, pol_lal_fd),
    ]

    # ── TD plots ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for name, color, hp_t, hc_t, _ in traces:
        axes[0].plot(t_phys, hp_t, label=f"{name} h+", lw=0.8, color=color, alpha=0.85)
        axes[1].plot(t_phys, hc_t, label=f"{name} hx", lw=0.8, color=color, alpha=0.85)
    axes[0].set_ylabel("h_+ (post-conditioning)")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.3)
    axes[1].set_ylabel("h_× (post-conditioning)")
    axes[1].set_xlabel("t [s]   (peak at t = 0)")
    axes[1].legend(loc="upper left")
    axes[1].grid(alpha=0.3)
    axes[0].set_title(
        f"TD comparison (canonical grid: t_start={t_start:.2f} s, "
        f"post_merger={args.post_merger:.1f} s)"
    )
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "td_full.png"), dpi=120)
    plt.close(fig)

    # Zoom on the left edge — Tukey ramp + LAL low-f taper (visible only on
    # LAL-FD, since LAL-TD uses lal_f_min=0 to disable LAL's Planck taper).
    left_extent = max(0.05 * duration, 0.4)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sel = t_phys < (t_start + left_extent)
    for name, color, hp_t, _, _ in traces:
        ax.plot(t_phys[sel], hp_t[sel], label=f"{name} h+", lw=0.9, color=color, alpha=0.85)
    ax.axvspan(t_start, t_start + args.tukey_alpha / 2.0 * duration,
               color="grey", alpha=0.15, label="Tukey ramp (NN/LAL-TD)")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("h_+")
    ax.set_title("Left edge zoom — Tukey ramp & LAL-FD Planck/HP taper")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "td_window_left.png"), dpi=120)
    plt.close(fig)

    # Zoom on the right edge — Tukey roll-off (NN/LAL-TD); LAL-FD has none.
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sel = t_phys > (t_phys[-1] - left_extent)
    for name, color, hp_t, _, _ in traces:
        ax.plot(t_phys[sel], hp_t[sel], label=f"{name} h+", lw=0.9, color=color, alpha=0.85)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("h_+")
    ax.set_title("Right edge zoom — post-merger Tukey roll-off")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "td_window_right.png"), dpi=120)
    plt.close(fig)

    # ── FD plots ────────────────────────────────────────────────────────
    h_nn_p     = np.asarray(pol_nn["plus"])
    h_lal_td_p = np.asarray(pol_lal_td["plus"])
    h_lal_fd_p = np.asarray(pol_lal_fd["plus"])

    # Unwrapped phase, demeaned in band so the constants are absorbed.
    def _phase_demean(h):
        ph = np.unwrap(np.angle(h))
        return ph - np.median(ph[band])

    ph_nn     = _phase_demean(h_nn_p)
    ph_lal_td = _phase_demean(h_lal_td_p)
    ph_lal_fd = _phase_demean(h_lal_fd_p)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

    # Panel 1: amplitude
    axes[0].loglog(f_bilby[band], np.abs(h_nn_p[band]),     label="NN |h+|",     lw=0.9, color="C0")
    axes[0].loglog(f_bilby[band], np.abs(h_lal_td_p[band]), label="LAL-TD |h+|", lw=0.9, color="C1", alpha=0.85)
    axes[0].loglog(f_bilby[band], np.abs(h_lal_fd_p[band]), label="LAL-FD |h+|", lw=0.9, color="C2", alpha=0.85)
    axes[0].set_ylabel("|h_+(f)|")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend()

    # Panel 2: phase residuals.
    #   NN     − LAL-FD  : waveform + conditioning combined (the bilby gap)
    #   LAL-TD − LAL-FD  : pure conditioning effect (waveform held fixed)
    #   NN     − LAL-TD  : pure waveform effect (conditioning held fixed)
    axes[1].plot(f_bilby[band], (ph_nn - ph_lal_fd)[band],
                 lw=0.9, color="C0", label="NN − LAL-FD (waveform + conditioning)")
    axes[1].plot(f_bilby[band], (ph_lal_td - ph_lal_fd)[band],
                 lw=0.9, color="C3", label="LAL-TD − LAL-FD (conditioning only)")
    axes[1].plot(f_bilby[band], (ph_nn - ph_lal_td)[band],
                 lw=0.9, color="C4", label="NN − LAL-TD (waveform only)")
    axes[1].set_ylabel("Δarg(h_+) − const  [rad]")
    axes[1].grid(alpha=0.3)
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].legend(fontsize=8, loc="best")
    # Restrict y-axis to the band where all three amplitudes have content
    # (≲ 1 kHz for typical BBH masses) so high-f phase noise doesn't squash
    # the in-band structure.
    inband = band & (f_bilby <= min(1024.0, f_s / 4.0))
    if inband.any():
        deltas = np.concatenate([
            (ph_nn - ph_lal_fd)[inband],
            (ph_lal_td - ph_lal_fd)[inband],
            (ph_nn - ph_lal_td)[inband],
        ])
        finite = deltas[np.isfinite(deltas)]
        if finite.size:
            lo, hi = np.percentile(finite, [1, 99])
            pad = 0.5 * max(1e-3, hi - lo)
            axes[1].set_ylim(lo - pad, hi + pad)

    # Panel 3: amplitude ratios w.r.t. LAL-FD.
    def _ratio(num, den):
        return np.where(np.abs(den) > 0, np.abs(num) / np.abs(den), np.nan)

    axes[2].semilogx(f_bilby[band], _ratio(h_nn_p, h_lal_fd_p)[band],
                     lw=0.9, color="C0", label="|NN| / |LAL-FD|")
    axes[2].semilogx(f_bilby[band], _ratio(h_lal_td_p, h_lal_fd_p)[band],
                     lw=0.9, color="C3", label="|LAL-TD| / |LAL-FD|")
    axes[2].axhline(1.0, color="k", lw=0.5)
    axes[2].set_ylabel("amplitude ratio")
    axes[2].set_xlabel("f [Hz]")
    axes[2].grid(alpha=0.3, which="both")
    axes[2].legend(fontsize=8, loc="best")
    if inband.any():
        ratios = np.concatenate([
            _ratio(h_nn_p, h_lal_fd_p)[inband],
            _ratio(h_lal_td_p, h_lal_fd_p)[inband],
        ])
        finite = ratios[np.isfinite(ratios)]
        if finite.size:
            lo, hi = np.percentile(finite, [1, 99])
            pad = 0.5 * max(0.05, hi - lo)
            axes[2].set_ylim(max(0.0, lo - pad), hi + pad)

    axes[0].set_title("FD 3-way comparison (h_+ on bilby frequency grid)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fd_amp_phase.png"), dpi=120)
    plt.close(fig)

    # FD residuals: each pair, against |LAL-FD| reference.
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.loglog(f_bilby[band], np.abs((h_nn_p     - h_lal_fd_p)[band]),
              label="|h_NN − h_LAL-FD|",     lw=0.9, color="C0")
    ax.loglog(f_bilby[band], np.abs((h_lal_td_p - h_lal_fd_p)[band]),
              label="|h_LAL-TD − h_LAL-FD|", lw=0.9, color="C3")
    ax.loglog(f_bilby[band], np.abs((h_nn_p     - h_lal_td_p)[band]),
              label="|h_NN − h_LAL-TD|",     lw=0.9, color="C4")
    ax.loglog(f_bilby[band], np.abs(h_lal_fd_p[band]),
              label="|h_LAL-FD|", lw=0.9, color="k", alpha=0.6, ls="--")
    ax.set_xlabel("f [Hz]")
    ax.set_ylabel("strain")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3, which="both")
    ax.set_title("FD pairwise residuals (h_+)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fd_residual.png"), dpi=120)
    plt.close(fig)

    # ── Numerical summary ──────────────────────────────────────────────
    # Peak times in TD frame (NN/LAL-TD: peak at t=0 by construction;
    # LAL-FD has its own epoch convention, the peak-time gap is then a
    # measure of the conditioning's time-shift effect).
    def _t_peak(hp_t, hc_t):
        return float(t_phys[int(np.argmax(hp_t * hp_t + hc_t * hc_t))])

    t_peak = {
        "NN":     _t_peak(hp_nn, hc_nn),
        "LAL-TD": _t_peak(hp_lal_td, hc_lal_td),
        "LAL-FD": _t_peak(hp_lal_fd, hc_lal_fd),
    }

    def _ovlp(a, b):
        """Flat-weight in-band overlap and constant phase offset (sanity number)."""
        inner = np.sum(a[band] * np.conj(b[band]))
        na = np.sum(np.abs(a[band]) ** 2)
        nb = np.sum(np.abs(b[band]) ** 2)
        return (
            float(np.abs(inner) / np.sqrt(na * nb)),
            float(np.angle(inner)),
            float(np.sqrt(na / nb)),
        )

    pairs = [
        ("NN     vs LAL-FD (waveform + conditioning)", h_nn_p,     h_lal_fd_p),
        ("LAL-TD vs LAL-FD (conditioning only)",       h_lal_td_p, h_lal_fd_p),
        ("NN     vs LAL-TD (waveform only)",           h_nn_p,     h_lal_td_p),
    ]
    pair_lines = ["In-band ({:.0f} Hz – {:g} Hz, flat weight):".format(
        args.minimum_frequency, f_s / 2.0)]
    for name, a, b in pairs:
        ov, dphi, amp = _ovlp(a, b)
        pair_lines.append(
            f"  {name}\n"
            f"    overlap        : {ov:.6f}\n"
            f"    Δφ const       : {dphi:+.4f} rad\n"
            f"    |a|/|b| amp    : {amp:.6f}"
        )

    summary = (
        f"Parameters: {params}\n"
        f"NN spin backend: {args.nn_spin_backend}\n"
        f"\n"
        f"TD peak times (canonical grid; NN & LAL-TD peak at t=0 by construction):\n"
        + "".join(f"  {k:<7}: {v:+.4e} s\n" for k, v in t_peak.items())
        + "\n"
        + "\n".join(pair_lines)
        + "\n"
    )
    print("\n" + summary)
    with open(os.path.join(args.outdir, "summary.txt"), "w") as f:
        f.write(summary)
    print(f"\nWrote plots and summary to {args.outdir}/")


if __name__ == "__main__":
    main()
