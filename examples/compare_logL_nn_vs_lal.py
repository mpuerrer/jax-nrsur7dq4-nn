#!/usr/bin/env python
# ruff: noqa: E402  (JAX platform/x64 must be set before importing jax)
"""Unmarginalised log-likelihood: NN surrogate (f_ref convention) vs LAL NRSur7dq4.

Injects LAL NRSur7dq4 (``lal_nrsur7dq4_td_frequency_domain``) into zero-noise
H1+L1 data and evaluates bilby's standard GravitationalWaveTransient with the
LAL source and with the NN source in the f_ref spin convention (gwsurrogate and
Newton spin backends), at the injection and at points scattered around it. The
TD->FD conditioning is identical for both sources, so

    Delta_i = logL_NN(theta_i) - logL_LAL(theta_i)

is the waveform difference alone, at the same theta and the same sampled phase.
Its spread is what cross-model importance sampling sees: weights exp(-Delta).
The points here are independent perturbations of the injection, which at SNR 25
fall well below the likelihood peak (the script prints how far); away from the
peak a small waveform difference enters Delta linearly through the residual.
The n_eff/N printed is therefore only indicative; a real importance-sampling
efficiency needs posterior samples.

Run it against two checkouts to compare before/after a change, e.g.

    PYTHONPATH=<checkout>/src LAL_DATA_PATH=<dir with NRSur7dq4_v1.0.h5> \\
        python examples/compare_logL_nn_vs_lal.py --n-points 30
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

import bilby
import gwsurrogate

from jax_nrsur7dq4_nn import NRSur7dq4NNModelGeometric
from jax_nrsur7dq4_nn.pe.bilby_source import (
    _condition_td_to_fd_numpy, nrsur7dq4_nn_frequency_domain,
)

try:  # >= 0.2.2: the NN source switches on with a Planck start taper
    from jax_nrsur7dq4_nn.pe.bilby_source import DEFAULT_START_TAPER_M, planck_start_taper
except ImportError:  # <= 0.2.1: hard switch-on at -4300 M
    planck_start_taper = None


def lal_source(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12,
               a_2, tilt_2, phi_jl, theta_jn, phase, **kw):
    """LAL NRSur7dq4 (TD) on LAL's own time axis + the NN adapter's conditioning.

    Defined here rather than imported so that runs against older checkouts use
    the same reference (their library version re-aligned LAL on the observer's
    peak, a parameter-dependent time shift). With a checkout that has the start
    taper, LAL gets the same taper as the NN source and is placed on the grid
    exactly (the default of ``_condition_td_to_fd_numpy`` there).
    """
    import lal
    import lalsimulation as lalsim
    from bilby.gw.conversion import bilby_to_lalsimulation_spins

    iota, *s = bilby_to_lalsimulation_spins(theta_jn, phi_jl, tilt_1, tilt_2, phi_12, a_1, a_2,
                                            mass_1 * lal.MSUN_SI, mass_2 * lal.MSUN_SI,
                                            kw["reference_frequency"], phase)
    dt = 1.0 / kw["sampling_frequency"]
    hp, hc = lalsim.SimInspiralChooseTDWaveform(
        mass_1 * lal.MSUN_SI, mass_2 * lal.MSUN_SI, *s, luminosity_distance * 1e6 * lal.PC_SI,
        iota, phase, 0.0, 0.0, 0.0, dt, 0.0, kw["reference_frequency"], lal.CreateDict(),
        lalsim.GetApproximantFromString("NRSur7dq4"))
    t = float(hp.epoch) + np.arange(hp.data.length) * dt
    hp, hc = hp.data.data, hc.data.data
    if planck_start_taper is not None:
        w = planck_start_taper(t / ((mass_1 + mass_2) * lal.MTSUN_SI),
                               kw.get("start_taper_M", DEFAULT_START_TAPER_M))
        hp, hc = hp * w, hc * w
    return _condition_td_to_fd_numpy(t, hp, hc, frequency_array,
                                     duration=kw["duration"],
                                     sampling_frequency=kw["sampling_frequency"])

INJECTIONS = {
    "strong precession": dict(
        mass_1=50.0, mass_2=25.0, a_1=0.75, a_2=0.3, tilt_1=1.3, tilt_2=0.9, phi_12=2.0,
        phi_jl=1.0, theta_jn=1.1, phase=1.3, psi=0.5, ra=1.2, dec=-0.4,
        geocent_time=1126259462.4),
    "mild precession": dict(
        mass_1=42.0, mass_2=33.0, a_1=0.35, a_2=0.15, tilt_1=0.8, tilt_2=1.6, phi_12=0.7,
        phi_jl=2.5, theta_jn=2.2, phase=5.1, psi=1.9, ra=-0.6, dec=0.8,
        geocent_time=1126259462.4),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-points", type=int, default=30)
    ap.add_argument("--snr", type=float, default=25.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scale", type=float, default=0.25,
                    help="width of the point cloud around the injection (1 = masses 1%%, "
                         "tilts 0.1 rad, ...); 0.25 keeps logL within a few nats of the peak")
    args = ap.parse_args()

    duration, fs, f_ref, f_min = 4.0, 2048.0, 20.0, 20.0
    model = NRSur7dq4NNModelGeometric()
    dyn_sur = gwsurrogate.LoadSurrogate("NRSur7dq4")._sur_dimless.dynamics_sur
    common = dict(duration=duration, sampling_frequency=fs, reference_frequency=f_ref)

    def wfg(src, **extra):
        return bilby.gw.WaveformGenerator(
            duration=duration, sampling_frequency=fs, frequency_domain_source_model=src,
            waveform_arguments=dict(common, **extra))

    gens = {
        "LAL": wfg(lal_source),
        "NN gws": wfg(nrsur7dq4_nn_frequency_domain, geometric_model=model,
                      spin_remap_backend="gwsurrogate", gwsurrogate_dyn_sur=dyn_sur),
        "NN newton": wfg(nrsur7dq4_nn_frequency_domain, geometric_model=model,
                         spin_remap_backend="newton"),
    }
    rng = np.random.default_rng(args.seed)
    for name, inj in INJECTIONS.items():
        inj = dict(inj, luminosity_distance=400.0)
        ifos = bilby.gw.detector.InterferometerList(["H1", "L1"])
        ifos.set_strain_data_from_zero_noise(sampling_frequency=fs, duration=duration,
                                             start_time=inj["geocent_time"] - duration + 1.0)
        for ifo in ifos:
            ifo.minimum_frequency = f_min
        # scale the distance to the requested network SNR, then inject
        pol = gens["LAL"].frequency_domain_strain(inj)
        snr2 = sum(ifo.optimal_snr_squared(ifo.get_detector_response(pol, inj)).real
                   for ifo in ifos)
        inj["luminosity_distance"] *= np.sqrt(snr2) / args.snr
        ifos.inject_signal(waveform_generator=gens["LAL"], parameters=inj)

        likes = {k: bilby.gw.likelihood.GravitationalWaveTransient(ifos, g)
                 for k, g in gens.items()}
        pts = [dict(inj)]
        for _ in range(args.n_points):
            p = dict(inj)
            p["mass_1"] *= 1 + 0.01 * args.scale * rng.normal()
            p["mass_2"] *= 1 + 0.01 * args.scale * rng.normal()
            for k, s in (("a_1", 0.03), ("a_2", 0.05), ("tilt_1", 0.1), ("tilt_2", 0.15),
                         ("phi_12", 0.3), ("phi_jl", 0.3), ("theta_jn", 0.1), ("phase", 0.3),
                         ("psi", 0.1)):
                p[k] += s * args.scale * rng.normal()
            p["a_1"], p["a_2"] = np.clip(p["a_1"], 0, 0.8), np.clip(p["a_2"], 0, 0.8)
            p["tilt_1"], p["tilt_2"] = np.clip(p["tilt_1"], 0.01, 3.13), np.clip(p["tilt_2"], 0.01, 3.13)
            pts.append(p)

        logL = {k: [] for k in gens}
        for p in pts:
            for k, lk in likes.items():
                lk.parameters.update(p)
                logL[k].append(lk.log_likelihood_ratio())
        logL = {k: np.array(v) for k, v in logL.items()}
        drop = logL["LAL"][0] - logL["LAL"]
        print(f"\n{name}: network SNR {args.snr:.0f}, {len(pts)} points "
              f"(injection + {args.n_points}), logL_LAL at injection {logL['LAL'][0]:.1f}; "
              f"points below it by median {np.median(drop[1:]):.1f}, max {drop.max():.1f} nats")
        for k in ("NN gws", "NN newton"):
            d = logL[k] - logL["LAL"]
            ok = np.isfinite(d)
            w = np.exp(-(d[ok] - d[ok].min()))
            n_eff = w.sum() ** 2 / (w * w).sum()
            print(f"  {k:<10s} Delta at injection {d[0]:+7.3f}   over points: mean {np.mean(d[ok]):+7.3f}"
                  f"  std {np.std(d[ok]):6.3f}  max|.| {np.max(np.abs(d[ok])):7.3f}"
                  f"  n_eff/N over these points {n_eff / ok.sum():.2f}  (failed {int((~ok).sum())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
