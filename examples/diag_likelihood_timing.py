#!/usr/bin/env python
"""Per-eval timing breakdown: NN-t0 vs NN-fref vs LAL-TD.

Splits the cost of a single bilby likelihood evaluation into stages so we
can see where the NN path is losing to LAL-TD. All three paths share the
same Tukey + FFT + epoch-correction conditioning, so the only intentional
differences are:

    NN-t0    : JAX NN forward pass (no spin remap)
    NN-fref  : JAX NN forward pass + gwsurrogate ODE spin remap (per call)
    LAL-TD   : SimInspiralChooseTDWaveform via lalsimulation

Stages timed (single process, no forkserver):

    (0) raw waveform call       -- TD waveform only, no conditioning, no bilby
                                   (JAX generate_waveform / lalsim
                                   SimInspiralChooseTDWaveform)
    (1) source-function call    -- raw FD polarisations dict (waveform +
                                   Tukey + FFT + interp conditioning)
    (2) waveform_generator call -- + bilby's parameter conversion / cache
    (3) likelihood log_L call   -- + IFO response + matched-filter dot product

Usage
-----
    python diag_likelihood_timing.py                        # 200 evals each
    python diag_likelihood_timing.py --n 50 --warmup 5      # quicker
    python diag_likelihood_timing.py --paths nn-t0 lal-td   # subset
"""

from __future__ import annotations

import argparse
import os
import statistics
import time

# JAX setup must happen before any JAX import.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def _stats(samples_s):
    """Return (median_ms, min_ms, p90_ms, n) from a list of seconds."""
    ms = sorted(s * 1e3 for s in samples_s)
    n = len(ms)
    p90 = ms[int(0.9 * (n - 1))]
    return statistics.median(ms), ms[0], p90, n


def _print_row(label, stage_times):
    """Print one row: label + median/min/p90 ms for each stage."""
    parts = [f"{label:<10}"]
    for s in stage_times:
        med, mn, p90, _ = _stats(s)
        parts.append(f"{med:7.1f} (min {mn:6.1f}, p90 {p90:7.1f})")
    print("  ".join(parts))


def time_calls(fn, n, warmup):
    """Run fn() warmup+n times; return list of n elapsed seconds."""
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=200,
        help="Timed evaluations per path/stage (default 200).")
    parser.add_argument("--warmup", type=int, default=10,
        help="Warmup evaluations not included in stats (default 10).")
    parser.add_argument("--paths", nargs="+",
        choices=["nn-t0", "nn-fref", "lal-td"],
        default=["nn-t0", "nn-fref", "lal-td"],
        help="Which paths to time (default: all three).")
    args = parser.parse_args()

    import jax
    jax.config.update("jax_enable_x64", True)

    import numpy as np
    import bilby
    from jax_nrsur7dq4_nn import (
        LazyDynSur,
        NRSur7dq4NNModel,
        NRSur7dq4NNModelGeometric,
        generate_waveform,
        lal_nrsur7dq4_td_frequency_domain,
        nrsur7dq4_nn_frequency_domain,
    )

    # ── Match the YAML configs ──────────────────────────────────────────────
    duration            = 4.0
    sampling_frequency  = 4096.0
    minimum_frequency   = 20.0
    reference_frequency = 20.0

    params = dict(
        mass_1=56.0, mass_2=39.0,
        a_1=0.1, tilt_1=0.5, phi_12=1.7,
        a_2=0.05, tilt_2=1.0, phi_jl=0.3,
        luminosity_distance=400.0,
        theta_jn=0.4, psi=2.659, phase=1.3,
        geocent_time=1126259642.413,
        ra=1.375, dec=-1.2108,
    )

    # ── Build waveform generators ───────────────────────────────────────────
    def _wfg_nn(spin_conv):
        geo = NRSur7dq4NNModelGeometric()
        backend = "t0" if spin_conv == "t0" else "gwsurrogate"
        wfa = dict(
            geometric_model=geo,
            duration=duration,
            sampling_frequency=sampling_frequency,
            reference_frequency=reference_frequency,
            spin_remap_backend=backend,
        )
        if backend == "gwsurrogate":
            wfa["gwsurrogate_dyn_sur"] = LazyDynSur()
        return bilby.gw.WaveformGenerator(
            duration=duration, sampling_frequency=sampling_frequency,
            frequency_domain_source_model=nrsur7dq4_nn_frequency_domain,
            waveform_arguments=wfa,
        )

    def _wfg_lal_td():
        return bilby.gw.WaveformGenerator(
            duration=duration, sampling_frequency=sampling_frequency,
            frequency_domain_source_model=lal_nrsur7dq4_td_frequency_domain,
            waveform_arguments=dict(
                duration=duration, sampling_frequency=sampling_frequency,
                reference_frequency=reference_frequency,
                minimum_frequency=minimum_frequency, lal_f_min=0.0,
            ),
        )

    builders = {
        "nn-t0":   lambda: _wfg_nn("t0"),
        "nn-fref": lambda: _wfg_nn("fref"),
        "lal-td":  _wfg_lal_td,
    }
    wfgs = {p: builders[p]() for p in args.paths}

    # IFOs + zero-noise data; injection comes from the LAL-TD waveform so the
    # measured likelihood is non-trivial for all three paths.
    ifos = bilby.gw.detector.InterferometerList(["H1", "L1"])
    ifos.set_strain_data_from_zero_noise(
        sampling_frequency=sampling_frequency, duration=duration,
        start_time=params["geocent_time"] - duration + 2.0,
    )
    ifos.inject_signal(waveform_generator=_wfg_lal_td(), parameters=params)

    likelihoods = {
        p: bilby.gw.GravitationalWaveTransient(
            interferometers=ifos, waveform_generator=wfgs[p], priors=None,
        )
        for p in args.paths
    }

    # bilby caches the polarisations on the WaveformGenerator and reuses them
    # if parameters haven't changed. Defeat that for stage-1/2 timing by
    # nudging a never-used parameter — we want every call to recompute.
    def _params(i):
        # Tiny perturbation: not in params dict, but acts as a cache-buster
        # via WaveformGenerator's hash of parameters.
        p = dict(params)
        # Perturb chirp_mass-equivalent without leaving the prior — picks up
        # in convert_to_lal_binary_black_hole_parameters.
        p["mass_1"] = 56.0 + 1e-6 * i
        return p

    # ── Stage 0: raw waveform — TD only, no conditioning, no bilby ──────────
    # NN: call generate_waveform directly with bilby-converted spins.
    # LAL: call SimInspiralChooseTDWaveform directly.
    from bilby.gw.conversion import bilby_to_lalsimulation_spins
    from bilby.core.utils.constants import solar_mass as SOLAR_MASS_KG
    iota, s1x, s1y, s1z, s2x, s2y, s2z = bilby_to_lalsimulation_spins(
        theta_jn=params["theta_jn"], phi_jl=params["phi_jl"],
        tilt_1=params["tilt_1"], tilt_2=params["tilt_2"],
        phi_12=params["phi_12"],
        a_1=params["a_1"], a_2=params["a_2"],
        mass_1=params["mass_1"] * SOLAR_MASS_KG,
        mass_2=params["mass_2"] * SOLAR_MASS_KG,
        reference_frequency=reference_frequency, phase=params["phase"],
    )
    M_total = params["mass_1"] + params["mass_2"]
    q = params["mass_1"] / params["mass_2"]
    nn_params = np.array([q, s1x, s1y, s1z, s2x, s2y, s2z])

    nn_model = NRSur7dq4NNModel(
        M_total_Msun=M_total, dist_mpc=params["luminosity_distance"],
    )

    raw_times = {}
    for p in args.paths:
        if p.startswith("nn"):
            def _call(nn_model=nn_model, nn_params=nn_params):
                hp, hc = nn_model(nn_params)
                # Force JAX to materialise; otherwise it's lazy.
                hp.block_until_ready()
                hc.block_until_ready()
                return hp, hc
        else:  # lal-td
            import lalsimulation as lalsim
            import lal
            def _call():
                hp, hc = lalsim.SimInspiralChooseTDWaveform(
                    params["mass_1"] * lal.MSUN_SI,
                    params["mass_2"] * lal.MSUN_SI,
                    s1x, s1y, s1z, s2x, s2y, s2z,
                    params["luminosity_distance"] * 1e6 * lal.PC_SI,
                    float(iota),
                    params["phase"], 0.0,    # phiRef, longAscNodes
                    0.0, 0.0,                # eccentricity, meanPerAno
                    1.0 / sampling_frequency,
                    0.0,                     # f_min: 0 = use surrogate's full span
                    reference_frequency,
                    None,                    # LALparams
                    lalsim.GetApproximantFromString("NRSur7dq4"),
                )
                return hp, hc
        raw_times[p] = time_calls(_call, args.n, args.warmup)

    # ── Stage 1: raw source-function call (no caching layer) ────────────────
    src_fns = {
        "nn-t0":   nrsur7dq4_nn_frequency_domain,
        "nn-fref": nrsur7dq4_nn_frequency_domain,
        "lal-td":  lal_nrsur7dq4_td_frequency_domain,
    }
    fa = wfgs[args.paths[0]].frequency_array

    src_fn_times = {}
    for p in args.paths:
        wfa = wfgs[p].waveform_arguments

        def _call(p=p, wfa=wfa, fa=fa):
            # Strip bilby spin params; source functions take BBH spin parameters.
            return src_fns[p](
                fa,
                mass_1=params["mass_1"], mass_2=params["mass_2"],
                luminosity_distance=params["luminosity_distance"],
                a_1=params["a_1"], tilt_1=params["tilt_1"],
                phi_12=params["phi_12"], a_2=params["a_2"],
                tilt_2=params["tilt_2"], phi_jl=params["phi_jl"],
                theta_jn=params["theta_jn"], phase=params["phase"],
                **wfa,
            )
        src_fn_times[p] = time_calls(_call, args.n, args.warmup)

    # ── Stage 2: full WaveformGenerator call (with bilby cache disabled by perturbing params) ─
    wfg_times = {}
    for p in args.paths:
        wfg = wfgs[p]
        ctr = [0]

        def _call(wfg=wfg, ctr=ctr):
            ctr[0] += 1
            return wfg.frequency_domain_strain(parameters=_params(ctr[0]))
        wfg_times[p] = time_calls(_call, args.n, args.warmup)

    # ── Stage 3: full likelihood log_L (incl. IFO response + dot product) ──
    lk_times = {}
    for p in args.paths:
        lk = likelihoods[p]
        ctr = [0]

        def _call(lk=lk, ctr=ctr):
            ctr[0] += 1
            lk.parameters = _params(ctr[0])
            return lk.log_likelihood_ratio()
        lk_times[p] = time_calls(_call, args.n, args.warmup)

    # ── Report ──────────────────────────────────────────────────────────────
    print()
    print(f"Timing: n={args.n} per path/stage, warmup={args.warmup}, "
          f"single process (no forkserver).")
    print()
    header = (f"{'path':<10}  {'raw_wf (ms)':<28}  {'src_fn (ms)':<28}  "
              f"{'wfg (ms)':<28}  {'log_L (ms)':<28}")
    print(header)
    print("-" * len(header))
    for p in args.paths:
        _print_row(p, [raw_times[p], src_fn_times[p], wfg_times[p], lk_times[p]])

    print()
    print("Reading the columns:")
    print("  raw_wf = TD-only waveform with no conditioning and no bilby:")
    print("           NN -> generate_waveform; LAL -> SimInspiralChooseTDWaveform.")
    print("  src_fn = the FD source function (waveform + Tukey + FFT + interp).")
    print("  wfg    = WaveformGenerator.frequency_domain_strain (+ bilby conv/cache).")
    print("  log_L  = full GravitationalWaveTransient.log_likelihood_ratio.")
    print()
    print("Differences between adjacent columns localise the cost:")
    print("  src_fn − raw_wf ≈ Tukey + FFT + interp + epoch correction")
    print("  wfg   − src_fn ≈ bilby parameter conversion + cache miss handling")
    print("  log_L − wfg    ≈ IFO response + matched-filter dot product")


if __name__ == "__main__":
    main()
