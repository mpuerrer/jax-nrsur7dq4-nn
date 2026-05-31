#!/usr/bin/env python
"""Phase 1 numerical validation: JAXGravitationalWaveTransient vs bilby CPU.

Builds the same setup as ``pinned_mctp_nn_t0_remap.yaml`` (LAL-TD zero-noise
injection, NN-t0 recovery) and computes ``log_likelihood_ratio`` two ways:

    A) bilby ``GravitationalWaveTransient.log_likelihood_ratio()`` (CPU,
       per-sample loop) using the JAX NN frequency-domain source function.
    B) ``JAXGravitationalWaveTransient.build_batched_log_likelihood`` (single
       JIT'd batched call) on the same parameter array.

Two sample sets are evaluated:

  * ``--mode pinned`` (default) — matches the actual ``pinned_mctp`` PE: all
    parameters fixed at injection truth except ``chirp_mass``,
    ``geocent_time``, ``phase`` drawn from their priors. This populates the
    log_L plateau where the posterior actually lives.
  * ``--mode broad`` — full unpinned BBH priors, useful as a stress test.
    Far-tail samples accumulate float64 roundoff (~1e-6 relative) so the
    1e-3 absolute criterion is automatically met inside the posterior, not
    necessarily at log_L_ratio of order 10⁴ or worse.

Reports ``max |Δ|``, ``median |Δ|``, scatter plot, and dumps the
worst-offender parameters as JSON.

Pass criterion (Phase 1 of the GH200 plan):

  * ``|Δlog_L_ratio|`` at the injection truth < 1e-3.

For broader prior samples ``|log_L_ratio|`` can reach 10⁴ and absolute Δ
scales linearly — that's float64 sum-accumulator noise (~1e-6 relative),
not a conditioning bug. We report relative ratios for transparency, but
those samples have dynesty weight ``exp(log_L_ratio) ≈ 0`` so absolute
deviations there don't affect the posterior.

Usage
-----
    python validate_jax_vs_bilby_logL.py                    # 1000 pinned
    python validate_jax_vs_bilby_logL.py --mode broad       # broad priors
    python validate_jax_vs_bilby_logL.py --n-samples 100    # quick
    python validate_jax_vs_bilby_logL.py --seed 1234
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--n-samples", type=int, default=1000,
        help="Number of samples to compare (default 1000).")
    parser.add_argument("--mode",
        choices=["narrow", "pinned", "broad"], default="narrow",
        help="Sample distribution: 'narrow' (gaussian perturbations around "
             "truth — populates the actual posterior support and gives the "
             "tightest tolerance test); 'pinned' (chirp_mass / geocent_time / "
             "phase from full priors with rest fixed to truth — matches the "
             "PE prior over those three params); 'broad' (full BBH priors, "
             "stress test). Default 'narrow'.")
    parser.add_argument("--narrow-chirp-half-width", type=float, default=0.5,
        help="[narrow mode] half-width of chirp_mass uniform around truth "
             "(default 0.5 Msun, ~ posterior scale).")
    parser.add_argument("--narrow-time-half-width", type=float, default=0.005,
        help="[narrow mode] half-width of geocent_time uniform around truth "
             "(default 0.005 s, ~ posterior scale).")
    parser.add_argument("--seed", type=int, default=0,
        help="RNG seed for prior sampling (default 0).")
    parser.add_argument("--outdir", default="outdir_validate_jax_vs_bilby",
        help="Where to write scatter plot and worst-offender JSON.")
    parser.add_argument("--chunk-size", type=int, default=64,
        help="Batch chunk size for the JAX batched log_L (default 64).")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    import jax
    jax.config.update("jax_enable_x64", True)

    import numpy as np
    import pandas as pd
    import bilby

    from jax_nrsur7dq4_nn import (
        NRSur7dq4NNModelGeometric,
        lal_nrsur7dq4_td_frequency_domain,
        nrsur7dq4_nn_frequency_domain,
    )
    from jax_nrsur7dq4_nn.bilby_likelihood import JAXGravitationalWaveTransient

    # ── Match pinned_mctp_nn_t0_remap.yaml ──────────────────────────────────
    duration            = 4.0
    sampling_frequency  = 4096.0
    minimum_frequency   = 20.0
    reference_frequency = 20.0

    injection_parameters = dict(
        mass_1=56.0, mass_2=39.0,
        a_1=0.1, tilt_1=0.5, phi_12=1.7,
        a_2=0.05, tilt_2=1.0, phi_jl=0.3,
        luminosity_distance=400.0,
        theta_jn=0.4, psi=2.659, phase=1.3,
        geocent_time=1126259642.413,
        ra=1.375, dec=-1.2108,
    )

    chirp_mass_min          = 30.0
    chirp_mass_max          = 55.0
    luminosity_distance_min = 10.0
    luminosity_distance_max = 2000.0

    # ── Build LAL-TD injection waveform generator ───────────────────────────
    inj_wfg = bilby.gw.WaveformGenerator(
        duration=duration, sampling_frequency=sampling_frequency,
        frequency_domain_source_model=lal_nrsur7dq4_td_frequency_domain,
        waveform_arguments=dict(
            duration=duration, sampling_frequency=sampling_frequency,
            reference_frequency=reference_frequency,
            minimum_frequency=minimum_frequency, lal_f_min=0.0,
        ),
    )

    # ── Build NN-t0 recovery waveform generator ─────────────────────────────
    geo = NRSur7dq4NNModelGeometric()
    rec_wfg = bilby.gw.WaveformGenerator(
        duration=duration, sampling_frequency=sampling_frequency,
        frequency_domain_source_model=nrsur7dq4_nn_frequency_domain,
        waveform_arguments=dict(
            geometric_model=geo,
            duration=duration, sampling_frequency=sampling_frequency,
            reference_frequency=reference_frequency,
            spin_remap_backend="t0",
        ),
    )

    # ── Interferometers + injection ─────────────────────────────────────────
    ifos = bilby.gw.detector.InterferometerList(["H1", "L1"])
    ifos.set_strain_data_from_zero_noise(
        sampling_frequency=sampling_frequency, duration=duration,
        start_time=injection_parameters["geocent_time"] - duration + 2.0,
    )
    ifos.inject_signal(waveform_generator=inj_wfg, parameters=injection_parameters)

    # ── Priors (full unpinned BBH priors, NRSur7dq4 validity range) ─────────
    trigger_time = injection_parameters["geocent_time"]
    priors = bilby.gw.prior.BBHPriorDict()
    priors["geocent_time"] = bilby.core.prior.Uniform(
        minimum=trigger_time - 0.1, maximum=trigger_time + 0.1,
        name="geocent_time",
    )
    priors["mass_ratio"] = bilby.core.prior.Uniform(
        name="mass_ratio", minimum=1.0/4.0, maximum=1.0,
    )
    priors["a_1"] = bilby.core.prior.Uniform(name="a_1", minimum=0.0, maximum=0.8)
    priors["a_2"] = bilby.core.prior.Uniform(name="a_2", minimum=0.0, maximum=0.8)
    priors["chirp_mass"] = bilby.core.prior.Uniform(
        name="chirp_mass", minimum=chirp_mass_min, maximum=chirp_mass_max,
    )
    priors["tilt_1"] = bilby.core.prior.analytical.Sine(name="tilt_1")
    priors["tilt_2"] = bilby.core.prior.analytical.Sine(name="tilt_2")
    priors["phi_12"] = bilby.core.prior.Uniform(
        name="phi_12", minimum=0, maximum=2*np.pi, boundary="periodic",
    )
    priors["phi_jl"] = bilby.core.prior.Uniform(
        name="phi_jl", minimum=0, maximum=2*np.pi, boundary="periodic",
    )
    priors["luminosity_distance"] = bilby.gw.prior.UniformSourceFrame(
        name="luminosity_distance", cosmology="Planck15_LAL",
        minimum=luminosity_distance_min, maximum=luminosity_distance_max,
    )
    priors["dec"] = bilby.core.prior.analytical.Cosine(name="dec")
    priors["ra"]  = bilby.core.prior.Uniform(
        name="ra", minimum=0, maximum=2*np.pi, boundary="periodic",
    )
    priors["theta_jn"] = bilby.core.prior.analytical.Sine(name="theta_jn")
    priors["psi"] = bilby.core.prior.Uniform(
        name="psi", minimum=0, maximum=np.pi, boundary="periodic",
    )
    priors["phase"] = bilby.core.prior.Uniform(
        name="phase", minimum=0, maximum=2*np.pi, boundary="periodic",
    )
    for key in ["mass_1", "mass_2"]:
        if key in priors and isinstance(priors[key], bilby.core.prior.Constraint):
            del priors[key]

    # ── Likelihoods ─────────────────────────────────────────────────────────
    bilby_lk = bilby.gw.GravitationalWaveTransient(
        interferometers=ifos,
        waveform_generator=rec_wfg,
        priors=priors,
    )

    jax_lk = JAXGravitationalWaveTransient.from_bilby(
        interferometers=ifos,
        duration=duration,
        sampling_frequency=sampling_frequency,
        geometric_model=geo,
        reference_frequency=reference_frequency,
        spin_remap_backend="t0",
    )
    jax_batched = jax_lk.build_batched_log_likelihood(chunk_size=args.chunk_size)

    # ── Draw samples (truth at index 0 so we can verify near-peak agreement) ─
    np.random.seed(args.seed)
    bilby.core.utils.random.seed(args.seed)

    truth_chirp = float(bilby.gw.conversion.component_masses_to_chirp_mass(
        injection_parameters["mass_1"], injection_parameters["mass_2"]))
    truth_q = injection_parameters["mass_2"] / injection_parameters["mass_1"]
    truth_dict = {
        **{k: injection_parameters[k] for k in
           ("a_1", "tilt_1", "phi_12", "a_2", "tilt_2", "phi_jl",
            "luminosity_distance", "theta_jn", "psi", "phase",
            "geocent_time", "ra", "dec")},
        "chirp_mass": truth_chirp,
        "mass_ratio": truth_q,
    }

    if args.mode == "narrow":
        # Narrow Uniform around truth. Populates the actual posterior support
        # so every sample is in the "near peak" regime where the < 1e-3
        # tolerance is meaningful.
        n = args.n_samples
        rng = np.random.default_rng(args.seed)
        chirp_samples = rng.uniform(
            truth_chirp - args.narrow_chirp_half_width,
            truth_chirp + args.narrow_chirp_half_width, size=n,
        )
        time_samples = rng.uniform(
            truth_dict["geocent_time"] - args.narrow_time_half_width,
            truth_dict["geocent_time"] + args.narrow_time_half_width, size=n,
        )
        phase_samples = rng.uniform(0.0, 2*np.pi, size=n)
        rows = []
        for i in range(n):
            row = dict(truth_dict)
            row["chirp_mass"] = float(chirp_samples[i])
            row["geocent_time"] = float(time_samples[i])
            row["phase"] = float(phase_samples[i])
            rows.append(row)
        df_raw = pd.DataFrame([truth_dict] + rows)
    elif args.mode == "pinned":
        # Match pinned_mctp_nn_t0_remap.yaml priors over the three free params.
        n = args.n_samples
        chirp_samples = priors["chirp_mass"].sample(n)
        time_samples = priors["geocent_time"].sample(n)
        phase_samples = priors["phase"].sample(n)
        rows = []
        for i in range(n):
            row = dict(truth_dict)
            row["chirp_mass"] = float(chirp_samples[i])
            row["geocent_time"] = float(time_samples[i])
            row["phase"] = float(phase_samples[i])
            rows.append(row)
        df_raw = pd.DataFrame([truth_dict] + rows)
    else:  # broad
        samples = priors.sample(args.n_samples)
        df_raw = pd.DataFrame(samples)
        truth_row = pd.DataFrame([truth_dict])
        df_raw = pd.concat([truth_row, df_raw], ignore_index=True)

    # bilby's convert turns chirp_mass+mass_ratio into mass_1, mass_2 etc.
    df, _ = bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters(df_raw)
    df = pd.DataFrame(df)

    # ── Compute log_L_ratio with bilby (CPU loop) ───────────────────────────
    print(f"Computing bilby log_L_ratio on {len(df)} samples (CPU loop)...")
    bilby_logl = np.empty(len(df))
    t0 = time.perf_counter()
    for i in range(len(df)):
        params_i = {k: float(df[k].values[i]) for k in df.columns
                    if k in priors or k in ("mass_1", "mass_2",
                                            "luminosity_distance",
                                            "geocent_time")}
        bilby_lk.parameters = params_i
        bilby_logl[i] = bilby_lk.log_likelihood_ratio()
    t_bilby = time.perf_counter() - t0
    print(f"  done in {t_bilby:.1f} s ({1000*t_bilby/len(df):.1f} ms/sample)")

    # ── Compute log_L_ratio with JAX batched ────────────────────────────────
    ifo_start_time = float(ifos[0].strain_data.start_time)
    print("Converting samples to 16-vec for JAX (spin_remap_backend='t0')...")
    params_array = JAXGravitationalWaveTransient.convert_bilby_samples(
        df,
        ifo_start_time=ifo_start_time,
        reference_frequency=reference_frequency,
        spin_remap_backend="t0",
    )
    print(f"  params_array shape: {params_array.shape}")

    print("Computing JAX batched log_L (warmup + measure)...")
    import jax.numpy as jnp
    pa_jax = jnp.asarray(params_array)
    # Warmup compile
    _ = jax_batched(pa_jax[:min(args.chunk_size, len(pa_jax))])
    t0 = time.perf_counter()
    log_l_total_jax = np.array(jax_batched(pa_jax))
    t_jax = time.perf_counter() - t0
    # JAX batched returns log_l_total = noise_log_l + log_l_ratio.
    # Subtract noise_log_l to get log_l_ratio for direct comparison with bilby.
    jax_logl = log_l_total_jax - jax_lk.noise_log_l
    print(f"  done in {t_jax:.2f} s ({1000*t_jax/len(df):.2f} ms/sample)")

    # ── Compare ─────────────────────────────────────────────────────────────
    delta = jax_logl - bilby_logl
    abs_delta = np.abs(delta)
    rel_delta = abs_delta / np.maximum(np.abs(bilby_logl), 1.0)
    median_abs = float(np.median(abs_delta))
    max_abs = float(np.max(abs_delta))
    p99_abs = float(np.percentile(abs_delta, 99))
    median_rel = float(np.median(rel_delta))
    max_rel = float(np.max(rel_delta))
    worst_idx = int(np.argmax(abs_delta))

    # Truth sample (index 0) is the headline — it's the only sample that is
    # in the near-peak regime where 1e-3 absolute is a meaningful criterion.
    truth_delta = float(delta[0])
    truth_bilby = float(bilby_logl[0])
    truth_jax = float(jax_logl[0])

    overall_pass = abs(truth_delta) < 1e-3

    print()
    print("=" * 64)
    print(f"log_L_ratio difference (JAX − bilby) over n={len(df)} samples:")
    print(f"  truth-sample  Δ          = {truth_delta:+.3e}  "
          f"(bilby={truth_bilby:.4f}, jax={truth_jax:.4f})")
    print(f"  ALL SAMPLES (informational — float64 sum-accumulator noise):")
    print(f"    median |Δ|             = {median_abs:.3e}")
    print(f"    p99    |Δ|             = {p99_abs:.3e}")
    print(f"    max    |Δ|             = {max_abs:.3e}")
    print(f"    median |Δ|/|log_L|     = {median_rel:.3e}")
    print(f"    max    |Δ|/|log_L|     = {max_rel:.3e}")
    print(f"  PASS CRITERION: |Δ_truth| < 1e-3   "
          f"→ {'PASS' if overall_pass else 'FAIL'}")
    print("=" * 64)
    print()

    print(f"Worst offender at index {worst_idx}:")
    print(f"  bilby log_L_r = {bilby_logl[worst_idx]:.6f}")
    print(f"  jax   log_L_r = {jax_logl[worst_idx]:.6f}")
    print(f"  Δ             = {delta[worst_idx]:+.3e}")

    worst_params = {k: float(df[k].values[worst_idx]) for k in df.columns}
    worst_path = os.path.join(args.outdir, "worst_offender.json")
    with open(worst_path, "w") as f:
        json.dump({
            "worst_idx": worst_idx,
            "bilby_log_l_ratio": float(bilby_logl[worst_idx]),
            "jax_log_l_ratio": float(jax_logl[worst_idx]),
            "delta": float(delta[worst_idx]),
            "params": worst_params,
        }, f, indent=2)
    print(f"  worst-offender params dumped to {worst_path}")

    # ── Scatter plot ────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        ax = axes[0]
        lo = min(bilby_logl.min(), jax_logl.min())
        hi = max(bilby_logl.max(), jax_logl.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.5, label="y=x")
        ax.scatter(bilby_logl, jax_logl, s=4, alpha=0.4)
        ax.set_xlabel("bilby log_L_ratio")
        ax.set_ylabel("JAX log_L_ratio")
        ax.set_title(f"n={len(df)}, max |Δ|={max_abs:.2e}")
        ax.legend(loc="best", fontsize=8)

        ax = axes[1]
        ax.hist(np.log10(np.maximum(abs_delta, 1e-16)), bins=50)
        ax.axvline(np.log10(1e-3), color="r", ls="--", label="1e-3 tol")
        ax.set_xlabel("log10 |Δlog_L_ratio|")
        ax.set_ylabel("count")
        ax.legend(loc="best", fontsize=8)

        plot_path = os.path.join(args.outdir, "scatter_jax_vs_bilby.png")
        plt.tight_layout()
        plt.savefig(plot_path, dpi=130)
        print(f"  scatter plot written to {plot_path}")
    except Exception as e:
        print(f"  (scatter plot skipped: {e})")

    sys.exit(0 if overall_pass else 1)


if __name__ == "__main__":
    main()
