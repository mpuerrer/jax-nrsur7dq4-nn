#!/usr/bin/env python
"""Phase 2 benchmark: batched ``JAXGravitationalWaveTransient`` on GPU.

Sweeps batch size for ``build_batched_log_likelihood`` on the same setup
as Phase 1 (LAL-TD zero-noise injection of the ``pinned_mctp`` config,
NN-t0 recovery) and reports per-sample wall time.

Pass criterion (Phase 2 of the GH200 plan):
  - bs=1   ≲ 3 ms / sample
  - bs=64  ≲ 0.2 ms / sample

Defaults to GPU (``JAX_PLATFORMS=gpu``); set ``JAX_PLATFORMS=cpu`` to
sanity-check locally.

Usage
-----
    JAX_PLATFORMS=gpu python bench_gpu_logL.py
    python bench_gpu_logL.py --batch-sizes 1 4 16 64 --warmup 5 --n 50
    JAX_PLATFORMS=cpu python bench_gpu_logL.py     # local sanity
"""

from __future__ import annotations

import argparse
import os
import time

# Honour user-set JAX_PLATFORMS; default to gpu (the deployment target).
os.environ.setdefault("JAX_PLATFORMS", "gpu")


def _bench(fn, n: int, warmup: int) -> tuple[float, float, float]:
    """Run fn() n+warmup times; return (median, p10, p90) ms per call."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return (
        times[n // 2],
        times[max(0, int(0.1 * n))],
        times[min(n - 1, int(0.9 * n))],
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--batch-sizes", type=int, nargs="+",
        default=[1, 4, 8, 16, 32, 64, 128],
        help="Batch sizes to benchmark (default 1,4,8,16,32,64,128).")
    parser.add_argument("--warmup", type=int, default=5,
        help="Warmup calls per batch size (default 5).")
    parser.add_argument("--n", type=int, default=50,
        help="Timed calls per batch size (default 50).")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import jax
    jax.config.update("jax_enable_x64", True)

    print(f"JAX backend: {jax.default_backend()}  "
          f"devices: {[d.platform + '/' + str(d.id) for d in jax.devices()]}")

    import numpy as np
    import bilby

    from jax_nrsur7dq4_nn import (
        NRSur7dq4NNModelGeometric,
        lal_nrsur7dq4_td_frequency_domain,
    )
    from jax_nrsur7dq4_nn.bilby_likelihood import JAXGravitationalWaveTransient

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

    inj_wfg = bilby.gw.WaveformGenerator(
        duration=duration, sampling_frequency=sampling_frequency,
        frequency_domain_source_model=lal_nrsur7dq4_td_frequency_domain,
        waveform_arguments=dict(
            duration=duration, sampling_frequency=sampling_frequency,
            reference_frequency=reference_frequency,
            minimum_frequency=minimum_frequency, lal_f_min=0.0,
        ),
    )
    ifos = bilby.gw.detector.InterferometerList(["H1", "L1"])
    ifos.set_strain_data_from_zero_noise(
        sampling_frequency=sampling_frequency, duration=duration,
        start_time=injection_parameters["geocent_time"] - duration + 2.0,
    )
    ifos.inject_signal(waveform_generator=inj_wfg, parameters=injection_parameters)

    # ── Build batched log_L (one chunk-size per benchmark to avoid recompiles) ─
    geo = NRSur7dq4NNModelGeometric()
    jax_lk = JAXGravitationalWaveTransient.from_bilby(
        interferometers=ifos,
        duration=duration,
        sampling_frequency=sampling_frequency,
        geometric_model=geo,
        reference_frequency=reference_frequency,
        spin_remap_backend="t0",
    )

    # Build a single (n_max, 16) param array; for each batch size we slice.
    import pandas as pd
    rng = np.random.default_rng(args.seed)
    n_max = max(args.batch_sizes)
    chirp_truth = float(bilby.gw.conversion.component_masses_to_chirp_mass(
        injection_parameters["mass_1"], injection_parameters["mass_2"]))
    rows = []
    for _ in range(n_max):
        rows.append({
            **{k: injection_parameters[k] for k in
               ("a_1", "tilt_1", "phi_12", "a_2", "tilt_2", "phi_jl",
                "luminosity_distance", "theta_jn", "psi", "dec", "ra")},
            "chirp_mass": chirp_truth + float(rng.uniform(-0.5, 0.5)),
            "mass_ratio": (injection_parameters["mass_2"]
                           / injection_parameters["mass_1"]),
            "phase": float(rng.uniform(0, 2*np.pi)),
            "geocent_time": (injection_parameters["geocent_time"]
                             + float(rng.uniform(-0.005, 0.005))),
        })
    df_raw = pd.DataFrame(rows)
    df, _ = bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters(df_raw)
    df = pd.DataFrame(df)
    params_full = JAXGravitationalWaveTransient.convert_bilby_samples(
        df, ifo_start_time=float(ifos[0].strain_data.start_time),
        reference_frequency=reference_frequency, spin_remap_backend="t0",
    )

    import jax.numpy as jnp
    params_full_jax = jnp.asarray(params_full)

    # ── Benchmark sweep ─────────────────────────────────────────────────────
    print()
    print(f"{'bs':>4} | {'compile (s)':>11} | {'median ms':>10} "
          f"{'p10':>8} {'p90':>8} | {'ms/sample':>10}")
    print("-" * 70)

    for bs in args.batch_sizes:
        # Build a fresh batched fn with chunk_size=bs (no chunking inside).
        fn = jax_lk.build_batched_log_likelihood(chunk_size=None)
        params_bs = params_full_jax[:bs]

        # Compile once (treat as warmup).
        t0 = time.perf_counter()
        out = fn(params_bs)
        out.block_until_ready()
        t_compile = time.perf_counter() - t0

        def _call(_fn=fn, _p=params_bs):
            r = _fn(_p)
            r.block_until_ready()
            return r

        med, p10, p90 = _bench(_call, n=args.n, warmup=args.warmup)
        per_sample = med / bs
        print(f"{bs:>4} | {t_compile:>11.2f} | {med:>10.3f} "
              f"{p10:>8.3f} {p90:>8.3f} | {per_sample:>10.3f}")

    print()
    print("Pass criterion (GH200 plan):  bs=1 ≲ 3 ms,  bs=64 ≲ 0.2 ms/sample")


if __name__ == "__main__":
    main()
