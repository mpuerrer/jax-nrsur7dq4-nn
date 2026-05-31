#!/usr/bin/env python
"""Phase 3 smoke test: GPU server + bilby proxy round-trip.

Builds the same pinned_mctp setup as Phase 1, spawns the GPU server,
then has two simulated worker processes hammer the request queue with
the truth sample. Reports whether the returned log_L_ratio matches
bilby's CPU value to < 1e-3.

Usage
-----
    JAX_PLATFORMS=cpu python smoke_gpu_likelihood_pool.py
    JAX_PLATFORMS=gpu python smoke_gpu_likelihood_pool.py --n-workers 4
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import time

# Default to CPU for local sanity; override with JAX_PLATFORMS=gpu.
os.environ.setdefault("JAX_PLATFORMS", "cpu")


def _worker_loop(proxy, truth_dict, n_calls, result_q, worker_idx):
    """Run inside each forkserver worker; return list of log_L values."""
    out = []
    for _ in range(n_calls):
        proxy.parameters = dict(truth_dict)
        out.append(proxy.log_likelihood_ratio())
    result_q.put((worker_idx, out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-workers", type=int, default=2)
    parser.add_argument("--n-calls", type=int, default=8,
                        help="Calls per worker.")
    parser.add_argument("--max-batch", type=int, default=8)
    parser.add_argument("--batch-window-ms", type=float, default=5.0)
    parser.add_argument("--log-path", default="smoke_gpu_server.log")
    args = parser.parse_args()

    import jax
    jax.config.update("jax_enable_x64", True)

    import numpy as np
    import bilby

    from jax_nrsur7dq4_nn import (
        NRSur7dq4NNModelGeometric,
        lal_nrsur7dq4_td_frequency_domain,
        nrsur7dq4_nn_frequency_domain,
    )
    from jax_nrsur7dq4_nn.gpu_likelihood_proxy import make_gpu_likelihood_pool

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

    # ── Reference: bilby CPU log_L_ratio at truth ───────────────────────────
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
    bilby_lk = bilby.gw.GravitationalWaveTransient(
        interferometers=ifos, waveform_generator=rec_wfg,
    )
    bilby_lk.parameters = dict(injection_parameters)
    bilby_truth = float(bilby_lk.log_likelihood_ratio())
    print(f"bilby truth log_L_ratio = {bilby_truth:.6f}")

    # ── Spawn GPU server + build proxy ──────────────────────────────────────
    print("Spawning GPU server...")
    proc, request_q, mgr, proxy = make_gpu_likelihood_pool(
        interferometers=ifos,
        duration=duration,
        sampling_frequency=sampling_frequency,
        reference_frequency=reference_frequency,
        spin_remap_backend="t0",
        batch_window_s=args.batch_window_ms / 1000.0,
        max_batch=args.max_batch,
        log_path=args.log_path,
        timeout_s=120.0,
    )
    print(f"  server pid={proc.pid}, log={args.log_path}")

    try:
        # ── Single-call sanity from the parent ──────────────────────────────
        proxy.parameters = dict(injection_parameters)
        t0 = time.perf_counter()
        single = proxy.log_likelihood_ratio()
        t_single = time.perf_counter() - t0
        delta_single = abs(single - bilby_truth)
        print(f"single call: jax={single:.6f}  Δ={delta_single:.3e}  "
              f"({1000*t_single:.1f} ms — first call includes a JIT cache hit)")

        # ── Fork N workers, hammer the queue ────────────────────────────────
        print(f"Spawning {args.n_workers} forkserver workers, "
              f"{args.n_calls} calls each ({args.n_workers * args.n_calls} total)...")
        ctx = multiprocessing.get_context("forkserver")
        result_q = ctx.Queue()
        workers = []
        truth_dict = dict(injection_parameters)
        t0 = time.perf_counter()
        for wi in range(args.n_workers):
            w = ctx.Process(
                target=_worker_loop,
                args=(proxy, truth_dict, args.n_calls, result_q, wi),
            )
            w.start()
            workers.append(w)

        results = {}
        for _ in range(args.n_workers):
            wi, vals = result_q.get(timeout=300.0)
            results[wi] = vals
        for w in workers:
            w.join(timeout=10.0)
        t_pool = time.perf_counter() - t0

        all_vals = []
        for wi in sorted(results):
            all_vals.extend(results[wi])
        all_vals = np.array(all_vals)
        deltas = np.abs(all_vals - bilby_truth)
        max_delta = float(deltas.max())
        median_delta = float(np.median(deltas))
        print()
        print("=" * 56)
        print(f"pool: {len(all_vals)} calls in {t_pool:.2f} s "
              f"({1000*t_pool/len(all_vals):.2f} ms/call wall, "
              f"includes queue overhead)")
        print(f"  median |Δ| = {median_delta:.3e}")
        print(f"  max    |Δ| = {max_delta:.3e}")
        passed = max_delta < 1e-3
        print(f"  PASS CRITERION: max |Δ| < 1e-3   "
              f"→ {'PASS' if passed else 'FAIL'}")
        print("=" * 56)
    finally:
        from jax_nrsur7dq4_nn.gpu_likelihood_server import stop_gpu_server
        print("Shutting down GPU server...")
        stop_gpu_server(proc, request_q, timeout=10.0)
        # mgr is shutdown via gc but explicit is cleaner.
        try:
            mgr.shutdown()
        except Exception:
            pass

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    # Set the spawn context BEFORE importing jax-heavy modules in main().
    multiprocessing.set_start_method("forkserver", force=True)
    main()
