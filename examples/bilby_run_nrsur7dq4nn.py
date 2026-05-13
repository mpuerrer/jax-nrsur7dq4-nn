#!/usr/bin/env python
"""Bilby + dynesty injection-recovery run using the JAX NRSur7dq4 NN surrogate.

This script:
  1. Sets up the JAX NN surrogate as a bilby frequency-domain source model.
  2. Injects a signal into simulated H1+L1 noise.
  3. Runs dynesty nested sampling via bilby.
  4. Saves the result for later importance sampling.

Parallelisation uses bilby's built-in multiprocessing pool with the
``forkserver`` start method.  The forkserver is started before JAX is
imported so that worker processes get a clean Python without JAX
threads.  XLA intra-op multithreading is disabled so that the pool
alone handles parallelism.

Usage
-----
    python bilby_run_nrsur7dq4nn.py --npool 60
    python bilby_run_nrsur7dq4nn.py --quick --npool 60

The result is saved to ``outdir/nrsur7dq4nn_injection_result.json``.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os


def main():
    # ── CLI ───────────────────────────────────────────────────────────────
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--npool", type=int, default=1, help="Number of workers (1 = serial)")
    parser.add_argument(
        "--sampler", choices=["dynesty", "bilby_mcmc"], default="dynesty",
        help="Sampler to use (bilby_mcmc is much faster for a sanity check)",
    )
    # dynesty kwargs
    parser.add_argument("--npoints", type=int, default=500, help="[dynesty] Number of live points")
    parser.add_argument("--naccept", type=int, default=60, help="[dynesty] Mean accepted steps per MCMC chain")
    parser.add_argument("--maxmcmc", type=int, default=5000, help="[dynesty] Maximum MCMC chain length")
    parser.add_argument("--dlogz", type=float, default=0.1, help="[dynesty] Stopping criterion for evidence accuracy")
    # bilby_mcmc kwargs
    parser.add_argument("--nsamples", type=int, default=1000, help="[bilby_mcmc] Number of posterior samples")
    parser.add_argument("--ntemps", type=int, default=8, help="[bilby_mcmc] Number of parallel temperatures")
    parser.add_argument("--L1steps", type=int, default=100, help="[bilby_mcmc] Steps between temperature swaps")
    parser.add_argument("--no-resume", action="store_true", help="Disable resume from checkpoint")
    parser.add_argument(
        "--quick", action="store_true",
        help="Fast test mode: fix extrinsic params (d_L, ra, dec, psi). "
        "Also relaxes sampler convergence (dynesty: npoints=100, naccept=20, "
        "maxmcmc=1000, dlogz=1.0; bilby_mcmc: nsamples=300, ntemps=4).",
    )
    args = parser.parse_args()

    if args.quick:
        args.npoints = 100
        args.naccept = 20
        args.maxmcmc = 1000
        args.dlogz = 1.0
        args.nsamples = 300
        args.ntemps = 4

    # ── Import heavy dependencies (after forkserver is already running) ──

    import jax

    jax.config.update("jax_enable_x64", True)

    import bilby

    from jax_nrsur7dq4_nn import LazyDynSur, NRSur7dq4NNModelGeometric, nrsur7dq4_nn_frequency_domain

    # Guard bilby_mcmc's Chain.plot against zero-range parameter chains.
    # np.histogram raises "Too many bins for data range" if a chain has not
    # moved yet (e.g. during early burn-in, or if a prior is too narrow for
    # the adaptive proposal scale). We want the run to continue, not crash.
    try:
        from bilby.bilby_mcmc.chain import Chain
        _orig_chain_plot = Chain.plot

        def _safe_chain_plot(self, *plot_args, **plot_kwargs):
            try:
                return _orig_chain_plot(self, *plot_args, **plot_kwargs)
            except ValueError as e:
                import logging
                logging.getLogger("bilby").warning(
                    f"Skipping bilby_mcmc diagnostic plot this checkpoint: {e}"
                )
        Chain.plot = _safe_chain_plot
    except ImportError:
        pass

    # ── Configuration ─────────────────────────────────────────────────────

    outdir = "outdir_nrsur7dq4nn"
    label = "nrsur7dq4nn_injection"

    duration = 4.0
    sampling_frequency = 4096.0
    minimum_frequency = 20.0
    reference_frequency = 20.0

    injection_parameters = dict(
        mass_1=56.0,
        mass_2=39.0,
        a_1=0.1,
        tilt_1=0.5,
        phi_12=1.7,
        a_2=0.05,
        tilt_2=1.0,
        phi_jl=0.3,
        luminosity_distance=400.0,
        theta_jn=0.4,
        psi=2.659,
        phase=1.3,
        geocent_time=1126259642.413,
        ra=1.375,
        dec=-1.2108,
    )

    # ── Model setup ───────────────────────────────────────────────────────

    geo_model = NRSur7dq4NNModelGeometric()

    # spin_remap_backend="t0": cartesian spins from bilby_to_lalsimulation_spins
    # are interpreted directly as spins at the surrogate's t[0] (~-4300 M).
    # No per-call ODE/Newton solve.  Switch to "gwsurrogate" to remap from
    # spins-at-reference_frequency via gwsurrogate's ODE backward integration;
    # LazyDynSur is only consumed in that case.
    waveform_arguments = dict(
        geometric_model=geo_model,
        gwsurrogate_dyn_sur=LazyDynSur(),
        duration=duration,
        sampling_frequency=sampling_frequency,
        reference_frequency=reference_frequency,
        spin_remap_backend="t0",
    )

    waveform_generator = bilby.gw.WaveformGenerator(
        duration=duration,
        sampling_frequency=sampling_frequency,
        frequency_domain_source_model=nrsur7dq4_nn_frequency_domain,
        waveform_arguments=waveform_arguments,
    )

    # ── Interferometers ───────────────────────────────────────────────────

    ifos = bilby.gw.detector.InterferometerList(["H1", "L1"])
    ifos.set_strain_data_from_zero_noise(
        sampling_frequency=sampling_frequency,
        duration=duration,
        start_time=injection_parameters["geocent_time"] - duration + 2.0,
    )
    ifos.inject_signal(
        waveform_generator=waveform_generator,
        parameters=injection_parameters,
    )

    # ── Priors ────────────────────────────────────────────────────────────

    priors = bilby.gw.prior.BBHPriorDict()
    priors["geocent_time"] = bilby.core.prior.Uniform(
        minimum=injection_parameters["geocent_time"] - 0.1,
        maximum=injection_parameters["geocent_time"] + 0.1,
        name="geocent_time",
        latex_label="$t_c$",
        unit="$s$",
    )
    # Constrain to NRSur7dq4 validity range
    priors["mass_ratio"] = bilby.core.prior.Uniform(
        name="mass_ratio", minimum=1.0 / 4.0, maximum=1.0,
    )
    priors["a_1"] = bilby.core.prior.Uniform(
        name="a_1", minimum=0.0, maximum=0.8,
    )
    priors["a_2"] = bilby.core.prior.Uniform(
        name="a_2", minimum=0.0, maximum=0.8,
    )
    # Remove component mass Constraint priors to work around a bilby 2.8.0 bug
    # where sample_subset_constrained fails with size=1 and Constraint priors.
    # The chirp_mass and mass_ratio priors already enforce valid mass ranges.
    for key in ["mass_1", "mass_2"]:
        if key in priors and isinstance(priors[key], bilby.core.prior.Constraint):
            del priors[key]

    if args.quick:
        # Tight-but-not-pointlike Uniforms. DeltaFunction breaks bilby_mcmc
        # diagnostic plots (constant-chain histogram). Too-narrow Uniforms
        # also break: if the prior range is smaller than the adaptive
        # proposal scale, every proposal is rejected and the chain never
        # moves. Widths below are narrow enough to speed convergence yet
        # wide enough that MCMC can mix.
        narrow_widths = dict(
            luminosity_distance=40.0,   # ± 40 Mpc   (≪ full prior ~2000 Mpc)
            ra=0.1, dec=0.1, psi=0.2,   # ± 0.1–0.2 rad
        )
        for key, half_width in narrow_widths.items():
            v = injection_parameters[key]
            priors[key] = bilby.core.prior.Uniform(
                minimum=v - half_width, maximum=v + half_width, name=key,
            )

    # ── Likelihood ────────────────────────────────────────────────────────

    likelihood = bilby.gw.GravitationalWaveTransient(
        interferometers=ifos,
        waveform_generator=waveform_generator,
        priors=priors,
    )

    # ── Sampling ──────────────────────────────────────────────────────────

    common_kwargs = dict(
        likelihood=likelihood,
        priors=priors,
        npool=args.npool,
        resume=not args.no_resume,
        injection_parameters=injection_parameters,
        outdir=outdir,
        label=label,
        conversion_function=bilby.gw.conversion.generate_all_bbh_parameters,
    )

    if args.sampler == "dynesty":
        result = bilby.run_sampler(
            sampler="dynesty",
            npoints=args.npoints,
            sample="acceptance-walk",
            naccept=args.naccept,
            maxmcmc=args.maxmcmc,
            dlogz=args.dlogz,
            **common_kwargs,
        )
    else:  # bilby_mcmc
        result = bilby.run_sampler(
            sampler="bilby_mcmc",
            nsamples=args.nsamples,
            ntemps=args.ntemps,
            L1steps=args.L1steps,
            printdt=60,
            check_point_delta_t=600,
            **common_kwargs,
        )

    # Strip the non-serializable JAX model from metadata so bilby can save
    # as JSON (portable across astropy / dill versions).
    wf_args = result.meta_data["likelihood"]["waveform_arguments"]
    wf_args.pop("geometric_model", None)
    wf_args.pop("gwsurrogate_dyn_sur", None)
    result.save_to_file(extension="json")

    ifos.to_pickle(outdir=outdir, label=label)

    result.plot_corner()


if __name__ == "__main__":
    # Set env vars before any JAX import (also inherited by workers).
    os.environ.setdefault(
        "XLA_FLAGS",
        "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
    )
    os.environ["JAX_ENABLE_X64"] = "True"

    # Use forkserver: workers fork from a server process that has never
    # imported JAX, avoiding the fork+threads deadlock.  bilby's pool
    # initializer pickles the likelihood to each worker, which then
    # imports JAX fresh.
    multiprocessing.set_start_method("forkserver")

    main()
