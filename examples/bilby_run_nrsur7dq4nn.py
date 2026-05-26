#!/usr/bin/env python
"""Bilby + dynesty injection-recovery run using the JAX NRSur7dq4 NN surrogate.

This script:
  1. Sets up the JAX NN surrogate (or LAL-NRSur7dq4 with matching conditioning)
     as a bilby frequency-domain source model.
  2. Injects a signal into simulated H1+L1 noise.
  3. Runs dynesty nested sampling via bilby.
  4. Saves the result for later importance sampling.

The ``--waveform`` flag selects the recovery template:

  * ``nn`` (default): JAX neural-network surrogate via
    ``nrsur7dq4_nn_frequency_domain``.
  * ``lal-td``: LAL ``NRSur7dq4`` via ``SimInspiralChooseTDWaveform`` followed
    by the *same* Tukey + FFT + epoch-correction conditioning as the NN path
    (``lal_nrsur7dq4_td_frequency_domain``). Use this to compare NN vs NRSur
    posteriors with conditioning held fixed — bilby's native
    ``lal_binary_black_hole`` instead routes through ``SimInspiralFD``
    (Planck taper + high-pass) and conflates conditioning with waveform
    content.

Parallelisation uses bilby's built-in multiprocessing pool with the
``forkserver`` start method.  The forkserver is started before JAX is
imported so that worker processes get a clean Python without JAX
threads.  XLA intra-op multithreading is disabled so that the pool
alone handles parallelism.

Usage
-----
    python bilby_run_nrsur7dq4nn.py --npool 60
    python bilby_run_nrsur7dq4nn.py --quick --npool 60

    # Sample with spins at t[0] (fast), then post-hoc remap to f_ref:
    python bilby_run_nrsur7dq4nn.py --npool 60 --spin-convention t0 --post-remap

    # Sample directly in the f_ref (LALSim) convention via gwsurrogate ODE:
    python bilby_run_nrsur7dq4nn.py --npool 60 --spin-convention fref

The result is saved to
``outdir_nrsur7dq4nn/nrsur7dq4nn_injection_<convention>_result.json``.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys


def main():
    # ── CLI ───────────────────────────────────────────────────────────────
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--waveform", choices=["nn", "lal-td"], default="nn",
        help="Recovery template: 'nn' (default) is the JAX NN surrogate; "
             "'lal-td' is LAL NRSur7dq4 routed through SimInspiralChooseTDWaveform "
             "and the same Tukey+FFT+epoch conditioning as the NN path. Use "
             "'lal-td' for an apples-to-apples NN-vs-NRSur posterior comparison.",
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
    # Spin convention: how cartesian spins from bilby_to_lalsimulation_spins
    # are interpreted by the NN surrogate during likelihood evaluation.
    parser.add_argument(
        "--spin-convention", choices=["t0", "fref"], default="t0",
        help="Spin convention used during sampling. "
             "'t0' (default): cartesian spins from bilby are fed directly "
             "to the NN as spins at the surrogate's t[0] (~-4300 M); no "
             "per-call ODE solve, fast. The posterior is in the t[0] "
             "convention; run with --post-remap (or call "
             "remap_posterior_t0_to_fref.py afterwards) to convert to the "
             "standard f_ref convention. "
             "'fref': spins at reference_frequency (LALSim convention); "
             "each likelihood call ODE-integrates back to t[0] via "
             "gwsurrogate. Slower per likelihood, but the posterior is "
             "already in the f_ref convention.",
    )
    parser.add_argument(
        "--post-remap", action="store_true",
        help="After sampling with --spin-convention t0, forward-remap the "
             "posterior to the f_ref convention (calls "
             "remap_posterior_t0_to_fref.py on the saved result). "
             "Only valid with --spin-convention t0.",
    )
    parser.add_argument(
        "--f-ref-remap-hz", type=float, default=None,
        help="Target f_ref (Hz) for --post-remap. Defaults to the run's "
             "reference_frequency.",
    )
    args = parser.parse_args()

    if args.post_remap and args.spin_convention != "t0":
        parser.error(
            "--post-remap is only meaningful with --spin-convention t0; "
            "an fref-convention posterior is already in the target frame."
        )

    if args.waveform == "lal-td":
        if args.post_remap:
            parser.error(
                "--post-remap does not apply to --waveform lal-td: LAL is "
                "intrinsically in the f_ref spin convention."
            )
        # --spin-convention is silently ignored for the LAL TD path.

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

    from jax_nrsur7dq4_nn import (
        LazyDynSur,
        NRSur7dq4NNModelGeometric,
        lal_nrsur7dq4_td_frequency_domain,
        nrsur7dq4_nn_frequency_domain,
    )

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
    if args.waveform == "lal-td":
        label = "nrsur7dq4_lal_td_injection"
    else:
        label = f"nrsur7dq4nn_injection_{args.spin_convention}"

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

    if args.waveform == "lal-td":
        # LAL NRSur7dq4 via SimInspiralChooseTDWaveform + same Tukey/FFT/epoch
        # conditioning as the NN path. f_min=0 in lal_f_min disables LAL's
        # Planck taper at f_min, matching gwsurrogate's f_low=0 behaviour.
        waveform_arguments = dict(
            duration=duration,
            sampling_frequency=sampling_frequency,
            reference_frequency=reference_frequency,
            minimum_frequency=minimum_frequency,
            lal_f_min=0.0,
        )
        source_model = lal_nrsur7dq4_td_frequency_domain
    else:
        # JAX NN surrogate. CLI --spin-convention selects spin_remap_backend.
        #   t0   -> "t0":          cartesian spins fed directly as spins at
        #                          the surrogate's t[0] (~-4300 M); no ODE.
        #   fref -> "gwsurrogate": cartesian spins interpreted at reference_
        #                          frequency and ODE-remapped to t[0] each call.
        geo_model = NRSur7dq4NNModelGeometric()
        spin_remap_backend = "t0" if args.spin_convention == "t0" else "gwsurrogate"
        waveform_arguments = dict(
            geometric_model=geo_model,
            duration=duration,
            sampling_frequency=sampling_frequency,
            reference_frequency=reference_frequency,
            spin_remap_backend=spin_remap_backend,
        )
        if spin_remap_backend == "gwsurrogate":
            waveform_arguments["gwsurrogate_dyn_sur"] = LazyDynSur()
        source_model = nrsur7dq4_nn_frequency_domain

    waveform_generator = bilby.gw.WaveformGenerator(
        duration=duration,
        sampling_frequency=sampling_frequency,
        frequency_domain_source_model=source_model,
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

    # ── Post-sampling: spin-convention follow-up ─────────────────────────
    result_path = os.path.join(outdir, f"{label}_result.json")

    if args.post_remap:
        import subprocess
        f_ref_remap = (
            args.f_ref_remap_hz if args.f_ref_remap_hz is not None
            else reference_frequency
        )
        remap_script = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "remap_posterior_t0_to_fref.py",
        )
        print(
            f"\n[post-remap] forward-remapping posterior to f_ref="
            f"{f_ref_remap} Hz via {remap_script}",
            file=sys.stderr,
        )
        subprocess.run(
            [
                sys.executable, remap_script, result_path,
                "--f-ref-hz", str(f_ref_remap),
                "--sampling-fref-hz", str(reference_frequency),
            ],
            check=True,
        )
    elif args.waveform == "nn" and args.spin_convention == "t0":
        print(
            "\n[NOTE] Posterior is in the t[0] spin convention. "
            "To convert to the standard f_ref convention, run:\n"
            f"    python {os.path.join(os.path.dirname(__file__) or '.', 'remap_posterior_t0_to_fref.py')} "
            f"{result_path}",
            file=sys.stderr,
        )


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
