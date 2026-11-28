#!/usr/bin/env python
"""Importance-sample a bilby posterior using the JAX batched likelihood.

This script:
  1. Loads a bilby Result (from ``bilby_run_nrsur7dq4nn.py`` or any bilby BBH run).
  2. Loads interferometer data (from a pickle, or reconstructs from injection params).
  3. Converts the posterior samples to the JAX likelihood's parameter format.
  4. Evaluates the batched JAX likelihood on GPU/CPU.
  5. Computes importance weights and diagnostics.
  6. Saves the reweighted result as a bilby Result (JSON) and a corner plot.

Usage
-----
Injection study (IFO pickle from bilby run)::

    python importance_sampling_bilby.py --result path/to/result.json \\
        --ifo-pickle path/to/ifo_list.pkl

Real event (IFO pickle with actual strain data)::

    python importance_sampling_bilby.py --result path/to/result.json \\
        --ifo-pickle path/to/ifo_list.pkl

Injection study (backwards compatible, reconstructs IFOs from injection params)::

    python importance_sampling_bilby.py --result path/to/result.json

To use weighted nested samples (typically 10-50x more proposal samples)
instead of the equal-weight posterior::

    python importance_sampling_bilby.py --result path/to/result.json \\
        --ifo-pickle path/to/ifo_list.pkl --use-nested-samples

If the bilby run used the same JAX source model and conditioning, the
importance weights should be ~1 and the effective sample size should be
close to the original sample size. If the bilby run used a different
waveform model (e.g. LAL NRSur7dq4), the weights will reflect the
waveform difference.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

import bilby

from jax_nrsur7dq4_nn import NRSur7dq4NNModelGeometric
from jax_nrsur7dq4_nn.pe import (
    DEFAULT_START_TAPER_M,
    JAXGravitationalWaveTransient,
    nrsur7dq4_nn_frequency_domain,
)


def reconstruct_interferometers(result, geo_model, reference_frequency=20.0,
                                start_taper_M=DEFAULT_START_TAPER_M):
    """Reconstruct bilby InterferometerList from a result's metadata.

    The bilby result stores likelihood metadata (duration, sampling_frequency,
    start_time, interferometer names) but not the actual strain data.  For
    zero-noise injection runs, we can reconstruct the interferometers exactly.
    """
    lk_meta = result.meta_data["likelihood"]
    duration = lk_meta["duration"]
    sampling_frequency = lk_meta["sampling_frequency"]
    start_time = lk_meta["start_time"]
    ifo_names = list(lk_meta["interferometers"].keys())

    inj_params = result.injection_parameters
    if inj_params is None:
        raise ValueError(
            "Result has no injection_parameters. Cannot reconstruct "
            "interferometers. Use --injection-json to provide them."
        )

    wfg = bilby.gw.WaveformGenerator(
        duration=duration,
        sampling_frequency=sampling_frequency,
        frequency_domain_source_model=nrsur7dq4_nn_frequency_domain,
        waveform_arguments=dict(
            geometric_model=geo_model,
            duration=duration,
            sampling_frequency=sampling_frequency,
            reference_frequency=reference_frequency,
            start_taper_M=start_taper_M,
        ),
    )

    ifos = bilby.gw.detector.InterferometerList(ifo_names)
    ifos.set_strain_data_from_zero_noise(
        sampling_frequency=sampling_frequency,
        duration=duration,
        start_time=start_time,
    )
    ifos.inject_signal(waveform_generator=wfg, parameters=dict(inj_params))

    return ifos


def prepare_nested_samples(result):
    """Extract nested samples and expand them to full BBH parameters.

    Nested samples from dynesty only contain the sampled parameters.  This
    function fills in fixed (delta-function prior) parameters, converts
    derived quantities (e.g. chirp_mass + mass_ratio -> mass_1 + mass_2),
    and returns the expanded DataFrame together with the proposal log-weights.

    Returns
    -------
    samples : DataFrame
        Nested samples with all BBH parameters (same columns as posterior).
    log_weights : ndarray
        Log of the dynesty proposal weights for each sample.
    """
    import bilby.gw.conversion

    ns = result.nested_samples.copy()

    for key in result.fixed_parameter_keys:
        prior = result.priors[key]
        ns[key] = prior.peak

    ns = bilby.gw.conversion.generate_all_bbh_parameters(ns)

    weights = ns.pop("weights").values
    log_weights = np.log(weights, where=weights > 0, out=np.full_like(weights, -np.inf))

    return ns, log_weights


def main():
    parser = argparse.ArgumentParser(
        description="Importance-sample a bilby posterior with the JAX likelihood",
    )
    parser.add_argument("--result", required=True, help="Path to bilby result JSON/HDF5/PKL")
    parser.add_argument("--ifo-pickle", default=None,
        help="Path to pickled InterferometerList (from bilby run). "
        "Required for real events; optional for injections.",
    )
    parser.add_argument("--injection-json", default=None,
        help="JSON file with injection parameters (if not stored in result)",
    )
    parser.add_argument("--outdir", default="outdir_importance_sampling", help="Output directory")
    parser.add_argument("--label", default="reweighted", help="Output label")
    parser.add_argument("--reference-frequency", type=float, default=20.0, help="Reference frequency [Hz]")
    parser.add_argument("--tukey-alpha", type=float, default=0.1, help="Tukey window parameter")
    parser.add_argument("--start-taper-M", type=float, default=None,
        help="Length [M] of the waveform's Planck start taper. Default: the "
        "result's waveform_arguments['start_taper_M'] if recorded, else the "
        f"package default ({DEFAULT_START_TAPER_M:g} M).",
    )
    parser.add_argument("--chunk-size", type=int, default=None, help="Batch chunk size (for GPU memory)")
    parser.add_argument("--use-nested-samples", action="store_true",
        help="Use weighted nested samples instead of equal-weight posterior (more samples)",
    )
    parser.add_argument(
        "--spin-remap-backend",
        choices=["auto", "gwsurrogate", "newton", "t0"],
        default="auto",
        help="How to interpret cartesian spins from the posterior when "
             "feeding the JAX likelihood. 'gwsurrogate': spins at "
             "reference_frequency, ODE-remapped to t[0] (matches "
             "--spin-convention fref runs). 'newton': same target via the "
             "JAX Newton solver (legacy). 't0': spins are already at the "
             "surrogate's t[0]; no remap (matches --spin-convention t0 "
             "runs without --post-remap). 'auto' (default) tries to read "
             "the backend from the result's waveform_arguments and falls "
             "back to 'gwsurrogate'.",
    )
    args = parser.parse_args()

    # ── 1. Load bilby result ──────────────────────────────────────────────
    print(f"Loading result from {args.result}")
    result = bilby.core.result.read_in_result(filename=args.result)

    if args.use_nested_samples:
        if result.nested_samples is None:
            raise ValueError("Result contains no nested_samples. Cannot use --use-nested-samples.")
        samples, proposal_ln_weights = prepare_nested_samples(result)
        print(f"  {len(samples)} nested samples (proposal distribution)")
    else:
        samples = result.posterior
        proposal_ln_weights = None
        print(f"  {len(samples)} posterior samples (equal-weight)")

    print(f"  Parameters: {list(samples.columns[:10])}...")

    # ── 2. Load interferometer data ─────────────────────────────────────
    if args.injection_json is not None:
        with open(args.injection_json) as f:
            result.injection_parameters = json.load(f)
        print(f"  Loaded injection parameters from {args.injection_json}")

    geo_model = NRSur7dq4NNModelGeometric()

    # Start taper: must match the run's, or the weights pick up the difference.
    wf_args_run = (result.meta_data.get("likelihood", {}) or {}).get(
        "waveform_arguments", {}) or {}
    if args.start_taper_M is not None:
        start_taper_M = args.start_taper_M
    else:
        start_taper_M = float(wf_args_run.get("start_taper_M", DEFAULT_START_TAPER_M))
        if "start_taper_M" not in wf_args_run:
            print(f"  start_taper_M not recorded in the result; using the default "
                  f"{start_taper_M:g} M (runs with jax-nrsur7dq4-nn <= 0.2.1 had none)")
    print(f"  Start taper: {start_taper_M:g} M")

    if args.ifo_pickle is not None:
        print(f"Loading interferometers from {args.ifo_pickle}")
        ifos = bilby.gw.detector.InterferometerList.from_pickle(args.ifo_pickle)
    elif result.injection_parameters is not None:
        print("Reconstructing interferometers from injection parameters...")
        ifos = reconstruct_interferometers(
            result, geo_model, reference_frequency=args.reference_frequency,
            start_taper_M=start_taper_M,
        )
    else:
        raise ValueError(
            "No interferometer data available. For real events, provide "
            "--ifo-pickle. For injections, ensure the result contains "
            "injection_parameters or use --injection-json."
        )

    lk_meta = result.meta_data["likelihood"]
    duration = lk_meta["duration"]
    sampling_frequency = lk_meta["sampling_frequency"]

    print(f"  Duration: {duration} s, Sampling frequency: {sampling_frequency} Hz")
    print(f"  Interferometers: {[ifo.name for ifo in ifos]}")

    # ── 3. Resolve spin-remap backend ─────────────────────────────────────
    # bilby_run_nrsur7dq4nn.py stamps spin_remap_backend into
    # waveform_arguments. Use it as the default, but let the user override.
    wf_args_meta = lk_meta.get("waveform_arguments", {}) or {}
    detected_backend = wf_args_meta.get("spin_remap_backend")

    if args.spin_remap_backend == "auto":
        if detected_backend in ("gwsurrogate", "newton", "t0"):
            spin_remap_backend = detected_backend
            print(f"  Auto-detected spin_remap_backend = {spin_remap_backend!r} "
                  f"from result metadata")
        else:
            spin_remap_backend = "gwsurrogate"
            print(f"  No spin_remap_backend in result metadata; defaulting "
                  f"to {spin_remap_backend!r}")
    else:
        spin_remap_backend = args.spin_remap_backend
        if detected_backend and detected_backend != spin_remap_backend:
            print(f"  WARNING: requested --spin-remap-backend "
                  f"{spin_remap_backend!r} differs from the backend in the "
                  f"result metadata ({detected_backend!r}). The IS "
                  f"likelihoods will not match the sampler's likelihoods, "
                  f"so the importance weights will reflect that "
                  f"convention difference.")
        else:
            print(f"  Using spin_remap_backend = {spin_remap_backend!r}")

    # ── 4. Construct JAX likelihood ───────────────────────────────────────
    print("Constructing JAX likelihood...")
    jax_like = JAXGravitationalWaveTransient.from_bilby(
        interferometers=ifos,
        duration=duration,
        sampling_frequency=sampling_frequency,
        geometric_model=geo_model,
        tukey_alpha=args.tukey_alpha,
        spin_remap_backend=spin_remap_backend,
        start_taper_M=start_taper_M,
    )

    print(f"  Noise log-likelihood: {jax_like.noise_log_l:.4f}")

    # ── 4. Convert samples ─────────────────────────────────────────────────
    print("Converting samples...")
    ifo_start_time = ifos[0].strain_data.start_time

    params_array = JAXGravitationalWaveTransient.convert_bilby_samples(
        posterior_df=samples,
        ifo_start_time=ifo_start_time,
        reference_frequency=args.reference_frequency,
        geometric_model=geo_model,
        spin_remap_backend=spin_remap_backend,
    )
    print(f"  Params array shape: {params_array.shape}")

    # ── 5. Batched evaluation ─────────────────────────────────────────────
    print("Building batched likelihood function...")
    batched_fn = jax_like.build_batched_log_likelihood(chunk_size=args.chunk_size)

    params_jnp = jnp.array(params_array)

    print("Evaluating (first call includes JIT compilation)...")
    t0 = time.time()
    new_log_likes = batched_fn(params_jnp)
    new_log_likes = np.array(new_log_likes)
    t1 = time.time()
    n_samples = len(samples)
    print(f"  Evaluation time: {t1 - t0:.2f} s for {n_samples} samples")
    print(f"  Throughput: {n_samples / (t1 - t0):.1f} samples/s")

    # ── 6. Compute importance weights and diagnostics ─────────────────────
    old_log_likes = samples["log_likelihood"].values

    ln_w_raw = new_log_likes - old_log_likes
    if proposal_ln_weights is not None:
        ln_w_raw = ln_w_raw + proposal_ln_weights

    ln_weights = ln_w_raw - np.max(ln_w_raw)
    weights = np.exp(ln_weights)
    weights /= np.sum(weights)

    n_eff = 1.0 / np.sum(weights**2)
    efficiency = n_eff / n_samples
    max_weight = np.max(weights)
    entropy = -np.sum(weights * np.log(weights + 1e-300))
    max_entropy = np.log(n_samples)
    kl_divergence = max_entropy - entropy
    perplexity = np.exp(entropy)

    print("\n  === Importance Sampling Diagnostics ===")
    print(f"  Total samples:       {n_samples}")
    print(f"  Effective samples:   {n_eff:.1f} ({100 * efficiency:.1f}%)")
    print(f"  Max weight:          {max_weight:.6f}")
    print(f"  Perplexity:          {perplexity:.1f} ({100 * perplexity / n_samples:.1f}%)")
    print(f"  KL(new||old):        {kl_divergence:.4f} nats")
    ln_w_finite = ln_w_raw[np.isfinite(ln_w_raw)]
    n_zero_weight = n_samples - len(ln_w_finite)
    if n_zero_weight > 0:
        print(f"  Zero-weight samples: {n_zero_weight}")
    print(f"  ln(weight) mean:     {np.mean(ln_w_finite):.4f}")
    print(f"  ln(weight) std:      {np.std(ln_w_finite):.4f}")
    print(f"  ln(weight) range:    [{np.min(ln_w_finite):.2f}, {np.max(ln_w_finite):.2f}]")

    if efficiency > 0.8:
        print("  --> Excellent: likelihoods nearly identical")
    elif efficiency > 0.5:
        print("  --> Good: moderate reweighting")
    elif efficiency > 0.1:
        print("  --> Fair: significant reweighting, check waveform differences")
    else:
        print("  --> Poor: likelihoods differ substantially, results unreliable")

    # ── 7. Build resampled posterior ──────────────────────────────────────
    rng = np.random.default_rng(42)
    n_resample = int(n_eff) if proposal_ln_weights is not None else n_samples
    idx = rng.choice(n_samples, size=n_resample, replace=True, p=weights)
    resampled = samples.iloc[idx].reset_index(drop=True)
    resampled["log_likelihood"] = new_log_likes[idx]

    # ── 8. Save results as bilby Result objects ───────────────────────────
    os.makedirs(args.outdir, exist_ok=True)

    # Original posterior with new likelihoods and weights
    weighted_result = bilby.core.result.Result()
    weighted_result.label = f"{args.label}_weighted"
    weighted_result.outdir = args.outdir
    weighted_result.search_parameter_keys = result.search_parameter_keys
    weighted_result.injection_parameters = result.injection_parameters
    weighted_result.priors = result.priors
    weighted_posterior = samples.copy()
    weighted_posterior["log_likelihood_new"] = new_log_likes
    weighted_posterior["log_likelihood_old"] = old_log_likes
    weighted_posterior["importance_weight"] = np.exp(ln_w_raw)
    if proposal_ln_weights is not None:
        weighted_posterior["proposal_log_weight"] = proposal_ln_weights
    weighted_result.posterior = weighted_posterior
    weighted_result.log_evidence = result.log_evidence
    weighted_result.log_evidence_err = result.log_evidence_err
    weighted_result.save_to_file(extension="json")
    print(f"\n  Saved weighted posterior to {args.outdir}/{args.label}_weighted_result.json")

    # Resampled posterior
    resampled_result = bilby.core.result.Result()
    resampled_result.label = f"{args.label}_resampled"
    resampled_result.outdir = args.outdir
    resampled_result.search_parameter_keys = result.search_parameter_keys
    resampled_result.injection_parameters = result.injection_parameters
    resampled_result.priors = result.priors
    resampled_result.posterior = resampled
    resampled_result.log_evidence = result.log_evidence
    resampled_result.log_evidence_err = result.log_evidence_err
    resampled_result.save_to_file(extension="json")
    print(f"  Saved resampled posterior to {args.outdir}/{args.label}_resampled_result.json")

    # ── 9. Save diagnostics ───────────────────────────────────────────────
    diagnostics = dict(
        use_nested_samples=args.use_nested_samples,
        n_samples=int(n_samples),
        n_resample=int(n_resample),
        n_eff=float(n_eff),
        efficiency=float(efficiency),
        max_weight=float(max_weight),
        perplexity=float(perplexity),
        kl_divergence=float(kl_divergence),
        n_zero_weight=int(n_zero_weight),
        ln_weight_mean=float(np.mean(ln_w_finite)),
        ln_weight_std=float(np.std(ln_w_finite)),
        ln_weight_min=float(np.min(ln_w_finite)),
        ln_weight_max=float(np.max(ln_w_finite)),
        evaluation_time_s=float(t1 - t0),
        throughput_samples_per_s=float(n_samples / (t1 - t0)),
    )
    diag_path = os.path.join(args.outdir, f"{args.label}_diagnostics.json")
    with open(diag_path, "w") as f:
        json.dump(diagnostics, f, indent=2)
    print(f"  Saved diagnostics to {diag_path}")

    # ── 10. Corner plots ─────────────────────────────────────────────────
    print("\nGenerating corner plots...")

    inj_params = result.injection_parameters
    if inj_params is not None:
        inj_params = bilby.gw.conversion.generate_all_bbh_parameters(
            dict(inj_params),
        )

    # Exclude parameters with zero variance (e.g. pinned by DeltaFunction priors)
    plot_params = [
        p for p in result.search_parameter_keys
        if samples[p].std() > 0
    ]

    truth_dict = (
        {p: inj_params[p] for p in plot_params if p in inj_params}
        if inj_params is not None else {}
    )

    # bilby.plot_corner with `parameters={}` produces an empty labels list
    # and crashes on ax.set_xlabel(labels[0]).  Pass None for real-event
    # runs (no injection_parameters), the truth dict otherwise.
    truths_kwarg = truth_dict if truth_dict else None

    # Original posterior
    result.outdir = args.outdir
    result.label = f"{args.label}_original"
    result.plot_corner(
        parameters=truths_kwarg,
        filename=os.path.join(args.outdir, f"{args.label}_corner_original.png"),
    )
    print("  Saved original corner plot")

    # Resampled posterior
    resampled_result.plot_corner(
        parameters=truths_kwarg,
        filename=os.path.join(args.outdir, f"{args.label}_corner_resampled.png"),
    )
    print("  Saved resampled corner plot")

    # Comparison: overlay original and resampled
    try:
        import corner
        import matplotlib.pyplot as plt

        samples_orig = result.posterior[plot_params].values
        samples_resamp = resampled[plot_params].values

        truths = (
            [inj_params.get(p) for p in plot_params] if inj_params else None
        )

        # Expand axis ranges to include injected values with some padding
        plot_range = []
        for i, p in enumerate(plot_params):
            lo = min(samples_orig[:, i].min(), samples_resamp[:, i].min())
            hi = max(samples_orig[:, i].max(), samples_resamp[:, i].max())
            if truths is not None and truths[i] is not None:
                lo = min(lo, truths[i])
                hi = max(hi, truths[i])
            margin = 0.1 * (hi - lo) if hi > lo else 0.1
            plot_range.append((lo - margin, hi + margin))

        fig = corner.corner(
            samples_orig, labels=plot_params, range=plot_range,
            color="#0072C1", hist_kwargs=dict(density=True),
            levels=(1 - np.exp(-0.5), 1 - np.exp(-2)),
            plot_datapoints=False, plot_density=False,
            fill_contours=True, smooth=0.9,
        )
        corner.corner(
            samples_resamp, fig=fig, range=plot_range,
            color="#D55E00", hist_kwargs=dict(density=True),
            levels=(1 - np.exp(-0.5), 1 - np.exp(-2)),
            plot_datapoints=False, plot_density=False,
            fill_contours=True, smooth=0.9,
        )
        if truths is not None:
            corner.overplot_lines(fig, truths, color="tab:orange", lw=1.5)

        # Force axis limits to plot_range so injected values are visible
        ndim = len(plot_params)
        axes = np.array(fig.axes).reshape(ndim, ndim)
        for i in range(ndim):
            for j in range(ndim):
                if j > i:
                    continue
                ax = axes[i, j]
                ax.set_xlim(plot_range[j])
                if i != j:
                    ax.set_ylim(plot_range[i])

        legend_handles = [
            plt.Line2D([], [], color="#0072C1", label="Original"),
            plt.Line2D([], [], color="#D55E00", label="Resampled"),
        ]
        if truths is not None:
            legend_handles.append(
                plt.Line2D([], [], color="tab:orange", ls="-", lw=1.5, label="Injected"),
            )
        fig.legend(handles=legend_handles, loc="upper right", fontsize=12)
        fig.suptitle(
            f"IS efficiency: {100 * efficiency:.1f}%  "
            f"(n_eff={n_eff:.0f}/{n_samples})",
            fontsize=14,
        )
        comp_path = os.path.join(args.outdir, f"{args.label}_corner_comparison.png")
        fig.savefig(comp_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved comparison corner plot to {comp_path}")
    except Exception as e:
        print(f"  Warning: comparison corner plot failed: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()
