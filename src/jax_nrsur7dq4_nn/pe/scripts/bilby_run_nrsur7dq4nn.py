#!/usr/bin/env python
"""Bilby + dynesty (or bilby_mcmc) PE run using the JAX NRSur7dq4 NN surrogate.

Supports two modes, selected via the ``mode`` key in the YAML config:

  * ``injection``: inject a signal into simulated zero noise across the configured 
    detectors. and recover it.  The ``--waveform`` flag selects the recovery template:

      - ``nn`` (default): JAX neural-network surrogate via
        ``nrsur7dq4_nn_frequency_domain``.
      - ``lal-td``: LAL ``NRSur7dq4`` via ``SimInspiralChooseTDWaveform``
        and the same Tukey+FFT+epoch conditioning as the NN path
        (``lal_nrsur7dq4_td_frequency_domain``).  Use this for an
        apples-to-apples NN-vs-NRSur posterior comparison.

  * ``real-event``: fetch open data for a named GW event, estimate the PSD
    from off-source data, and run PE.

Parallelisation uses bilby's built-in multiprocessing pool with the
``forkserver`` start method.  The forkserver is started before JAX is
imported so that worker processes get a clean Python without JAX threads.
XLA intra-op multithreading is disabled so that the pool alone handles
parallelism.

Usage
-----
    # Dump example configs for both modes:
    python bilby_run_nrsur7dq4nn.py --dump-config injection
    python bilby_run_nrsur7dq4nn.py --dump-config real-event

    # Run from a config file:
    python bilby_run_nrsur7dq4nn.py --config my_run.yaml
    python bilby_run_nrsur7dq4nn.py --config my_run.yaml --npool 60

    # CLI flags override the corresponding YAML values:
    python bilby_run_nrsur7dq4nn.py --config my_run.yaml --npoints 2000 --dlogz 0.05

    # Boolean overrides work in both directions:
    python bilby_run_nrsur7dq4nn.py --config my_run.yaml --quick
    python bilby_run_nrsur7dq4nn.py --config my_run.yaml --no-quick
    python bilby_run_nrsur7dq4nn.py --config my_run.yaml --no-resume
    python bilby_run_nrsur7dq4nn.py --config my_run.yaml --post-remap
    python bilby_run_nrsur7dq4nn.py --config my_run.yaml --no-post-remap
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys


# ── Example YAML templates ────────────────────────────────────────────────────

EXAMPLE_YAML_INJECTION = """\
# ── Mode ──────────────────────────────────────────────────────────────────────
mode: injection            # injection | real-event

# ── Output ────────────────────────────────────────────────────────────────────
outdir: outdir_nrsur7dq4nn
label: nrsur7dq4nn_injection   # spin convention is appended automatically

# ── Sampler ───────────────────────────────────────────────────────────────────
sampler: dynesty           # dynesty | bilby_mcmc

# dynesty
npool: 60
npoints: 1000
naccept: 60
maxmcmc: 5000
dlogz: 0.1

# bilby_mcmc (ignored when sampler: dynesty)
nsamples: 1000
ntemps: 8
L1steps: 100

# Likelihood backend. 'gpu-batcher' batches log_L across all dynesty
# workers on a single GPU server (nn + spin_convention=t0 only).
likelihood_backend: bilby-cpu     # bilby-cpu | gpu-batcher
gpu_batch_window_ms: 2.0          # gpu-batcher: time window to fill a batch (ms)
gpu_max_batch: 64                 # gpu-batcher: max batch per JIT call
gpu_timing: false                 # gpu-batcher: log avg_gpu_rt/avg_inter_call per worker

# ── Waveform ──────────────────────────────────────────────────────────────────
nn_h5path: null              # path to NN surrogate h5 file; null → default path in package
waveform: nn               # nn | lal-td | lal-fd
spin_convention: t0        # t0 | fref  (ignored for lal-td)
post_remap: false          # remap t0 posterior to f_ref after sampling
f_ref_remap_hz: null       # target f_ref for post_remap; null → reference_frequency
remap_backend: gwsurrogate # post_remap backend: gwsurrogate | nn  (gwsurrogate is exact; nn is fast but unreliable on strongly-precessing systems)

# Inject with a different template than recovery (injection mode only).
# null → use the recovery template (default).
injection_waveform: null         # null | nn | lal-td | lal-fd
injection_spin_convention: t0    # t0 | fref  (used only when injection_waveform: nn)

# ── Data / signal ─────────────────────────────────────────────────────────────
detectors: [H1, L1]
duration: 4.0              # seconds
sampling_frequency: 4096.0 # Hz
minimum_frequency: 20.0    # Hz
reference_frequency: 20.0  # Hz
start_taper_M: 300.0       # Planck switch-on over the waveform's first 300 M (nn and lal-td)
psd_gap: 8.0               # seconds between end of analysis segment and start of PSD segment

injection_parameters:
  mass_1: 56.0
  mass_2: 39.0
  a_1: 0.1
  tilt_1: 0.5
  phi_12: 1.7
  a_2: 0.05
  tilt_2: 1.0
  phi_jl: 0.3
  luminosity_distance: 400.0
  theta_jn: 0.4
  psi: 2.659
  phase: 1.3
  geocent_time: 1126259642.413
  ra: 1.375
  dec: -1.2108

# ── Priors ────────────────────────────────────────────────────────────────────
# NRSur7dq4 validity: mass_ratio in [1/4, 1], spins in [0, 0.8]
# chirp_mass and luminosity_distance bounds are event-specific
chirp_mass_min: 20.0
chirp_mass_max: 100.0
luminosity_distance_min: 10.0
luminosity_distance_max: 2000.0

# Pin all parameters except chirp_mass, geocent_time, phase to injection values
# (uses DeltaFunction for dynesty; narrow Uniform for bilby_mcmc).
# Useful for diagnostic 3-way (NN-fref / NN-t0+remap / LAL-TD) experiments.
pin_mode: none             # none | chirp-time-phase

# ── Misc ──────────────────────────────────────────────────────────────────────
no_resume: false
no_plot: false              # skip result.plot_corner() (slow for large posteriors)
sampling_only: false        # sampling only: skip SNR/per-detector/corner/remap (run post-processing on a CPU node)
quick: false
"""

EXAMPLE_YAML_REAL_EVENT = """\
# ── Mode ──────────────────────────────────────────────────────────────────────
mode: real-event           # injection | real-event

# ── Output ────────────────────────────────────────────────────────────────────
outdir: outdir_nrsur7dq4nn_gw190521
label: nrsur7dq4nn_gw190521   # spin convention is appended automatically

# ── Sampler ───────────────────────────────────────────────────────────────────
sampler: dynesty           # dynesty | bilby_mcmc

# dynesty
npool: 60
npoints: 1000
naccept: 60
maxmcmc: 5000
dlogz: 0.1

# bilby_mcmc (ignored when sampler: dynesty)
nsamples: 1000
ntemps: 8
L1steps: 100

# Likelihood backend. 'gpu-batcher' batches log_L across all dynesty
# workers on a single GPU server (nn + spin_convention=t0 only).
likelihood_backend: bilby-cpu     # bilby-cpu | gpu-batcher
gpu_batch_window_ms: 2.0          # gpu-batcher: time window to fill a batch (ms)
gpu_max_batch: 64                 # gpu-batcher: max batch per JIT call
gpu_timing: false                 # gpu-batcher: log avg_gpu_rt/avg_inter_call per worker

# ── Waveform ──────────────────────────────────────────────────────────────────
nn_h5path: null              # path to NN surrogate h5 file; null → default path in package
waveform: nn               # nn | lal-td | lal-fd
spin_convention: t0        # t0 | fref  (ignored for lal-td)
post_remap: false          # remap t0 posterior to f_ref after sampling
f_ref_remap_hz: null       # target f_ref for post_remap; null → reference_frequency
remap_backend: gwsurrogate # post_remap backend: gwsurrogate | nn  (gwsurrogate is exact; nn is fast but unreliable on strongly-precessing systems)

# ── Data ──────────────────────────────────────────────────────────────────────
event: "GW190521"          # passed to bilby.gw.utils.get_event_time
detectors: [H1, L1, V1]
duration: 8.0              # seconds
sampling_frequency: 1024.0 # Hz
minimum_frequency: 11.0    # Hz
reference_frequency: 11.0  # Hz
start_taper_M: 300.0       # Planck switch-on over the waveform's first 300 M (nn and lal-td)
roll_off: 1.0              # Tukey roll-off (seconds)
psd_duration: 1024         # seconds of off-source data for PSD estimation
psd_gap: 8.0               # seconds between end of analysis segment and start of PSD segment
# start_time_offset: how far before trigger_time the analysis segment begins
start_time_offset: 2.0     # seconds  (start_time = trigger_time - start_time_offset)

# ── Priors ────────────────────────────────────────────────────────────────────
# NRSur7dq4 validity: mass_ratio in [1/4, 1], spins in [0, 0.8]
# chirp_mass and luminosity_distance bounds are event-specific
chirp_mass_min: 70.0
chirp_mass_max: 150.0
luminosity_distance_min: 10.0
luminosity_distance_max: 10000.0

# ── Misc ──────────────────────────────────────────────────────────────────────
no_resume: false
no_plot: false              # skip result.plot_corner() (slow for large posteriors)
sampling_only: false        # sampling only: skip SNR/per-detector/corner/remap (run post-processing on a CPU node)
quick: false
"""


def dump_example_config(mode: str) -> None:
    """Print an example YAML config for *mode* and exit."""
    if mode == "injection":
        print(EXAMPLE_YAML_INJECTION)
    elif mode == "real-event":
        print(EXAMPLE_YAML_REAL_EVENT)
    else:
        print(f"Unknown mode '{mode}'. Choose 'injection' or 'real-event'.",
              file=sys.stderr)
        sys.exit(1)


def load_yaml(path: str) -> dict:
    """Load and return the YAML config at *path*."""
    try:
        import yaml
    except ImportError:
        print("PyYAML is required. Install with: pip install pyyaml", file=sys.stderr)
        sys.exit(1)
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        print(f"Config file '{path}' did not parse as a YAML mapping.", file=sys.stderr)
        sys.exit(1)
    return cfg


def cfg_get(cfg: dict, key: str, default=None):
    """Return cfg[key] if present and not None, else default."""
    v = cfg.get(key)
    return default if v is None else v


def main():
    # ── CLI ───────────────────────────────────────────────────────────────
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", metavar="FILE",
        help="Path to YAML config file (required unless --dump-config is used).",
    )
    parser.add_argument(
        "--dump-config", metavar="MODE", choices=["injection", "real-event"],
        help="Print an example YAML config for MODE (injection | real-event) "
             "and exit. Redirect to a file to save: "
             "--dump-config injection > my_injection.yaml",
    )
    # CLI overrides — all optional; each overrides the YAML value when supplied.
    parser.add_argument("--npool",    type=int,   default=None, help="Override: number of workers")
    parser.add_argument("--sampler",  choices=["dynesty", "bilby_mcmc"], default=None,
                        help="Override: sampler")
    parser.add_argument("--npoints",  type=int,   default=None, help="Override: [dynesty] live points")
    parser.add_argument("--naccept",  type=int,   default=None, help="Override: [dynesty] naccept")
    parser.add_argument("--maxmcmc",  type=int,   default=None, help="Override: [dynesty] maxmcmc")
    parser.add_argument("--dlogz",    type=float, default=None, help="Override: [dynesty] dlogz")
    parser.add_argument("--nsamples", type=int,   default=None, help="Override: [bilby_mcmc] nsamples")
    parser.add_argument("--ntemps",   type=int,   default=None, help="Override: [bilby_mcmc] ntemps")
    parser.add_argument("--L1steps",  type=int,   default=None, help="Override: [bilby_mcmc] L1steps")
    parser.add_argument(
        "--waveform", choices=["nn", "lal-td", "lal-fd"], default=None,
        help="Override: recovery template (nn | lal-td | lal-fd)",
    )
    parser.add_argument(
        "--spin-convention", choices=["t0", "fref"], default=None,
        dest="spin_convention",
        help="Override: spin convention (t0 | fref)",
    )
    parser.add_argument(
        "--post-remap", action=argparse.BooleanOptionalAction, default=None,
        help="Override: remap t0 posterior to f_ref after sampling "
             "(--no-post-remap to disable even if YAML says true)",
    )
    parser.add_argument(
        "--f-ref-remap-hz", type=float, default=None,
        dest="f_ref_remap_hz",
        help="Override: target f_ref (Hz) for --post-remap",
    )
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=None,
        help="Override: resume from checkpoint "
             "(--no-resume to disable even if YAML says no_resume: false)",
    )
    parser.add_argument(
        "--quick", action=argparse.BooleanOptionalAction, default=None,
        help="Override: fast test mode "
             "(--no-quick to disable even if YAML says quick: true)",
    )
    parser.add_argument(
        "--sampling-only", action=argparse.BooleanOptionalAction, default=None,
        dest="sampling_only",
        help="Override: --sampling-only skips post-processing; "
             "--no-sampling-only forces post-processing even if YAML says "
             "sampling_only: true (use on CPU job to process a GPU result).",
    )
    parser.add_argument(
        "--pin-mode", choices=["none", "chirp-time-phase"], default=None,
        dest="pin_mode",
        help="Override: pin all params except chirp_mass / geocent_time / "
             "phase to injection values (injection mode only).",
    )
    parser.add_argument(
        "--injection-waveform", choices=["nn", "lal-td", "lal-fd"], default=None,
        dest="injection_waveform",
        help="Override: template used to generate the injection signal "
             "(injection mode only). Defaults to the recovery template.",
    )
    parser.add_argument(
        "--injection-spin-convention", choices=["t0", "fref"], default=None,
        dest="injection_spin_convention",
        help="Override: spin convention for injection_waveform=nn "
             "(ignored otherwise).",
    )
    parser.add_argument(
        "--likelihood-backend", choices=["bilby-cpu", "gpu-batcher"],
        default=None, dest="likelihood_backend",
        help="Override: 'bilby-cpu' (default) runs bilby's Python "
             "log_L per worker; 'gpu-batcher' ships params to a single "
             "GPU server that batches across workers (nn-t0 only).",
    )
    parser.add_argument(
        "--gpu-batch-window-ms", type=float, default=None,
        dest="gpu_batch_window_ms",
        help="Override: [gpu-batcher] time window to fill a batch (ms).",
    )
    parser.add_argument(
        "--gpu-max-batch", type=int, default=None,
        dest="gpu_max_batch",
        help="Override: [gpu-batcher] max batch size per JIT call.",
    )

    args = parser.parse_args()

    # ── --dump-config shortcircuit ────────────────────────────────────────
    if args.dump_config:
        dump_example_config(args.dump_config)
        sys.exit(0)

    if not args.config:
        parser.error("--config FILE is required (or use --dump-config to get a template).")

    # ── Load YAML ─────────────────────────────────────────────────────────
    cfg = load_yaml(args.config)

    # ── Merge: CLI wins over YAML ─────────────────────────────────────────
    def resolve(cli_val, yaml_key, default=None):
        """Return CLI value if not None, else YAML value, else default."""
        if cli_val is not None:
            return cli_val
        return cfg_get(cfg, yaml_key, default)

    mode = cfg_get(cfg, "mode")
    if mode not in ("injection", "real-event"):
        print(f"Config 'mode' must be 'injection' or 'real-event', got: {mode!r}",
              file=sys.stderr)
        sys.exit(1)

    outdir           = cfg_get(cfg, "outdir", "outdir_nrsur7dq4nn")
    label_base       = cfg_get(cfg, "label",  "nrsur7dq4nn_run")
    sampler          = resolve(args.sampler,         "sampler",          "dynesty")
    npool            = resolve(args.npool,           "npool",            1)
    npoints          = resolve(args.npoints,         "npoints",          1000)
    naccept          = resolve(args.naccept,         "naccept",          60)
    maxmcmc          = resolve(args.maxmcmc,         "maxmcmc",          5000)
    dlogz            = resolve(args.dlogz,           "dlogz",            0.1)
    nsamples         = resolve(args.nsamples,        "nsamples",         1000)
    ntemps           = resolve(args.ntemps,          "ntemps",           8)
    L1steps          = resolve(args.L1steps,         "L1steps",          100)
    waveform         = resolve(args.waveform,        "waveform",         "nn")
    spin_convention  = resolve(args.spin_convention, "spin_convention",  "t0")
    post_remap       = resolve(args.post_remap,      "post_remap",       False)
    f_ref_remap_hz   = resolve(args.f_ref_remap_hz,  "f_ref_remap_hz",   None)
    remap_backend    = str(resolve(None,              "remap_backend",    "gwsurrogate"))
    no_plot          = bool(resolve(None,             "no_plot",          False))
    sampling_only    = bool(resolve(args.sampling_only, "sampling_only",   False))
    quick            = resolve(args.quick,           "quick",            False)
    pin_mode         = resolve(args.pin_mode,        "pin_mode",         "none")
    injection_waveform        = resolve(args.injection_waveform,        "injection_waveform",        None)
    injection_spin_convention = resolve(args.injection_spin_convention, "injection_spin_convention", "t0")
    likelihood_backend        = resolve(args.likelihood_backend,        "likelihood_backend",        "bilby-cpu")
    gpu_batch_window_ms       = resolve(args.gpu_batch_window_ms,       "gpu_batch_window_ms",       2.0)
    gpu_max_batch             = resolve(args.gpu_max_batch,             "gpu_max_batch",             64)
    gpu_timing                = bool(resolve(None,                     "gpu_timing",                False))

    # --resume / --no-resume on the CLI maps to the YAML's no_resume key.
    # CLI args.resume is True/False/None; YAML no_resume is kept for
    # back-compatibility with existing config files.
    if args.resume is not None:
        resume = args.resume
    else:
        resume = not cfg_get(cfg, "no_resume", False)

    # Physical settings
    detectors          = cfg_get(cfg, "detectors",          ["H1", "L1"])
    duration           = cfg_get(cfg, "duration",           4.0)
    sampling_frequency = cfg_get(cfg, "sampling_frequency", 4096.0)
    minimum_frequency  = cfg_get(cfg, "minimum_frequency",  20.0)
    reference_frequency= cfg_get(cfg, "reference_frequency",20.0)
    # None → the package default (bilby_source.DEFAULT_START_TAPER_M, 300 M)
    start_taper_M      = cfg_get(cfg, "start_taper_M",      None)

    # Prior bounds
    chirp_mass_min           = cfg_get(cfg, "chirp_mass_min",           20.0)
    chirp_mass_max           = cfg_get(cfg, "chirp_mass_max",           100.0)
    luminosity_distance_min  = cfg_get(cfg, "luminosity_distance_min",  10.0)
    luminosity_distance_max  = cfg_get(cfg, "luminosity_distance_max",  2000.0)

    # ── Validate flag combinations ────────────────────────────────────────
    if post_remap and spin_convention != "t0":
        print("Error: post_remap is only meaningful with spin_convention=t0; "
              "an fref-convention posterior is already in the target frame.",
              file=sys.stderr)
        sys.exit(1)

    if waveform in ("lal-td", "lal-fd"):
        if post_remap:
            print(f"Error: post_remap does not apply to waveform={waveform}: LAL is "
                  "intrinsically in the f_ref spin convention.", file=sys.stderr)
            sys.exit(1)
        # spin_convention is silently ignored for both LAL paths

    if pin_mode not in ("none", "chirp-time-phase"):
        print(f"Error: pin_mode must be 'none' or 'chirp-time-phase', got: "
              f"{pin_mode!r}", file=sys.stderr)
        sys.exit(1)
    if pin_mode != "none" and mode != "injection":
        print("Error: pin_mode is only supported in injection mode "
              "(injection_parameters needed as truth values).", file=sys.stderr)
        sys.exit(1)

    if injection_waveform is not None:
        if mode != "injection":
            print("Error: injection_waveform is only meaningful in injection "
                  "mode.", file=sys.stderr)
            sys.exit(1)
        if injection_waveform not in ("nn", "lal-td", "lal-fd"):
            print(f"Error: injection_waveform must be 'nn', 'lal-td', or 'lal-fd', got: "
                  f"{injection_waveform!r}", file=sys.stderr)
            sys.exit(1)

    if quick:
        npoints  = 100
        naccept  = 20
        maxmcmc  = 1000
        dlogz    = 1.0
        nsamples = 300
        ntemps   = 4

    # ── Label (spin convention suffix, waveform prefix) ───────────────────
    if waveform == "lal-td":
        label = f"{label_base}_lal_td"
    elif waveform == "lal-fd":
        label = f"{label_base}_lal_fd"
    else:
        label = f"{label_base}_{spin_convention}"

    if pin_mode == "chirp-time-phase":
        label = f"{label}_pinned_mctp"

    if injection_waveform is not None and injection_waveform != waveform:
        inj_tag = injection_waveform.replace("-", "")
        if injection_waveform == "nn":
            inj_tag = f"nn_{injection_spin_convention}"
        label = f"{label}_inj_{inj_tag}"

    # ── Import heavy dependencies (after forkserver is already running) ───
    import jax
    jax.config.update("jax_enable_x64", True)

    import numpy as np
    import bilby

    from jax_nrsur7dq4_nn import NRSur7dq4NNModelGeometric
    from jax_nrsur7dq4_nn.pe import (
        DEFAULT_START_TAPER_M,
        LazyDynSur,
        lal_nrsur7dq4_td_frequency_domain,
        nrsur7dq4_nn_frequency_domain,
    )

    if start_taper_M is None:
        start_taper_M = DEFAULT_START_TAPER_M
    start_taper_M = float(start_taper_M)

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

    # ── Waveform / source model ───────────────────────────────────────────
    def _build_wfg(wf_kind: str, spin_conv: str):
        """Build a bilby WaveformGenerator for ``wf_kind`` ('nn' | 'lal-td' | 'lal-fd')."""
        if wf_kind == "lal-td":
            wfa = dict(
                duration=duration,
                sampling_frequency=sampling_frequency,
                reference_frequency=reference_frequency,
                lal_f_min=0.0,
                start_taper_M=start_taper_M,
                catch_waveform_errors=True,
            )
            src = lal_nrsur7dq4_td_frequency_domain
        elif wf_kind == "lal-fd":
            # Use bilby's built-in lal_binary_black_hole source which calls
            # SimInspiralChooseFDWaveform — LAL applies its own TD→FD
            # conditioning internally, distinct from our custom lal-td path.
            wfa = dict(
                waveform_approximant="NRSur7dq4",
                reference_frequency=reference_frequency,
                minimum_frequency=minimum_frequency,
                catch_waveform_errors=True,
            )
            src = bilby.gw.source.lal_binary_black_hole
        else:
            nn_h5path = cfg_get(cfg, "nn_h5path", None)
            geo = (NRSur7dq4NNModelGeometric(h5path=nn_h5path) if nn_h5path
                   else NRSur7dq4NNModelGeometric())
            backend = "t0" if spin_conv == "t0" else "gwsurrogate"
            wfa = dict(
                geometric_model=geo,
                duration=duration,
                sampling_frequency=sampling_frequency,
                reference_frequency=reference_frequency,
                spin_remap_backend=backend,
                start_taper_M=start_taper_M,
                catch_waveform_errors=True,
            )
            if backend == "gwsurrogate":
                wfa["gwsurrogate_dyn_sur"] = LazyDynSur()
            src = nrsur7dq4_nn_frequency_domain

        return bilby.gw.WaveformGenerator(
            duration=duration,
            sampling_frequency=sampling_frequency,
            frequency_domain_source_model=src,
            waveform_arguments=wfa,
        )

    waveform_generator = _build_wfg(waveform, spin_convention)

    if injection_waveform is None or injection_waveform == waveform:
        injection_waveform_generator = waveform_generator
    else:
        injection_waveform_generator = _build_wfg(
            injection_waveform, injection_spin_convention,
        )

    # ── Interferometers ───────────────────────────────────────────────────
    ifos = bilby.gw.detector.InterferometerList(detectors)

    # Apply the config's minimum_frequency to every detector.  Bilby otherwise
    # defaults each detector to 20 Hz, so the analysis band (enforced downstream
    # via ifo.frequency_mask in the likelihood) would silently ignore the config.
    for ifo in ifos:
        ifo.minimum_frequency = minimum_frequency

    if mode == "injection":
        injection_parameters = cfg_get(cfg, "injection_parameters")
        if injection_parameters is None:
            print("Config must contain an 'injection_parameters' mapping for "
                  "mode=injection.", file=sys.stderr)
            sys.exit(1)

        ifos.set_strain_data_from_zero_noise(
            sampling_frequency=sampling_frequency,
            duration=duration,
            start_time=injection_parameters["geocent_time"] - duration + 2.0,
        )
        ifos.inject_signal(
            waveform_generator=injection_waveform_generator,
            parameters=injection_parameters,
        )
        trigger_time = injection_parameters["geocent_time"]

    else:  # real-event
        from bilby.gw.detector.psd import PowerSpectralDensity
        from bilby.gw.utils import get_event_time
        from gwpy.timeseries import TimeSeries

        event = cfg_get(cfg, "event")
        if event is None:
            print("Config must contain an 'event' key for mode=real-event.",
                  file=sys.stderr)
            sys.exit(1)
        roll_off          = cfg_get(cfg, "roll_off",          1.0)
        psd_duration      = cfg_get(cfg, "psd_duration",      1024)
        start_time_offset = cfg_get(cfg, "start_time_offset", 2.0)
        psd_gap           = cfg_get(cfg, "psd_gap", 8.0)

        trigger_time = get_event_time(str(event))
        start_time   = trigger_time - start_time_offset
        end_time     = start_time + duration

        for ifo in ifos:
            print(f"Getting analysis segment data for {ifo.name}")
            analysis_data = TimeSeries.fetch_open_data(ifo.name, start_time, end_time)
            ifo.strain_data.set_from_gwpy_timeseries(analysis_data)
            ifo.strain_data.roll_off = roll_off

        psd_start    = start_time + duration + psd_gap          # gap keeps PSD comfortably off-source
        psd_end      = psd_start + psd_duration
        tukey_alpha  = 2 * roll_off / duration
        overlap      = duration / 2

        for ifo in ifos:
            print(f"Getting PSD segment data for {ifo.name}")
            psd_data = TimeSeries.fetch_open_data(ifo.name, psd_start, psd_end)
            psd = psd_data.psd(
                fftlength=duration, overlap=overlap,
                window=("tukey", tukey_alpha), method="median",
            )
            ifo.power_spectral_density = PowerSpectralDensity(
                frequency_array=psd.frequencies.value, psd_array=psd.value,
            )

    # ── Priors ────────────────────────────────────────────────────────────
    priors = bilby.gw.prior.BBHPriorDict()

    priors["geocent_time"] = bilby.core.prior.Uniform(
        minimum=trigger_time - 0.1,
        maximum=trigger_time + 0.1,
        name="geocent_time",
        latex_label="$t_c$",
        unit="$s$",
    )
    # Constrain to NRSur7dq4 validity range
    priors["mass_ratio"] = bilby.core.prior.Uniform(
        name="mass_ratio", minimum=1.0 / 4.0, maximum=1.0,
    )
    priors["a_1"] = bilby.core.prior.Uniform(name="a_1", minimum=0.0, maximum=0.8)
    priors["a_2"] = bilby.core.prior.Uniform(name="a_2", minimum=0.0, maximum=0.8)
    priors["chirp_mass"] = bilby.core.prior.Uniform(
        name="chirp_mass",
        minimum=chirp_mass_min,
        maximum=chirp_mass_max,
        unit="$M_{\\odot}$",
    )
    priors["tilt_1"]  = bilby.core.prior.analytical.Sine(name="tilt_1")
    priors["tilt_2"]  = bilby.core.prior.analytical.Sine(name="tilt_2")
    priors["phi_12"]  = bilby.core.prior.Uniform(
        name="phi_12", minimum=0, maximum=2 * np.pi, boundary="periodic")
    priors["phi_jl"]  = bilby.core.prior.Uniform(
        name="phi_jl", minimum=0, maximum=2 * np.pi, boundary="periodic")
    priors["luminosity_distance"] = bilby.gw.prior.UniformSourceFrame(
        name="luminosity_distance", cosmology="Planck15_LAL",
        minimum=luminosity_distance_min, maximum=luminosity_distance_max,
        unit="Mpc",
    )
    priors["dec"]     = bilby.core.prior.analytical.Cosine(name="dec")
    priors["ra"]      = bilby.core.prior.Uniform(
        name="ra", minimum=0, maximum=2 * np.pi, boundary="periodic")
    priors["theta_jn"]= bilby.core.prior.analytical.Sine(name="theta_jn")
    priors["psi"]     = bilby.core.prior.Uniform(
        name="psi", minimum=0, maximum=np.pi, boundary="periodic")
    priors["phase"]   = bilby.core.prior.Uniform(
        name="phase", minimum=0, maximum=2 * np.pi, boundary="periodic")

    # Remove component mass Constraint priors to work around a bilby 2.8.0 bug
    # where sample_subset_constrained fails with size=1 and Constraint priors.
    # The chirp_mass and mass_ratio priors already enforce valid mass ranges.
    for key in ["mass_1", "mass_2"]:
        if key in priors and isinstance(priors[key], bilby.core.prior.Constraint):
            del priors[key]

    if mode == "injection" and quick:
        # Tight-but-not-pointlike Uniforms. DeltaFunction breaks bilby_mcmc
        # diagnostic plots (constant-chain histogram). Too-narrow Uniforms
        # also break: if the prior range is smaller than the adaptive
        # proposal scale, every proposal is rejected and the chain never
        # moves. Widths below are narrow enough to speed convergence yet
        # wide enough that MCMC can mix.
        narrow_widths = dict(
            luminosity_distance=40.0,
            ra=0.1, dec=0.1, psi=0.2,
        )
        for key, half_width in narrow_widths.items():
            v = injection_parameters[key]
            priors[key] = bilby.core.prior.Uniform(
                minimum=v - half_width, maximum=v + half_width, name=key,
            )

    if pin_mode == "chirp-time-phase":
        # Pin every PE parameter except chirp_mass, geocent_time, phase to its
        # injection truth.  Use DeltaFunction with dynesty (handled cleanly)
        # and narrow Uniform with bilby_mcmc (DeltaFunction breaks the chain
        # diagnostic histogram, and too-narrow Uniforms stall the adaptive
        # proposal — see the `quick` block above).
        m1 = float(injection_parameters["mass_1"])
        m2 = float(injection_parameters["mass_2"])
        if m2 > m1:
            m1, m2 = m2, m1
        truth_mass_ratio = m2 / m1

        truths = {
            "mass_ratio":          truth_mass_ratio,
            "a_1":                 float(injection_parameters["a_1"]),
            "a_2":                 float(injection_parameters["a_2"]),
            "tilt_1":              float(injection_parameters["tilt_1"]),
            "tilt_2":              float(injection_parameters["tilt_2"]),
            "phi_12":              float(injection_parameters["phi_12"]),
            "phi_jl":              float(injection_parameters["phi_jl"]),
            "theta_jn":            float(injection_parameters["theta_jn"]),
            "luminosity_distance": float(injection_parameters["luminosity_distance"]),
            "ra":                  float(injection_parameters["ra"]),
            "dec":                 float(injection_parameters["dec"]),
            "psi":                 float(injection_parameters["psi"]),
        }

        if sampler == "dynesty":
            for key, v in truths.items():
                priors[key] = bilby.core.prior.DeltaFunction(peak=v, name=key)
        else:  # bilby_mcmc — narrow Uniform around truth
            half_widths = dict(
                mass_ratio=0.01,
                a_1=0.01, a_2=0.01,
                tilt_1=0.05, tilt_2=0.05,
                phi_12=0.05, phi_jl=0.05,
                theta_jn=0.05,
                luminosity_distance=20.0,
                ra=0.02, dec=0.02, psi=0.05,
            )
            for key, v in truths.items():
                hw = half_widths[key]
                priors[key] = bilby.core.prior.Uniform(
                    minimum=v - hw, maximum=v + hw, name=key,
                )

    # ── Likelihood ────────────────────────────────────────────────────────
    # Detect a cached sampling result so we can skip the GPU server when
    # bilby is going to load it directly.  bilby appends injection info to
    # the label so the exact filename isn't predictable; glob for any
    # *_result.json in outdir instead.
    import glob as _glob
    _sampling_cached = (
        resume  # True when no_resume: false — bilby will load the cached result
        and bool(_glob.glob(os.path.join(outdir, "*_result.json")))
    )

    gpu_server_proc = None
    gpu_server_conns = None
    if likelihood_backend == "gpu-batcher" and not _sampling_cached:
        if waveform != "nn" or spin_convention != "t0":
            raise ValueError(
                "likelihood_backend=gpu-batcher requires waveform=nn and "
                f"spin_convention=t0; got waveform={waveform!r}, "
                f"spin_convention={spin_convention!r}."
            )
        from jax_nrsur7dq4_nn.pe.gpu_likelihood_proxy import make_gpu_likelihood_pool
        gpu_log_path = os.path.join(outdir, f"{label}_gpu_server.log")
        os.makedirs(outdir, exist_ok=True)
        print(f"[gpu-batcher] starting GPU server "
              f"(batch_window_ms={gpu_batch_window_ms}, "
              f"max_batch={gpu_max_batch}, log={gpu_log_path})",
              file=sys.stderr)
        gpu_server_proc, gpu_server_conns, _gpu_mgr, likelihood = (
            make_gpu_likelihood_pool(
                interferometers=ifos,
                duration=duration,
                sampling_frequency=sampling_frequency,
                reference_frequency=reference_frequency,
                spin_remap_backend="t0",
                batch_window_s=gpu_batch_window_ms / 1000.0,
                max_batch=gpu_max_batch,
                npool=npool,
                log_path=gpu_log_path,
                timing=gpu_timing,
                start_taper_M=start_taper_M,
            )
        )
    else:
        if likelihood_backend == "gpu-batcher" and _sampling_cached:
            print("[gpu-batcher] cached result found — skipping GPU server, "
                  "using CPU likelihood for post-processing only",
                  file=sys.stderr)
        likelihood = bilby.gw.GravitationalWaveTransient(
            interferometers=ifos,
            waveform_generator=waveform_generator,
            priors=priors,
        )

    # For the gpu-batcher path the sampling likelihood is a GPULikelihoodProxy
    # which doesn't implement waveform_generator, compute_snrs, or
    # compute_per_detector_log_likelihood.  Build a standard CPU likelihood
    # here so that bilby's post-processing (SNR computation, per-detector
    # log-likelihoods, corner-plot metadata) works correctly.  This is only
    # used after sampling completes; it never touches the GPU.
    _postproc_likelihood = (
        bilby.gw.GravitationalWaveTransient(
            interferometers=ifos,
            waveform_generator=waveform_generator,
            priors=priors,
        )
        if likelihood_backend == "gpu-batcher"
        else likelihood
    )

    # ── Post-processing conversion function ──────────────────────────────
    # Mutable ref so the conversion_fn can stop the GPU server before bilby
    # spawns its post-processing worker pool.  The GPU server holds the JAX
    # model (~4-8 GB CPU RAM); freeing it before 64 SNR-computation workers
    # spawn prevents OOM on 128 GB nodes.
    _gpu_server_ref = {"proc": gpu_server_proc, "conns": gpu_server_conns}

    def _conversion_fn(s, likelihood=None, priors=None, npool=1):
        # Stop the GPU server as the first thing in post-processing so its
        # memory is released before bilby's SNR/per-detector worker pool starts.
        if _gpu_server_ref["proc"] is not None:
            from jax_nrsur7dq4_nn.pe.gpu_likelihood_server import (
                stop_gpu_server as _stop)
            print("[gpu-batcher] stopping GPU server before post-processing",
                  file=sys.stderr)
            _stop(_gpu_server_ref["proc"], _gpu_server_ref["conns"],
                  timeout=30.0)
            _gpu_server_ref["proc"] = None
            _gpu_server_ref["conns"] = None
        if sampling_only:
            # Skip SNR and per-detector computation entirely; just convert
            # parameters so bilby can save the result.  Run post-processing
            # on a CPU node by re-running with the cached result.
            return bilby.gw.conversion.generate_all_bbh_parameters(
                s, likelihood=None, priors=priors, npool=1)
        # Cap post-processing pool: bilby passes npool=<sampling_npool> (e.g.
        # 64) but each worker holds a CPU waveform + bilby/LAL overhead; 16
        # workers is plenty for SNR computation and avoids RAM exhaustion.
        _postproc_npool = min(npool, 16) if likelihood_backend == "gpu-batcher" \
            else npool
        return bilby.gw.conversion.generate_all_bbh_parameters(
            s, likelihood=_postproc_likelihood, priors=priors,
            npool=_postproc_npool)

    # ── Sampling ──────────────────────────────────────────────────────────
    common_kwargs = dict(
        likelihood=likelihood,
        priors=priors,
        npool=npool,
        resume=resume,
        outdir=outdir,
        label=label,
        conversion_function=_conversion_fn,
    )
    if mode == "injection":
        common_kwargs["injection_parameters"] = injection_parameters

    try:
        if sampler == "dynesty":
            result = bilby.run_sampler(
                sampler="dynesty",
                npoints=npoints,
                sample="acceptance-walk",
                naccept=naccept,
                maxmcmc=maxmcmc,
                dlogz=dlogz,
                **common_kwargs,
            )
        else:  # bilby_mcmc
            result = bilby.run_sampler(
                sampler="bilby_mcmc",
                nsamples=nsamples,
                ntemps=ntemps,
                L1steps=L1steps,
                printdt=60,
                check_point_delta_t=600,
                **common_kwargs,
            )
    finally:
        if _gpu_server_ref.get("proc") is not None:
            from jax_nrsur7dq4_nn.pe.gpu_likelihood_server import stop_gpu_server
            print("[gpu-batcher] shutting down GPU server", file=sys.stderr)
            stop_gpu_server(_gpu_server_ref["proc"], _gpu_server_ref["conns"],
                            timeout=30.0)
            _gpu_server_ref["proc"] = None

    # Strip the non-serializable JAX model from metadata so bilby can save
    # as JSON (portable across astropy / dill versions). The gpu-batcher
    # proxy has no waveform_generator, so the entry may be absent.
    lk_meta = (result.meta_data or {}).get("likelihood") or {}
    wf_args = lk_meta.get("waveform_arguments")
    if wf_args is not None:
        wf_args.pop("geometric_model", None)
        wf_args.pop("gwsurrogate_dyn_sur", None)
    result.save_to_file(extension="json")

    ifos.to_pickle(outdir=outdir, label=label)

    if not no_plot and not sampling_only:
        result.plot_corner()

    # ── Post-sampling: spin-convention follow-up ──────────────────────────
    result_path = os.path.join(outdir, f"{label}_result.json")

    remap_module = "jax_nrsur7dq4_nn.pe.scripts.remap_posterior_t0_to_fref"

    if post_remap and not sampling_only:
        import subprocess
        f_ref_target = f_ref_remap_hz if f_ref_remap_hz is not None else reference_frequency
        print(
            f"\n[post-remap] forward-remapping posterior to f_ref="
            f"{f_ref_target} Hz via {remap_module}",
            file=sys.stderr,
        )
        subprocess.run(
            [
                sys.executable, "-m", remap_module, result_path,
                "--f-ref-hz", str(f_ref_target),
                "--sampling-fref-hz", str(reference_frequency),
                "--remap-backend", remap_backend,
            ],
            check=True,
        )
    elif waveform == "nn" and spin_convention == "t0":
        print(
            "\n[NOTE] Posterior is in the t[0] spin convention. "
            "To convert to the standard f_ref convention, run:\n"
            f"    nrsur7dq4nn-remap-posterior {result_path}",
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
