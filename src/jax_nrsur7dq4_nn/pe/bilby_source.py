"""Bilby-compatible frequency-domain source model using the JAX NN surrogate.

This module provides a source model function that can be passed directly to
``bilby.gw.WaveformGenerator(frequency_domain_source_model=...)``.

The surrogate produces a time-domain waveform which is switched on with a
Planck taper over its first ``start_taper_M`` (default 300 M) after the
first node at -4300 M, windowed (Tukey), FFT'd, and returned as
frequency-domain polarisations on bilby's ``frequency_array``.  The same
conditioning is used by
:class:`~jax_nrsur7dq4_nn.pe.bilby_likelihood.JAXGravitationalWaveTransient`
so the two paths agree by construction, and by the LAL ``NRSur7dq4`` source
:func:`lal_nrsur7dq4_td_frequency_domain`, which places LAL's samples on the
analysis grid exactly so that NN-vs-LAL comparisons see only the waveforms.

Spin-input convention: the ``a_1, tilt_1, ...`` bilby parameters give
Cartesian spins ``(s1, s2)``.  The default (``spin_remap_backend="t0"``)
interprets these directly as spins at the start of the NN's native time
grid (``t[0] ≈ -4300 M``), which is the frame the NN was trained in.  No
backward dynamics integration runs per likelihood call.  This is the
``f_low=0`` / ``t_ref=t[0]`` convention: the reference time is fixed by
the surrogate, not by the requested spin state, so it is identical for
every parameter point.

For self-consistent PE this is the cheapest, cleanest choice: spin
magnitudes are conserved under precession (so |a_1|, |a_2| priors are
preserved) and isotropic directional priors are approximately preserved
(precession is roughly a rigid rotation).  Posterior samples are
"spins-at-t[0]"; if you need to compare with results reported at
``f_ref = 20 Hz``, forward-integrate the posterior samples after sampling.

For users who need the standard LALSim convention (spins specified at
``reference_frequency``), two opt-in remap backends are available:

  * ``"gwsurrogate"`` — gwsurrogate's ODE backward integration.  Gives t0
    spins numerically identical to ``gwsurrogate.NRSur7dq4(f_ref=...)``,
    correct for strongly-precessing configurations.  Requires either
    ``gwsurrogate_dyn_sur`` in waveform_arguments or a prior call to
    :func:`set_process_dyn_sur`.
  * ``"newton"`` — JAX Newton solver in :mod:`jax_nrsur7dq4_nn.fref`.
    Does not require gwsurrogate at inference time, but can fail to
    converge for strongly precessing systems.

When a remap backend is selected the surrogate is evaluated with the
``t_ref`` returned by the remap so that ``orbphase(t_ref) = 0`` and the
frame is anchored there — matching the ``dynamics_sur(omega_ref=...)``
convention used by gwsurrogate/LAL.
"""

from __future__ import annotations

import logging

import numpy as np
from bilby.gw.conversion import bilby_to_lalsimulation_spins
from bilby.core.utils.constants import solar_mass as SOLAR_MASS_KG

from jax_nrsur7dq4_nn.fref import WaveformDomainError

from jax_nrsur7dq4_nn.constants import (
    MTSUN_SI as _MTSUN_SI,
    MPC_SI as _MPC_SI,
    C_SI as _C_SI,
)

_JIT_NN_FD_PIPELINE_CACHE: dict = {}

# Running tally of rejected parameter points, keyed by reason. A point is
# rejected when the surrogate cannot produce a waveform for it (spin remap out
# of domain, or non-finite output); the source model then returns ``None`` so
# bilby assigns -inf log-likelihood and the sampler moves on. The count gives a
# sense of how much prior volume is being truncated.
_REJECT_COUNTS: dict[str, int] = {}


def _warn_rejected(reason: str, detail: str) -> None:
    """Log a rate-limited warning that a parameter point was rejected.

    During sampling the same out-of-domain region can be hit many thousands of
    times; logging every occurrence would flood the log. Emit on the 1st, 2nd,
    5th, then once per power-of-ten decade (10, 20, 50, 100, ...) so the user
    keeps visibility of the running count without the spam.
    """
    n = _REJECT_COUNTS.get(reason, 0) + 1
    _REJECT_COUNTS[reason] = n
    decade = 10 ** int(np.floor(np.log10(n)))
    if n in (1, 2, 5) or n % decade == 0:
        logging.getLogger("bilby").warning(
            "NRSur7dq4NN: rejected point (%s), occurrence #%d: %s",
            reason, n, detail,
        )


def _get_jit_nn_fd_pipeline(model):
    """Return a memoised eqx.filter_jit wrapping the entire NN→FD pipeline.

    The model is **captured in closure**, not passed as an argument. Passing
    an equinox Module as a JIT arg makes its ~50+ weight tensors dynamic
    inputs, and the per-call binding/dispatch cost on CPU is huge (≳10×
    slower than the captured-closure form). Capturing bakes the weights into
    the trace as constants, matching the benchmark path.

    Cached per ``id(model)`` — typically one entry per process for the
    lifetime of a PE run. Different models (or freshly reloaded ones) get
    their own JIT'd function and their own compilation.
    """
    key = id(model)
    cached = _JIT_NN_FD_PIPELINE_CACHE.get(key)
    if cached is not None:
        return cached

    import equinox as eqx
    import jax.numpy as jnp

    @eqx.filter_jit
    def _f(t_M_eval, sur_params, inclination, phi_ref,
           t_ref, anchor_frame_at_tref,
           valid_mask, start_taper_M, amp, window, dt, t_start, freqs_fft, f_bilby):
        hp_dim, hc_dim = model(
            t_M_eval, sur_params,
            inclination=inclination, phi_ref=phi_ref,
            t_ref=t_ref, anchor_frame_at_tref=anchor_frame_at_tref,
        )
        # Planck switch-on over [T_START, T_START + start_taper_M] (a traced
        # scalar, so changing it does not recompile); 0 keeps the hard mask.
        # t_M_eval is clipped to the native grid, so samples before the start
        # sit at x ≈ 0, where both the taper and the mask vanish.
        tapered = start_taper_M > 0.0
        x = (t_M_eval - NRSUR7DQ4_T_START_M) / jnp.where(tapered, start_taper_M, 1.0)
        mask = valid_mask * jnp.where(tapered, _planck_rise(x, jnp), 1.0)
        hp_t = hp_dim.astype(jnp.float64) * amp * mask * window
        hc_t = hc_dim.astype(jnp.float64) * amp * mask * window
        phase_corr = jnp.exp(-2j * jnp.pi * freqs_fft * t_start)
        hp_f = jnp.fft.rfft(hp_t) * dt * phase_corr
        hc_f = jnp.fft.rfft(hc_t) * dt * phase_corr
        hp_r = jnp.interp(f_bilby, freqs_fft, jnp.real(hp_f), left=0.0, right=0.0)
        hp_i = jnp.interp(f_bilby, freqs_fft, jnp.imag(hp_f), left=0.0, right=0.0)
        hc_r = jnp.interp(f_bilby, freqs_fft, jnp.real(hc_f), left=0.0, right=0.0)
        hc_i = jnp.interp(f_bilby, freqs_fft, jnp.imag(hc_f), left=0.0, right=0.0)
        return hp_r + 1j * hp_i, hc_r + 1j * hc_i

    _JIT_NN_FD_PIPELINE_CACHE[key] = _f
    return _f

class LazyDynSur:
    """Picklable lazy-loading proxy for gwsurrogate's dynamics surrogate.

    gwsurrogate's internal dynamics surrogate contains locally-defined
    functions that cannot be pickled, making it incompatible with
    ``forkserver`` multiprocessing pools.  This proxy is picklable: it
    holds no gwsurrogate state, and loads
    ``gwsurrogate.LoadSurrogate("NRSur7dq4")._sur_dimless.dynamics_sur``
    on first use inside each process, then caches the result.

    Usage in ``waveform_arguments``::

        waveform_arguments = dict(
            geometric_model=geo_model,
            gwsurrogate_dyn_sur=LazyDynSur(),
            ...
        )

    Each worker pays the ~1 s gwsurrogate load cost once, on its first
    likelihood evaluation, rather than at pool construction time.
    """

    def __init__(self):
        self._inner = None

    def _load(self):
        if self._inner is None:
            import gwsurrogate
            sur = gwsurrogate.LoadSurrogate("NRSur7dq4")
            self._inner = sur._sur_dimless.dynamics_sur
        return self._inner

    def __call__(self, *args, **kwargs):
        return self._load()(*args, **kwargs)

    def __getattr__(self, name):
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._load(), name)

    def __reduce__(self):
        # Pickle as a fresh unloaded instance — workers each load gwsurrogate
        # themselves on first use.
        return (self.__class__, ())


_process_model = None
_process_dyn_sur = None


def set_process_model(model) -> None:
    """Set a process-level geometric model used as fallback by the source function.

    For multiprocessing with spawn, call this in the main process (so it can
    evaluate the likelihood locally) and in each worker via a pool initializer.
    Then set ``geometric_model=None`` in ``waveform_arguments`` so that the
    heavy model object is not pickled with the bilby likelihood.
    """
    global _process_model
    _process_model = model


def set_process_dyn_sur(dyn_sur) -> None:
    """Set a process-level gwsurrogate dynamics surrogate for spin remapping.

    Obtain ``dyn_sur`` via::

        sur = gwsurrogate.LoadSurrogate("NRSur7dq4")
        dyn_sur = sur._sur_dimless.dynamics_sur

    For multiprocessing with spawn, call this (or :func:`init_process_gwsurrogate`)
    in each worker initializer.  Then omit ``gwsurrogate_dyn_sur`` from
    ``waveform_arguments`` so the object is not pickled with the likelihood.
    """
    global _process_dyn_sur
    _process_dyn_sur = dyn_sur


def init_process_model() -> None:
    """Pool initializer for spawn workers: loads the surrogate model."""
    from jax_nrsur7dq4_nn import NRSur7dq4NNModelGeometric

    set_process_model(NRSur7dq4NNModelGeometric())


def init_process_gwsurrogate() -> None:
    """Pool initializer for spawn workers: loads the gwsurrogate dynamics surrogate."""
    import gwsurrogate

    sur = gwsurrogate.LoadSurrogate("NRSur7dq4")
    set_process_dyn_sur(sur._sur_dimless.dynamics_sur)


def _tukey_window(N: int, alpha: float) -> np.ndarray:
    """Tukey window identical to ``scipy.signal.windows.tukey``."""
    t = np.linspace(0.0, 1.0, N, endpoint=True)
    w = alpha / 2.0
    return np.where(
        t < w,
        0.5 * (1.0 - np.cos(np.pi * t / w)),
        np.where(t > 1.0 - w, 0.5 * (1.0 - np.cos(np.pi * (1.0 - t) / w)), 1.0),
    )


# ── Start of the waveform ────────────────────────────────────────────────
#
# NRSur7dq4 (and the NN) start at t = -4300 M with ~25% of the peak amplitude,
# well inside the flat part of the Tukey window. Left as is, that step leaks
# into the analysis band, and since the NN and LAL steps fall a fraction of a
# sample apart it dominates NN-vs-LAL comparisons at the 1e-5 mismatch level.
# Both adapters therefore switch the waveform on with the same Planck taper
# over [T_START_M, T_START_M + start_taper_M].

#: NRSur7dq4's first time node [M], where the NN's native grid and LAL's
#: ``f_min = 0`` time series begin.
NRSUR7DQ4_T_START_M = -4300.0

#: Default length of the start taper [M]. The (2,2)-mode frequency at
#: -4300 M + 300 M is below 20 Hz for M >= 65 Msun at any spin (q <= 4,
#: |chi| <= 0.8), and from ~57 Msun for typical spins -- close to the masses
#: below which NRSur7dq4 itself starts above 20 Hz (~55-63 Msun).
DEFAULT_START_TAPER_M = 300.0

#: Default placement of LAL's samples on the analysis grid; see
#: :func:`_condition_td_to_fd_numpy`. ``"auto"`` is exact placement whenever
#: the input is sampled at the analysis rate, as LAL's is.
DEFAULT_TD_PLACEMENT = "auto"

_PLACEMENTS = ("auto", "exact", "linear")


def set_conditioning_defaults(start_taper_M=None, td_placement=None) -> dict:
    """Set the process-wide conditioning defaults of the bilby sources.

    :func:`nrsur7dq4_nn_frequency_domain`, :func:`lal_nrsur7dq4_td_frequency_domain`
    and :class:`~jax_nrsur7dq4_nn.pe.bilby_likelihood.JAXGravitationalWaveTransient`
    (and so the GPU likelihood server) use :data:`DEFAULT_START_TAPER_M` and
    :data:`DEFAULT_TD_PLACEMENT` whenever ``start_taper_M`` / ``td_placement`` are
    not given; the sources read them at call time, the likelihood at construction.
    An explicit waveform or constructor argument always wins. For example,
    ``set_conditioning_defaults(start_taper_M=0, td_placement="linear")``
    reproduces the conditioning of v0.2.1.

    Parameters
    ----------
    start_taper_M : float, optional
        New default start-taper length [M]; ``None`` leaves it unchanged.
    td_placement : {"auto", "exact", "linear"}, optional
        New default placement of LAL's samples; ``None`` leaves it unchanged.

    Returns
    -------
    dict
        The previous defaults, as keyword arguments to restore them with.
    """
    global DEFAULT_START_TAPER_M, DEFAULT_TD_PLACEMENT
    previous = dict(start_taper_M=DEFAULT_START_TAPER_M, td_placement=DEFAULT_TD_PLACEMENT)
    if td_placement is not None:
        if td_placement not in _PLACEMENTS:
            raise ValueError(f"Unknown td_placement={td_placement!r}; choose one of {_PLACEMENTS}.")
        DEFAULT_TD_PLACEMENT = td_placement
    if start_taper_M is not None:
        start_taper_M = float(start_taper_M)
        if not start_taper_M >= 0.0:
            raise ValueError(f"start_taper_M must be >= 0, got {start_taper_M}")
        DEFAULT_START_TAPER_M = start_taper_M
    return previous


def _planck_rise(x, xp=np):
    """Planck taper rising from 0 (``x <= 0``) to 1 (``x >= 1``), C-infinity in between.

    ``xp`` is ``numpy`` or ``jax.numpy``; the arguments of the exponential are
    clipped so neither backend overflows or produces NaN gradients.
    """
    xc = xp.clip(x, 1e-9, 1.0 - 1e-9)
    z = xp.clip(1.0 / xc - 1.0 / (1.0 - xc), -700.0, 700.0)
    return xp.where(x <= 0.0, 0.0, xp.where(x >= 1.0, 1.0, 1.0 / (1.0 + xp.exp(z))))


def planck_start_taper(
    t_M,
    start_taper_M: float | None = None,
    t_start_M: float = NRSUR7DQ4_T_START_M,
) -> np.ndarray:
    """Start-of-waveform window used by the bilby/JAX adapters.

    Parameters
    ----------
    t_M : array_like
        Times in units of the total mass, ``t = 0`` at NRSur7dq4's peak.
    start_taper_M : float, optional
        Taper length [M]; ``None`` takes :data:`DEFAULT_START_TAPER_M`. ``0``
        gives a hard switch-on at ``t_start_M`` (the behaviour of v0.2.1 and
        earlier).
    t_start_M : float
        Start of the waveform [M].

    Returns
    -------
    ndarray
        Weights in ``[0, 1]``: 0 before ``t_start_M``, a Planck rise over
        ``[t_start_M, t_start_M + start_taper_M]``, 1 afterwards.
    """
    t_M = np.asarray(t_M, dtype=np.float64)
    if start_taper_M is None:
        start_taper_M = DEFAULT_START_TAPER_M
    if start_taper_M <= 0.0:
        return (t_M >= t_start_M).astype(np.float64)
    return _planck_rise((t_M - t_start_M) / start_taper_M)


def build_td_grid(
    duration: float,
    sampling_frequency: float,
    post_merger: float = 2.0,
):
    """Construct the TD evaluation grid used by the bilby/JAX adapters.

    The grid is chosen so that the surrogate peak (``t_M = 0``) lands inside
    the buffer with ``post_merger`` seconds of room after it. After the FD
    phase correction ``exp(-2πi f t_start)``, the returned frequency-domain
    strain represents a TD signal whose peak is at ``t = 0`` in the FD
    reference frame — bilby's IFO then shifts that to ``geocent_time``.

    Parameters
    ----------
    duration : float
        Analysis segment duration [s].
    sampling_frequency : float
        Sampling frequency [Hz].
    post_merger : float
        Seconds of buffer space after the waveform peak. Must be large
        enough for the ringdown (≳ 50 M for NRSur7dq4) and the Tukey
        roll-off not to bite into the merger/ringdown. Default 2.0 s.

    Returns
    -------
    N : int
    dt : float
    t_start : float
        First sample's physical time (``t_M = 0`` at ``t = 0``).
    t_phys : np.ndarray of shape (N,)
    """
    if not (0.0 < post_merger <= duration):
        raise ValueError(
            f"post_merger must satisfy 0 < post_merger <= duration, "
            f"got post_merger={post_merger}, duration={duration}"
        )
    N = int(duration * sampling_frequency)
    dt = 1.0 / sampling_frequency
    t_start = -(duration - post_merger)
    t_phys = t_start + np.arange(N) * dt
    return N, dt, t_start, t_phys


def nrsur7dq4_nn_frequency_domain(
    frequency_array,
    mass_1,
    mass_2,
    luminosity_distance,
    a_1,
    tilt_1,
    phi_12,
    a_2,
    tilt_2,
    phi_jl,
    theta_jn,
    phase,
    **kwargs,
):
    """Bilby FD source model wrapping the JAX NRSur7dq4 neural surrogate.

    This function has the same signature as ``bilby.gw.source.lal_binary_black_hole``
    and can be used as a drop-in replacement via::

        wfg = bilby.gw.WaveformGenerator(
            duration=..., sampling_frequency=...,
            frequency_domain_source_model=nrsur7dq4_nn_frequency_domain,
            waveform_arguments=dict(geometric_model=geo_model),
        )

    Parameters
    ----------
    frequency_array : ndarray
        Frequencies [Hz] at which bilby wants the strain.
    mass_1, mass_2 : float
        Component masses in solar masses (mass_1 >= mass_2).
    luminosity_distance : float
        Luminosity distance in Mpc.
    a_1, a_2 : float
        Dimensionless spin magnitudes.
    tilt_1, tilt_2 : float
        Spin tilt angles [rad].
    phi_12, phi_jl : float
        Spin azimuthal angles [rad].
    theta_jn : float
        Inclination angle between total angular momentum and line of sight [rad].
    phase : float
        Reference phase [rad].
    **kwargs
        Must contain ``geometric_model`` (:class:`NRSur7dq4NNModelGeometric`).
        Optional keys:

        ``duration``, ``sampling_frequency``, ``tukey_alpha``,
        ``reference_frequency``, ``minimum_frequency``

        ``start_taper_M`` : float
            Length [M] of the Planck taper that switches the waveform on at
            its first node, -4300 M. Default :data:`DEFAULT_START_TAPER_M`
            (300 M; see :func:`set_conditioning_defaults`); the LAL adapter :func:`lal_nrsur7dq4_td_frequency_domain`
            and :class:`~jax_nrsur7dq4_nn.pe.bilby_likelihood.JAXGravitationalWaveTransient`
            apply the same taper. ``0`` restores the hard switch-on of
            v0.2.1 and earlier.

        ``spin_remap_backend`` : ``"t0"`` (default), ``"gwsurrogate"``, or
            ``"newton"``.
            ``"t0"`` skips the spin remap and feeds the bilby cartesian spins
            directly to the NN as spins at ``t[0] ≈ -4300 M`` (the start of
            the surrogate's native grid).  No gwsurrogate dependency at
            evaluation time, no per-call ODE/Newton solve, fixed reference
            time across the prior.  See module docstring for the prior
            interpretation.
            ``"gwsurrogate"`` and ``"newton"`` interpret the cartesian spins
            at ``reference_frequency`` (standard LALSim convention) and
            remap them to ``t[0]`` per-call.  ``"gwsurrogate"`` uses ODE
            backward integration and requires either ``gwsurrogate_dyn_sur``
            below or a prior call to :func:`set_process_dyn_sur`.
            ``"newton"`` uses the JAX-based solver in
            :mod:`jax_nrsur7dq4_nn.fref` and needs no gwsurrogate at
            inference time but can fail for strongly precessing systems.

        ``gwsurrogate_dyn_sur`` : gwsurrogate dynamics surrogate object.
            Required when ``spin_remap_backend="gwsurrogate"`` unless
            :func:`set_process_dyn_sur` was called beforehand; ignored by
            the ``"t0"`` and ``"newton"`` backends.  Obtain via::

                sur = gwsurrogate.LoadSurrogate("NRSur7dq4")
                dyn_sur = sur._sur_dimless.dynamics_sur

    Returns
    -------
    dict
        ``{'plus': h_plus(f), 'cross': h_cross(f)}`` as complex ndarrays
        of the same length as *frequency_array*.
    """
    import jax.numpy as jnp

    geometric_model = kwargs.get("geometric_model") or _process_model
    if geometric_model is None:
        raise RuntimeError(
            "No geometric model available. Either pass geometric_model in "
            "waveform_arguments or call set_process_model() first."
        )
    duration = float(kwargs.get("duration", 8.0))
    f_s = float(kwargs.get("sampling_frequency", 4096.0))
    tukey_alpha = float(kwargs.get("tukey_alpha", 0.1))
    f_ref = float(kwargs.get("reference_frequency", 20.0))
    post_merger = float(kwargs.get("post_merger", 2.0))
    start_taper_M = float(kwargs.get("start_taper_M", DEFAULT_START_TAPER_M))

    # ── 1. Convert bilby spin parameters → Cartesian + inclination ───────
    # For NRSur7dq4, spins are defined at the starting frequency.
    # We pass f_ref to lalsimulation for the frame rotation; this should
    # be set to the starting frequency of the waveform (f_min ≈ 20 Hz).
    iota, s1x, s1y, s1z, s2x, s2y, s2z = bilby_to_lalsimulation_spins(
        theta_jn=theta_jn,
        phi_jl=phi_jl,
        tilt_1=tilt_1,
        tilt_2=tilt_2,
        phi_12=phi_12,
        a_1=a_1,
        a_2=a_2,
        mass_1=mass_1 * SOLAR_MASS_KG,
        mass_2=mass_2 * SOLAR_MASS_KG,
        reference_frequency=f_ref,
        phase=phase,
    )

    q = mass_1 / mass_2
    M_total = mass_1 + mass_2
    M_total_sec = M_total * _MTSUN_SI

    # ── 2. Spin convention: cartesian spins → NN input ───────────────────
    # bilby_to_lalsimulation_spins returns cartesian (s1, s2) in the L-aligned
    # frame.  The default ``t0`` backend interprets these directly as spins
    # at the surrogate's t[0]; the ``gwsurrogate``/``newton`` backends treat
    # them as spins at reference_frequency and remap to t[0] per-call.
    chiA_at_fref = np.array([s1x, s1y, s1z])
    chiB_at_fref = np.array([s2x, s2y, s2z])

    spin_remap_backend = kwargs.get("spin_remap_backend", "t0")

    # The remap backends can request a spin state the surrogate cannot
    # represent (e.g. a low-total-mass system whose waveform starts above the
    # requested reference_frequency, so omega_ref < omega_0). Such points raise
    # WaveformDomainError; we reject them by returning None so bilby assigns
    # -inf log-likelihood and the sampler moves on, rather than crashing the
    # whole run. Config errors (unknown backend, missing dyn_sur) are *not*
    # WaveformDomainError and still propagate.
    try:
        if spin_remap_backend == "t0":
            sur_params_remap = np.concatenate(
                [[q], chiA_at_fref, chiB_at_fref]
            )
            _remap_info = {"t_ref": None}
        elif spin_remap_backend == "gwsurrogate":
            dyn_sur = kwargs.get("gwsurrogate_dyn_sur") or _process_dyn_sur
            if dyn_sur is None:
                raise RuntimeError(
                    "spin_remap_backend='gwsurrogate' requires a gwsurrogate "
                    "dynamics surrogate. Pass gwsurrogate_dyn_sur in "
                    "waveform_arguments, or call set_process_dyn_sur() / "
                    "init_process_gwsurrogate() before evaluating the likelihood."
                )
            from jax_nrsur7dq4_nn.pe.spin_remap_gwsur import find_input_spins_gwsur
            sur_params_remap, _remap_info = find_input_spins_gwsur(
                dyn_sur, q, chiA_at_fref, chiB_at_fref,
                f_ref_Hz=f_ref, M_total_Msun=M_total,
            )
        elif spin_remap_backend == "newton":
            from jax_nrsur7dq4_nn.fref import find_input_spins_at_fref_Hz
            sur_params_remap, _remap_info = find_input_spins_at_fref_Hz(
                geometric_model, q, chiA_at_fref, chiB_at_fref,
                f_ref_Hz=f_ref, M_total_Msun=M_total,
            )
        else:
            raise ValueError(
                f"Unknown spin_remap_backend={spin_remap_backend!r}. "
                "Choose 't0', 'gwsurrogate', or 'newton'."
            )
    except WaveformDomainError as exc:
        _warn_rejected("spin remap out of domain", str(exc))
        return None

    sur_params = jnp.asarray(sur_params_remap, dtype=jnp.float64)

    # ── 3. Build time grid and evaluate surrogate ────────────────────────
    # Grid places the surrogate peak (t_M=0) at t=0 with `post_merger`
    # seconds of buffer after it, so the ringdown is captured and the
    # Tukey roll-off never touches the merger.
    N, dt, t_start, t_phys = build_td_grid(duration, f_s, post_merger)
    t_M = t_phys / M_total_sec

    t_native_min = float(geometric_model.t_native[0])
    t_native_max = float(geometric_model.t_native[-1])

    t_M_jax = jnp.array(t_M, dtype=jnp.float64)
    valid_mask = (t_M_jax >= t_native_min) & (t_M_jax <= t_native_max)
    t_M_eval = jnp.clip(t_M_jax, t_native_min, t_native_max)

    # For the remap backends, reuse the reference time computed by the remap.
    # gwsurrogate fixes t_ref from the requested spins-at-f_ref state, then
    # evolves from that epoch. For the ``t0`` backend, t_ref is None and the
    # NN's natural t[0] frame is used (no orbphase shift, no quaternion
    # rotation).
    #
    # t_ref_M must be a JAX scalar (not Python float) when non-None: eqx.filter_jit
    # treats Python scalars as static, so a fresh compilation would fire on every
    # likelihood evaluation when t_ref drifts (~8s/call vs ~20ms steady-state).
    # ``None`` and tracer are distinct trace types, so the t0 path keeps its own
    # compiled trace and is unaffected.
    t_ref_M_val = _remap_info["t_ref"]
    anchor_frame = t_ref_M_val is not None
    t_ref_M = (jnp.asarray(t_ref_M_val, dtype=jnp.float64)
               if anchor_frame else None)

    # ── 3-5. JIT'd block: model eval → amp/mask/taper/window → FFT → interp ──
    # Pre-build all dynamic JAX arrays so eqx.filter_jit treats them as
    # dynamic (Python floats would be static and trigger a recompile per
    # likelihood evaluation).
    amp = M_total_sec * _C_SI / (luminosity_distance * _MPC_SI)
    window = jnp.array(_tukey_window(N, tukey_alpha), dtype=jnp.float64)
    freqs_fft = jnp.array(np.fft.rfftfreq(N, d=dt), dtype=jnp.float64)
    f_bilby = jnp.array(frequency_array, dtype=jnp.float64)

    h_plus_j, h_cross_j = _get_jit_nn_fd_pipeline(geometric_model)(
        t_M_eval, sur_params,
        jnp.asarray(iota, dtype=jnp.float64),
        jnp.asarray(phase, dtype=jnp.float64),
        t_ref_M, anchor_frame,
        valid_mask,
        jnp.asarray(start_taper_M, dtype=jnp.float64),
        jnp.asarray(amp, dtype=jnp.float64),
        window,
        jnp.asarray(dt, dtype=jnp.float64),
        jnp.asarray(t_start, dtype=jnp.float64),
        freqs_fft, f_bilby,
    )
    h_plus = np.array(h_plus_j)
    h_cross = np.array(h_cross_j)

    # Guard against non-finite output (e.g. NN extrapolation blow-up at the
    # edge of the training range). Reject the point rather than feeding NaN/inf
    # into the likelihood, which would poison the evidence integral.
    if not (np.all(np.isfinite(h_plus)) and np.all(np.isfinite(h_cross))):
        _warn_rejected(
            "non-finite waveform",
            f"q={q:.4f}, M_total={M_total:.2f} Msun, "
            f"backend={spin_remap_backend}",
        )
        return None

    return dict(plus=h_plus, cross=h_cross)


def _condition_td_to_fd_numpy(
    t_raw: np.ndarray,
    hp_raw: np.ndarray,
    hc_raw: np.ndarray,
    frequency_array: np.ndarray,
    duration: float,
    sampling_frequency: float,
    tukey_alpha: float = 0.1,
    post_merger: float = 2.0,
    placement: str = "auto",
) -> dict:
    """Numpy mirror of the Tukey/FFT/epoch conditioning used by the JAX path.

    Places a peak-aligned TD waveform on :func:`build_td_grid`'s canonical
    grid (peak at ``t = 0`` inside a ``post_merger``-second buffer), applies
    a Tukey window, FFTs, applies the ``exp(-2πi f t_start)`` epoch correction,
    and linearly interpolates onto bilby's ``frequency_array``.

    Steps and constants match :func:`nrsur7dq4_nn_frequency_domain`'s
    post-evaluation conditioning, so any TD waveform passed through here is
    bilby-compatible in the same frame as the NN adapter. The start taper is
    not applied here; :func:`lal_nrsur7dq4_td_frequency_domain` applies it to
    the input series first.

    Placement. The input samples generally sit a fraction ``eps`` of a sample
    off the analysis grid (LAL's epoch is ``-4300 M``, not a grid time).
    ``placement="exact"`` puts them on the grid indices at or below them and
    applies the remaining delay ``eps * dt`` (``0 <= eps < 1``) as
    ``exp(-2πi f eps dt)`` after the FFT, which is exact for a band-limited
    signal; it requires the input to be uniformly sampled at the analysis
    rate and raises otherwise. ``placement="linear"`` linearly interpolates
    onto the grid (the behaviour of v0.2.1 and earlier), which leaves a
    relative error of ``(2π f dt)² eps (1 - eps) / 2`` — a few per cent near
    merger at 2048 Hz. ``placement="auto"`` (default) is ``"exact"`` when the
    input is sampled at the analysis rate and ``"linear"`` otherwise, so any
    input accepted by v0.2.1 is still accepted.

    Parameters
    ----------
    t_raw : ndarray
        Sample times [s] of the input TD, with ``t = 0`` at NRSur7dq4's peak
        (the peak of the total amplitude summed over modes).
    hp_raw, hc_raw : ndarray
        Plus/cross polarisations [strain] sampled at ``t_raw``.
    frequency_array : ndarray
        Target frequency grid [Hz] supplied by bilby's WaveformGenerator.
    duration, sampling_frequency : float
        Analysis-segment specification — must match the bilby WaveformGenerator.
    tukey_alpha : float
    post_merger : float
        Post-peak buffer [s]. Default 2.0 s; same as the NN path's default.
    placement : {"auto", "exact", "linear"}
        How the input samples are moved onto the analysis grid (see above).

    Returns
    -------
    dict
        ``{'plus': h_plus(f), 'cross': h_cross(f)}``.
    """
    N, dt, t_start, t_phys = build_td_grid(duration, sampling_frequency, post_merger)
    t_raw = np.asarray(t_raw, dtype=np.float64)
    hp_raw = np.asarray(hp_raw, dtype=np.float64)
    hc_raw = np.asarray(hc_raw, dtype=np.float64)
    freqs_fft = np.fft.rfftfreq(N, d=dt)

    n_raw = len(t_raw)
    on_analysis_rate = (
        n_raw >= 2
        and abs((t_raw[-1] - t_raw[0]) / ((n_raw - 1) * dt) - 1.0) <= 1e-9
        and np.max(np.abs(np.diff(t_raw) / dt - 1.0)) <= 1e-6
    )
    if placement == "auto":
        placement = "exact" if on_analysis_rate else "linear"

    if placement == "linear":
        hp_t = np.interp(t_phys, t_raw, hp_raw, left=0.0, right=0.0)
        hc_t = np.interp(t_phys, t_raw, hc_raw, left=0.0, right=0.0)
        delay = 0.0
    elif placement == "exact":
        if not on_analysis_rate:
            raise ValueError(
                "placement='exact' needs the input sampled uniformly at the analysis "
                f"rate (dt = {dt:g} s); resample it first or use placement='linear'."
            )
        # Grid index at or below each sample (as the v0.2.1-era referee-check
        # conditioning did, so untapered results agree); the 1e-9 keeps an
        # on-grid series on its own indices despite rounding in t_raw.
        s = (t_raw[0] - t_start) / dt
        m = int(np.floor(s + 1e-9))
        delay = (s - m) * dt     # raw sample k sits at t_phys[m + k] + delay, 0 <= delay < dt
        k0, k1 = max(0, -m), min(n_raw, N - m)

        def _place(h):
            x = np.zeros(N)
            if k1 > k0:
                x[m + k0:m + k1] = h[k0:k1]
            return x

        hp_t, hc_t = _place(hp_raw), _place(hc_raw)
    else:
        raise ValueError(f"Unknown placement={placement!r}; choose one of {_PLACEMENTS}.")

    w = _tukey_window(N, tukey_alpha)
    hp_t = hp_t * w
    hc_t = hc_t * w

    # The grid series is h(t + delay); the extra exp(-2πi f delay) undoes that.
    phase_corr = np.exp(-2j * np.pi * freqs_fft * (t_start + delay))

    hp_f = np.fft.rfft(hp_t) * dt * phase_corr
    hc_f = np.fft.rfft(hc_t) * dt * phase_corr

    f_arr = np.asarray(frequency_array)
    h_plus = (np.interp(f_arr, freqs_fft, hp_f.real, left=0.0, right=0.0)
              + 1j * np.interp(f_arr, freqs_fft, hp_f.imag, left=0.0, right=0.0))
    h_cross = (np.interp(f_arr, freqs_fft, hc_f.real, left=0.0, right=0.0)
               + 1j * np.interp(f_arr, freqs_fft, hc_f.imag, left=0.0, right=0.0))

    return dict(plus=h_plus, cross=h_cross)


def lal_nrsur7dq4_td_frequency_domain(
    frequency_array,
    mass_1,
    mass_2,
    luminosity_distance,
    a_1,
    tilt_1,
    phi_12,
    a_2,
    tilt_2,
    phi_jl,
    theta_jn,
    phase,
    **kwargs,
):
    """Bilby FD source model wrapping LAL ``NRSur7dq4`` via TD + custom conditioning.

    Drop-in alternative to :func:`nrsur7dq4_nn_frequency_domain` that calls
    ``lalsimulation.SimInspiralChooseTDWaveform`` with the ``NRSur7dq4``
    approximant, keeps LAL's time axis (t = 0 at NRSur7dq4's peak, the NN
    adapter's convention), and feeds it through the same start taper and
    Tukey-window + FFT + epoch-correction conditioning used by the NN adapter
    (:func:`planck_start_taper`, :func:`_condition_td_to_fd_numpy`). LAL's
    samples are placed on the analysis grid exactly: on the grid indices at or
    below them, with the remaining sub-sample delay applied in the frequency
    domain.

    Use this to compare NN-vs-NRSur posteriors with conditioning held fixed:
    the only thing that differs between this source model and
    :func:`nrsur7dq4_nn_frequency_domain` is the underlying TD waveform.
    Bilby's native ``lal_binary_black_hole`` path goes through ``SimInspiralFD``
    with Planck-taper + high-pass instead, so it conflates conditioning with
    waveform content.

    Spin convention
    ---------------
    Cartesian spins are interpreted at ``reference_frequency`` (LALSim
    convention).  This is equivalent to the JAX adapter's ``"gwsurrogate"`` /
    ``"newton"`` ``spin_remap_backend`` — for an apples-to-apples comparison,
    run the NN side with ``spin_remap_backend="gwsurrogate"``.

    Parameters
    ----------
    frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12,
    a_2, tilt_2, phi_jl, theta_jn, phase
        Same as :func:`nrsur7dq4_nn_frequency_domain`.
    **kwargs
        Recognised keys:

        ``duration``, ``sampling_frequency``, ``tukey_alpha``, ``post_merger``
            Analysis-grid parameters; must match the bilby WaveformGenerator.
        ``reference_frequency`` : float
            f_ref [Hz]. Spins are defined here.
        ``minimum_frequency`` : float
            Analysis ``f_min`` [Hz]. Default 20.
        ``lal_f_min`` : float
            ``f_min`` passed to ``SimInspiralChooseTDWaveform`` [Hz]. Default
            ``0.0``, which LAL interprets as "use the surrogate's full native
            span and apply no Planck taper" — this matches gwsurrogate's
            ``f_low=0`` mode and the JAX adapter's behaviour, so the only
            difference between this source and the NN source is the underlying
            waveform content. LAL also accepts any value above the
            surrogate's native ``f_min`` for the requested mass/spin
            (≈ 11 Hz for a M ~ 95 M⊙ system at moderate spin); intermediate
            values raise a ``RuntimeError`` from LAL.
        ``start_taper_M`` : float
            Length [M] of the Planck taper switching the waveform on at
            -4300 M; same default (:data:`DEFAULT_START_TAPER_M`, 300 M) and
            meaning as in :func:`nrsur7dq4_nn_frequency_domain`. Keep the two equal in
            NN-vs-LAL comparisons. Intended for ``lal_f_min = 0``, where
            LAL's series starts at -4300 M.
        ``td_placement`` : ``"auto"``, ``"exact"`` or ``"linear"``
            How LAL's samples are moved onto the analysis grid (default
            :data:`DEFAULT_TD_PLACEMENT`, ``"auto"``, which is exact for LAL's
            series); ``"linear"`` reproduces v0.2.1 (see
            :func:`_condition_td_to_fd_numpy`).

    Returns
    -------
    dict
        ``{'plus': h_plus(f), 'cross': h_cross(f)}`` on ``frequency_array``.
    """
    import lal
    import lalsimulation as lalsim

    duration = float(kwargs.get("duration", 4.0))
    f_s = float(kwargs.get("sampling_frequency", 4096.0))
    tukey_alpha = float(kwargs.get("tukey_alpha", 0.1))
    post_merger = float(kwargs.get("post_merger", 2.0))
    f_ref = float(kwargs.get("reference_frequency", 20.0))
    lal_f_min = float(kwargs.get("lal_f_min", 0.0))
    start_taper_M = float(kwargs.get("start_taper_M", DEFAULT_START_TAPER_M))
    td_placement = kwargs.get("td_placement", DEFAULT_TD_PLACEMENT)

    # ── 1. Convert bilby spin parameters → Cartesian + inclination ───────
    iota, s1x, s1y, s1z, s2x, s2y, s2z = bilby_to_lalsimulation_spins(
        theta_jn=theta_jn,
        phi_jl=phi_jl,
        tilt_1=tilt_1,
        tilt_2=tilt_2,
        phi_12=phi_12,
        a_1=a_1,
        a_2=a_2,
        mass_1=mass_1 * SOLAR_MASS_KG,
        mass_2=mass_2 * SOLAR_MASS_KG,
        reference_frequency=f_ref,
        phase=phase,
    )

    # ── 2. Generate TD waveform via LAL ──────────────────────────────────
    wfdict = lal.CreateDict()
    approx = lalsim.GetApproximantFromString("NRSur7dq4")
    dt = 1.0 / f_s
    m1_kg = float(mass_1) * lal.MSUN_SI
    m2_kg = float(mass_2) * lal.MSUN_SI
    dist_m = float(luminosity_distance) * 1e6 * lal.PC_SI

    try:
        hp_ts, hc_ts = lalsim.SimInspiralChooseTDWaveform(
            m1_kg, m2_kg,
            float(s1x), float(s1y), float(s1z),
            float(s2x), float(s2y), float(s2z),
            dist_m, float(iota), float(phase),
            0.0, 0.0, 0.0,
            dt, lal_f_min, f_ref, wfdict, approx,
        )
    except RuntimeError:
        # NRSur7dq4 raises RuntimeError (XLAL domain error) when the requested
        # f_low/f_ref is below the surrogate's minimum omega for the given
        # mass/spin configuration.  Return None so bilby maps this sample to
        # -inf log-likelihood and the sampler skips it.
        return None
    hp_raw = np.asarray(hp_ts.data.data, dtype=np.float64)
    hc_raw = np.asarray(hc_ts.data.data, dtype=np.float64)
    epoch = hp_ts.epoch.gpsSeconds + hp_ts.epoch.gpsNanoSeconds * 1e-9
    t_raw = epoch + np.arange(len(hp_raw)) * dt

    # ── 3. Time axis: LAL's epoch already puts NRSur7dq4's t = 0 (peak of the
    #    total amplitude summed over modes) at t = 0, the same convention as
    #    gwsurrogate and the NN adapter (agreement ~1e-11 in mismatch). Do NOT
    #    re-align on the peak of |h+|^2 + |hx|^2 seen by this observer: for
    #    inclined, precessing systems that peak is shifted by ~1 M, a
    #    parameter-dependent time offset worth tens of nats at SNR 25.
    t_aligned = t_raw

    # ── 4. Start taper, as a function of t / M exactly as in the NN adapter ──
    if start_taper_M > 0.0:
        M_total_sec = (float(mass_1) + float(mass_2)) * _MTSUN_SI
        w_start = planck_start_taper(t_aligned / M_total_sec, start_taper_M)
        hp_raw = hp_raw * w_start
        hc_raw = hc_raw * w_start

    # ── 5. Exact placement + Tukey + FFT + epoch correction (as NN adapter) ──
    return _condition_td_to_fd_numpy(
        t_aligned, hp_raw, hc_raw, frequency_array,
        duration=duration,
        sampling_frequency=f_s,
        tukey_alpha=tukey_alpha,
        post_merger=post_merger,
        placement=td_placement,
    )
