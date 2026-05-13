"""Bilby-compatible frequency-domain source model using the JAX NN surrogate.

This module provides a source model function that can be passed directly to
``bilby.gw.WaveformGenerator(frequency_domain_source_model=...)``.

The surrogate produces a time-domain waveform which is windowed (Tukey),
FFT'd, and returned as frequency-domain polarisations on bilby's
``frequency_array``.  The same conditioning is used by
:class:`~jax_nrsur7dq4_nn.bilby_likelihood.JAXGravitationalWaveTransient`
so the two paths agree by construction.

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

import numpy as np
from bilby.gw.conversion import bilby_to_lalsimulation_spins
from bilby.core.utils.constants import solar_mass as SOLAR_MASS_KG

_MTSUN_SI: float = 4.925491025543576e-06
_MPC_SI: float = 3.085677581491367e+22
_C_SI: float = 299792458.0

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
        from jax_nrsur7dq4_nn.fref import find_input_spins_gwsur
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
    t_ref_M = _remap_info["t_ref"]
    anchor_frame = t_ref_M is not None

    hp_dim, hc_dim = geometric_model(
        t_M_eval, sur_params, inclination=iota, phi_ref=phase,
        t_ref=t_ref_M, anchor_frame_at_tref=anchor_frame,
    )

    # ── 3. Physical amplitude scaling + mask + window ────────────────────
    amp = M_total_sec * _C_SI / (luminosity_distance * _MPC_SI)
    hp_t = hp_dim.astype(jnp.float64) * amp * valid_mask
    hc_t = hc_dim.astype(jnp.float64) * amp * valid_mask

    window = jnp.array(_tukey_window(N, tukey_alpha), dtype=jnp.float64)
    hp_t = hp_t * window
    hc_t = hc_t * window

    # ── 4. FFT + normalisation + phase correction ────────────────────────
    freqs_fft = np.fft.rfftfreq(N, d=dt)
    phase_corr = jnp.exp(-2j * jnp.pi * jnp.array(freqs_fft, dtype=jnp.float64) * t_start)

    hp_f = jnp.fft.rfft(hp_t) * dt * phase_corr
    hc_f = jnp.fft.rfft(hc_t) * dt * phase_corr

    # ── 5. Interpolate onto bilby's frequency_array ──────────────────────
    f_fft = jnp.array(freqs_fft, dtype=jnp.float64)
    f_bilby = jnp.array(frequency_array, dtype=jnp.float64)

    hp_r = jnp.interp(f_bilby, f_fft, jnp.real(hp_f), left=0.0, right=0.0)
    hp_i = jnp.interp(f_bilby, f_fft, jnp.imag(hp_f), left=0.0, right=0.0)
    hc_r = jnp.interp(f_bilby, f_fft, jnp.real(hc_f), left=0.0, right=0.0)
    hc_i = jnp.interp(f_bilby, f_fft, jnp.imag(hc_f), left=0.0, right=0.0)

    h_plus = np.array(hp_r + 1j * hp_i)
    h_cross = np.array(hc_r + 1j * hc_i)

    return dict(plus=h_plus, cross=h_cross)
