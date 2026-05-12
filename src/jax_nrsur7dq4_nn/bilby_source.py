"""Bilby-compatible frequency-domain source model using the JAX NN surrogate.

This module provides a source model function that can be passed directly to
``bilby.gw.WaveformGenerator(frequency_domain_source_model=...)``.

The surrogate produces a time-domain waveform which is windowed (Tukey),
FFT'd, and returned as frequency-domain polarisations on bilby's
``frequency_array``.  The same conditioning is used by
:class:`~jax_nrsur7dq4_nn.bilby_likelihood.JAXGravitationalWaveTransient`
so the two paths agree by construction.

Spin-input convention: the ``a_1, tilt_1, ...`` bilby parameters give
Cartesian spins ``(s1, s2)`` interpreted at ``reference_frequency`` — the
standard LALSimulation / PE convention.  The JAX NN itself is trained with
spins at the start of its native time grid (~-4300 M); these two references
differ substantially for strongly-precessing systems because the spins
precess over the inspiral.  We close the gap by running the Newton solver
in :mod:`jax_nrsur7dq4_nn.fref` to remap
``(s1, s2)_at_fref → (s1, s2)_at_t[0]`` before evaluating the NN, matching
``gwsurrogate.LoadSurrogate(...).__call__(f_ref=...)``.

After the remap, the surrogate is additionally evaluated with ``t_ref``
set to the time at which ``omega = π * reference_frequency * M_total_sec``
so that ``orbphase(t_ref) = 0`` — matching the ``dynamics_sur(t_ref=...)``
convention used by gwsurrogate/LAL.
"""

from __future__ import annotations

import numpy as np
from bilby.gw.conversion import bilby_to_lalsimulation_spins
from bilby.core.utils.constants import solar_mass as SOLAR_MASS_KG

_MTSUN_SI: float = 4.925491025543576e-06
_MPC_SI: float = 3.085677581491367e+22
_C_SI: float = 299792458.0

_process_model = None


def set_process_model(model) -> None:
    """Set a process-level geometric model used as fallback by the source function.

    For multiprocessing with spawn, call this in the main process (so it can
    evaluate the likelihood locally) and in each worker via a pool initializer.
    Then set ``geometric_model=None`` in ``waveform_arguments`` so that the
    heavy model object is not pickled with the bilby likelihood.
    """
    global _process_model
    _process_model = model


def init_process_model() -> None:
    """Pool initializer for spawn workers: loads the surrogate model."""
    from jax_nrsur7dq4_nn import NRSur7dq4NNModelGeometric

    set_process_model(NRSur7dq4NNModelGeometric())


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
        Optional: ``duration``, ``sampling_frequency``, ``tukey_alpha``,
        ``reference_frequency``, ``minimum_frequency``.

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

    # ── 2. Remap spins: (s1, s2)_at_fref → (s1, s2)_at_t[0] ──────────────
    # bilby supplies spins at reference_frequency (the LALSim convention),
    # but the NN is trained with spins at the start of its native time grid.
    # Run the JAX Newton solver to find the spin input parameters that the
    # NN must take to produce the requested spins at t_ref = t(omega_ref).
    from jax_nrsur7dq4_nn.fref import find_input_spins_at_fref_Hz, _omega_to_tref

    chiA_at_fref = np.array([s1x, s1y, s1z])
    chiB_at_fref = np.array([s2x, s2y, s2z])
    sur_params_remap, _remap_info = find_input_spins_at_fref_Hz(
        geometric_model, q, chiA_at_fref, chiB_at_fref,
        f_ref_Hz=f_ref, M_total_Msun=M_total,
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

    # Convert reference_frequency → t_ref in units of M by inverting the
    # surrogate's omega(t).  This makes orbphase(t_ref) = 0, matching
    # LAL/gwsurrogate's fM_ref → t_ref convention.
    omega_ref = np.pi * f_ref * M_total_sec   # orbital freq in 1/M
    dyn = geometric_model.get_dynamics(sur_params)
    t_ref_M = _omega_to_tref(dyn["t_native"], dyn["omega"], omega_ref)

    hp_dim, hc_dim = geometric_model(
        t_M_eval, sur_params, inclination=iota, phi_ref=phase,
        t_ref=t_ref_M, anchor_frame_at_tref=True,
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
