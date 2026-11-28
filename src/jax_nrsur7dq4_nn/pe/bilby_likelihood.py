"""JAX batched gravitational-wave likelihood for importance sampling.

Reproduces bilby's ``GravitationalWaveTransient`` (unmarginalized) exactly,
using the same TD→FD conditioning as :mod:`~jax_nrsur7dq4_nn.pe.bilby_source`.
Since both paths share the same start-taper + Tukey-window + rfft +
phase-correction pipeline, the log-likelihoods agree by construction.

Typical workflow::

    from jax_nrsur7dq4_nn.pe.bilby_likelihood import JAXGravitationalWaveTransient

    jax_like = JAXGravitationalWaveTransient.from_bilby(
        interferometers=ifos,
        duration=duration,
        sampling_frequency=sampling_frequency,
    )
    params_array = jax_like.convert_bilby_samples(posterior_df)
    log_likes = jax_like.batched_log_likelihood(params_array)
"""

from __future__ import annotations


import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from jax_nrsur7dq4_nn.pe import bilby_source as _bilby_source
from jax_nrsur7dq4_nn.pe.bilby_source import (
    NRSUR7DQ4_T_START_M,
    _planck_rise,
    build_td_grid,
)
from jax_nrsur7dq4_nn.pe.detector_response import (
    antenna_response_plus_cross,
    time_delay_from_geocenter,
)
from jax_nrsur7dq4_nn.model import NRSur7dq4NNModelGeometric
from jax_nrsur7dq4_nn.constants import (
    MTSUN_SI as _MTSUN_SI,
    MPC_SI as _MPC_SI,
    C_SI as _C_SI,
    MSUN_SI as _MSUN_SI,
)


def _tukey_window(N: int, alpha: float) -> np.ndarray:
    """Tukey window identical to ``scipy.signal.windows.tukey``."""
    t = np.linspace(0.0, 1.0, N, endpoint=True)
    w = alpha / 2.0
    return np.where(
        t < w,
        0.5 * (1.0 - np.cos(np.pi * t / w)),
        np.where(t > 1.0 - w, 0.5 * (1.0 - np.cos(np.pi * (1.0 - t) / w)), 1.0),
    )


def _start_mask(t_M, t_native_min: float, t_native_max: float, start_taper_M: float):
    """Validity mask on the native grid, times the Planck start taper.

    Identical to the mask built in
    :func:`~jax_nrsur7dq4_nn.pe.bilby_source.nrsur7dq4_nn_frequency_domain`:
    0 outside ``[t_native_min, t_native_max]``, a Planck rise over
    ``[-4300 M, -4300 M + start_taper_M]``, 1 afterwards. ``start_taper_M`` is
    a Python float, so ``0`` (hard switch-on) is resolved at trace time.
    """
    valid = ((t_M >= t_native_min) & (t_M <= t_native_max)).astype(jnp.float64)
    if start_taper_M <= 0.0:
        return valid
    t_M_eval = jnp.clip(t_M, t_native_min, t_native_max)
    return valid * _planck_rise((t_M_eval - NRSUR7DQ4_T_START_M) / start_taper_M, jnp)


class JAXGravitationalWaveTransient:
    """JAX batched likelihood reproducing bilby's unmarginalized log-likelihood.

    This class is NOT a bilby likelihood subclass — it is standalone, designed
    for use inside ``jax.jit`` and ``jax.vmap``.

    Parameters
    ----------
    geometric_model : NRSur7dq4NNModelGeometric
        The JAX neural surrogate in geometric units.
    ifo_data : dict
        Per-interferometer data, keyed by name (e.g. ``'H1'``).
        Each value is a dict with keys:
        ``'d_f'`` (complex), ``'psd'`` (real), ``'freqs'`` (real),
        ``'detector_tensor'`` (3,3), ``'vertex'`` (3,), ``'start_time'`` (float).
    duration : float
        Analysis segment duration [s].
    sampling_frequency : float
        Sampling frequency [Hz].
    tukey_alpha : float
        Tukey window roll-off parameter.
    start_taper_M : float, optional
        Length [M] of the Planck taper switching the waveform on at -4300 M;
        must match the ``start_taper_M`` waveform argument of
        :func:`~jax_nrsur7dq4_nn.pe.bilby_source.nrsur7dq4_nn_frequency_domain`.
        ``None`` (default) takes the sources' default at construction,
        ``bilby_source.DEFAULT_START_TAPER_M`` (300 M unless changed with
        :func:`~jax_nrsur7dq4_nn.pe.bilby_source.set_conditioning_defaults`).
        ``0`` restores the hard switch-on of v0.2.1.
    """

    def __init__(
        self,
        geometric_model: NRSur7dq4NNModelGeometric,
        ifo_data: dict,
        duration: float,
        sampling_frequency: float,
        tukey_alpha: float = 0.1,
        post_merger: float = 2.0,
        reference_frequency: float = 20.0,
        spin_remap_backend: str = "gwsurrogate",
        start_taper_M: float | None = None,
    ):
        if spin_remap_backend not in ("gwsurrogate", "newton", "t0"):
            raise ValueError(
                f"Unknown spin_remap_backend={spin_remap_backend!r}. "
                "Choose 'gwsurrogate', 'newton', or 't0'."
            )
        self.geometric_model = geometric_model
        self.duration = float(duration)
        self.sampling_frequency = float(sampling_frequency)
        self.tukey_alpha = float(tukey_alpha)
        self.post_merger = float(post_merger)
        self.reference_frequency = float(reference_frequency)
        self.spin_remap_backend = spin_remap_backend
        if start_taper_M is None:
            start_taper_M = _bilby_source.DEFAULT_START_TAPER_M
        self.start_taper_M = float(start_taper_M)
        self._anchor_frame_at_tref = spin_remap_backend != "t0"

        # Shared grid: surrogate peak (t_M=0) lands at t=0 with `post_merger`
        # seconds of room after it, matching bilby_source.py.
        N, dt, t_start, t_phys_np = build_td_grid(
            duration, sampling_frequency, post_merger,
        )

        # FFT infrastructure (static, computed once)
        freqs_fft_np = np.fft.rfftfreq(N, d=dt)
        phase_corr_np = np.exp(-2j * np.pi * freqs_fft_np * t_start)
        window_np = _tukey_window(N, tukey_alpha)

        self._N = N
        self._dt = dt
        self._t_start = t_start
        self._freqs_fft = jnp.array(freqs_fft_np, dtype=jnp.float64)
        self._phase_corr = jnp.array(phase_corr_np, dtype=jnp.complex128)
        self._window = jnp.array(window_np, dtype=jnp.float64)
        self._t_phys = jnp.array(t_phys_np, dtype=jnp.float64)
        self._t_native_min = float(geometric_model.t_native[0])
        self._t_native_max = float(geometric_model.t_native[-1])

        # Per-interferometer arrays
        self.ifo_names = sorted(ifo_data.keys())
        self._d_f = {}
        self._inv_psd = {}
        self._freqs = {}
        self._detector_tensors = {}
        self._vertices = {}
        self._start_times = {}
        noise_log_l = 0.0

        for name in self.ifo_names:
            d = ifo_data[name]
            d_f = jnp.array(d["d_f"], dtype=jnp.complex128)
            psd = jnp.array(d["psd"], dtype=jnp.float64)
            freqs = jnp.array(d["freqs"], dtype=jnp.float64)

            self._d_f[name] = d_f
            self._inv_psd[name] = 1.0 / psd
            self._freqs[name] = freqs
            self._detector_tensors[name] = jnp.array(
                d["detector_tensor"], dtype=jnp.float64
            )
            self._vertices[name] = jnp.array(d["vertex"], dtype=jnp.float64)
            self._start_times[name] = float(d["start_time"])

            # noise_log_l = -(1/2) * sum_ifo <d|d>
            noise_log_l -= float(
                0.5
                * (4.0 / duration)
                * jnp.sum(jnp.real(jnp.conj(d_f) * d_f / psd))
            )

        self.noise_log_l = noise_log_l

    @classmethod
    def from_bilby(
        cls,
        interferometers,
        duration: float,
        sampling_frequency: float,
        geometric_model: NRSur7dq4NNModelGeometric | None = None,
        tukey_alpha: float = 0.1,
        post_merger: float = 2.0,
        reference_frequency: float = 20.0,
        spin_remap_backend: str = "gwsurrogate",
        start_taper_M: float | None = None,
    ):
        """Construct from a bilby ``InterferometerList``.

        Parameters
        ----------
        interferometers : bilby.gw.detector.InterferometerList
            Must already have strain data and PSD set.
        duration : float
            Analysis segment duration [s].
        sampling_frequency : float
            Sampling frequency [Hz].
        geometric_model : NRSur7dq4NNModelGeometric, optional
            If None, a fresh model is instantiated.
        tukey_alpha : float
            Tukey window roll-off.
        start_taper_M : float
            Start-taper length [M]; see the class docstring.
        """
        if geometric_model is None:
            geometric_model = NRSur7dq4NNModelGeometric()

        ifo_data = {}
        for ifo in interferometers:
            mask = ifo.frequency_mask
            ifo_data[ifo.name] = dict(
                d_f=np.array(ifo.frequency_domain_strain[mask]),
                psd=np.array(ifo.power_spectral_density_array[mask]),
                freqs=np.array(ifo.frequency_array[mask]),
                detector_tensor=np.array(ifo.geometry.detector_tensor),
                vertex=np.array(ifo.geometry.vertex),
                start_time=float(ifo.strain_data.start_time),
            )

        return cls(
            geometric_model=geometric_model,
            ifo_data=ifo_data,
            duration=duration,
            sampling_frequency=sampling_frequency,
            tukey_alpha=tukey_alpha,
            post_merger=post_merger,
            reference_frequency=reference_frequency,
            spin_remap_backend=spin_remap_backend,
            start_taper_M=start_taper_M,
        )

    def _generate_fd_waveform(
        self,
        q: Float[Array, ""],
        s1x: Float[Array, ""],
        s1y: Float[Array, ""],
        s1z: Float[Array, ""],
        s2x: Float[Array, ""],
        s2y: Float[Array, ""],
        s2z: Float[Array, ""],
        M_total: Float[Array, ""],
        d_L: Float[Array, ""],
        iota: Float[Array, ""],
        phi_ref: Float[Array, ""],
        t_ref_M: Float[Array, ""] | None = None,
    ) -> tuple[Float[Array, "F"], Float[Array, "F"]]:
        """Generate FD waveform with same conditioning as bilby_source."""
        sur_params = jnp.array([q, s1x, s1y, s1z, s2x, s2y, s2z])
        M_total_sec = M_total * _MTSUN_SI

        t_M = self._t_phys / M_total_sec
        valid_mask = _start_mask(
            t_M, self._t_native_min, self._t_native_max, self.start_taper_M,
        )
        t_M_eval = jnp.clip(t_M, self._t_native_min, self._t_native_max)

        if self._anchor_frame_at_tref:
            if t_ref_M is None:
                from jax_nrsur7dq4_nn.fref import tref_from_t0_dynamics

                # Backward-compatible fallback for older 16-column parameter
                # arrays. New converted arrays carry the gwsurrogate-compatible
                # t_ref computed during the spin remap. NRSur7dq4's rule needs
                # the spins at t_ref, so it is iterated from the omega crossing.
                omega_ref = jnp.pi * self.reference_frequency * M_total_sec
                dyn = self.geometric_model.get_dynamics(sur_params)
                t_ref_M = tref_from_t0_dynamics(
                    self.geometric_model, dyn, sur_params[0], omega_ref,
                )
            anchor = True
        else:
            # ``t0`` backend: spins are interpreted as already at t[0] of the
            # NN's native grid; the NN's natural t[0] frame is used (no
            # orbphase shift, no quaternion rotation). Matches
            # ``bilby_source.spin_remap_backend='t0'``.
            t_ref_M = None
            anchor = False

        hp_dim, hc_dim = self.geometric_model(
            t_M_eval, sur_params, inclination=iota, phi_ref=phi_ref,
            t_ref=t_ref_M, anchor_frame_at_tref=anchor,
        )

        amp = M_total_sec * _C_SI / (d_L * _MPC_SI)
        hp_t = hp_dim.astype(jnp.float64) * amp * valid_mask
        hc_t = hc_dim.astype(jnp.float64) * amp * valid_mask

        hp_t = hp_t * self._window
        hc_t = hc_t * self._window

        hp_f = jnp.fft.rfft(hp_t) * self._dt * self._phase_corr
        hc_f = jnp.fft.rfft(hc_t) * self._dt * self._phase_corr

        return hp_f, hc_f

    def _interpolate_to_ifo_freqs(
        self,
        hp_f: Float[Array, "F_fft"],
        hc_f: Float[Array, "F_fft"],
        ifo_freqs: Float[Array, "F_ifo"],
    ) -> tuple[Float[Array, "F_ifo"], Float[Array, "F_ifo"]]:
        """Interpolate FFT-grid waveform onto interferometer frequency array."""
        f = self._freqs_fft
        hp_r = jnp.interp(ifo_freqs, f, jnp.real(hp_f), left=0.0, right=0.0)
        hp_i = jnp.interp(ifo_freqs, f, jnp.imag(hp_f), left=0.0, right=0.0)
        hc_r = jnp.interp(ifo_freqs, f, jnp.real(hc_f), left=0.0, right=0.0)
        hc_i = jnp.interp(ifo_freqs, f, jnp.imag(hc_f), left=0.0, right=0.0)
        return hp_r + 1j * hp_i, hc_r + 1j * hc_i

    def single_log_likelihood(
        self,
        params: Float[Array, "N"],
    ) -> Float[Array, ""]:
        """Compute log-likelihood for a single parameter set.

        Parameters
        ----------
        params : (16,) or (17,) array
            [q, s1x, s1y, s1z, s2x, s2y, s2z, M_total, d_L, iota, phi_ref,
             ra, dec, psi, t_geo, gmst, t_ref_M?]

            Columns 0-15 are required; ``t_ref_M`` at index 16 is optional
            and, when supplied by :meth:`convert_bilby_samples` with the
            default ``remap_spins_to_t0=True``, carries the gwsurrogate-
            matched reference time so the waveform uses the same ``t_ref``
            as the spin remap.  If absent, ``t_ref_M`` is recomputed from
            the NN dynamics at ``reference_frequency``.

            ``t_geo = geocent_time - start_time`` to avoid float64
            precision loss from ~1e9 GPS times.

        Returns
        -------
        log_l : scalar
        """
        if params.shape[0] < 16:
            raise ValueError(
                f"params has {params.shape[0]} columns; expected 16 or 17. "
                "Columns 0-15 [q, s1x, s1y, s1z, s2x, s2y, s2z, M_total, "
                "d_L, iota, phi_ref, ra, dec, psi, t_geo, gmst] are "
                "required; index 16 (t_ref_M) is optional."
            )
        q, s1x, s1y, s1z, s2x, s2y, s2z = params[0:7]
        M_total = params[7]
        d_L = params[8]
        iota = params[9]
        phi_ref = params[10]
        ra = params[11]
        dec = params[12]
        psi = params[13]
        t_geo = params[14]
        gmst = params[15]
        t_ref_M = params[16] if params.shape[0] > 16 else None

        hp_f_fft, hc_f_fft = self._generate_fd_waveform(
            q, s1x, s1y, s1z, s2x, s2y, s2z, M_total, d_L, iota, phi_ref,
            t_ref_M=t_ref_M,
        )

        log_l_ratio = 0.0
        for name in self.ifo_names:
            hp_f, hc_f = self._interpolate_to_ifo_freqs(
                hp_f_fft, hc_f_fft, self._freqs[name],
            )

            f_plus, f_cross = antenna_response_plus_cross(
                self._detector_tensors[name], ra, dec, gmst, psi,
            )

            h_det = f_plus * hp_f + f_cross * hc_f

            dt = t_geo + time_delay_from_geocenter(
                self._vertices[name], ra, dec, gmst,
            )
            time_shift = jnp.exp(
                -2j * jnp.pi * dt * self._freqs[name],
            )
            h_det = h_det * time_shift

            inv_psd = self._inv_psd[name]
            norm = 4.0 / self.duration

            d_inner_h = norm * jnp.sum(jnp.conj(self._d_f[name]) * h_det * inv_psd)
            h_inner_h = norm * jnp.sum(jnp.conj(h_det) * h_det * inv_psd)

            log_l_ratio = log_l_ratio + jnp.real(d_inner_h) - jnp.real(h_inner_h) / 2.0

        return self.noise_log_l + log_l_ratio

    def _make_single_ll_fn(self):
        """Build a JIT-compiled single-sample log-likelihood function.

        Returns a function ``f(params) -> scalar`` where params is (16,) or (17,):
        [q, s1x, s1y, s1z, s2x, s2y, s2z, M_total, d_L, iota, phi_ref,
         ra, dec, psi, t_geo, gmst, (t_ref_M)].
        """
        from jax_nrsur7dq4_nn.fref import tref_from_t0_dynamics

        # Capture all ifo data as closed-over constants
        ifo_names = self.ifo_names
        d_f_list = [self._d_f[n] for n in ifo_names]
        inv_psd_list = [self._inv_psd[n] for n in ifo_names]
        freqs_list = [self._freqs[n] for n in ifo_names]
        det_tensor_list = [self._detector_tensors[n] for n in ifo_names]
        vertex_list = [self._vertices[n] for n in ifo_names]
        duration = self.duration
        noise_log_l = self.noise_log_l
        model = self.geometric_model
        t_phys = self._t_phys
        window = self._window
        phase_corr = self._phase_corr
        freqs_fft = self._freqs_fft
        dt_val = self._dt
        t_native_min = self._t_native_min
        t_native_max = self._t_native_max
        start_taper_M = self.start_taper_M
        reference_frequency = self.reference_frequency
        anchor_frame_at_tref = self._anchor_frame_at_tref
        # Fixed, conservative inspiral cutoff for JIT-compatible omega→t_ref
        # inversion. Min observed n_safe across random draws was 185; 180
        # leaves headroom and avoids the numpy path in _safe_inspiral_range.
        n_safe = 180
        n_ifos = len(ifo_names)

        def _single_ll(params):
            q = params[0]
            s1x, s1y, s1z = params[1], params[2], params[3]
            s2x, s2y, s2z = params[4], params[5], params[6]
            M_total = params[7]
            d_L = params[8]
            iota = params[9]
            phi_ref = params[10]
            ra = params[11]
            dec = params[12]
            psi = params[13]
            t_geo = params[14]
            gmst = params[15]
            t_ref_from_params = params[16] if params.shape[0] > 16 else None

            sur_params = jnp.array([q, s1x, s1y, s1z, s2x, s2y, s2z])
            M_total_sec = M_total * _MTSUN_SI

            t_M = t_phys / M_total_sec
            valid_mask = _start_mask(t_M, t_native_min, t_native_max, start_taper_M)
            t_M_eval = jnp.clip(t_M, t_native_min, t_native_max)

            if anchor_frame_at_tref:
                if t_ref_from_params is None:
                    # Backward-compatible fallback for older 16-column arrays:
                    # NRSur7dq4's reference-time rule, iterated from the
                    # omega crossing (jit-compatible with a fixed n_safe).
                    omega_ref = jnp.pi * reference_frequency * M_total_sec
                    dyn = model.get_dynamics(sur_params)
                    t_ref_M = tref_from_t0_dynamics(
                        model, dyn, q, omega_ref, n_safe=n_safe,
                    )
                else:
                    t_ref_M = t_ref_from_params
            else:
                # ``t0`` backend: no frame anchor, no omega→t_ref solve.
                # Sidesteps the lineax solve in _omega_to_tref entirely,
                # which is the right thing both for correctness and for
                # avoiding GPU/float32 NaN failures in the spline solver.
                t_ref_M = None

            hp_dim, hc_dim = model(
                t_M_eval, sur_params, inclination=iota, phi_ref=phi_ref,
                t_ref=t_ref_M, anchor_frame_at_tref=anchor_frame_at_tref,
            )

            amp = M_total_sec * _C_SI / (d_L * _MPC_SI)
            hp_t = hp_dim.astype(jnp.float64) * amp * valid_mask
            hc_t = hc_dim.astype(jnp.float64) * amp * valid_mask

            hp_t = hp_t * window
            hc_t = hc_t * window

            hp_f_fft = jnp.fft.rfft(hp_t) * dt_val * phase_corr
            hc_f_fft = jnp.fft.rfft(hc_t) * dt_val * phase_corr

            log_l_ratio = jnp.float64(0.0)

            for i in range(n_ifos):
                ifo_freqs = freqs_list[i]

                hp_r = jnp.interp(ifo_freqs, freqs_fft, jnp.real(hp_f_fft), left=0.0, right=0.0)
                hp_i = jnp.interp(ifo_freqs, freqs_fft, jnp.imag(hp_f_fft), left=0.0, right=0.0)
                hc_r = jnp.interp(ifo_freqs, freqs_fft, jnp.real(hc_f_fft), left=0.0, right=0.0)
                hc_i = jnp.interp(ifo_freqs, freqs_fft, jnp.imag(hc_f_fft), left=0.0, right=0.0)
                hp_f = hp_r + 1j * hp_i
                hc_f = hc_r + 1j * hc_i

                f_plus, f_cross = antenna_response_plus_cross(
                    det_tensor_list[i], ra, dec, gmst, psi,
                )

                h_det = f_plus * hp_f + f_cross * hc_f

                dt_delay = t_geo + time_delay_from_geocenter(
                    vertex_list[i], ra, dec, gmst,
                )
                h_det = h_det * jnp.exp(-2j * jnp.pi * dt_delay * ifo_freqs)

                inv_psd = inv_psd_list[i]
                norm = 4.0 / duration

                d_inner_h = norm * jnp.sum(jnp.conj(d_f_list[i]) * h_det * inv_psd)
                h_inner_h = norm * jnp.sum(jnp.conj(h_det) * h_det * inv_psd)

                log_l_ratio = log_l_ratio + jnp.real(d_inner_h) - jnp.real(h_inner_h) / 2.0

            return noise_log_l + log_l_ratio

        return _single_ll

    def build_batched_log_likelihood(self, chunk_size: int | None = None):
        """Build a JIT-compiled, vmapped log-likelihood function.

        Parameters
        ----------
        chunk_size : int, optional
            If given, process in chunks to limit GPU memory.

        Returns
        -------
        fn : callable
            ``fn(params_batch)`` where params_batch is ``(n_samples, 16)``
            or ``(n_samples, 17)``.
            Returns ``(n_samples,)`` log-likelihood array.
        """
        single_ll = self._make_single_ll_fn()

        batched_ll = jax.vmap(single_ll)
        jitted_batched = eqx.filter_jit(batched_ll)

        if chunk_size is None:
            return jitted_batched

        def chunked_fn(params_batch):
            results = []
            for start in range(0, params_batch.shape[0], chunk_size):
                results.append(jitted_batched(params_batch[start:start + chunk_size]))
            return jnp.concatenate(results)

        return chunked_fn

    @staticmethod
    def convert_bilby_samples(
        posterior_df,
        ifo_start_time: float,
        reference_frequency: float = 20.0,
        geometric_model: NRSur7dq4NNModelGeometric | None = None,
        spin_remap_backend: str = "gwsurrogate",
        remap_spins_to_t0: bool | None = None,
    ) -> np.ndarray:
        """Convert a bilby posterior DataFrame to the parameter array expected
        by :meth:`single_log_likelihood` / :meth:`build_batched_log_likelihood`.

        Parameters
        ----------
        posterior_df : pandas.DataFrame
            Bilby posterior samples. Expected columns: ``mass_1, mass_2,
            a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase,
            luminosity_distance, ra, dec, psi, geocent_time``.
        ifo_start_time : float
            GPS start time of the interferometer data segment.
            ``t_geo = geocent_time - ifo_start_time``.
        reference_frequency : float
            Reference frequency for spin conversion [Hz].
        geometric_model : NRSur7dq4NNModelGeometric, optional
            Required for the ``"newton"`` backend; auto-instantiated if None.
        spin_remap_backend : {"gwsurrogate", "newton", "t0"}
            How to interpret the cartesian spins returned by
            ``bilby_to_lalsimulation_spins``.

            - ``"gwsurrogate"`` (default): treat them as spins at
              ``reference_frequency`` and ODE-integrate backward to t[0]
              using gwsurrogate's internal dynamics surrogate. Matches a
              run made with ``--spin-convention fref`` in
              ``bilby_run_nrsur7dq4nn.py``.
            - ``"newton"``: same target as gwsurrogate but using the JAX
              Newton solver (``find_input_spins_at_fref_Hz``). Older
              behaviour; slightly less accurate on strongly-precessing
              configurations.
            - ``"t0"``: treat them as spins already at t[0] (no remap, no
              ODE solve). Matches a run made with ``--spin-convention t0``.

        remap_spins_to_t0 : bool, deprecated
            Legacy boolean flag. ``True`` ↦ ``"newton"``, ``False`` ↦
            ``"t0"``. If supplied, overrides ``spin_remap_backend``.

        Returns
        -------
        params : (n_samples, 16 or 17) float64 ndarray
            Columns: [q, s1x, s1y, s1z, s2x, s2y, s2z, M_total, d_L, iota,
            phi_ref, ra, dec, psi, t_geo, gmst, (t_ref_M)]. The spin
            components are values at t[0] for the ``"gwsurrogate"`` and
            ``"newton"`` backends; ``t_ref_M`` is appended so the likelihood
            uses the same gwsurrogate-compatible reference time as the
            spin remap.  For ``"t0"`` no remap is done and the array is
            16 columns wide.
        """
        from bilby.gw.conversion import bilby_to_lalsimulation_spins
        from bilby_cython.time import greenwich_mean_sidereal_time

        if remap_spins_to_t0 is not None:
            spin_remap_backend = "newton" if remap_spins_to_t0 else "t0"

        if spin_remap_backend not in ("gwsurrogate", "newton", "t0"):
            raise ValueError(
                f"Unknown spin_remap_backend={spin_remap_backend!r}. "
                "Choose 'gwsurrogate', 'newton', or 't0'."
            )

        if spin_remap_backend == "newton" and geometric_model is None:
            geometric_model = NRSur7dq4NNModelGeometric()

        solar_mass_kg = _MSUN_SI

        df = posterior_df
        n = len(df)

        mass_1 = df["mass_1"].values
        mass_2 = df["mass_2"].values
        q = mass_1 / mass_2
        M_total = mass_1 + mass_2

        # Spin conversion (NumPy, not JAX)
        iota_arr = np.empty(n)
        s1x_arr = np.empty(n)
        s1y_arr = np.empty(n)
        s1z_arr = np.empty(n)
        s2x_arr = np.empty(n)
        s2y_arr = np.empty(n)
        s2z_arr = np.empty(n)
        t_ref_arr = np.empty(n)

        for i in range(n):
            iota_arr[i], s1x_arr[i], s1y_arr[i], s1z_arr[i], s2x_arr[i], s2y_arr[i], s2z_arr[i] = (
                bilby_to_lalsimulation_spins(
                    theta_jn=df["theta_jn"].values[i],
                    phi_jl=df["phi_jl"].values[i],
                    tilt_1=df["tilt_1"].values[i],
                    tilt_2=df["tilt_2"].values[i],
                    phi_12=df["phi_12"].values[i],
                    a_1=df["a_1"].values[i],
                    a_2=df["a_2"].values[i],
                    mass_1=mass_1[i] * solar_mass_kg,
                    mass_2=mass_2[i] * solar_mass_kg,
                    reference_frequency=reference_frequency,
                    phase=df["phase"].values[i],
                )
            )

        # Spins from bilby_to_lalsimulation_spins are defined at
        # ``reference_frequency``. The NN consumes spins at t[0] of its
        # native grid, so remap each sample using the requested backend.
        if spin_remap_backend == "newton":
            from jax_nrsur7dq4_nn.fref import find_input_spins_at_fref_Hz

            for i in range(n):
                chiA = np.array([s1x_arr[i], s1y_arr[i], s1z_arr[i]])
                chiB = np.array([s2x_arr[i], s2y_arr[i], s2z_arr[i]])
                params_remap, remap_info = find_input_spins_at_fref_Hz(
                    geometric_model, float(q[i]), chiA, chiB,
                    f_ref_Hz=reference_frequency,
                    M_total_Msun=float(M_total[i]),
                )
                s1x_arr[i] = float(params_remap[1])
                s1y_arr[i] = float(params_remap[2])
                s1z_arr[i] = float(params_remap[3])
                s2x_arr[i] = float(params_remap[4])
                s2y_arr[i] = float(params_remap[5])
                s2z_arr[i] = float(params_remap[6])
                t_ref_arr[i] = float(remap_info["t_ref"])
        elif spin_remap_backend == "gwsurrogate":
            import gwsurrogate
            from jax_nrsur7dq4_nn.pe.spin_remap_gwsur import find_input_spins_gwsur

            sur = gwsurrogate.LoadSurrogate("NRSur7dq4")
            dyn_sur = sur._sur_dimless.dynamics_sur

            for i in range(n):
                chiA = np.array([s1x_arr[i], s1y_arr[i], s1z_arr[i]])
                chiB = np.array([s2x_arr[i], s2y_arr[i], s2z_arr[i]])
                params_remap, remap_info = find_input_spins_gwsur(
                    dyn_sur, float(q[i]), chiA, chiB,
                    f_ref_Hz=reference_frequency,
                    M_total_Msun=float(M_total[i]),
                )
                s1x_arr[i] = float(params_remap[1])
                s1y_arr[i] = float(params_remap[2])
                s1z_arr[i] = float(params_remap[3])
                s2x_arr[i] = float(params_remap[4])
                s2y_arr[i] = float(params_remap[5])
                s2z_arr[i] = float(params_remap[6])
                t_ref_arr[i] = float(remap_info["t_ref"])
        # else: spin_remap_backend == "t0" — leave spins as-is, omit t_ref.

        geocent_time = df["geocent_time"].values
        t_geo = geocent_time - ifo_start_time

        gmst = np.array([
            greenwich_mean_sidereal_time(float(t)) for t in geocent_time
        ])

        columns = [
            q,
            s1x_arr, s1y_arr, s1z_arr,
            s2x_arr, s2y_arr, s2z_arr,
            M_total,
            df["luminosity_distance"].values,
            iota_arr,
            df["phase"].values,
            df["ra"].values,
            df["dec"].values,
            df["psi"].values,
            t_geo,
            gmst,
        ]
        if spin_remap_backend in ("gwsurrogate", "newton"):
            columns.append(t_ref_arr)

        params = np.column_stack(columns)

        return params.astype(np.float64)
