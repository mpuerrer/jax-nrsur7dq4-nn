"""TD -> FD conditioning of the PE adapters: exact placement and the start taper.

Verifies:
  - the Planck start taper (numpy and JAX agree; limits, symmetry; anchored at
    the NN's first node)
  - exact placement of an off-grid, uniformly sampled series reproduces a
    band-limited signal to round-off, where linear interpolation does not
  - the batched JAX likelihood applies the same taper as the bilby source and
    matches bilby's GravitationalWaveTransient
  - with exact placement and the start taper, the NN-vs-LAL NRSur7dq4 mismatch
    no longer depends on the taper length, sampling rate or f_max, i.e. it
    measures the waveforms, not the conditioning
"""

import functools

import jax.numpy as jnp
import numpy as np
import pytest

bilby = pytest.importorskip("bilby")

from jax_nrsur7dq4_nn.pe.bilby_source import (  # noqa: E402 (after importorskip)
    DEFAULT_START_TAPER_M,
    NRSUR7DQ4_T_START_M,
    _condition_td_to_fd_numpy,
    _planck_rise,
    build_td_grid,
    lal_nrsur7dq4_td_frequency_domain,
    nrsur7dq4_nn_frequency_domain,
    planck_start_taper,
    set_conditioning_defaults,
)

BILBY_KEYS = ("mass_1", "mass_2", "luminosity_distance", "a_1", "tilt_1", "phi_12",
              "a_2", "tilt_2", "phi_jl", "theta_jn", "phase")


@pytest.fixture(scope="module")
def geo_model(h5_path):
    from jax_nrsur7dq4_nn import NRSur7dq4NNModelGeometric

    return NRSur7dq4NNModelGeometric(h5_path)


# ── Start taper ──────────────────────────────────────────────────────────


class TestStartTaper:
    def test_planck_rise(self):
        x = np.linspace(-0.5, 1.5, 2001)
        w = _planck_rise(x)
        assert np.all(w[x <= 0] == 0.0) and np.all(w[x >= 1] == 1.0)
        assert np.all(np.diff(w) >= 0.0)
        np.testing.assert_allclose(w + _planck_rise(1.0 - x), 1.0, atol=1e-15)
        np.testing.assert_allclose(np.asarray(_planck_rise(jnp.asarray(x), jnp)), w,
                                   rtol=1e-14, atol=1e-300)

    def test_start_taper_window(self):
        t0, L = NRSUR7DQ4_T_START_M, DEFAULT_START_TAPER_M
        t = np.array([t0 - 10.0, t0, t0 + L / 2, t0 + L, t0 + L + 10.0, 0.0])
        np.testing.assert_allclose(planck_start_taper(t), [0, 0, 0.5, 1, 1, 1], atol=1e-15)
        # start_taper_M = 0 is the hard switch-on of v0.2.1
        np.testing.assert_array_equal(planck_start_taper(t, 0.0), [0, 1, 1, 1, 1, 1])

    def test_anchor_is_the_nn_grid_start(self, geo_model):
        assert abs(float(geo_model.t_native[0]) - NRSUR7DQ4_T_START_M) < 1e-6


# ── Exact placement of an off-grid series ────────────────────────────────


def _chirp(t, t_c=-1.0, sigma=0.1, f0=300.0, fdot=500.0):
    """Gaussian-windowed chirp, 150-450 Hz within 3 sigma: band-limited well below
    1024 Hz to double precision, and zero to double precision at the segment edges."""
    tau = t - t_c
    return np.exp(-0.5 * (tau / sigma) ** 2) * np.cos(2 * np.pi * (f0 * tau + 0.5 * fdot * tau**2))


class TestExactPlacement:
    DURATION = 4.0

    @pytest.mark.parametrize("fs", [2048.0, 4096.0])
    @pytest.mark.parametrize("eps", [0.0, 0.3, 0.77])
    def test_band_limited_signal(self, fs, eps):
        N, dt, t_start, t_phys = build_td_grid(self.DURATION, fs)
        f = np.fft.rfftfreq(N, dt)
        # Reference: the signal sampled on the analysis grid itself.
        ref = _condition_td_to_fd_numpy(t_phys, _chirp(t_phys), _chirp(t_phys), f,
                                        self.DURATION, fs)["plus"]
        # The same signal sampled eps of a sample off the grid, over a shorter
        # span that still covers it to double precision.
        t_raw = t_start + (100 + eps + np.arange(N - 400)) * dt
        h = _chirp(t_raw)
        exact = _condition_td_to_fd_numpy(t_raw, h, h, f, self.DURATION, fs)["plus"]
        linear = _condition_td_to_fd_numpy(t_raw, h, h, f, self.DURATION, fs,
                                           placement="linear")["plus"]

        scale = np.max(np.abs(ref))
        assert np.max(np.abs(exact - ref)) / scale < 1e-10
        if eps > 0:
            # (2 pi f dt)^2 eps (1 - eps) / 2 at f ~ 300 Hz: per cent level
            assert np.max(np.abs(linear - ref)) / scale > 1e-3

    def test_truncation_matches_linear_on_grid(self):
        # A series on the grid (eps = 0) that overruns both ends of the segment:
        # exact placement must cut it exactly where linear interpolation does.
        fs = 2048.0
        N, dt, t_start, t_phys = build_td_grid(self.DURATION, fs)
        f = np.fft.rfftfreq(N, dt)
        t_raw = t_start + (np.arange(N + 400) - 200) * dt
        h = np.sin(2 * np.pi * 37.0 * t_raw) + 0.1
        exact = _condition_td_to_fd_numpy(t_raw, h, -h, f, self.DURATION, fs)
        linear = _condition_td_to_fd_numpy(t_raw, h, -h, f, self.DURATION, fs,
                                           placement="linear")
        for k in ("plus", "cross"):
            scale = np.max(np.abs(linear[k]))
            assert np.max(np.abs(exact[k] - linear[k])) / scale < 1e-11

    def test_exact_rejects_other_sampling(self):
        N, dt, t_start, _ = build_td_grid(self.DURATION, 2048.0)
        t_raw = t_start + 10.3 * dt + np.arange(100) * dt / 2
        f = np.fft.rfftfreq(N, dt)
        with pytest.raises(ValueError, match="uniformly at the analysis rate"):
            _condition_td_to_fd_numpy(t_raw, np.ones(100), np.ones(100), f,
                                      self.DURATION, 2048.0, placement="exact")
        with pytest.raises(ValueError, match="Unknown placement"):
            _condition_td_to_fd_numpy(t_raw, np.ones(100), np.ones(100), f,
                                      self.DURATION, 2048.0, placement="cubic")

    def test_auto_placement(self):
        # The default: exact at the analysis rate, linear (as v0.2.1) otherwise,
        # so input that v0.2.1 accepted never fails.
        fs = 2048.0
        N, dt, t_start, _ = build_td_grid(self.DURATION, fs)
        f = np.fft.rfftfreq(N, dt)
        for step in (dt, dt / 2):
            t_raw = t_start + (100.3 + np.arange(int(2 * N / 3))) * step
            h = _chirp(t_raw)
            auto = _condition_td_to_fd_numpy(t_raw, h, h, f, self.DURATION, fs)["plus"]
            want = "exact" if step == dt else "linear"
            ref = _condition_td_to_fd_numpy(t_raw, h, h, f, self.DURATION, fs,
                                            placement=want)["plus"]
            np.testing.assert_array_equal(auto, ref)


# ── Process-wide conditioning defaults ───────────────────────────────────


class TestConditioningDefaults:
    @pytest.fixture(autouse=True)
    def _restore_defaults(self):
        from jax_nrsur7dq4_nn.pe import bilby_source

        saved = (bilby_source.DEFAULT_START_TAPER_M, bilby_source.DEFAULT_TD_PLACEMENT)
        yield
        set_conditioning_defaults(start_taper_M=saved[0], td_placement=saved[1])

    def test_set_and_restore(self):
        from jax_nrsur7dq4_nn.pe import bilby_source

        prev = set_conditioning_defaults(start_taper_M=0, td_placement="linear")
        assert prev == dict(start_taper_M=DEFAULT_START_TAPER_M, td_placement="auto")
        assert bilby_source.DEFAULT_START_TAPER_M == 0.0
        assert bilby_source.DEFAULT_TD_PLACEMENT == "linear"
        np.testing.assert_array_equal(planck_start_taper([-4300.0, -4299.0]), [1.0, 1.0])
        set_conditioning_defaults(**prev)
        assert bilby_source.DEFAULT_START_TAPER_M == DEFAULT_START_TAPER_M
        assert bilby_source.DEFAULT_TD_PLACEMENT == "auto"

    def test_rejects_bad_values(self):
        with pytest.raises(ValueError, match="td_placement"):
            set_conditioning_defaults(td_placement="cubic")
        with pytest.raises(ValueError, match="start_taper_M"):
            set_conditioning_defaults(start_taper_M=-1.0)

    def test_sources_and_likelihood_follow_defaults(self, geo_model):
        from jax_nrsur7dq4_nn.pe.bilby_likelihood import JAXGravitationalWaveTransient

        D, fs = 8.0, 2048.0
        f = np.fft.rfftfreq(int(D * fs), 1.0 / fs)
        par = dict(mass_1=50.0, mass_2=25.0, luminosity_distance=800.0, a_1=0.6, tilt_1=1.2,
                   phi_12=2.0, a_2=0.4, tilt_2=0.7, phi_jl=1.0, theta_jn=1.1, phase=1.3)
        kw = dict(geometric_model=geo_model, duration=D, sampling_frequency=fs,
                  spin_remap_backend="t0")

        def nn(**extra):
            return nrsur7dq4_nn_frequency_domain(f, **par, **kw, **extra)["plus"]

        tapered, hard = nn(start_taper_M=300.0), nn(start_taper_M=0.0)
        np.testing.assert_array_equal(nn(), tapered)
        set_conditioning_defaults(start_taper_M=0.0)
        np.testing.assert_array_equal(nn(), hard)        # read at call time
        np.testing.assert_array_equal(nn(start_taper_M=300.0), tapered)  # explicit wins

        ifo = dict(d_f=np.zeros(3, complex), psd=np.ones(3), freqs=np.array([20.0, 30.0, 40.0]),
                   detector_tensor=np.eye(3), vertex=np.zeros(3), start_time=0.0)
        like = JAXGravitationalWaveTransient(geo_model, {"H1": ifo}, D, fs,
                                             spin_remap_backend="t0")
        assert like.start_taper_M == 0.0                  # read at construction
        set_conditioning_defaults(start_taper_M=DEFAULT_START_TAPER_M)
        assert like.start_taper_M == 0.0
        assert JAXGravitationalWaveTransient(geo_model, {"H1": ifo}, D, fs,
                                             spin_remap_backend="t0").start_taper_M == 300.0


# ── Batched JAX likelihood: same taper as the bilby source ───────────────


class TestLikelihoodTaper:
    DURATION = 8.0
    FS = 2048.0
    INJ = dict(mass_1=50.0, mass_2=25.0, luminosity_distance=800.0, a_1=0.6, tilt_1=1.2,
               phi_12=2.0, a_2=0.4, tilt_2=0.7, phi_jl=1.0, theta_jn=1.1, phase=1.3,
               ra=1.2, dec=-0.4, psi=0.5, geocent_time=1126259462.4)
    # Off the injection, so the log-likelihood ratio is not trivially zero.
    EVAL = dict(INJ, mass_1=50.15, phase=1.45, luminosity_distance=850.0)

    @pytest.fixture(scope="class")
    def setup(self, geo_model):
        from bilby.gw.conversion import bilby_to_lalsimulation_spins
        from bilby_cython.time import greenwich_mean_sidereal_time

        from jax_nrsur7dq4_nn.constants import MSUN_SI

        def wfg(taper):
            return bilby.gw.WaveformGenerator(
                duration=self.DURATION, sampling_frequency=self.FS,
                frequency_domain_source_model=nrsur7dq4_nn_frequency_domain,
                waveform_arguments=dict(
                    geometric_model=geo_model, duration=self.DURATION,
                    sampling_frequency=self.FS, reference_frequency=20.0,
                    spin_remap_backend="t0", start_taper_M=taper))

        ifos = bilby.gw.detector.InterferometerList(["H1", "L1"])
        ifos.set_strain_data_from_zero_noise(
            sampling_frequency=self.FS, duration=self.DURATION,
            start_time=self.INJ["geocent_time"] - self.DURATION + 2.0)
        ifos.inject_signal(waveform_generator=wfg(DEFAULT_START_TAPER_M),
                           parameters=self.INJ)

        p = self.EVAL
        iota, *spins = bilby_to_lalsimulation_spins(
            p["theta_jn"], p["phi_jl"], p["tilt_1"], p["tilt_2"], p["phi_12"],
            p["a_1"], p["a_2"], p["mass_1"] * MSUN_SI, p["mass_2"] * MSUN_SI, 20.0, p["phase"])
        params = jnp.array([
            p["mass_1"] / p["mass_2"], *spins, p["mass_1"] + p["mass_2"],
            p["luminosity_distance"], iota, p["phase"], p["ra"], p["dec"], p["psi"],
            p["geocent_time"] - ifos[0].strain_data.start_time,
            greenwich_mean_sidereal_time(p["geocent_time"]),
        ], dtype=jnp.float64)
        return dict(ifos=ifos, wfg=wfg, params=params, model=geo_model)

    def _jax_like(self, setup, taper):
        from jax_nrsur7dq4_nn.pe.bilby_likelihood import JAXGravitationalWaveTransient

        return JAXGravitationalWaveTransient.from_bilby(
            setup["ifos"], self.DURATION, self.FS, geometric_model=setup["model"],
            spin_remap_backend="t0", start_taper_M=taper)

    def _bilby_logl(self, setup, taper):
        like = bilby.gw.GravitationalWaveTransient(setup["ifos"], setup["wfg"](taper))
        return like.log_likelihood(parameters=dict(self.EVAL))

    @pytest.mark.parametrize("taper", [DEFAULT_START_TAPER_M, 0.0])
    def test_jit_likelihood_matches_bilby(self, setup, taper):
        import jax

        jax_ll = float(jax.jit(self._jax_like(setup, taper)._make_single_ll_fn())(
            setup["params"]))
        assert abs(jax_ll - self._bilby_logl(setup, taper)) < 1e-3

    def test_taper_changes_likelihood(self, setup):
        import jax

        ll = {t: float(jax.jit(self._jax_like(setup, t)._make_single_ll_fn())(setup["params"]))
              for t in (DEFAULT_START_TAPER_M, 0.0)}
        # The step at -4300 M is worth ~0.6 nat at this SNR ~ 20 point.
        assert abs(ll[DEFAULT_START_TAPER_M] - ll[0.0]) > 0.1

    @pytest.mark.parametrize("taper", [DEFAULT_START_TAPER_M, 0.0])
    def test_fd_waveform_matches_source(self, setup, taper):
        p = self.EVAL
        f = np.fft.rfftfreq(int(self.DURATION * self.FS), 1.0 / self.FS)
        src = setup["wfg"](taper).frequency_domain_source_model(
            f, **{k: p[k] for k in BILBY_KEYS}, **setup["wfg"](taper).waveform_arguments)
        v = setup["params"]
        hp, hc = self._jax_like(setup, taper)._generate_fd_waveform(*v[:11])
        # float32 network evaluated eagerly vs inside the source's JIT: ~5e-7
        for a, b in ((hp, src["plus"]), (hc, src["cross"])):
            assert np.linalg.norm(np.asarray(a) - b) / np.linalg.norm(b) < 1e-5


# ── NN vs LAL NRSur7dq4: invariance of the mismatch ──────────────────────


@functools.cache
def _aligo_psd():
    return bilby.gw.detector.PowerSpectralDensity.from_aligo()


def _network_mismatch(f, a, b, f_min=20.0, f_max=2048.0):
    """1 - max over a common time shift and phase of the normalised overlap.

    ``a`` and ``b`` are (plus, cross) pairs; plus and cross are treated as two
    detectors with the aLIGO design PSD. The time shift is located on a padded
    inverse-FFT grid and refined continuously.
    """
    from scipy.optimize import minimize_scalar

    psd = _aligo_psd()
    df = f[1] - f[0]
    m = (f >= f_min) & (f <= f_max)
    fm, w = f[m], 1.0 / psd.power_spectral_density_interpolated(f[m])
    na = sum(np.sum(np.abs(x[m]) ** 2 * w) for x in a)
    nb = sum(np.sum(np.abs(x[m]) ** 2 * w) for x in b)
    z = sum(np.conj(x[m]) * y[m] * w for x, y in zip(a, b))

    n = 16 * len(f)
    zp = np.zeros(n, complex)
    zp[np.round(fm / df).astype(int)] = z
    c = np.abs(np.fft.ifft(zp))
    k = int(np.argmax(c))
    h = 1.0 / (n * df)
    tau_k = k * h if k * h < 0.5 / df else k * h - 1.0 / df
    res = minimize_scalar(lambda t: -np.abs(np.sum(z * np.exp(2j * np.pi * fm * t))),
                          bounds=(tau_k - h, tau_k + h), method="bounded",
                          options=dict(xatol=1e-12))
    return 1.0 - (-res.fun) / np.sqrt(na * nb)


# Precessing draws from the paper's prior (M in [60, 120] Msun, q in [1, 4],
# |chi| <= 0.8 isotropic), spins at f_ref = 20 Hz.
NN_LAL_DRAWS = [
    dict(mass_1=63.257, mass_2=34.961, a_1=0.033, a_2=0.013, tilt_1=0.894, tilt_2=0.6,
         phi_12=3.812, phi_jl=4.584, theta_jn=1.483, phase=5.875),
    dict(mass_1=47.211, mass_2=14.804, a_1=0.141, a_2=0.691, tilt_1=1.488, tilt_2=1.983,
         phi_12=2.656, phi_jl=0.178, theta_jn=2.421, phase=4.214),
    dict(mass_1=59.536, mass_2=21.932, a_1=0.257, a_2=0.475, tilt_1=1.901, tilt_2=1.789,
         phi_12=5.594, phi_jl=1.427, theta_jn=1.322, phase=0.528),
]


@pytest.fixture(scope="module")
def lal_nrsur7dq4():
    """Skip unless LAL's NRSur7dq4 (lalsimulation + its data file) is usable."""
    lal = pytest.importorskip("lal")
    lalsim = pytest.importorskip("lalsimulation")
    try:
        lalsim.SimInspiralChooseTDWaveform(
            40 * lal.MSUN_SI, 30 * lal.MSUN_SI, 0, 0, 0, 0, 0, 0, 1e6 * lal.PC_SI, 0, 0,
            0, 0, 0, 1 / 1024, 0.0, 20.0, lal.CreateDict(),
            lalsim.GetApproximantFromString("NRSur7dq4"))
    except Exception as exc:  # missing NRSur7dq4 data (LAL_DATA_PATH)
        pytest.skip(f"LAL NRSur7dq4 unavailable: {exc}")


class TestNNvsLALConditioning:
    DURATION = 8.0
    # Without the taper the mismatch moves by 1e-6 to 1e-4 between these
    # settings; with it, by < 1e-8 (~1e-3 relative, from the residual taper
    # and band-edge terms).
    TOL = 2e-8

    @pytest.fixture(scope="class")
    def mismatches(self, geo_model, gws_sur, lal_nrsur7dq4):
        dyn_sur = gws_sur._sur_dimless.dynamics_sur
        out = {}
        for taper, fs in ((300.0, 4096.0), (600.0, 4096.0), (300.0, 2048.0), (0.0, 4096.0)):
            f = np.fft.rfftfreq(int(self.DURATION * fs), 1.0 / fs)
            common = dict(duration=self.DURATION, sampling_frequency=fs,
                          reference_frequency=20.0, start_taper_M=taper)
            for i, p in enumerate(NN_LAL_DRAWS):
                par = dict(p, luminosity_distance=400.0)
                lal = lal_nrsur7dq4_td_frequency_domain(f, **par, **common)
                nn = nrsur7dq4_nn_frequency_domain(
                    f, **par, **common, geometric_model=geo_model,
                    spin_remap_backend="gwsurrogate", gwsurrogate_dyn_sur=dyn_sur)
                pair = ((lal["plus"], lal["cross"]), (nn["plus"], nn["cross"]))
                for f_max in (2048.0, 1024.0):
                    if f_max <= fs / 2:
                        out[taper, fs, f_max, i] = _network_mismatch(f, *pair, f_max=f_max)
        return out

    def _diff(self, mm, a, b):
        return np.array([abs(mm[(*a, i)] - mm[(*b, i)]) for i in range(len(NN_LAL_DRAWS))])

    def test_mismatch_small(self, mismatches):
        mm = [mismatches[300.0, 4096.0, 2048.0, i] for i in range(len(NN_LAL_DRAWS))]
        assert max(mm) < 1e-5, mm

    def test_invariant_to_taper_length(self, mismatches):
        d = self._diff(mismatches, (300.0, 4096.0, 2048.0), (600.0, 4096.0, 2048.0))
        assert np.all(d < self.TOL), d

    def test_invariant_to_sampling_rate(self, mismatches):
        d = self._diff(mismatches, (300.0, 4096.0, 1024.0), (300.0, 2048.0, 1024.0))
        assert np.all(d < self.TOL), d

    def test_invariant_to_f_max(self, mismatches):
        d = self._diff(mismatches, (300.0, 4096.0, 2048.0), (300.0, 4096.0, 1024.0))
        assert np.all(d < self.TOL), d

    def test_untapered_start_is_not_invariant(self, mismatches):
        # Control: the hard switch-on leaks into the band, so f_max matters.
        d = self._diff(mismatches, (0.0, 4096.0, 2048.0), (0.0, 4096.0, 1024.0))
        assert np.all(d > 50 * self.TOL), d
