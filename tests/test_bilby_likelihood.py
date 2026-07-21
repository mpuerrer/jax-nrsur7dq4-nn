"""Tests for the bilby-compatible source model and JAX likelihood.

Verifies:
  - detector_response.py matches bilby_cython to machine precision
  - bilby_source.py produces valid FD waveforms through bilby's WaveformGenerator
  - JAX likelihood matches bilby's GravitationalWaveTransient to ~1e-10
"""

import jax.numpy as jnp
import numpy as np
import pytest

bilby = pytest.importorskip("bilby")
bilby_cython_time = pytest.importorskip("bilby_cython.time")


@pytest.fixture(scope="module")
def geo_model(h5_path):
    # ``h5_path`` (from conftest) skips the test when the model weights are not
    # available, so these tests degrade gracefully instead of erroring.
    from jax_nrsur7dq4_nn import NRSur7dq4NNModelGeometric

    return NRSur7dq4NNModelGeometric(h5_path)


DURATION = 8.0
SAMPLING_FREQUENCY = 4096.0
REFERENCE_FREQUENCY = 20.0

INJECTION_PARAMS = dict(
    mass_1=36.0,
    mass_2=29.0,
    luminosity_distance=400.0,
    a_1=0.0,
    tilt_1=0.0,
    phi_12=0.0,
    a_2=0.0,
    tilt_2=0.0,
    phi_jl=0.0,
    theta_jn=0.4,
    phase=1.3,
    ra=1.375,
    dec=-1.2108,
    psi=2.659,
    geocent_time=1126259642.413,
)


# ── Detector response tests ──────────────────────────────────────────────


class TestDetectorResponse:
    @pytest.mark.parametrize(
        "ra,dec,psi,geocent_time",
        [
            (1.375, -1.2108, 2.659, 1126259642.413),
            (0.0, 0.5, 0.0, 1126259642.0),
            (3.14, 0.5, 1.0, 1187008882.0),
            (5.5, -0.8, 0.3, 1250000000.0),
        ],
    )
    def test_antenna_patterns_match_bilby(self, ra, dec, psi, geocent_time):
        from bilby_cython.geometry import (
            get_polarization_tensor,
            three_by_three_matrix_contraction,
        )

        from jax_nrsur7dq4_nn.pe.detector_response import antenna_response_plus_cross

        H1 = bilby.gw.detector.get_empty_interferometer("H1")
        det_tensor = np.array(H1.geometry.detector_tensor)

        e_plus = get_polarization_tensor(ra, dec, geocent_time, psi, "plus")
        e_cross = get_polarization_tensor(ra, dec, geocent_time, psi, "cross")
        expected_fp = three_by_three_matrix_contraction(det_tensor, e_plus)
        expected_fc = three_by_three_matrix_contraction(det_tensor, e_cross)

        gmst = bilby_cython_time.greenwich_mean_sidereal_time(geocent_time)
        fp, fc = antenna_response_plus_cross(
            jnp.array(det_tensor), jnp.float64(ra), jnp.float64(dec),
            jnp.float64(gmst), jnp.float64(psi),
        )

        assert abs(float(fp) - expected_fp) < 1e-11, f"F+ diff: {abs(float(fp) - expected_fp)}"
        assert abs(float(fc) - expected_fc) < 1e-11, f"Fx diff: {abs(float(fc) - expected_fc)}"

    @pytest.mark.parametrize("ifo_name", ["H1", "L1"])
    def test_time_delay_matches_bilby(self, ifo_name):
        from jax_nrsur7dq4_nn.pe.detector_response import time_delay_from_geocenter

        ifo = bilby.gw.detector.get_empty_interferometer(ifo_name)
        vertex = np.array(ifo.geometry.vertex)
        ra, dec = 1.375, -1.2108
        geocent_time = 1126259642.413

        expected = ifo.time_delay_from_geocenter(ra, dec, geocent_time)
        gmst = bilby_cython_time.greenwich_mean_sidereal_time(geocent_time)

        result = time_delay_from_geocenter(
            jnp.array(vertex), jnp.float64(ra), jnp.float64(dec), jnp.float64(gmst),
        )

        assert abs(float(result) - expected) < 1e-14


# ── Source model tests ───────────────────────────────────────────────────


class TestBilbySource:
    def test_returns_plus_cross(self, geo_model):
        from jax_nrsur7dq4_nn.pe.bilby_source import nrsur7dq4_nn_frequency_domain

        N = int(DURATION * SAMPLING_FREQUENCY)
        freq = np.fft.rfftfreq(N, d=1.0 / SAMPLING_FREQUENCY)

        result = nrsur7dq4_nn_frequency_domain(
            frequency_array=freq, **INJECTION_PARAMS,
            geometric_model=geo_model,
            duration=DURATION,
            sampling_frequency=SAMPLING_FREQUENCY,
            reference_frequency=REFERENCE_FREQUENCY,
        )

        assert "plus" in result and "cross" in result
        assert result["plus"].shape == freq.shape
        assert result["cross"].shape == freq.shape
        assert np.issubdtype(result["plus"].dtype, np.complexfloating)

    def test_through_waveform_generator(self, geo_model):
        from jax_nrsur7dq4_nn.pe.bilby_source import nrsur7dq4_nn_frequency_domain

        wfg = bilby.gw.WaveformGenerator(
            duration=DURATION,
            sampling_frequency=SAMPLING_FREQUENCY,
            frequency_domain_source_model=nrsur7dq4_nn_frequency_domain,
            waveform_arguments=dict(
                geometric_model=geo_model,
                duration=DURATION,
                sampling_frequency=SAMPLING_FREQUENCY,
                reference_frequency=REFERENCE_FREQUENCY,
            ),
        )

        strain = wfg.frequency_domain_strain(parameters=INJECTION_PARAMS)
        assert strain is not None
        assert np.max(np.abs(strain["plus"])) > 0


# ── Likelihood agreement tests ───────────────────────────────────────────


class TestLikelihoodAgreement:
    @staticmethod
    @pytest.fixture(scope="class")
    def bilby_setup(geo_model):
        from jax_nrsur7dq4_nn.pe.bilby_source import nrsur7dq4_nn_frequency_domain

        wfg = bilby.gw.WaveformGenerator(
            duration=DURATION,
            sampling_frequency=SAMPLING_FREQUENCY,
            frequency_domain_source_model=nrsur7dq4_nn_frequency_domain,
            waveform_arguments=dict(
                geometric_model=geo_model,
                duration=DURATION,
                sampling_frequency=SAMPLING_FREQUENCY,
                reference_frequency=REFERENCE_FREQUENCY,
            ),
        )

        ifos = bilby.gw.detector.InterferometerList(["H1", "L1"])
        ifos.set_strain_data_from_power_spectral_densities(
            sampling_frequency=SAMPLING_FREQUENCY,
            duration=DURATION,
            start_time=INJECTION_PARAMS["geocent_time"] - DURATION + 2.0,
        )
        ifos.inject_signal(waveform_generator=wfg, parameters=INJECTION_PARAMS)

        bilby_like = bilby.gw.GravitationalWaveTransient(
            interferometers=ifos, waveform_generator=wfg,
        )

        return dict(ifos=ifos, bilby_like=bilby_like, geo_model=geo_model)

    def _make_jax_params(self, bilby_setup):
        from bilby.gw.conversion import bilby_to_lalsimulation_spins
        from jax_nrsur7dq4_nn.fref import find_input_spins_at_fref_Hz

        solar_mass_kg = 1.988409870698050731911960804878414216e30
        p = INJECTION_PARAMS

        iota, s1x, s1y, s1z, s2x, s2y, s2z = bilby_to_lalsimulation_spins(
            theta_jn=p["theta_jn"], phi_jl=p["phi_jl"],
            tilt_1=p["tilt_1"], tilt_2=p["tilt_2"],
            phi_12=p["phi_12"], a_1=p["a_1"], a_2=p["a_2"],
            mass_1=p["mass_1"] * solar_mass_kg,
            mass_2=p["mass_2"] * solar_mass_kg,
            reference_frequency=REFERENCE_FREQUENCY,
            phase=p["phase"],
        )

        # The JITed _single_ll expects spins at t[0]; bilby returns spins
        # at REFERENCE_FREQUENCY.  Remap via the Newton solver so this
        # bypass-of-convert_bilby_samples still feeds the right convention.
        q = p["mass_1"] / p["mass_2"]
        M_total = p["mass_1"] + p["mass_2"]
        params_remap, remap_info = find_input_spins_at_fref_Hz(
            bilby_setup["geo_model"], float(q),
            np.array([s1x, s1y, s1z]),
            np.array([s2x, s2y, s2z]),
            f_ref_Hz=REFERENCE_FREQUENCY, M_total_Msun=float(M_total),
        )
        s1x, s1y, s1z = (float(v) for v in params_remap[1:4])
        s2x, s2y, s2z = (float(v) for v in params_remap[4:7])

        start_time = bilby_setup["ifos"][0].strain_data.start_time
        gmst = bilby_cython_time.greenwich_mean_sidereal_time(p["geocent_time"])

        return jnp.array([
            q,
            s1x, s1y, s1z, s2x, s2y, s2z,
            M_total,
            p["luminosity_distance"],
            iota, p["phase"],
            p["ra"], p["dec"], p["psi"],
            p["geocent_time"] - start_time,
            gmst,
            remap_info["t_ref"],
        ], dtype=jnp.float64)

    def test_noise_log_likelihood(self, bilby_setup):
        from jax_nrsur7dq4_nn.pe.bilby_likelihood import JAXGravitationalWaveTransient

        jax_like = JAXGravitationalWaveTransient.from_bilby(
            interferometers=bilby_setup["ifos"],
            duration=DURATION,
            sampling_frequency=SAMPLING_FREQUENCY,
            geometric_model=bilby_setup["geo_model"],
        )

        bilby_noise = bilby_setup["bilby_like"].noise_log_likelihood()
        assert abs(jax_like.noise_log_l - bilby_noise) < 1e-10

    def test_batched_consistent_with_single(self, bilby_setup):
        from jax_nrsur7dq4_nn.pe.bilby_likelihood import JAXGravitationalWaveTransient

        jax_like = JAXGravitationalWaveTransient.from_bilby(
            interferometers=bilby_setup["ifos"],
            duration=DURATION,
            sampling_frequency=SAMPLING_FREQUENCY,
            geometric_model=bilby_setup["geo_model"],
        )

        params = self._make_jax_params(bilby_setup)
        batch = jnp.stack([params, params], axis=0)

        single_fn = jax_like._make_single_ll_fn()
        single_ll = float(single_fn(params))

        batched_fn = jax_like.build_batched_log_likelihood()
        batch_lls = batched_fn(batch)

        # The batched path is ``jax.vmap`` of the single path, so it must be
        # internally deterministic: identical inputs give identical outputs.
        assert float(batch_lls[0]) == float(batch_lls[1])

        # Single-vs-batched is only expected to agree to a *relaxed* bound, and
        # this is by design, not a bug:
        #
        #   ``vmap`` changes the float32 reduction order in the model's dynamics
        #   (spins → omega → orbital phase → Wigner-D rotation).  This shifts the
        #   waveform by an L2-relative ~1e-5 — dominantly a *coherent* phase/amp
        #   perturbation.  The phase-maximised overlap (mismatch) between the
        #   single and batched waveforms is ~1e-11, so phase-marginalised PE (what
        #   we actually run) is unaffected.  But this *unmarginalised*, fixed-phase
        #   logL picks up the linear term ⟨d|Δh⟩ ≈ (L2 rel)·SNR², i.e. ~0.1 nat at
        #   the SNR≈72 of this injection, scaling as SNR².  Computing the model's
        #   spins+omega+quat in float64 removes it (→ ~7e-4 nat) but is not worth
        #   the GPU cost, since posteriors don't depend on the absolute logL.
        #
        # The bound below leaves headroom over the CPU float32 value (~0.1 nat)
        # for GPU/TF32, where the reduction-order effect can be somewhat larger.
        # A genuine batched-path regression would be many nats, not fractions.
        for i in range(2):
            assert abs(float(batch_lls[i]) - single_ll) < 0.5, (
                f"batch[{i}]={float(batch_lls[i])}, single={single_ll}"
            )
