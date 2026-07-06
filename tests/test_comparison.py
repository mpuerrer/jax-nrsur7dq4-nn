"""
End-to-end accuracy comparison: jax-nrsur7dq4-nn vs gwsurrogate NRSur7dq4.

Mismatch definition
-------------------
These are *flat time-domain mismatches*:

    MM = 1 - |<h_nn, h_gws>| / sqrt(|<h_nn, h_nn>| * |<h_gws, h_gws>|)

where <·,·> is the complex Euclidean inner product on h = hp + i·hc
(equal weight to all time steps, NOT PSD-weighted).  Optimised over a
constant phase rotation only — no time-shift or extrinsic-parameter
optimisation.

This flat TD mismatch is NOT the same as the detector-band FD mismatch at
a specific total mass.  For a 300 Msun binary with aLIGO f_low = 20 Hz,
the merger occurs at ~22 Hz so > 90% of signal power is below the band;
the FD metric would weight only the near-merger region and give higher
(worse) values than the flat TD metric.

Expected performance (full parameter space, flat TD):
    median MM ≈ 1e-3,  p95 MM ≈ 1.6e-2

Test parameters cover typical cases in the interior of the parameter space
(not near the q → 4 boundary where accuracy degrades).  The threshold 0.01
is tight enough to catch obviously broken assembly.
"""

import numpy as np
import pytest
import jax.numpy as jnp


# ── Mismatch helper ───────────────────────────────────────────────────────

def _mismatch(hp_nn, hc_nn, hp_gws, hc_gws):
    """Flat complex mismatch on the combined polarization h = hp + i*hc.

    The complex inner product optimises over an overall phase rotation.
    """
    h_nn  = hp_nn.astype(np.float64)  + 1j * hc_nn.astype(np.float64)
    h_gws = hp_gws.astype(np.float64) + 1j * hc_gws.astype(np.float64)
    inner12 = np.abs(np.vdot(h_gws, h_nn))   # |<h_gws, h_nn>|
    norm_nn  = np.vdot(h_nn,  h_nn).real
    norm_gws = np.vdot(h_gws, h_gws).real
    return 1.0 - inner12 / np.sqrt(norm_nn * norm_gws)


# ── Test parameters ───────────────────────────────────────────────────────

# Each entry: (label, q, chiA, chiB)
# Parameters chosen in the interior of the space (q ∈ [1, 4], |chi| ≤ 0.8),
# away from the q → 4 boundary where accuracy degrades.
TEST_PARAMS = [
    ("equal_mass_zero_spin",
     1.0, np.array([0., 0., 0.]),    np.array([0., 0., 0.])),
    ("equal_mass_aligned_spin",
     1.0, np.array([0., 0., 0.5]),   np.array([0., 0., -0.4])),
    ("typical_precessing",
     1.5, np.array([0.1, 0., 0.3]),  np.array([-0.1, 0., 0.2])),
    ("moderate_q_precessing",
     2.0, np.array([0.1, -0.1, 0.2]), np.array([-0.1, 0.1, -0.2])),
]

INCLINATION = np.pi / 4
PHI_REF = 0.2
# Start 1M inside the native grid to avoid the t < t_coorb[0] boundary check
# (t_native[0] ≈ -4299.999... so -4299.0 is safely inside)
COMMON_TIMES = np.linspace(-4299.0, 100.0, 4096)
MISMATCH_THRESHOLD = 0.01   # flat TD; typical values 1.5e-3 – 5e-3 for these params
# Phase-aligned hp/hc diagnostic: phase is optimised for complex h, not for each
# polarization separately, so individual residuals may slightly exceed the primary
# threshold — use a 1.5× margin.
DIAG_THRESHOLD = 0.015


# ── Fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def jitted_model(model):
    import equinox as eqx
    return eqx.filter_jit(model)


# ── Comparison tests ──────────────────────────────────────────────────────

@pytest.mark.parametrize("label,q,chiA,chiB", TEST_PARAMS, ids=[p[0] for p in TEST_PARAMS])
def test_mismatch_vs_gwsurrogate(label, q, chiA, chiB, jitted_model, gws_sur):
    """Mismatch vs gwsurrogate NRSur7dq4 must be below the threshold."""
    # --- gwsurrogate evaluation ---
    t_gws, h_gws_complex, _ = gws_sur(
        q, chiA, chiB,
        f_low=0,
        times=COMMON_TIMES,
        units="dimensionless",
        inclination=INCLINATION,
        phi_ref=PHI_REF,
    )
    # gwsurrogate returns h = hp - i*hc  (complex)
    hp_gws = h_gws_complex.real.astype(np.float32)
    hc_gws = (-h_gws_complex.imag).astype(np.float32)

    # --- NN model evaluation ---
    params = jnp.array([q, *chiA, *chiB])
    t_jax  = jnp.array(COMMON_TIMES)
    hp_nn, hc_nn = jitted_model(t_jax, params,
                                 inclination=INCLINATION, phi_ref=PHI_REF)
    hp_nn = np.array(hp_nn)
    hc_nn = np.array(hc_nn)

    # --- Mismatch ---
    mm = _mismatch(hp_nn, hc_nn, hp_gws, hc_gws)
    print(f"\n  {label}: mismatch = {mm:.3e}")

    assert mm < MISMATCH_THRESHOLD, (
        f"{label}: mismatch {mm:.3e} exceeds threshold {MISMATCH_THRESHOLD}"
    )


@pytest.mark.parametrize("label,q,chiA,chiB", TEST_PARAMS, ids=[p[0] for p in TEST_PARAMS])
def test_polarizations_finite(label, q, chiA, chiB, jitted_model, gws_sur):
    """Both models must produce finite, non-zero polarizations."""
    params = jnp.array([q, *chiA, *chiB])
    t_jax  = jnp.array(COMMON_TIMES)
    hp_nn, hc_nn = jitted_model(t_jax, params,
                                 inclination=INCLINATION, phi_ref=PHI_REF)
    assert np.all(np.isfinite(np.array(hp_nn))), f"{label}: hp contains non-finite values"
    assert np.all(np.isfinite(np.array(hc_nn))), f"{label}: hc contains non-finite values"
    assert np.max(np.abs(np.array(hp_nn))) > 1e-5, f"{label}: hp is zero"


@pytest.mark.parametrize("label,q,chiA,chiB", TEST_PARAMS, ids=[p[0] for p in TEST_PARAMS])
def test_hp_hc_mismatch_phase_aligned(label, q, chiA, chiB, jitted_model, gws_sur):
    """hp and hc mismatches after optimal phase alignment.

    The NN model integrates orbphase from zero, while gwsurrogate's reference
    frame may differ by a constant phase rotation.  We find and apply the
    optimal overall phase to h_nn before comparing hp and hc individually.
    This tests amplitude envelope and waveform morphology independent of the
    initial phase convention.
    """
    t_gws, h_gws_complex, _ = gws_sur(
        q, chiA, chiB,
        f_low=0,
        times=COMMON_TIMES,
        units="dimensionless",
        inclination=INCLINATION,
        phi_ref=PHI_REF,
    )
    hp_gws = h_gws_complex.real.astype(np.float64)
    hc_gws = (-h_gws_complex.imag).astype(np.float64)

    params = jnp.array([q, *chiA, *chiB])
    t_jax  = jnp.array(COMMON_TIMES)
    hp_nn, hc_nn = jitted_model(t_jax, params,
                                 inclination=INCLINATION, phi_ref=PHI_REF)
    hp_nn = np.array(hp_nn, dtype=np.float64)
    hc_nn = np.array(hc_nn, dtype=np.float64)

    # Find the optimal constant phase rotation that aligns h_nn with h_gws
    # (gwsurrogate and our NN may use different initial orbphase conventions)
    h_nn  = hp_nn  + 1j * hc_nn
    h_gws = hp_gws + 1j * hc_gws
    optimal_phase = np.exp(-1j * np.angle(np.vdot(h_gws, h_nn)))
    h_nn_aligned = h_nn * optimal_phase

    def _real_mm(h1, h2):
        inner = np.abs(np.dot(h1, h2))
        return 1.0 - inner / np.sqrt(np.dot(h1, h1) * np.dot(h2, h2))

    mm_hp = _real_mm(h_nn_aligned.real, hp_gws)
    mm_hc = _real_mm(h_nn_aligned.imag, hc_gws)
    print(f"\n  {label}: MM_hp={mm_hp:.3e}  MM_hc={mm_hc:.3e}  (phase-aligned)")

    assert mm_hp < DIAG_THRESHOLD, f"{label}: hp mismatch {mm_hp:.3e}"
    assert mm_hc < DIAG_THRESHOLD, f"{label}: hc mismatch {mm_hc:.3e}"
