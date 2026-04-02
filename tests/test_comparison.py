"""
End-to-end accuracy comparison: jax-nrsur7dq4-nn vs gwsurrogate NRSur7dq4.

Evaluates both models on a common uniform time grid and computes the
time-domain mismatch.  The mismatch is defined as

    MM = 1 - |<h_nn, h_gws>| / sqrt(|<h_nn, h_nn>| * |<h_gws, h_gws>|)

where the inner product is the complex Euclidean inner product on the
combined polarization h = hp + i*hc.  Optimised over a constant phase
rotation (but NOT over time shift or extrinsic parameters).

Expected performance (from end-to-end evaluation on the full parameter space):
    median MM ≈ 1e-3,  p95 MM ≈ 1.6e-2

The test threshold is 0.05 — generous enough to cover typical worst-case
parameters, tight enough to catch obviously broken assembly.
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
TEST_PARAMS = [
    ("equal_mass_zero_spin",
     1.0, np.array([0., 0., 0.]), np.array([0., 0., 0.])),
    ("typical_precessing",
     1.5, np.array([0.1, 0., 0.3]), np.array([-0.1, 0., 0.2])),
    ("unequal_aligned_spin",
     2.5, np.array([0., 0., 0.4]), np.array([0., 0., -0.3])),
    ("high_q_precessing",
     3.5, np.array([0.2, -0.1, 0.3]), np.array([-0.2, 0.1, -0.2])),
]

INCLINATION = np.pi / 4
PHI_REF = 0.2
# Start 1M inside the native grid to avoid the t < t_coorb[0] boundary check
# (t_native[0] ≈ -4299.999... so -4299.0 is safely inside)
COMMON_TIMES = np.linspace(-4299.0, 100.0, 4096)
MISMATCH_THRESHOLD = 0.05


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

    assert mm_hp < MISMATCH_THRESHOLD, f"{label}: hp mismatch {mm_hp:.3e}"
    assert mm_hc < MISMATCH_THRESHOLD, f"{label}: hc mismatch {mm_hc:.3e}"
