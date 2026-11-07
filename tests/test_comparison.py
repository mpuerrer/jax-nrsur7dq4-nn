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


def _complex_mismatch(h_nn, h_gws):
    """Flat complex mismatch for a single complex time series.

    The absolute value of the complex inner product optimises over one
    constant phase rotation.  This is important for mode-by-mode comparisons:
    small reference-frame phase offsets enter each (l, m) mode as a constant
    factor, while the morphology is the physically meaningful check here.
    """
    h_nn = np.asarray(h_nn, dtype=np.complex128)
    h_gws = np.asarray(h_gws, dtype=np.complex128)
    inner12 = np.abs(np.vdot(h_gws, h_nn))
    norm_nn = np.vdot(h_nn, h_nn).real
    norm_gws = np.vdot(h_gws, h_gws).real
    if norm_nn == 0.0 and norm_gws == 0.0:
        return 0.0
    if norm_nn == 0.0 or norm_gws == 0.0:
        return 1.0
    return 1.0 - inner12 / np.sqrt(norm_nn * norm_gws)


# ── Test parameters ───────────────────────────────────────────────────────

# Each entry: (label, q, chiA, chiB)
# Parameters chosen in the interior of the space (q ∈ [1, 4], |chi| ≤ 0.8),
# away from the q → 4 boundary where accuracy degrades.
TEST_PARAMS = [
    ("near_equal_mass_zero_spin", # ue q>1 to avoid odd-m modes which should be 0 (messes up tests!)
     1.2, np.array([0., 0., 0.]),    np.array([0., 0., 0.])),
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
MODE_MISMATCH_THRESHOLD = 2e-3
MODE_WEAK_MISMATCH_THRESHOLD = 0.1 # large value for odd-m q=1, nonspinning modes

# GWSurrogate's regression tests compare each complex mode vector pointwise
# using an absolute tolerance floor plus a fraction of that mode's scale.  The
# NN is an approximate surrogate rather than a byte-for-byte regression target,
# so the scale fraction is intentionally much looser than gwsurrogate's own
# cross-platform regression tolerance.
#
# Corresponding gwsurrogate test_model_regression.py for NRSur7dq4
# quoted as a comment below for reference.
MODE_LOCAL_RTOL = 1e-5     # in gws... rtol = 1e-11
MODE_ATOL_FLOOR = 1e-7     # in gws... mode_atol_floor = 1e-12
MODE_SCALE_FRACTION = 1e-1 # in gws... mode_scale_fraction = 1e-7
MODE_WEAK_ATOL_FLOOR = 1e-3
MODE_WEAK_SCALE_FRACTION = 1e-1

# Modes below this norm fraction are still tested, but with weak-mode
# thresholds.  These modes have tiny amplitudes, so relative mismatch
# diagnostics are noisy even when absolute errors are small.
MODE_WEAK_NORM_FRACTION = 1e-5

MKS_TOTAL_MASS_MSUN = 60.0
MKS_DISTANCE_MPC = 400.0

# Output-interpolation regression.  The strain was once assembled on the 230
# native nodes (spacing up to ~37 M) and then splined, which aliases the
# higher modes near merger: flat mismatch 2.5e-4 for this inclined, strongly
# precessing case, against 1.2e-5 with the m' assembly (the network's own
# error).  The threshold sits between the two.
INTERP_CASE = ("strong_q3p5", 3.5, np.array([0.7, 0.0, 0.3]), np.array([-0.1, 0.0, 0.2]))
INTERP_INCLINATION = np.pi / 3
INTERP_MISMATCH_THRESHOLD = 5e-5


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
def test_inertial_modes_vs_gwsurrogate(label, q, chiA, chiB, model, gws_sur):
    """Each inertial-frame mode should match gwsurrogate.

    The polarization tests can hide mistakes because the spherical-harmonic
    projection sums all modes.  This checks the exposed native-grid modes
    directly against the mode dictionary returned by gwsurrogate when
    ``inclination`` is omitted.
    """
    t_gws, h_gws_modes, _ = gws_sur(
        q, chiA, chiB,
        f_low=0,
        times=np.asarray(model.t_native),
        units="dimensionless",
        ellMax=4,
    )

    params = jnp.array([q, *chiA, *chiB])
    d = model.get_modes(params)
    h_nn_modes = np.asarray(d["h_inertial"])

    np.testing.assert_allclose(t_gws, np.asarray(model.t_native), rtol=0, atol=1e-10)

    gws_norms = {
        mode: float(np.vdot(h, h).real)
        for mode, h in h_gws_modes.items()
    }
    weak_norm_cut = MODE_WEAK_NORM_FRACTION * max(gws_norms.values())

    checked_strong = []
    checked_weak = []
    worst_strong = (None, 0.0)
    worst_weak = (None, 0.0)
    for i, mode in enumerate(model.mode_list):
        is_weak = gws_norms[mode] < weak_norm_cut
        h_nn = h_nn_modes[i]
        h_gws = h_gws_modes[mode]
        mode_atol_floor = MODE_WEAK_ATOL_FLOOR if is_weak else MODE_ATOL_FLOOR
        mode_scale_fraction = MODE_WEAK_SCALE_FRACTION if is_weak else MODE_SCALE_FRACTION
        mode_atol = mode_atol_floor + mode_scale_fraction * np.max(np.abs(h_gws))
        mismatch_threshold = (
            MODE_WEAK_MISMATCH_THRESHOLD if is_weak else MODE_MISMATCH_THRESHOLD
        )
        err_msg = (
            f"{label}: failed pointwise mode check for "
            f"(ell={mode[0]}, m={mode[1]})"
        )

        # np.testing.assert_allclose applies `rtol` pointwise through
        #     |actual_i - desired_i| <= atol + rtol * |desired_i|
        np.testing.assert_allclose(
            h_nn,
            h_gws,
            rtol=MODE_LOCAL_RTOL, # local_rtol in gwsurrogate testing
            atol=mode_atol,
            err_msg=err_msg,
        )

        mm = _complex_mismatch(h_nn, h_gws)
        assert mm < mismatch_threshold, (
            f"{label}: mode {mode} mismatch {mm:.3e} exceeds "
            f"{mismatch_threshold}"
        )
        if is_weak:
            checked_weak.append(mode)
            if mm > worst_weak[1]:
                worst_weak = (mode, mm)
        else:
            checked_strong.append(mode)
            if mm > worst_strong[1]:
                worst_strong = (mode, mm)

    print(
        f"\n  {label}: checked {len(checked_strong)} strong modes "
        f"and {len(checked_weak)} weak modes; "
        f"worst strong {worst_strong[0]} mismatch = {worst_strong[1]:.3e}; "
        f"worst weak {worst_weak[0]} mismatch = {worst_weak[1]:.3e}"
    )

    assert checked_strong, f"{label}: no modes passed the strong-mode cut"
    assert len(checked_strong) + len(checked_weak) == len(model.mode_list)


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


def test_mks_waveform_vs_gwsurrogate(model, gws_sur):
    """Physical-units wrapper should match gwsurrogate's MKS scaling."""
    from jax_nrsur7dq4_nn import NRSur7dq4NNModel
    from jax_nrsur7dq4_nn.model import _MTSUN_SI

    label, q, chiA, chiB = TEST_PARAMS[2]
    params = jnp.array([q, *chiA, *chiB])

    t_scale = MKS_TOTAL_MASS_MSUN * _MTSUN_SI
    delta_t_s = (COMMON_TIMES[1] - COMMON_TIMES[0]) * t_scale
    t_start_s = COMMON_TIMES[0] * t_scale

    phys_model = NRSur7dq4NNModel(
        M_total_Msun=MKS_TOTAL_MASS_MSUN,
        dist_mpc=MKS_DISTANCE_MPC,
        delta_t_s=delta_t_s,
        t_start_s=t_start_s,
        geometric_model=model,
    )
    hp_nn, hc_nn = phys_model(params, inclination=INCLINATION, phi_ref=PHI_REF)
    times_s = phys_model.times_s

    t_gws, h_gws_complex, _ = gws_sur(
        q, chiA, chiB,
        M=MKS_TOTAL_MASS_MSUN,
        dist_mpc=MKS_DISTANCE_MPC,
        f_low=0,
        times=times_s,
        units="mks",
        inclination=INCLINATION,
        phi_ref=PHI_REF,
    )
    hp_gws = h_gws_complex.real.astype(np.float64)
    hc_gws = (-h_gws_complex.imag).astype(np.float64)

    np.testing.assert_allclose(t_gws, times_s, rtol=0, atol=1e-14)
    max_hp = np.max(np.abs(np.asarray(hp_nn)))
    max_hc = np.max(np.abs(np.asarray(hc_nn)))
    assert 1e-23 < max_hp < 1e-18
    assert 1e-23 < max_hc < 1e-18

    mm = _mismatch(np.asarray(hp_nn), np.asarray(hc_nn), hp_gws, hc_gws)
    print(f"\n  {label} MKS: mismatch = {mm:.3e}")

    assert mm < MISMATCH_THRESHOLD, (
        f"{label} MKS: mismatch {mm:.3e} exceeds threshold {MISMATCH_THRESHOLD}"
    )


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


def test_inclined_mismatch_below_strain_interpolation_floor(jitted_model, gws_sur):
    """Higher modes must not be aliased by interpolating from the native grid."""
    label, q, chiA, chiB = INTERP_CASE
    _, h_gws, _ = gws_sur(
        q, chiA, chiB, f_low=0, times=COMMON_TIMES, units="dimensionless",
        inclination=INTERP_INCLINATION, phi_ref=0.0,
    )
    hp_nn, hc_nn = jitted_model(jnp.array(COMMON_TIMES), jnp.array([q, *chiA, *chiB]),
                                inclination=INTERP_INCLINATION, phi_ref=0.0)
    mm = _mismatch(np.asarray(hp_nn), np.asarray(hc_nn), h_gws.real, -h_gws.imag)
    print(f"\n  {label} (iota=pi/3): mismatch = {mm:.3e}")
    assert mm < INTERP_MISMATCH_THRESHOLD, (
        f"{label}: mismatch {mm:.3e} exceeds {INTERP_MISMATCH_THRESHOLD} -- "
        "is the oscillating strain being interpolated from the native grid?"
    )
